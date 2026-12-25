// SPDX-License-Identifier: Apache-2.0
//! P4 performance/allocator probe (native Windows x86-64 validation host).
//!
//! A counting #[global_allocator] gives exact allocator call counts and bytes
//! for this process. Peak RSS comes from GetProcessMemoryInfo. Numbers are
//! specific to this probe build; they are not inferred from code size.

use edge_core::Tensor;
use edge_runtime::{read_tensor_file, ExecutionOptions, Runtime, SimdMode};
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static REALLOCS: AtomicU64 = AtomicU64::new(0);
static DEALLOCS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        pointer
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        pointer
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let result = unsafe { System.realloc(pointer, layout, new_size) };
        if !result.is_null() {
            REALLOCS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        }
        result
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        DEALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn alloc_snapshot() -> (u64, u64) {
    (
        ALLOCS.load(Ordering::Relaxed) + REALLOCS.load(Ordering::Relaxed),
        ALLOC_BYTES.load(Ordering::Relaxed),
    )
}

#[cfg(windows)]
#[repr(C)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[cfg(windows)]
fn rss() -> (u64, u64) {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
    }
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    let mut counters = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    let ok = unsafe {
        GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut counters,
            std::mem::size_of::<ProcessMemoryCounters>() as u32,
        )
    };
    if ok != 0 {
        (
            counters.peak_working_set_size as u64,
            counters.working_set_size as u64,
        )
    } else {
        (0, 0)
    }
}

#[cfg(not(windows))]
fn rss() -> (u64, u64) {
    (0, 0)
}

struct Fixture {
    key: &'static str,
    model: &'static str,
    input: &'static str,
    expected: &'static str,
    input_name: &'static str,
    output_name: &'static str,
}

const CASES: &[Fixture] = &[
    Fixture {
        key: "tiny_mlp",
        model: "models/tiny_mlp.onnx",
        input: "models/tiny_mlp_input.etnf",
        expected: "models/tiny_mlp_expected.etnf",
        input_name: "x",
        output_name: "y",
    },
    Fixture {
        key: "bench_medium_mlp",
        model: "models/p1/p1_bench_medium_mlp.onnx",
        input: "models/p1/p1_bench_medium_mlp_x.etnf",
        expected: "models/p1/bench_medium_mlp_y_expected.etnf",
        input_name: "x",
        output_name: "y",
    },
    Fixture {
        key: "bench_matmul_large",
        model: "models/p1/p1_bench_matmul_large.onnx",
        input: "models/p1/p1_bench_matmul_large_a.etnf",
        expected: "models/p1/bench_matmul_large_Y_expected.etnf",
        input_name: "A",
        output_name: "Y",
    },
    Fixture {
        key: "sensor_classifier",
        model: "models/p1/p1_sensor_classifier.onnx",
        input: "models/p1/p1_bench_sensor_x.etnf",
        expected: "models/p1/sensor_classifier_probs_expected.etnf",
        input_name: "x",
        output_name: "probs",
    },
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn percentile(sorted: &[u64], percent: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let index = (((sorted.len() - 1) as f64) * percent / 100.0).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn main() {
    let main_start = Instant::now();
    let args: Vec<String> = env::args().skip(1).collect();
    let mut case_key = "tiny_mlp".to_string();
    let mut mode = "auto".to_string();
    let mut threads = 1usize;
    let mut runs = 500usize;
    let mut output: Option<PathBuf> = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--case" => {
                case_key = args[index + 1].clone();
                index += 2;
            }
            "--mode" => {
                mode = args[index + 1].clone();
                index += 2;
            }
            "--threads" => {
                threads = args[index + 1].parse().unwrap();
                index += 2;
            }
            "--runs" => {
                runs = args[index + 1].parse().unwrap();
                index += 2;
            }
            "--output" => {
                output = Some(PathBuf::from(&args[index + 1]));
                index += 2;
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
    }
    let root = repo_root();
    let fixture = CASES
        .iter()
        .find(|item| item.key == case_key)
        .unwrap_or_else(|| {
            eprintln!("unknown case {case_key}");
            std::process::exit(2);
        });
    let simd_mode = if mode == "scalar" {
        SimdMode::Scalar
    } else {
        SimdMode::Auto
    };
    let options = ExecutionOptions {
        threads,
        ..ExecutionOptions::default()
    };
    let input_tensor = read_tensor_file(root.join(fixture.input)).unwrap();
    let expected_tensor = read_tensor_file(root.join(fixture.expected)).unwrap();
    let mut inputs_owned: BTreeMap<String, Tensor> = BTreeMap::new();
    inputs_owned.insert(fixture.input_name.to_string(), input_tensor);
    let shared: BTreeMap<String, std::sync::Arc<Tensor>> = inputs_owned
        .iter()
        .map(|(name, tensor)| (name.clone(), std::sync::Arc::new(tensor.clone())))
        .collect();

    // Cold path: in-process main() entry -> runtime + model + session ready.
    let runtime = Runtime::with_defaults().unwrap();
    let model = runtime.load_onnx_file(root.join(fixture.model)).unwrap();
    let mut session = runtime
        .create_session_with_simd(&model, options.clone(), simd_mode)
        .unwrap();
    let cold_start_ns = main_start.elapsed().as_nanos() as u64;

    // Model load latency (separate samples; excludes session compile).
    let mut load_samples = Vec::new();
    let mut load_alloc = (0u64, 0u64);
    for sample in 0..9 {
        if sample == 2 {
            ALLOCS.store(0, Ordering::Relaxed);
            REALLOCS.store(0, Ordering::Relaxed);
            ALLOC_BYTES.store(0, Ordering::Relaxed);
        }
        let started = Instant::now();
        let loaded = runtime.load_onnx_file(root.join(fixture.model)).unwrap();
        let elapsed = started.elapsed().as_nanos() as u64;
        if sample == 2 {
            load_alloc = alloc_snapshot();
        }
        drop(loaded);
        if sample >= 2 {
            load_samples.push(elapsed);
        }
    }
    let model_load_median_ns = median(&mut load_samples.clone());
    let mut session_samples = Vec::new();
    for _ in 0..9 {
        let started = Instant::now();
        let created = runtime
            .create_session_with_simd(&model, options.clone(), simd_mode)
            .unwrap();
        session_samples.push(started.elapsed().as_nanos() as u64);
        drop(created);
    }
    let session_compile_median_ns = median(&mut session_samples);

    // First inference after session compile (no warmup).
    let first_start = Instant::now();
    let first_alloc_start = alloc_snapshot();
    let first_result = session.run_named_shared(&shared).unwrap();
    let first_wall_ns = first_start.elapsed().as_nanos() as u64;
    let first_alloc_end = alloc_snapshot();
    let first_output = first_result
        .output(fixture.output_name)
        .unwrap()
        .as_f32()
        .unwrap()
        .to_vec();
    let expected = expected_tensor.as_f32().unwrap();
    let first_max_abs = first_output
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let first_workspace_peak = first_result.stats().workspace.peak_in_use_bytes;
    let first_workspace_allocations = first_result.stats().workspace.allocations;
    let first_workspace_reuses = first_result.stats().workspace.reuses;
    let first_nodes = first_result.stats().nodes_executed;
    drop(first_result);

    // Warmup then steady-state loop (shared path, selected mode/threads).
    for _ in 0..10 {
        let _ = session.run_named_shared(&shared).unwrap();
    }
    let warm_alloc_start = alloc_snapshot();
    let warm_start = Instant::now();
    let mut warm_samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let started = Instant::now();
        let result = session.run_named_shared(&shared).unwrap();
        let elapsed = started.elapsed().as_nanos() as u64;
        drop(result);
        warm_samples.push(elapsed);
    }
    let warm_total_ns = warm_start.elapsed().as_nanos() as u64;
    let warm_alloc_end = alloc_snapshot();

    // Owned-input path (old API) for allocation/copy comparison (Auto only, same runs).
    let mut owned_session = runtime
        .create_session_with_simd(&model, options.clone(), simd_mode)
        .unwrap();
    for _ in 0..10 {
        let _ = owned_session.run_named(&inputs_owned).unwrap();
    }
    let owned_alloc_start = alloc_snapshot();
    let mut owned_samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let started = Instant::now();
        let result = owned_session.run_named(&inputs_owned).unwrap();
        owned_samples.push(started.elapsed().as_nanos() as u64);
        drop(result);
    }
    let owned_alloc_end = alloc_snapshot();
    // P5: repeat shared measurement after owned to test order/thermal effects
    // (P4 saw a sensor_classifier shared-vs-owned inversion).
    let mut after_owned_samples = Vec::with_capacity(runs);
    for _ in 0..runs {
        let started = Instant::now();
        let result = session.run_named_shared(&shared).unwrap();
        after_owned_samples.push(started.elapsed().as_nanos() as u64);
        drop(result);
    }
    let warm_after_owned_p50_ns = median(&mut after_owned_samples);

    let mut sorted = warm_samples.clone();
    sorted.sort_unstable();
    let (peak_rss, working_set) = rss();
    let p50 = percentile(&sorted, 50.0);
    let p95 = percentile(&sorted, 95.0);
    let p99 = percentile(&sorted, 99.0);
    let mean = sorted.iter().sum::<u64>() / sorted.len() as u64;
    let throughput = runs as f64 / (warm_total_ns as f64 / 1e9);
    let warm_allocs = warm_alloc_end.0 - warm_alloc_start.0;
    let warm_bytes = warm_alloc_end.1 - warm_alloc_start.1;
    let owned_allocs = owned_alloc_end.0 - owned_alloc_start.0;
    let owned_bytes = owned_alloc_end.1 - owned_alloc_start.1;
    let json = format!(
        "{{\"schema\":\"edge-alloc-probe-v1\",\"case\":\"{}\",\"mode\":\"{}\",\"threads\":{},\"runs\":{},\"workspace_peak_bytes\":{first_workspace_peak},\"workspace_allocations\":{first_workspace_allocations},\"workspace_reuses\":{first_workspace_reuses},\"nodes_executed\":{first_nodes},\"cold_start_ns\":{cold_start_ns},\"model_load\":{{\"median_ns\":{model_load_median_ns},\"alloc_calls\":{},\"alloc_bytes\":{},\"samples\":7}},\"session_compile\":{{\"median_ns\":{session_compile_median_ns},\"samples\":9}},\"first_inference\":{{\"wall_ns\":{first_wall_ns},\"alloc_calls\":{},\"alloc_bytes\":{},\"max_abs_vs_ort\":{first_max_abs:.9}}},\"warm\":{{\"p50_ns\":{p50},\"p95_ns\":{p95},\"p99_ns\":{p99},\"mean_ns\":{mean},\"min_ns\":{},\"max_ns\":{},\"throughput_runs_per_sec\":{throughput:.3},\"total_wall_ns\":{warm_total_ns},\"alloc_calls_per_run\":{:.3},\"alloc_bytes_per_run\":{:.1}}},\"owned\":{{\"p50_ns\":{},\"mean_ns\":{},\"alloc_calls_per_run\":{:.3},\"alloc_bytes_per_run\":{:.1},\"input_bytes\":{}}},\"warm_after_owned\":{{\"p50_ns\":{warm_after_owned_p50_ns}}},\"peak_rss_bytes\":{peak_rss},\"working_set_bytes\":{working_set},\"environment\":{{\"os\":\"{}\",\"arch\":\"{}\",\"runtime_version\":\"{}\",\"logical_cpus\":{},\"allocator\":\"counting global allocator wrapping std System; counts alloc/realloc calls incl. process internals during measured window\"}},\"allocation_note\":\"exact calls observed by counting global allocator; dealloc={}; not inferred\"}}",
        fixture.key,
        if mode == "scalar" { "scalar" } else { "auto" },
        threads,
        runs,
        load_alloc.0,
        load_alloc.1,
        (first_alloc_end.0 - first_alloc_start.0),
        (first_alloc_end.1 - first_alloc_start.1),
        sorted.first().copied().unwrap_or(0),
        sorted.last().copied().unwrap_or(0),
        warm_allocs as f64 / runs as f64,
        warm_bytes as f64 / runs as f64,
        median(&mut owned_samples.clone()),
        owned_samples.iter().sum::<u64>() / owned_samples.len() as u64,
        owned_allocs as f64 / runs as f64,
        owned_bytes as f64 / runs as f64,
        inputs_owned.values().map(|t| t.byte_len()).sum::<usize>(),
        std::env::consts::OS,
        std::env::consts::ARCH,
        env!("CARGO_PKG_VERSION"),
        std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1),
        DEALLOCS.load(Ordering::Relaxed)
    );
    if let Some(path) = output {
        fs::write(&path, format!("{json}\n")).unwrap();
    }
    println!("{json}");
}
