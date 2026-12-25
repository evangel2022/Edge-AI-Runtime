// SPDX-License-Identifier: Apache-2.0
//! P6 ABI 5 lifecycle safety suite: double free, stale/forged/wrong-type
//! handles, free-vs-inflight run, two concurrent frees, reverse free order and
//! registry leak checks. Uses only the exported C ABI.

#![allow(unused_unsafe)]

use edge_runtime::read_tensor_file;
use edge_runtime_c::{
    edge_abi_version, edge_error_code, edge_error_free, edge_error_message, edge_live_handle_count,
    edge_model_free, edge_result_free, edge_result_output_count, edge_result_output_f32,
    edge_result_output_name, edge_runtime_free, edge_runtime_load_onnx_bytes,
    edge_runtime_load_onnx_file, edge_runtime_new, edge_session_clear_inputs, edge_session_free,
    edge_session_memory_report, edge_session_new_ex, edge_session_run, edge_session_set_input,
    edge_session_simd_active, EdgeError, EdgeMemoryReport, EdgeModel, EdgeResult, EdgeRuntime,
    EdgeSession,
};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

fn repo_path(relative: &str) -> PathBuf {
    if let Ok(data_dir) = std::env::var("EDGE_DATA_DIR") {
        return Path::new(&data_dir).join(relative);
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

unsafe fn take_error(error: *mut EdgeError) -> String {
    if error.is_null() {
        return "NULL_ERROR".into();
    }
    let code = unsafe { CStr::from_ptr(edge_error_code(error)) }
        .to_string_lossy()
        .into_owned();
    let message = unsafe { CStr::from_ptr(edge_error_message(error)) }
        .to_string_lossy()
        .into_owned();
    unsafe { edge_error_free(error) };
    format!("{code}: {message}")
}

unsafe fn expect_run_error(session: *mut EdgeSession) -> String {
    let mut error: *mut EdgeError = ptr::null_mut();
    let result = unsafe { edge_session_run(session, &mut error) };
    assert!(
        result.is_null(),
        "expected failure for invalid/busy session"
    );
    assert!(!error.is_null(), "expected EdgeError");
    unsafe { take_error(error) }
}

unsafe fn create_tiny(runtime: *mut EdgeRuntime) -> (*mut EdgeModel, *mut EdgeSession) {
    let mut error: *mut EdgeError = ptr::null_mut();
    let path = CString::new(repo_path("models/tiny_mlp.onnx").to_str().unwrap()).unwrap();
    let model = unsafe { edge_runtime_load_onnx_file(runtime, path.as_ptr(), &mut error) };
    assert!(!model.is_null(), "load failed: {}", unsafe {
        take_error(error)
    });
    let session = unsafe { edge_session_new_ex(runtime, model, 1, 0, 0, &mut error) };
    assert!(!session.is_null(), "session failed: {}", unsafe {
        take_error(error)
    });
    let input = read_tensor_file(repo_path("models/tiny_mlp_input.etnf")).unwrap();
    let values = input.as_f32().unwrap();
    let code = unsafe {
        edge_session_set_input(
            session,
            c"x".as_ptr(),
            1,
            [1u64, 4].as_ptr(),
            2,
            values.as_ptr().cast(),
            std::mem::size_of_val(values),
            &mut error,
        )
    };
    assert_eq!(code, 0, "set_input failed: {}", unsafe {
        take_error(error)
    });
    (model, session)
}

fn forged_handles() -> Vec<usize> {
    vec![
        1,
        0x1000,
        0xdead_beef,
        0x0000_2000_0000_0000, // current HANDLE_BASE range (not registered)
        usize::MAX,
        usize::MAX - 1,
        0x7fff_ffff_ffff,
    ]
}

#[test]
fn p6_handle_registry_lifecycle_suite() {
    assert_eq!(unsafe { edge_abi_version() }, 5);
    let baseline = unsafe { edge_live_handle_count() };
    assert_eq!(
        baseline, 0,
        "registry must start empty in this test process"
    );

    // --- 1. Forged / wrong-type handles never crash and fail deterministically.
    unsafe {
        for forged in forged_handles() {
            assert_eq!(edge_session_simd_active(forged as *const EdgeSession), -1);
            let message = expect_run_error(forged as *mut EdgeSession);
            assert!(
                message.contains("invalid") || message.contains("null"),
                "{message}"
            );
            assert_eq!(edge_result_output_count(forged as *const EdgeResult), 0);
            let mut error: *mut EdgeError = ptr::null_mut();
            assert!(edge_runtime_load_onnx_file(
                forged as *const EdgeRuntime,
                c"/nonexistent".as_ptr(),
                &mut error
            )
            .is_null());
            let _ = take_error(error);
            // Free of forged handles is a no-op.
            edge_runtime_free(forged as *mut EdgeRuntime);
            edge_model_free(forged as *mut EdgeModel);
            edge_session_free(forged as *mut EdgeSession);
            edge_result_free(forged as *mut EdgeResult);
            edge_error_free(forged as *mut EdgeError);
        }
        assert_eq!(edge_live_handle_count(), baseline);

        // Error accessors on stale/unknown non-null handles: static strings, no deref.
        let stale = 0xdead_beef_usize as *mut EdgeError;
        assert_eq!(
            CStr::from_ptr(edge_error_code(stale)).to_bytes(),
            b"INVALID_HANDLE"
        );
        assert!(CStr::from_ptr(edge_error_message(stale))
            .to_bytes()
            .starts_with(b"invalid"));
        edge_error_free(stale); // no-op
        assert_eq!(edge_live_handle_count(), baseline);
    }

    // --- 2. Create -> use -> double-free every handle type; stale accesses fail.
    unsafe {
        let mut error: *mut EdgeError = ptr::null_mut();
        let runtime = edge_runtime_new(&mut error);
        assert!(!runtime.is_null());
        let (model, session) = create_tiny(runtime);
        let result = edge_session_run(session, &mut error);
        assert!(!result.is_null(), "{}", take_error(error));
        let mut report = EdgeMemoryReport {
            model_constant_bytes: 0,
            input_bytes: 0,
            output_bytes: 0,
            workspace_peak_in_use_bytes: 0,
            workspace_reserved_bytes: 0,
            workspace_configured_limit_bytes: 0,
            worker_threads: 0,
            estimated_worker_stack_bytes: 0,
            observed_peak_with_worker_stacks_bytes: 0,
        };
        assert_eq!(
            edge_session_memory_report(session, result, &mut report, &mut error),
            0
        );
        assert_eq!(report.observed_peak_with_worker_stacks_bytes, 424);
        assert!(
            edge_live_handle_count() >= 4,
            "runtime+model+session+result"
        );

        // Capture a real error handle too.
        let mut bad_error: *mut EdgeError = ptr::null_mut();
        let bad = edge_runtime_load_onnx_bytes(runtime, b"bad".as_ptr(), 3, &mut bad_error);
        assert!(bad.is_null());
        assert!(!bad_error.is_null());

        // Wrong-type token: session used as runtime/model/result/error.
        let mut type_error: *mut EdgeError = ptr::null_mut();
        assert!(edge_runtime_load_onnx_file(
            session.cast(),
            c"/nonexistent".as_ptr(),
            &mut type_error
        )
        .is_null());
        let msg = take_error(type_error);
        assert!(msg.contains("invalid") && msg.contains("runtime"), "{msg}");
        assert_eq!(edge_result_output_count(session.cast()), 0);

        // Double free every handle.
        edge_result_free(result);
        edge_result_free(result);
        edge_session_free(session);
        edge_session_free(session);
        edge_model_free(model);
        edge_model_free(model);
        edge_runtime_free(runtime);
        edge_runtime_free(runtime);
        edge_error_free(bad_error);
        edge_error_free(bad_error);
        assert_eq!(edge_live_handle_count(), baseline, "all handles removed");

        // Post-free use is deterministic, not UB.
        let message = expect_run_error(session);
        assert!(
            message.contains("invalid") && message.contains("session"),
            "{message}"
        );
        assert_eq!(edge_session_simd_active(session), -1);
        assert_eq!(edge_result_output_count(result), 0);
        let mut out_name: *const i8 = ptr::null();
        let mut out_len = 0usize;
        let mut err: *mut EdgeError = ptr::null_mut();
        assert_eq!(
            edge_result_output_name(result, 0, &mut out_name, &mut out_len, &mut err),
            -1
        );
        let msg = take_error(err);
        assert!(msg.contains("invalid") && msg.contains("result"), "{msg}");
        let mut data: *const f32 = ptr::null();
        let mut shape: *const u64 = ptr::null();
        let (mut rank, mut len) = (0usize, 0usize);
        let mut err: *mut EdgeError = ptr::null_mut();
        assert_eq!(
            edge_result_output_f32(
                result,
                c"y".as_ptr(),
                &mut data,
                &mut shape,
                &mut rank,
                &mut len,
                &mut err
            ),
            -1
        );
        let msg = take_error(err);
        assert!(msg.contains("invalid") && msg.contains("result"), "{msg}");
        assert_eq!(
            CStr::from_ptr(edge_error_code(bad_error)).to_bytes(),
            b"INVALID_HANDLE"
        );
        // Clearing a stale session is a no-op; simd/memory report fail safely.
        edge_session_clear_inputs(session);
        assert_eq!(edge_session_simd_active(session), -1);
        let mut err: *mut EdgeError = ptr::null_mut();
        assert_eq!(
            edge_session_memory_report(session, result, &mut report, &mut err),
            -1
        );
        let _ = take_error(err);
        assert_eq!(edge_live_handle_count(), baseline);
    }

    // --- 3. Double-free with an error handle of the wrong type / NULL safety.
    unsafe {
        let mut error: *mut EdgeError = ptr::null_mut();
        let runtime = edge_runtime_new(&mut error);
        let bad = edge_runtime_load_onnx_bytes(runtime, b"x".as_ptr(), 1, &mut error);
        assert!(bad.is_null());
        assert!(!error.is_null());
        // Treating an error token as a runtime/model/session handle fails by type.
        let mut stray: *mut EdgeError = ptr::null_mut();
        assert!(edge_runtime_load_onnx_file(error.cast(), c"/x".as_ptr(), &mut stray).is_null());
        let _ = take_error(stray);
        assert_eq!(edge_session_simd_active(error.cast()), -1);
        edge_model_free(error.cast());
        edge_runtime_free(error.cast());
        // The error handle is still distinct and valid (wrong-type frees no-op).
        assert_ne!(edge_error_code(error), ptr::null());
        edge_error_free(error);
        edge_error_free(error);
        edge_runtime_free(runtime);
        edge_runtime_free(runtime);
        assert_eq!(edge_live_handle_count(), baseline);
    }

    // --- 4. Runtime and model freed before session: session stays usable (Arc).
    unsafe {
        let mut error: *mut EdgeError = ptr::null_mut();
        let runtime = edge_runtime_new(&mut error);
        let (model, session) = create_tiny(runtime);
        edge_runtime_free(runtime);
        edge_model_free(model);
        edge_runtime_free(runtime);
        edge_model_free(model);
        let result = edge_session_run(session, &mut error);
        assert!(
            !result.is_null(),
            "session must survive runtime/model free: {}",
            take_error(error)
        );
        let mut data: *const f32 = ptr::null();
        let mut shape: *const u64 = ptr::null();
        let (mut rank, mut len) = (0usize, 0usize);
        assert_eq!(
            edge_result_output_f32(
                result,
                c"y".as_ptr(),
                &mut data,
                &mut shape,
                &mut rank,
                &mut len,
                &mut error
            ),
            0
        );
        assert_eq!(len, 3);
        let sum: f32 = std::slice::from_raw_parts(data, len).iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "sum={sum}");
        edge_result_free(result);
        edge_session_free(session);
        assert_eq!(edge_live_handle_count(), baseline);
    }

    // --- 5. Two threads free the same session concurrently (one removes, others no-op).
    unsafe {
        let mut error: *mut EdgeError = ptr::null_mut();
        let runtime = edge_runtime_new(&mut error);
        let (model, session) = create_tiny(runtime);
        let address = session as usize;
        let barrier = Arc::new(Barrier::new(3));
        let mut joins = Vec::new();
        for _ in 0..2 {
            let barrier = Arc::clone(&barrier);
            joins.push(std::thread::spawn(move || {
                barrier.wait();
                unsafe { edge_session_free(address as *mut EdgeSession) };
            }));
        }
        barrier.wait();
        for join in joins {
            join.join().unwrap();
        }
        assert_eq!(edge_session_simd_active(session), -1);
        assert!(expect_run_error(session).contains("invalid"));
        edge_model_free(model);
        edge_runtime_free(runtime);
        assert_eq!(edge_live_handle_count(), baseline);
    }

    // --- 6. Free session while a run is in flight: free waits, run is safe.
    unsafe {
        // EDGE_FAST_TEST is used for sanitizer runs (TSan under QEMU TCG is very
        // slow on the 256^3 MatMul); the default regression keeps full coverage.
        let fast = std::env::var("EDGE_FAST_TEST").is_ok();
        let (model_file, input_file, input_name, dims, iterations): (
            &str,
            &str,
            CString,
            Vec<u64>,
            usize,
        ) = if fast {
            (
                "models/tiny_mlp.onnx",
                "models/tiny_mlp_input.etnf",
                CString::new("x").unwrap(),
                vec![1, 4],
                2,
            )
        } else {
            (
                "models/p1/p1_bench_matmul_large.onnx",
                "models/p1/p1_bench_matmul_large_a.etnf",
                CString::new("A").unwrap(),
                vec![256, 256],
                6,
            )
        };
        let path = CString::new(repo_path(model_file).to_str().unwrap()).unwrap();
        let input = read_tensor_file(repo_path(input_file)).unwrap();
        let values = input.as_f32().unwrap();
        for iteration in 0..iterations {
            let mut error: *mut EdgeError = ptr::null_mut();
            let runtime = edge_runtime_new(&mut error);
            let model = edge_runtime_load_onnx_file(runtime, path.as_ptr(), &mut error);
            assert!(!model.is_null());
            let session = edge_session_new_ex(runtime, model, 1, 0, 0, &mut error);
            assert!(!session.is_null());
            let code = edge_session_set_input(
                session,
                input_name.as_ptr(),
                1,
                dims.as_ptr(),
                dims.len(),
                values.as_ptr().cast(),
                std::mem::size_of_val(values),
                &mut error,
            );
            assert_eq!(code, 0);
            let address = session as usize;
            let barrier = Arc::new(Barrier::new(2));
            let started = Arc::new(AtomicUsize::new(0));
            let barrier_thread = Arc::clone(&barrier);
            let started_thread = Arc::clone(&started);
            let handle = std::thread::spawn(move || {
                let s = address as *mut EdgeSession;
                barrier_thread.wait();
                started_thread.store(1, Ordering::SeqCst);
                let mut err: *mut EdgeError = ptr::null_mut();
                let result = unsafe { edge_session_run(s, &mut err) };
                if result.is_null() {
                    let msg = unsafe { take_error(err) };
                    Err(msg)
                } else {
                    let count = unsafe { edge_result_output_count(result) };
                    let stats = unsafe { edge_runtime_c::edge_result_nodes_executed(result) };
                    unsafe { edge_result_free(result) };
                    Ok((count, stats))
                }
            });
            barrier.wait();
            while started.load(Ordering::SeqCst) == 0 {
                std::hint::spin_loop();
            }
            // Give the worker a moment to enter run; free must remain safe either way.
            std::thread::sleep(std::time::Duration::from_micros(50 + iteration as u64 * 40));
            let free_started = std::time::Instant::now();
            edge_session_free(session);
            let free_wait = free_started.elapsed();
            let outcome = handle.join().unwrap();
            match outcome {
                Ok((count, nodes)) => {
                    assert_eq!(count, 1);
                    assert_eq!(nodes, if fast { 6 } else { 1 });
                }
                Err(message) => {
                    assert!(
                        message.contains("invalid")
                            || message.contains("null")
                            || message.contains("busy"),
                        "unexpected in-flight error: {message}"
                    );
                }
            }
            // After free, the handle is always invalid.
            assert!(expect_run_error(session).contains("invalid"));
            edge_model_free(model);
            edge_runtime_free(runtime);
            assert_eq!(
                edge_live_handle_count(),
                baseline,
                "iteration {iteration} leaked; free_wait={free_wait:?}"
            );
        }
    }

    // --- 7. Repeated create/use/destroy + error-path cycles: no handle leaks.
    unsafe {
        let cycles = if std::env::var("EDGE_FAST_TEST").is_ok() {
            20
        } else {
            250
        };
        for _ in 0..cycles {
            let mut error: *mut EdgeError = ptr::null_mut();
            let runtime = edge_runtime_new(&mut error);
            assert!(!runtime.is_null());
            let (model, session) = create_tiny(runtime);
            let result = edge_session_run(session, &mut error);
            assert!(!result.is_null());
            edge_result_free(result);
            edge_session_free(session);
            edge_model_free(model);
            let bad = edge_runtime_load_onnx_bytes(runtime, b"not-onnx".as_ptr(), 8, &mut error);
            assert!(bad.is_null());
            edge_error_free(error);
            edge_runtime_free(runtime);
        }
        assert_eq!(edge_live_handle_count(), baseline);
    }
}
