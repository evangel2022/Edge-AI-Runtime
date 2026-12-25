// SPDX-License-Identifier: Apache-2.0
use edge_runtime_c::{
    edge_abi_version, edge_error_free, edge_model_free, edge_result_free,
    edge_result_nodes_executed, edge_result_output_f32, edge_runtime_arch, edge_runtime_free,
    edge_runtime_load_onnx_file, edge_runtime_new, edge_session_free, edge_session_memory_report,
    edge_session_new_ex, edge_session_run, edge_session_set_input, edge_session_simd_active,
    EdgeError, EdgeMemoryReport,
};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;

fn repo_path(relative: &str) -> PathBuf {
    if let Ok(data_dir) = std::env::var("EDGE_DATA_DIR") {
        return Path::new(&data_dir).join(relative);
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

unsafe fn run_cycle(simd_mode: u32) -> (i32, EdgeMemoryReport) {
    let mut error: *mut EdgeError = ptr::null_mut();
    let runtime = unsafe { edge_runtime_new(&mut error) };
    assert!(error.is_null());
    assert!(!runtime.is_null());
    let path = CString::new(repo_path("models/tiny_mlp.onnx").to_str().unwrap()).unwrap();
    let model = unsafe { edge_runtime_load_onnx_file(runtime, path.as_ptr(), &mut error) };
    assert!(error.is_null());
    let session = unsafe { edge_session_new_ex(runtime, model, 1, 0, simd_mode, &mut error) };
    assert!(error.is_null());
    assert!(!session.is_null());
    let active = unsafe { edge_session_simd_active(session) };
    let name = CString::new("x").unwrap();
    let shape = [1u64, 4];
    let data = [0.2f32, -0.4, 0.7, 0.1];
    let code = unsafe {
        edge_session_set_input(
            session,
            name.as_ptr(),
            1,
            shape.as_ptr(),
            2,
            data.as_ptr().cast(),
            std::mem::size_of_val(&data),
            &mut error,
        )
    };
    assert_eq!(code, 0);
    let result = unsafe { edge_session_run(session, &mut error) };
    assert!(error.is_null());
    assert!(!result.is_null());
    assert_eq!(unsafe { edge_result_nodes_executed(result) }, 6);
    let mut out: *const f32 = ptr::null();
    let mut out_shape: *const u64 = ptr::null();
    let (mut rank, mut len) = (0usize, 0usize);
    let code = unsafe {
        edge_result_output_f32(
            result,
            c"y".as_ptr(),
            &mut out,
            &mut out_shape,
            &mut rank,
            &mut len,
            &mut error,
        )
    };
    assert_eq!(code, 0);
    let values = unsafe { std::slice::from_raw_parts(out, len) };
    let expected = [0.2624485f32, 0.4804634, 0.2570881];
    assert_eq!(values.len(), expected.len());
    assert!(values
        .iter()
        .zip(expected)
        .all(|(actual, target)| (actual - target).abs() < 1e-5));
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
    let code = unsafe { edge_session_memory_report(session, result, &mut report, &mut error) };
    assert_eq!(code, 0);
    assert_eq!(report.input_bytes, 16);
    assert_eq!(report.output_bytes, 12);
    assert_eq!(report.model_constant_bytes, 268);
    assert!(report.workspace_peak_in_use_bytes >= 128);
    assert_eq!(report.worker_threads, 1);
    assert_eq!(report.estimated_worker_stack_bytes, 0);
    assert_eq!(
        report.observed_peak_with_worker_stacks_bytes,
        report.model_constant_bytes
            + report.input_bytes
            + report.output_bytes
            + report.workspace_peak_in_use_bytes
    );
    unsafe {
        edge_result_free(result);
        edge_session_free(session);
        edge_model_free(model);
        edge_runtime_free(runtime);
    }
    (active, report)
}

#[test]
fn p3_abi_capability_and_memory_report_exports() {
    assert_eq!(edge_abi_version(), 5);
    let arch = unsafe { CStr::from_ptr(edge_runtime_arch()) }
        .to_str()
        .unwrap();
    assert!(matches!(arch, "x86_64" | "aarch64" | "riscv64"));
    let (auto_active, report) = unsafe { run_cycle(0) };
    assert!(auto_active == 0 || auto_active == 1);
    assert_eq!(report.output_bytes, 12);
    let (scalar_active, _) = unsafe { run_cycle(1) };
    assert_eq!(scalar_active, 0);
    // Invalid handles are safe.
    assert_eq!(unsafe { edge_session_simd_active(ptr::null()) }, -1);
    let mut error: *mut EdgeError = ptr::null_mut();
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
    let code =
        unsafe { edge_session_memory_report(ptr::null(), ptr::null(), &mut report, &mut error) };
    assert_eq!(code, -1);
    assert!(!error.is_null());
    unsafe { edge_error_free(error) };
}
