// SPDX-License-Identifier: Apache-2.0
//! P4 C ABI boundary tests: same-session concurrency policy, independent
//! sessions, and error recovery after invalid loads/inputs/workspace limits.

#![allow(unused_unsafe)]

use edge_runtime::read_tensor_file;
use edge_runtime_c::{
    edge_error_code, edge_error_free, edge_error_message, edge_model_free, edge_result_free,
    edge_result_nodes_executed, edge_result_output_f32, edge_runtime_free,
    edge_runtime_load_onnx_bytes, edge_runtime_load_onnx_file, edge_runtime_new, edge_session_free,
    edge_session_new_ex, edge_session_run, edge_session_set_input, EdgeError, EdgeSession,
};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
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
        return "null error handle".into();
    }
    unsafe {
        let code = CStr::from_ptr(edge_error_code(error))
            .to_string_lossy()
            .into_owned();
        let message = CStr::from_ptr(edge_error_message(error))
            .to_string_lossy()
            .into_owned();
        edge_error_free(error);
        format!("{code}: {message}")
    }
}

unsafe fn set_f32(
    session: *mut EdgeSession,
    name: &CStr,
    dims: &[u64],
    data: &[f32],
) -> Result<(), String> {
    let mut error: *mut EdgeError = ptr::null_mut();
    let code = unsafe {
        edge_session_set_input(
            session,
            name.as_ptr(),
            1,
            dims.as_ptr(),
            dims.len(),
            data.as_ptr().cast(),
            std::mem::size_of_val(data),
            &mut error,
        )
    };
    if code == 0 {
        Ok(())
    } else {
        Err(unsafe { take_error(error) })
    }
}

unsafe fn run_and_free(session: *mut EdgeSession) -> Result<usize, String> {
    let mut error: *mut EdgeError = ptr::null_mut();
    let result = unsafe { edge_session_run(session, &mut error) };
    if result.is_null() {
        Err(unsafe { take_error(error) })
    } else {
        let nodes = unsafe { edge_result_nodes_executed(result) };
        unsafe { edge_result_free(result) };
        Ok(nodes)
    }
}

#[test]
fn same_session_concurrent_calls_are_rejected_not_raced() {
    unsafe {
        let mut error: *mut EdgeError = ptr::null_mut();
        let runtime = edge_runtime_new(&mut error);
        assert!(!runtime.is_null());
        let path = CString::new(
            repo_path("models/p1/p1_bench_matmul_large.onnx")
                .to_str()
                .unwrap(),
        )
        .unwrap();
        let model = edge_runtime_load_onnx_file(runtime, path.as_ptr(), &mut error);
        assert!(!model.is_null(), "{}", take_error(error));
        let session = edge_session_new_ex(runtime, model, 1, 0, 0, &mut error);
        assert!(!session.is_null(), "{}", take_error(error));
        let input = read_tensor_file(repo_path("models/p1/p1_bench_matmul_large_a.etnf")).unwrap();
        let values = input.as_f32().unwrap();
        set_f32(session, c"A", &[256, 256], values).unwrap();

        let address = session as usize;
        let barrier = Arc::new(Barrier::new(4));
        let mut outcomes: Vec<Result<usize, String>> = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let barrier = Arc::clone(&barrier);
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    let session_ptr = address as *mut EdgeSession;
                    unsafe { run_and_free(session_ptr) }
                }));
            }
            for handle in handles {
                outcomes.push(handle.join().unwrap());
            }
        });
        let successes = outcomes.iter().filter(|item| item.is_ok()).count();
        let busy = outcomes
            .iter()
            .filter(|item| matches!(item, Err(message) if message.contains("session is busy")))
            .count();
        assert!(
            successes >= 1,
            "at least one concurrent call should win: {outcomes:?}"
        );
        assert!(
            busy >= 1,
            "expected busy rejection under contention: {outcomes:?}"
        );
        assert_eq!(
            successes + busy,
            outcomes.len(),
            "unexpected error under contention: {outcomes:?}"
        );
        assert!(outcomes
            .iter()
            .filter_map(|item| item.as_ref().err())
            .all(|message| message.contains("session is busy")));
        // Gate must be released; same session remains usable after contention.
        assert_eq!(run_and_free(session).unwrap(), 1);
        edge_session_free(session);
        edge_model_free(model);
        edge_runtime_free(runtime);
    }
}

#[test]
fn independent_sessions_run_in_parallel_and_errors_do_not_poison_runtime() {
    unsafe {
        let mut error: *mut EdgeError = ptr::null_mut();
        let runtime = edge_runtime_new(&mut error);
        assert!(!runtime.is_null());
        // Invalid ONNX must fail without corrupting the runtime; a valid load follows.
        let bad = b"not an onnx model";
        let bad_model = edge_runtime_load_onnx_bytes(runtime, bad.as_ptr(), bad.len(), &mut error);
        assert!(bad_model.is_null());
        let bad_message = take_error(error);
        assert!(
            bad_message.contains(':'),
            "missing stable error code: {bad_message}"
        );
        let path = CString::new(
            repo_path("models/p1/p1_bench_matmul_large.onnx")
                .to_str()
                .unwrap(),
        )
        .unwrap();
        let model = edge_runtime_load_onnx_file(runtime, path.as_ptr(), &mut error);
        assert!(
            !model.is_null(),
            "runtime not usable after bad ONNX: {}",
            take_error(error)
        );
        let expected =
            read_tensor_file(repo_path("models/p1/bench_matmul_large_Y_expected.etnf")).unwrap();
        let input = read_tensor_file(repo_path("models/p1/p1_bench_matmul_large_a.etnf")).unwrap();
        let values = input.as_f32().unwrap();
        let expected_values = expected.as_f32().unwrap();

        // Workspace limit error on one session does not affect another session.
        let limited = edge_session_new_ex(runtime, model, 1, 1, 0, &mut error);
        assert!(!limited.is_null(), "{}", take_error(error));
        set_f32(limited, c"A", &[256, 256], values).unwrap();
        let limited_error = run_and_free(limited).unwrap_err();
        assert!(
            limited_error.contains("out of memory") || limited_error.contains("allocation"),
            "{limited_error}"
        );
        edge_session_free(limited);

        let addresses: Vec<usize> = (0..4)
            .map(|_| {
                let session = edge_session_new_ex(runtime, model, 1, 0, 0, &mut error);
                assert!(!session.is_null(), "{}", take_error(error));
                set_f32(session, c"A", &[256, 256], values).unwrap();
                session as usize
            })
            .collect();
        let barrier = Arc::new(Barrier::new(4));
        let mut max_errors = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for address in addresses.iter().copied() {
                let barrier = Arc::clone(&barrier);
                handles.push(scope.spawn(move || {
                    barrier.wait();
                    let session = address as *mut EdgeSession;
                    let result = unsafe { edge_session_run(session, &mut ptr::null_mut()) };
                    assert!(!result.is_null());
                    let mut data: *const f32 = ptr::null();
                    let mut shape: *const u64 = ptr::null();
                    let (mut rank, mut len) = (0usize, 0usize);
                    let code = unsafe {
                        edge_result_output_f32(
                            result,
                            c"Y".as_ptr(),
                            &mut data,
                            &mut shape,
                            &mut rank,
                            &mut len,
                            &mut ptr::null_mut(),
                        )
                    };
                    assert_eq!(code, 0);
                    let actual = unsafe { std::slice::from_raw_parts(data, len) };
                    let max_abs = actual
                        .iter()
                        .zip(expected_values)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    unsafe { edge_result_free(result) };
                    max_abs
                }));
            }
            for handle in handles {
                max_errors.push(handle.join().unwrap());
            }
        });
        assert!(
            max_errors.iter().all(|error| *error <= 1e-4),
            "{max_errors:?}"
        );
        for address in addresses {
            edge_session_free(address as *mut EdgeSession);
        }
        // Wrong input shape, then valid input on a fresh session (error path recovery).
        let session = edge_session_new_ex(runtime, model, 1, 0, 0, &mut error);
        assert!(!session.is_null());
        let shape_error = set_f32(session, c"A", &[1, 4], &[0.0; 4]).unwrap_err();
        assert!(
            shape_error.contains("INVALID_SHAPE") || shape_error.contains("shape"),
            "{shape_error}"
        );
        set_f32(session, c"A", &[256, 256], values).unwrap();
        assert_eq!(run_and_free(session).unwrap(), 1);
        edge_session_free(session);
        edge_model_free(model);
        edge_runtime_free(runtime);
    }
}
