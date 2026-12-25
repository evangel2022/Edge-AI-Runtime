// SPDX-License-Identifier: Apache-2.0
//! P9: compact ABI5 concurrency/error-path suite sized for Valgrind under QEMU.
//! Covers independent sessions, same-session busy, double free, free-vs-run,
//! runtime/model freed before session, stale handles and error recovery.
#![allow(clippy::manual_c_str_literals)]
use edge_runtime::read_tensor_file;
use edge_runtime_c::{
    edge_error_free, edge_live_handle_count, edge_model_free, edge_result_free,
    edge_result_output_count, edge_runtime_free, edge_runtime_load_onnx_bytes,
    edge_runtime_load_onnx_file, edge_runtime_new, edge_session_free, edge_session_new_ex,
    edge_session_run, edge_session_set_input, edge_session_simd_active, EdgeError, EdgeModel,
    EdgeRuntime, EdgeSession,
};
use std::ffi::CString;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

fn repo_path(relative: &str) -> PathBuf {
    if let Ok(data_dir) = std::env::var("EDGE_DATA_DIR") {
        return std::path::Path::new(&data_dir).join(relative);
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

fn tiny_model_path() -> CString {
    CString::new(repo_path("models/tiny_mlp.onnx").to_str().unwrap()).unwrap()
}

fn new_runtime_model_session() -> (*mut EdgeRuntime, *mut EdgeModel, *mut EdgeSession) {
    unsafe {
        let mut err: *mut EdgeError = ptr::null_mut();
        let rt = edge_runtime_new(&mut err);
        assert!(!rt.is_null());
        let model = edge_runtime_load_onnx_file(rt, tiny_model_path().as_ptr(), &mut err);
        assert!(!model.is_null(), "model load failed");
        let session = edge_session_new_ex(rt, model, 1, 0, 0, &mut err);
        assert!(!session.is_null(), "session new failed");
        let input = read_tensor_file(repo_path("models/tiny_mlp_input.etnf")).unwrap();
        let values = input.as_f32().unwrap();
        let code = edge_session_set_input(
            session,
            b"x\0".as_ptr().cast(),
            1,
            [1u64, 4].as_ptr(),
            2,
            values.as_ptr().cast(),
            std::mem::size_of_val(values),
            &mut err,
        );
        assert_eq!(code, 0);
        (rt, model, session)
    }
}

fn take_error(err: *mut EdgeError) -> String {
    if err.is_null() {
        return "NULL".into();
    }
    unsafe {
        edge_error_free(err);
    }
    "error".into()
}

#[test]
fn p9_concurrency_and_lifecycle_for_valgrind() {
    unsafe {
        // 1. Four independent sessions in parallel, each doing several runs.
        let (rt, model, initial_session) = new_runtime_model_session();
        edge_session_free(initial_session);
        let rt_addr = rt as usize;
        let model_addr = model as usize;
        let barrier = Arc::new(Barrier::new(5));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let mut err: *mut EdgeError = ptr::null_mut();
                let s = edge_session_new_ex(
                    rt_addr as *mut EdgeRuntime,
                    model_addr as *mut EdgeModel,
                    1,
                    0,
                    0,
                    &mut err,
                );
                assert!(!s.is_null());
                let input = read_tensor_file(repo_path("models/tiny_mlp_input.etnf")).unwrap();
                let values = input.as_f32().unwrap();
                assert_eq!(
                    edge_session_set_input(
                        s,
                        b"x\0".as_ptr().cast(),
                        1,
                        [1u64, 4].as_ptr(),
                        2,
                        values.as_ptr().cast(),
                        std::mem::size_of_val(values),
                        &mut err
                    ),
                    0
                );
                b.wait();
                for _ in 0..10 {
                    let mut e: *mut EdgeError = ptr::null_mut();
                    let result = edge_session_run(s, &mut e);
                    assert!(!result.is_null(), "independent run failed");
                    assert_eq!(edge_result_output_count(result), 1);
                    edge_result_free(result);
                    edge_result_free(result);
                }
                edge_session_free(s);
                edge_session_free(s);
                barrier_for_thread(&b);
            }));
        }
        barrier.wait();
        for h in handles {
            h.join().unwrap();
        }
        edge_model_free(model);
        edge_runtime_free(rt);
        assert_eq!(edge_live_handle_count(), 0);

        // 2. Same-session concurrent run: one succeeds, other busy (or invalid).
        let (rt, model, session) = new_runtime_model_session();
        let sess_addr = session as usize;
        let barrier = Arc::new(Barrier::new(3));
        let successes = Arc::new(AtomicUsize::new(0));
        let busy = Arc::new(AtomicUsize::new(0));
        let mut hs = Vec::new();
        for _ in 0..2 {
            let b = Arc::clone(&barrier);
            let sc = Arc::clone(&successes);
            let bc = Arc::clone(&busy);
            hs.push(std::thread::spawn(move || {
                b.wait();
                let mut e: *mut EdgeError = ptr::null_mut();
                let r = edge_session_run(sess_addr as *mut EdgeSession, &mut e);
                if r.is_null() {
                    take_error(e);
                    bc.fetch_add(1, Ordering::SeqCst);
                } else {
                    sc.fetch_add(1, Ordering::SeqCst);
                    edge_result_free(r);
                }
            }));
        }
        barrier.wait();
        for h in hs {
            h.join().unwrap();
        }
        // Tiny model can finish before the second thread starts; both outcomes
        // (one success + one busy, or two serialized successes) are valid.
        let s_ok = successes.load(Ordering::SeqCst);
        let b_ok = busy.load(Ordering::SeqCst);
        assert!(
            s_ok >= 1 && s_ok + b_ok == 2,
            "successes={s_ok} busy={b_ok}"
        );

        // 3. free-vs-run race (5 rounds) + stale handle checks.
        for i in 0..5 {
            let mut e: *mut EdgeError = ptr::null_mut();
            let s = edge_session_new_ex(rt, model, 1, 0, 0, &mut e);
            assert!(!s.is_null());
            let input = read_tensor_file(repo_path("models/tiny_mlp_input.etnf")).unwrap();
            let values = input.as_f32().unwrap();
            assert_eq!(
                edge_session_set_input(
                    s,
                    b"x\0".as_ptr().cast(),
                    1,
                    [1u64, 4].as_ptr(),
                    2,
                    values.as_ptr().cast(),
                    std::mem::size_of_val(values),
                    &mut e
                ),
                0
            );
            let addr = s as usize;
            let b = Arc::new(Barrier::new(2));
            let b2 = Arc::clone(&b);
            let h = std::thread::spawn(move || {
                b2.wait();
                let mut ee: *mut EdgeError = ptr::null_mut();
                let r = edge_session_run(addr as *mut EdgeSession, &mut ee);
                if r.is_null() {
                    take_error(ee);
                } else {
                    edge_result_free(r);
                }
            });
            b.wait();
            std::thread::sleep(std::time::Duration::from_micros(50 + i as u64 * 30));
            edge_session_free(s);
            edge_session_free(s);
            h.join().unwrap();
            let mut ee: *mut EdgeError = ptr::null_mut();
            let r = edge_session_run(s, &mut ee);
            if !r.is_null() {
                edge_result_free(r);
                panic!("stale run succeeded");
            } else {
                let _ = take_error(ee);
            }
            assert_eq!(edge_session_simd_active(s), -1);
        }
        // 4. Runtime/model freed before session still usable; then invalid ONNX error recovery.
        edge_model_free(model);
        edge_runtime_free(rt);
        let mut e: *mut EdgeError = ptr::null_mut();
        let r = edge_session_run(session, &mut e);
        assert!(!r.is_null(), "session must survive runtime/model free");
        edge_result_free(r);
        let mut e: *mut EdgeError = ptr::null_mut();
        let bad = edge_runtime_load_onnx_bytes(ptr::null_mut(), b"x".as_ptr().cast(), 1, &mut e);
        assert!(bad.is_null());
        let _ = take_error(e);
        edge_session_free(session);
        edge_session_free(session);
        assert_eq!(edge_live_handle_count(), 0);
    }
}

fn barrier_for_thread(_b: &Barrier) {}
