// SPDX-License-Identifier: Apache-2.0
use edge_runtime::read_tensor_file;
use edge_runtime_c::{
    edge_error_code, edge_error_free, edge_error_message, edge_model_free, edge_result_elapsed_ns,
    edge_result_free, edge_result_kernel_elapsed_ns, edge_result_nodes_executed,
    edge_result_output_copies, edge_result_output_count, edge_result_output_f32,
    edge_result_output_i32, edge_result_output_i64, edge_result_output_name, edge_result_output_u8,
    edge_result_workspace_allocations, edge_result_workspace_peak_bytes,
    edge_result_workspace_reuses, edge_runtime_backend_name, edge_runtime_device_name,
    edge_runtime_free, edge_runtime_load_onnx_bytes, edge_runtime_load_onnx_file, edge_runtime_new,
    edge_runtime_version, edge_session_clear_inputs, edge_session_free, edge_session_new,
    edge_session_run, edge_session_set_input, EdgeError, EdgeResult,
};
use std::ffi::{c_char, CStr, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::slice;

fn repo_path(relative: &str) -> PathBuf {
    if let Ok(data_dir) = std::env::var("EDGE_DATA_DIR") {
        return Path::new(&data_dir).join(relative);
    }
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

fn c_path(relative: &str) -> CString {
    CString::new(repo_path(relative).to_str().unwrap()).unwrap()
}

fn shape_u64(dims: &[usize]) -> Vec<u64> {
    dims.iter().map(|&dim| dim as u64).collect()
}

unsafe fn error_pair(error: *mut EdgeError) -> (String, String) {
    unsafe {
        assert!(!error.is_null(), "expected a non-null C API error");
        let code_pointer = edge_error_code(error);
        let message_pointer = edge_error_message(error);
        assert!(!code_pointer.is_null());
        assert!(!message_pointer.is_null());
        let code = CStr::from_ptr(code_pointer).to_str().unwrap().to_string();
        let message = CStr::from_ptr(message_pointer)
            .to_str()
            .unwrap()
            .to_string();
        edge_error_free(error);
        (code, message)
    }
}

unsafe fn expect_error(error: *mut EdgeError, expected_code: &str) -> String {
    let (code, message) = unsafe { error_pair(error) };
    assert_eq!(code, expected_code, "unexpected error: {message}");
    message
}

fn approx(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (*actual - *expected).abs() <= tolerance,
            "index {index}: {actual} vs {expected}"
        );
    }
}

#[test]
fn c_api_end_to_end_inference_owns_handles_and_reports_statistics() {
    unsafe {
        let version = CStr::from_ptr(edge_runtime_version()).to_str().unwrap();
        assert_eq!(version, "0.9.0");
        assert_eq!(
            CStr::from_ptr(edge_runtime_backend_name())
                .to_str()
                .unwrap(),
            "cpu"
        );
        assert_eq!(
            CStr::from_ptr(edge_runtime_device_name()).to_str().unwrap(),
            "cpu-sequential"
        );
        let mut error: *mut EdgeError = ptr::null_mut();
        let runtime = edge_runtime_new(&mut error);
        assert!(!runtime.is_null());
        assert!(error.is_null());
        let model_path = c_path("models/tiny_mlp.onnx");
        let model = edge_runtime_load_onnx_file(runtime, model_path.as_ptr(), &mut error);
        assert!(!model.is_null());
        assert!(error.is_null());

        // The byte loader is an independent entry point.
        let model_bytes = fs::read(repo_path("models/tiny_mlp.onnx")).unwrap();
        let bytes_runtime = edge_runtime_new(&mut error);
        let bytes_model = edge_runtime_load_onnx_bytes(
            bytes_runtime,
            model_bytes.as_ptr(),
            model_bytes.len(),
            &mut error,
        );
        assert!(!bytes_model.is_null());
        assert!(error.is_null());
        edge_model_free(bytes_model);
        edge_runtime_free(bytes_runtime);

        let session = edge_session_new(runtime, model, 1, 0, &mut error);
        assert!(!session.is_null());
        assert!(error.is_null());

        // Sessions retain their own Runtime and Model references.
        edge_model_free(model);
        edge_runtime_free(runtime);

        let input = read_tensor_file(repo_path("models/tiny_mlp_input.etnf")).unwrap();
        let expected = read_tensor_file(repo_path("models/tiny_mlp_expected.etnf")).unwrap();
        let input_shape = shape_u64(input.shape().dims());
        let name_x = CString::new("x").unwrap();
        let status = edge_session_set_input(
            session,
            name_x.as_ptr(),
            1,
            input_shape.as_ptr(),
            input_shape.len(),
            input.as_f32().unwrap().as_ptr().cast::<u8>(),
            input.byte_len(),
            &mut error,
        );
        assert_eq!(status, 0);
        assert!(error.is_null());
        let result = edge_session_run(session, &mut error);
        assert!(!result.is_null());
        assert!(error.is_null());
        assert_eq!(edge_result_output_count(result), 1);

        let mut name_pointer: *const c_char = ptr::null();
        let mut name_length = 0usize;
        assert_eq!(
            edge_result_output_name(result, 0, &mut name_pointer, &mut name_length, &mut error),
            0
        );
        assert!(error.is_null());
        assert!(!name_pointer.is_null());
        let output_name = slice::from_raw_parts(name_pointer.cast::<u8>(), name_length);
        assert_eq!(output_name, b"y");

        let mut data: *const f32 = ptr::null();
        let mut output_shape: *const u64 = ptr::null();
        let mut rank = 0usize;
        let mut length = 0usize;
        let y_name = CString::new("y").unwrap();
        assert_eq!(
            edge_result_output_f32(
                result,
                y_name.as_ptr(),
                &mut data,
                &mut output_shape,
                &mut rank,
                &mut length,
                &mut error,
            ),
            0
        );
        assert!(error.is_null());
        assert_eq!(rank, 2);
        assert_eq!(length, 3);
        assert_eq!(slice::from_raw_parts(output_shape, rank), &[1u64, 3]);
        let actual = slice::from_raw_parts(data, length);
        approx(actual, expected.as_f32().unwrap(), 1e-5);

        assert!(edge_result_elapsed_ns(result) > 0);
        assert!(edge_result_kernel_elapsed_ns(result) > 0);
        assert_eq!(edge_result_nodes_executed(result), 6);
        assert!(edge_result_workspace_peak_bytes(result) >= 64);
        assert_eq!(edge_result_workspace_allocations(result), 6);
        assert!(edge_result_workspace_reuses(result) > 0);
        assert_eq!(edge_result_output_copies(result), 1);

        // Wrong typed accessor is a clean error, not a type pun.
        let mut wrong_data: *const i32 = ptr::null();
        let mut wrong_shape: *const u64 = ptr::null();
        let mut wrong_rank = 0usize;
        let mut wrong_length = 0usize;
        assert_eq!(
            edge_result_output_i32(
                result,
                y_name.as_ptr(),
                &mut wrong_data,
                &mut wrong_shape,
                &mut wrong_rank,
                &mut wrong_length,
                &mut error,
            ),
            -1
        );
        let message = expect_error(error, "UNSUPPORTED_DTYPE");
        assert!(message.contains("f32"));
        error = ptr::null_mut();

        // Missing output name and out-of-range index are also clean errors.
        let missing_name = CString::new("missing").unwrap();
        assert_eq!(
            edge_result_output_f32(
                result,
                missing_name.as_ptr(),
                &mut data,
                &mut output_shape,
                &mut rank,
                &mut length,
                &mut error,
            ),
            -1
        );
        let _ = expect_error(error, "INVALID_ARGUMENT");
        error = ptr::null_mut();
        assert_eq!(
            edge_result_output_name(result, 5, &mut name_pointer, &mut name_length, &mut error),
            -1
        );
        let _ = expect_error(error, "INVALID_ARGUMENT");

        edge_result_free(result);
        edge_session_clear_inputs(session);
        edge_session_free(session);
    }
}

#[test]
fn c_api_validates_inputs_and_supports_i32_u8_and_i64_tensors() {
    unsafe {
        let mut error: *mut EdgeError = ptr::null_mut();
        let runtime = edge_runtime_new(&mut error);
        let model_path = c_path("models/integers.onnx");
        let model = edge_runtime_load_onnx_file(runtime, model_path.as_ptr(), &mut error);
        assert!(!model.is_null());
        let session = edge_session_new(runtime, model, 1, 0, &mut error);
        assert!(!session.is_null());

        // Running before required inputs exist reports a clean error.
        assert!(edge_session_run(session, &mut error).is_null());
        let message = expect_error(error, "INVALID_ARGUMENT");
        assert!(message.contains("missing input"));
        error = ptr::null_mut();

        let unknown = CString::new("unknown").unwrap();
        let scalar_shape = [1u64];
        let one_f32 = [1.0f32];
        assert_eq!(
            edge_session_set_input(
                session,
                unknown.as_ptr(),
                1,
                scalar_shape.as_ptr(),
                1,
                one_f32.as_ptr().cast::<u8>(),
                4,
                &mut error,
            ),
            -1
        );
        let _ = expect_error(error, "INVALID_ARGUMENT");
        error = ptr::null_mut();

        let x = read_tensor_file(repo_path("models/ints_x.etnf")).unwrap();
        let y = read_tensor_file(repo_path("models/ints_y.etnf")).unwrap();
        let flags = read_tensor_file(repo_path("models/ints_flags.etnf")).unwrap();
        let expected_i32 =
            read_tensor_file(repo_path("models/ints_out_i32_expected.etnf")).unwrap();
        let expected_u8 = read_tensor_file(repo_path("models/ints_out_u8_expected.etnf")).unwrap();
        let name_x = CString::new("x").unwrap();
        let name_y = CString::new("y").unwrap();
        let name_flags = CString::new("flags").unwrap();

        // Wrong shape and wrong dtype are rejected before storage is retained.
        let wrong_shape = [4u64];
        let wrong_values = [1i32, 2, 3, 4];
        assert_eq!(
            edge_session_set_input(
                session,
                name_x.as_ptr(),
                2,
                wrong_shape.as_ptr(),
                1,
                wrong_values.as_ptr().cast::<u8>(),
                16,
                &mut error,
            ),
            -1
        );
        let _ = expect_error(error, "INVALID_SHAPE");
        error = ptr::null_mut();
        let x_shape = shape_u64(x.shape().dims());
        assert_eq!(
            edge_session_set_input(
                session,
                name_x.as_ptr(),
                1,
                x_shape.as_ptr(),
                x_shape.len(),
                x.as_i32().unwrap().as_ptr().cast::<u8>(),
                x.byte_len(),
                &mut error,
            ),
            -1
        );
        let _ = expect_error(error, "UNSUPPORTED_DTYPE");
        error = ptr::null_mut();

        let y_shape = shape_u64(y.shape().dims());
        let flag_shape = shape_u64(flags.shape().dims());
        assert_eq!(
            edge_session_set_input(
                session,
                name_x.as_ptr(),
                2,
                x_shape.as_ptr(),
                x_shape.len(),
                x.as_i32().unwrap().as_ptr().cast::<u8>(),
                x.byte_len(),
                &mut error,
            ),
            0
        );
        assert_eq!(
            edge_session_set_input(
                session,
                name_y.as_ptr(),
                2,
                y_shape.as_ptr(),
                y_shape.len(),
                y.as_i32().unwrap().as_ptr().cast::<u8>(),
                y.byte_len(),
                &mut error,
            ),
            0
        );
        assert_eq!(
            edge_session_set_input(
                session,
                name_flags.as_ptr(),
                4,
                flag_shape.as_ptr(),
                flag_shape.len(),
                flags.as_u8().unwrap().as_ptr(),
                flags.byte_len(),
                &mut error,
            ),
            0
        );
        assert!(error.is_null());
        let result = edge_session_run(session, &mut error);
        assert!(!result.is_null());
        assert!(error.is_null());

        let name_out_i32 = CString::new("out_i32").unwrap();
        let name_out_u8 = CString::new("out_u8").unwrap();
        let mut i32_data: *const i32 = ptr::null();
        let mut i32_shape: *const u64 = ptr::null();
        let mut i32_rank = 0usize;
        let mut i32_len = 0usize;
        assert_eq!(
            edge_result_output_i32(
                result,
                name_out_i32.as_ptr(),
                &mut i32_data,
                &mut i32_shape,
                &mut i32_rank,
                &mut i32_len,
                &mut error,
            ),
            0
        );
        assert_eq!(i32_rank, 2);
        assert_eq!(slice::from_raw_parts(i32_shape, i32_rank), &[2u64, 2]);
        assert_eq!(
            slice::from_raw_parts(i32_data, i32_len),
            expected_i32.as_i32().unwrap()
        );
        let mut u8_data: *const u8 = ptr::null();
        let mut u8_shape: *const u64 = ptr::null();
        let mut u8_rank = 0usize;
        let mut u8_len = 0usize;
        assert_eq!(
            edge_result_output_u8(
                result,
                name_out_u8.as_ptr(),
                &mut u8_data,
                &mut u8_shape,
                &mut u8_rank,
                &mut u8_len,
                &mut error,
            ),
            0
        );
        assert_eq!(slice::from_raw_parts(u8_shape, u8_rank), &[3u64]);
        assert_eq!(
            slice::from_raw_parts(u8_data, u8_len),
            expected_u8.as_u8().unwrap()
        );
        edge_result_free(result);
        edge_session_free(session);
        edge_model_free(model);
        edge_runtime_free(runtime);

        // I64 input/output plus a scalar constant output.
        error = ptr::null_mut();
        let runtime = edge_runtime_new(&mut error);
        let model_path = c_path("models/i64_identity.onnx");
        let model = edge_runtime_load_onnx_file(runtime, model_path.as_ptr(), &mut error);
        let session = edge_session_new(runtime, model, 1, 0, &mut error);
        assert!(!session.is_null());
        let i64_input = read_tensor_file(repo_path("models/i64_input.etnf")).unwrap();
        let i64_expected = read_tensor_file(repo_path("models/i64_expected.etnf")).unwrap();
        let i64_shape = shape_u64(i64_input.shape().dims());
        let name_x = CString::new("x").unwrap();
        assert_eq!(
            edge_session_set_input(
                session,
                name_x.as_ptr(),
                3,
                i64_shape.as_ptr(),
                i64_shape.len(),
                i64_input.as_i64().unwrap().as_ptr().cast::<u8>(),
                i64_input.byte_len(),
                &mut error,
            ),
            0
        );
        let result = edge_session_run(session, &mut error);
        assert!(!result.is_null());
        let name_y = CString::new("y").unwrap();
        let mut i64_data: *const i64 = ptr::null();
        let mut i64_out_shape: *const u64 = ptr::null();
        let mut i64_rank = 0usize;
        let mut i64_len = 0usize;
        assert_eq!(
            edge_result_output_i64(
                result,
                name_y.as_ptr(),
                &mut i64_data,
                &mut i64_out_shape,
                &mut i64_rank,
                &mut i64_len,
                &mut error,
            ),
            0
        );
        assert_eq!(
            slice::from_raw_parts(i64_data, i64_len),
            i64_expected.as_i64().unwrap()
        );
        edge_result_free(result);
        edge_session_free(session);
        edge_model_free(model);
        edge_runtime_free(runtime);

        error = ptr::null_mut();
        let runtime = edge_runtime_new(&mut error);
        let model_path = c_path("models/constant_branch.onnx");
        let model = edge_runtime_load_onnx_file(runtime, model_path.as_ptr(), &mut error);
        let session = edge_session_new(runtime, model, 1, 0, &mut error);
        let const_x = read_tensor_file(repo_path("models/const_x.etnf")).unwrap();
        let const_shape = shape_u64(const_x.shape().dims());
        let name_x = CString::new("x").unwrap();
        assert_eq!(
            edge_session_set_input(
                session,
                name_x.as_ptr(),
                1,
                const_shape.as_ptr(),
                const_shape.len(),
                const_x.as_f32().unwrap().as_ptr().cast::<u8>(),
                const_x.byte_len(),
                &mut error,
            ),
            0
        );
        let result = edge_session_run(session, &mut error);
        assert!(!result.is_null());
        let label = CString::new("label").unwrap();
        let mut label_data: *const i64 = ptr::null();
        let mut label_shape: *const u64 = ptr::null();
        let mut label_rank = usize::MAX;
        let mut label_len = 0usize;
        assert_eq!(
            edge_result_output_i64(
                result,
                label.as_ptr(),
                &mut label_data,
                &mut label_shape,
                &mut label_rank,
                &mut label_len,
                &mut error,
            ),
            0
        );
        assert_eq!(label_rank, 0);
        assert_eq!(label_len, 1);
        assert_eq!(slice::from_raw_parts(label_data, 1), &[7i64]);
        edge_result_free(result);
        edge_session_free(session);
        edge_model_free(model);
        edge_runtime_free(runtime);
    }
}

#[test]
fn c_api_null_handles_and_invalid_options_are_safe() {
    unsafe {
        edge_runtime_free(ptr::null_mut());
        edge_model_free(ptr::null_mut());
        edge_session_free(ptr::null_mut());
        edge_error_free(ptr::null_mut());
        edge_result_free(ptr::null_mut());
        assert_eq!(edge_result_output_count(ptr::null()), 0);
        assert_eq!(edge_result_elapsed_ns(ptr::null()), 0);
        assert_eq!(edge_result_kernel_elapsed_ns(ptr::null()), 0);
        assert_eq!(edge_result_nodes_executed(ptr::null()), 0);
        assert_eq!(edge_result_workspace_peak_bytes(ptr::null()), 0);
        assert_eq!(edge_result_workspace_allocations(ptr::null()), 0);
        assert_eq!(edge_result_workspace_reuses(ptr::null()), 0);
        assert_eq!(edge_result_output_copies(ptr::null()), 0);
        assert!(edge_error_code(ptr::null()).is_null());
        assert!(edge_error_message(ptr::null()).is_null());
        edge_session_clear_inputs(ptr::null_mut());

        let mut error: *mut EdgeError = ptr::null_mut();
        let null_session = edge_session_new(ptr::null(), ptr::null(), 1, 0, &mut error);
        assert!(null_session.is_null());
        let _ = expect_error(error, "INVALID_ARGUMENT");
        error = ptr::null_mut();
        let runtime = edge_runtime_new(&mut error);
        assert!(!runtime.is_null());
        let missing_path = CString::new("models/definitely_missing.onnx").unwrap();
        assert!(edge_runtime_load_onnx_file(runtime, missing_path.as_ptr(), &mut error).is_null());
        let message = expect_error(error, "IO_ERROR");
        assert!(message.contains("definitely_missing.onnx"));
        error = ptr::null_mut();
        let bad_path = c_path("models/unsupported_abs.onnx");
        assert!(edge_runtime_load_onnx_file(runtime, bad_path.as_ptr(), &mut error).is_null());
        let message = expect_error(error, "FORMAT_ERROR");
        assert!(message.contains("unsupported ONNX operator 'Abs'"));
        error = ptr::null_mut();
        let good_path = c_path("models/tiny_mlp.onnx");
        let model = edge_runtime_load_onnx_file(runtime, good_path.as_ptr(), &mut error);
        assert!(!model.is_null());
        assert!(edge_session_new(runtime, model, 0, 0, &mut error).is_null());
        let message = expect_error(error, "INVALID_ARGUMENT");
        assert!(message.contains("outside the supported range"));
        error = ptr::null_mut();
        let tiny_session = edge_session_new(runtime, model, 1, 36, &mut error);
        assert!(!tiny_session.is_null());
        assert!(error.is_null());
        edge_session_free(tiny_session);

        // Null output pointers to a null result must not crash.
        let name = CString::new("y").unwrap();
        assert_eq!(
            edge_result_output_f32(
                ptr::null(),
                name.as_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut error,
            ),
            -1
        );
        let _ = expect_error(error, "INVALID_ARGUMENT");
        error = ptr::null_mut();
        let result: *const EdgeResult = ptr::null();
        let mut out: *const c_char = ptr::null();
        let mut len = 0usize;
        assert_eq!(
            edge_result_output_name(result, 0, &mut out, &mut len, &mut error),
            -1
        );
        let _ = expect_error(error, "INVALID_ARGUMENT");

        edge_model_free(model);
        edge_runtime_free(runtime);
    }
}
