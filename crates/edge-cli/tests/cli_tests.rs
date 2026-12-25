// SPDX-License-Identifier: Apache-2.0
use edge_runtime::read_tensor_file;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_edge-cli"))
        .args(args)
        .current_dir(repo_root())
        .output()
        .expect("edge-cli should launch")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn approx(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (*actual - *expected).abs() <= tolerance,
            "index {index}: actual {actual}, expected {expected}"
        );
    }
}

fn scratch_dir(label: &str) -> PathBuf {
    let directory = repo_root()
        .join(".cache")
        .join("cli-test-tmp")
        .join(format!("{label}_{}", std::process::id()));
    if directory.exists() {
        fs::remove_dir_all(&directory).unwrap();
    }
    fs::create_dir_all(&directory).unwrap();
    directory
}

#[test]
fn help_version_and_validate_commands_work() {
    let output = cli(&["version"]);
    assert!(output.status.success());
    assert_eq!(stdout(&output).trim(), "edge-cli 0.9.0");
    let output = cli(&["--version"]);
    assert!(output.status.success());
    assert!(stdout(&output).contains("0.9.0"));
    let output = cli(&["help"]);
    assert!(output.status.success());
    let help = stdout(&output);
    for command in ["inspect", "validate", "run", "version", "help"] {
        assert!(help.contains(command), "help is missing {command}");
    }
    assert!(help.contains("--input"));
    assert!(help.contains("--shape"));
    let output = cli(&[]);
    assert!(output.status.success());
    assert!(stdout(&output).contains("USAGE:"));

    let output = cli(&["validate", "--model", "models/tiny_mlp.onnx", "--json"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("\"valid\":true"));
    assert!(text.contains("\"model\":\"tiny_mlp_graph\""));
    let output = cli(&["validate", "--model", "models/tiny_mlp.onnx"]);
    assert!(output.status.success());
    assert!(stdout(&output).contains("valid: tiny_mlp_graph"));
}

#[test]
fn inspect_reports_onnx_versions_shapes_and_execution_order() {
    let output = cli(&["inspect", "--model", "models/tiny_mlp.onnx", "--json"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let json = stdout(&output);
    for expected in [
        "\"name\":\"tiny_mlp_graph\"",
        "\"format\":\"onnx\"",
        "\"opset_version\":17",
        "\"ir_version\":10",
        "\"node_count\":6",
        "\"name\":\"x\",\"dtype\":\"f32\",\"shape\":\"1x4\"",
        "\"name\":\"y\",\"dtype\":\"f32\",\"shape\":\"1x3\"",
        "\"op_type\":\"MatMul\"",
        "\"op_type\":\"Softmax\"",
    ] {
        assert!(json.contains(expected), "JSON missing {expected}: {json}");
    }
    let output = cli(&["inspect", "--model", "models/tiny_mlp.onnx"]);
    assert!(output.status.success());
    let text = stdout(&output);
    for expected in [
        "model: tiny_mlp_graph (onnx)",
        "onnx: ir_version=10 opset=17",
        "backend=cpu device=cpu-sequential nodes=6",
        "inputs:",
        "  x: f32 1x4",
        "outputs:",
        "  y: f32 1x3",
        "execution order:",
        "1. matmul_1 [MatMul]: (x, w1) -> (h0)",
        "6. softmax_1 [Softmax]: (z1) -> (y)",
        "workspace_limit_bytes: 134217728",
    ] {
        assert!(text.contains(expected), "text missing {expected}:\n{text}");
    }
    let output = cli(&["inspect", "--model", "models/tiny_mlp_v28.onnx", "--json"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let json = stdout(&output);
    assert!(json.contains("\"opset_version\":28"));
    assert!(json.contains("\"ir_version\":14"));
}

#[test]
fn run_inline_inputs_multiple_runs_and_saves_independent_outputs() {
    let directory = scratch_dir("inline");
    let output = cli(&[
        "run",
        "--model",
        "models/ops_showcase.onnx",
        "--input",
        "a=-1.5,0.5,2.0,3.0,-2.0,0.0",
        "--shape",
        "a=2x3",
        "--input",
        "b=0.25,-0.5,1.0",
        "--output-dir",
        directory.to_str().unwrap(),
        "--warmup",
        "2",
        "--runs",
        "3",
        "--no-profile",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let json = stdout(&output);
    for expected in [
        "\"status\":\"ok\"",
        "\"runs\":3",
        "\"warmup\":2",
        "\"profile_enabled\":false",
        "\"nodes_executed\":6",
        "\"output_copies\":2",
        "\"in_use_bytes_at_end\":0",
        "\"threads\":1",
        "\"output_files\":[",
        "\"elapsed_ns\":[",
    ] {
        assert!(json.contains(expected), "JSON missing {expected}: {json}");
    }
    for (name, expected_file) in [
        ("copied", "models/ops_copied_expected.etnf"),
        ("probs", "models/ops_probs_expected.etnf"),
    ] {
        let actual = read_tensor_file(directory.join(format!("{name}.etnf"))).unwrap();
        let expected = read_tensor_file(repo_root().join(expected_file)).unwrap();
        assert_eq!(actual.shape(), expected.shape());
        approx(actual.as_f32().unwrap(), expected.as_f32().unwrap(), 1e-5);
    }
    assert!(json.contains("\"name\":\"copied\""));
    assert!(json.contains("\"name\":\"probs\""));
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn run_etnf_inputs_human_output_and_integer_outputs_are_saved() {
    let directory = scratch_dir("etnf");
    let output = cli(&[
        "run",
        "--model",
        "models/integers.onnx",
        "--input",
        "x=@models/ints_x.etnf",
        "--input",
        "y=@models/ints_y.etnf",
        "--input",
        "flags=@models/ints_flags.etnf",
        "--output-dir",
        directory.to_str().unwrap(),
        "--runs",
        "2",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let text = stdout(&output);
    for expected in [
        "model: integers_graph",
        "backend: cpu (cpu-sequential) threads=1 profile=true",
        "inference: 2 run(s), 0 warmup",
        "outputs:",
        "  out_i32: i32 2x2",
        "  out_u8: u8 3",
        "last_run: nodes=5",
        "workspace_in_use_end=0",
    ] {
        assert!(text.contains(expected), "text missing {expected}:\n{text}");
    }
    for (name, expected_file) in [
        ("out_i32", "models/ints_out_i32_expected.etnf"),
        ("out_u8", "models/ints_out_u8_expected.etnf"),
    ] {
        let actual = read_tensor_file(directory.join(format!("{name}.etnf"))).unwrap();
        let expected = read_tensor_file(repo_root().join(expected_file)).unwrap();
        match expected.dtype() {
            edge_runtime::DType::I32 => {
                assert_eq!(actual.as_i32().unwrap(), expected.as_i32().unwrap())
            }
            edge_runtime::DType::U8 => {
                assert_eq!(actual.as_u8().unwrap(), expected.as_u8().unwrap())
            }
            other => panic!("unexpected fixture dtype {other}"),
        }
    }
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn run_json_with_tiny_mlp_matches_ort_reference() {
    let directory = scratch_dir("tiny");
    let output = cli(&[
        "run",
        "--model",
        "models/tiny_mlp.onnx",
        "--input",
        "x=@models/tiny_mlp_input.etnf",
        "--output-dir",
        directory.to_str().unwrap(),
        "--warmup",
        "1",
        "--runs",
        "2",
        "--json",
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let json = stdout(&output);
    assert!(json.contains("\"nodes_executed\":6"));
    assert!(json.contains("\"node_name\":\"matmul_1\""));
    assert!(json.contains("\"node_name\":\"softmax_1\""));
    assert!(json.contains("\"output_files\":[{\"name\":\"y\""));
    let actual = read_tensor_file(directory.join("y.etnf")).unwrap();
    let expected = read_tensor_file(repo_root().join("models/tiny_mlp_expected.etnf")).unwrap();
    approx(actual.as_f32().unwrap(), expected.as_f32().unwrap(), 1e-5);
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn usage_model_and_option_errors_have_nonzero_exit_codes_and_clear_messages() {
    let output = cli(&["unknown-command"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("unknown command"));
    assert!(stderr(&output).contains("edge-cli help"));

    let output = cli(&["inspect"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("inspect requires --model"));

    let output = cli(&["run", "--model", "models/definitely_missing.onnx"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("error[IO_ERROR]"));
    assert!(stderr(&output).contains("definitely_missing.onnx"));

    let output = cli(&["validate", "--model", "models/unsupported_abs.onnx"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("error[FORMAT_ERROR]"));
    assert!(stderr(&output).contains("unsupported ONNX operator 'Abs'"));

    let output = cli(&["validate", "--model", "models/dynamic_shape.onnx"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("dynamic dimension 'batch'"));

    let output = cli(&[
        "run",
        "--model",
        "models/tiny_mlp.onnx",
        "--input",
        "x=@models/tiny_mlp_input.etnf",
        "--threads",
        "257",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("error[INVALID_ARGUMENT]"));
    assert!(stderr(&output).contains("outside the supported range"));

    let output = cli(&["run", "--model", "models/tiny_mlp.onnx", "--runs", "0"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("--runs must be at least 1"));

    let output = cli(&[
        "run",
        "--model",
        "models/tiny_mlp.onnx",
        "--input",
        "x=1.0,2.0",
        "--shape",
        "x=1x4",
    ]);
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("cannot reshape input 'x'"));

    let output = cli(&[
        "run",
        "--model",
        "models/tiny_mlp.onnx",
        "--input",
        "x=not_a_float",
    ]);
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("is not an f32"));

    let output = cli(&["inspect", "--model", "models/tiny_mlp.onnx", "--bogus"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(stderr(&output).contains("unknown option '--bogus'"));
}
