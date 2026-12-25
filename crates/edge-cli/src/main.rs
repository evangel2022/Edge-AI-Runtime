// SPDX-License-Identifier: Apache-2.0
//! Command-line inference and model-inspection tool for Edge AI Runtime.

mod render;

use edge_runtime::{
    read_tensor_file, write_tensor_file, Error, ExecutionOptions, Runtime, Shape, Tensor,
};
use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

enum CliError {
    Usage(String),
    Runtime(Error),
}

impl From<Error> for CliError {
    fn from(error: Error) -> Self {
        CliError::Runtime(error)
    }
}

type CliResult<T> = std::result::Result<T, CliError>;

fn usage(message: impl Into<String>) -> CliError {
    CliError::Usage(message.into())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(CliError::Usage(message)) => {
            eprintln!("usage error: {message}");
            eprintln!("Run 'edge-cli help' for command syntax.");
            ExitCode::from(2)
        }
        Err(CliError::Runtime(error)) => {
            eprintln!("error[{}]: {error}", error.code());
            ExitCode::from(1)
        }
    }
}

fn run() -> CliResult<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(command) = args.first() else {
        print_help();
        return Ok(());
    };
    match command.as_str() {
        "help" | "--help" | "-h" => {
            print_help();
            Ok(())
        }
        "version" | "--version" | "-V" => {
            println!("edge-cli {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "inspect" => cmd_inspect(&args[1..]),
        "validate" => cmd_validate(&args[1..]),
        "run" => cmd_run(&args[1..]),
        other => Err(usage(format!("unknown command '{other}'"))),
    }
}

fn print_help() {
    println!(
        "Edge AI Runtime CLI {}\n\
         \n\
         USAGE:\n\
           edge-cli <COMMAND> [OPTIONS]\n\
         \n\
         COMMANDS:\n\
           inspect   Load a supported ONNX model and show inputs, outputs and nodes\n\
           validate  Check that a supported ONNX model loads and validates\n\
           run       Run inference and optionally save outputs as ETNF tensor files\n\
           version   Print CLI version\n\
           help      Show this help\n\
         \n\
         inspect --model <PATH> [--json]\n\
         validate --model <PATH> [--json]\n\
         \n\
         run --model <PATH> [--input <NAME>=@<ETNF_FILE>]... [--input <NAME>=<F32,...>]...\n\
             [--shape <NAME>=<DIMS>]... [--output-dir <DIR>] [--warmup <N>] [--runs <N>]\n\
             [--threads 1] [--no-profile] [--json]\n\
         \n\
         Inputs:\n\
           --input x=@input.etnf   load a typed ETNF tensor (f32, i32, i64 or u8)\n\
           --input x=1,2,3,4      create an inline f32 vector; use --shape x=2x2 for a matrix\n\
           --shape x=1x4          reshape an input when element counts match\n\
         \n\
         Examples:\n\
           edge-cli inspect --model models/tiny_mlp.onnx\n\
           edge-cli run --model models/tiny_mlp.onnx --input x=@models/tiny_mlp_input.etnf --output-dir out --json\n\
           edge-cli run --model models/tiny_mlp.onnx --input x=0.2,-0.4,0.7,0.1 --shape x=1x4 --json",
        env!("CARGO_PKG_VERSION")
    );
}

fn parse_flags(
    args: &[String],
    value_flags: &[&str],
    boolean_flags: &[&str],
) -> CliResult<Vec<(String, Option<String>)>> {
    let mut parsed = Vec::new();
    let mut index = 0usize;
    while index < args.len() {
        let argument = &args[index];
        let Some(body) = argument.strip_prefix("--") else {
            return Err(usage(format!(
                "unexpected positional argument '{argument}'"
            )));
        };
        let (name, inline_value) = match body.split_once('=') {
            Some((name, value)) => (format!("--{name}"), Some(value.to_string())),
            None => (format!("--{body}"), None),
        };
        if boolean_flags.contains(&name.as_str()) {
            if inline_value.is_some() {
                return Err(usage(format!("flag {name} does not take a value")));
            }
            parsed.push((name, None));
        } else if value_flags.contains(&name.as_str()) {
            let value = if let Some(value) = inline_value {
                value
            } else {
                index += 1;
                let Some(value) = args.get(index) else {
                    return Err(usage(format!("option {name} requires a value")));
                };
                if value.starts_with("--") {
                    return Err(usage(format!("option {name} requires a value")));
                }
                value.clone()
            };
            parsed.push((name, Some(value)));
        } else {
            return Err(usage(format!("unknown option '{name}'")));
        }
        index += 1;
    }
    Ok(parsed)
}

fn single<'a>(flags: &'a [(String, Option<String>)], name: &str) -> CliResult<Option<&'a str>> {
    let mut values = flags
        .iter()
        .filter(|(flag, _)| flag == name)
        .map(|(_, value)| value.as_deref().unwrap_or(""));
    let first = values.next();
    if values.next().is_some() {
        return Err(usage(format!("option {name} may only be specified once")));
    }
    Ok(first)
}

fn has_flag(flags: &[(String, Option<String>)], name: &str) -> bool {
    flags.iter().any(|(flag, _)| flag == name)
}

fn parse_number<T: std::str::FromStr>(value: &str, option: &str) -> CliResult<T> {
    value
        .parse::<T>()
        .map_err(|_| usage(format!("option {option} has invalid value '{value}'")))
}

fn cmd_inspect(args: &[String]) -> CliResult<()> {
    let flags = parse_flags(args, &["--model"], &["--json"])?;
    let model_path =
        single(&flags, "--model")?.ok_or_else(|| usage("inspect requires --model <PATH>"))?;
    let runtime = Runtime::with_defaults()?;
    let model = runtime.load_onnx_file(model_path)?;
    let session = runtime.create_session_default(&model)?;
    if has_flag(&flags, "--json") {
        println!("{}", render::model_json(&model));
        return Ok(());
    }
    let info = model.info();
    println!("model: {} ({})", info.name, info.format);
    if let Some(onnx) = info.onnx.as_ref() {
        println!(
            "onnx: ir_version={} opset={} producer={} {} model_version={}",
            onnx.ir_version,
            onnx.opset_version,
            onnx.producer_name,
            onnx.producer_version,
            onnx.model_version
        );
    }
    println!(
        "plan: backend={} device={} nodes={} values={} constants={} bytes",
        session.backend_name(),
        session.device(),
        info.node_count,
        info.value_count,
        info.constant_bytes
    );
    println!("inputs:");
    for spec in session.input_specs() {
        println!("  {}: {} {}", spec.name, spec.dtype, spec.shape);
    }
    println!("outputs:");
    for spec in session.output_specs() {
        println!("  {}: {} {}", spec.name, spec.dtype, spec.shape);
    }
    println!("execution order:");
    for (index, node_id) in model.graph().topological_order()?.iter().enumerate() {
        let node = model.graph().node(*node_id)?;
        let inputs: Vec<&str> = node
            .inputs()
            .iter()
            .filter_map(|id| model.graph().value(*id).ok().map(|value| value.name()))
            .collect();
        let outputs: Vec<&str> = node
            .outputs()
            .iter()
            .filter_map(|id| model.graph().value(*id).ok().map(|value| value.name()))
            .collect();
        println!(
            "  {}. {} [{}]: ({}) -> ({})",
            index + 1,
            node.name(),
            node.op_type(),
            inputs.join(", "),
            outputs.join(", ")
        );
    }
    println!(
        "workspace_limit_bytes: {}",
        session.configured_workspace_limit()
    );
    Ok(())
}

fn cmd_validate(args: &[String]) -> CliResult<()> {
    let flags = parse_flags(args, &["--model"], &["--json"])?;
    let model_path =
        single(&flags, "--model")?.ok_or_else(|| usage("validate requires --model <PATH>"))?;
    let runtime = Runtime::with_defaults()?;
    let model = runtime.load_onnx_file(model_path)?;
    let _session = runtime.create_session_default(&model)?;
    if has_flag(&flags, "--json") {
        println!(
            "{{\"valid\":true,\"model\":{},\"inputs\":{},\"outputs\":{}}}",
            render::quote(&model.info().name),
            model.info().inputs.len(),
            model.info().outputs.len()
        );
    } else {
        println!(
            "valid: {} ({} inputs, {} outputs, {} nodes)",
            model.info().name,
            model.info().inputs.len(),
            model.info().outputs.len(),
            model.info().node_count
        );
    }
    Ok(())
}

fn cmd_run(args: &[String]) -> CliResult<()> {
    let flags = parse_flags(
        args,
        &[
            "--model",
            "--input",
            "--shape",
            "--output-dir",
            "--warmup",
            "--runs",
            "--threads",
        ],
        &["--json", "--no-profile"],
    )?;
    let model_path =
        single(&flags, "--model")?.ok_or_else(|| usage("run requires --model <PATH>"))?;
    let warmup: usize = match single(&flags, "--warmup")? {
        Some(value) => parse_number(value, "--warmup")?,
        None => 0,
    };
    let runs: usize = match single(&flags, "--runs")? {
        Some(value) => parse_number(value, "--runs")?,
        None => 1,
    };
    if runs == 0 {
        return Err(usage("--runs must be at least 1"));
    }
    let threads: usize = match single(&flags, "--threads")? {
        Some(value) => parse_number(value, "--threads")?,
        None => 1,
    };
    let options = ExecutionOptions {
        threads,
        profile: !has_flag(&flags, "--no-profile"),
        ..ExecutionOptions::default()
    };
    options.validate()?;

    let mut raw_inputs: Vec<&str> = Vec::new();
    let mut shapes: BTreeMap<String, Shape> = BTreeMap::new();
    for (flag, value) in &flags {
        let value = value.as_deref().unwrap_or("");
        match flag.as_str() {
            "--input" => raw_inputs.push(value),
            "--shape" => {
                let (name, shape_text) = value
                    .split_once('=')
                    .ok_or_else(|| usage("--shape expects NAME=DIMS"))?;
                if name.is_empty() {
                    return Err(usage("--shape input name must not be empty"));
                }
                let shape = Shape::parse(shape_text)
                    .map_err(|error| usage(format!("invalid --shape '{value}': {error}")))?;
                if shapes.insert(name.to_string(), shape).is_some() {
                    return Err(usage(format!(
                        "--shape for '{name}' was specified more than once"
                    )));
                }
            }
            _ => {}
        }
    }

    let mut inputs: BTreeMap<String, Tensor> = BTreeMap::new();
    for raw in raw_inputs {
        let (name, value) = raw
            .split_once('=')
            .ok_or_else(|| usage(format!("--input expects NAME=VALUE, got '{raw}'")))?;
        if name.is_empty() {
            return Err(usage("--input name must not be empty"));
        }
        if inputs.contains_key(name) {
            return Err(usage(format!(
                "--input '{name}' was specified more than once"
            )));
        }
        let tensor = if let Some(path) = value.strip_prefix('@') {
            if path.is_empty() {
                return Err(usage(format!("--input {name}=@ requires a file path")));
            }
            read_tensor_file(path).map_err(|error| {
                usage(format!("cannot load input '{name}' from '{path}': {error}"))
            })?
        } else {
            let values: Vec<f32> = if value.trim().is_empty() {
                Vec::new()
            } else {
                value
                    .split(',')
                    .map(|part| {
                        part.trim().parse::<f32>().map_err(|_| {
                            usage(format!(
                                "inline --input {name} value '{part}' is not an f32 (use @file.etnf for other dtypes)"
                            ))
                        })
                    })
                    .collect::<CliResult<Vec<_>>>()?
            };
            let shape = Shape::new([values.len()])?;
            Tensor::from_f32(shape, &values)?
        };
        inputs.insert(name.to_string(), tensor);
    }
    for (name, shape) in shapes {
        let Some(tensor) = inputs.remove(&name) else {
            return Err(usage(format!("--shape references unknown input '{name}'")));
        };
        let reshaped = tensor
            .reshape(shape)
            .map_err(|error| usage(format!("cannot reshape input '{name}': {error}")))?;
        inputs.insert(name, reshaped);
    }

    let runtime = Runtime::with_defaults()?;
    let model = runtime.load_onnx_file(model_path)?;
    let mut session = runtime.create_session(&model, options)?;
    for _ in 0..warmup {
        let _ = session.run_named(&inputs)?;
    }
    let mut elapsed_ns = Vec::with_capacity(runs);
    let mut last_result = None;
    for _ in 0..runs {
        let result = session.run_named(&inputs)?;
        elapsed_ns.push(result.stats().total_elapsed_ns);
        last_result = Some(result);
    }
    let result =
        last_result.ok_or_else(|| Error::Internal("run loop produced no result".into()))?;

    let mut output_files: Vec<(String, String)> = Vec::new();
    if let Some(directory) = single(&flags, "--output-dir")? {
        let directory = PathBuf::from(directory);
        fs::create_dir_all(&directory)
            .map_err(|error| Error::io(directory.display().to_string(), error))?;
        let mut used = HashSet::new();
        for (name, tensor) in result.outputs() {
            let file_name = output_file_name(name, &mut used);
            let path = directory.join(file_name);
            write_tensor_file(&path, tensor)?;
            output_files.push((name.clone(), path.display().to_string()));
        }
    }

    if has_flag(&flags, "--json") {
        println!(
            "{}",
            render::result_json(&model, runs, warmup, &elapsed_ns, &result, &output_files)
        );
        return Ok(());
    }
    let sum = elapsed_ns.iter().copied().sum::<u64>();
    let mean = sum / elapsed_ns.len() as u64;
    let min = elapsed_ns.iter().copied().min().unwrap_or(0);
    let max = elapsed_ns.iter().copied().max().unwrap_or(0);
    println!("model: {}", model.info().name);
    println!(
        "backend: {} ({}) threads=1 profile={}",
        session.backend_name(),
        session.device(),
        !has_flag(&flags, "--no-profile")
    );
    println!(
        "inference: {} run(s), {} warmup; mean={} ns min={} ns max={} ns",
        runs, warmup, mean, min, max
    );
    let stats = result.stats();
    println!(
        "last_run: nodes={} kernel_ns={} total_ns={} workspace_peak_bytes={} workspace_in_use_end={}",
        stats.nodes_executed,
        stats.total_op_elapsed_ns,
        stats.total_elapsed_ns,
        stats.workspace.peak_in_use_bytes,
        stats.workspace.in_use_bytes_at_end
    );
    println!("outputs:");
    for (name, tensor) in result.outputs() {
        let saved = output_files
            .iter()
            .find(|(output_name, _)| output_name == name)
            .map(|(_, path)| format!(" -> {path}"))
            .unwrap_or_default();
        println!(
            "  {}: {} {} ({}) bytes{}",
            name,
            tensor.dtype(),
            tensor.shape(),
            tensor.byte_len(),
            saved
        );
    }
    Ok(())
}

/// Create a filesystem-safe, collision-free output file component.
fn output_file_name(name: &str, used: &mut HashSet<String>) -> String {
    let mut base: String = name
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.') {
                character
            } else {
                '_'
            }
        })
        .collect();
    while base.starts_with('.') {
        base.remove(0);
    }
    if base.is_empty() {
        base = "output".into();
    }
    let mut candidate = format!("{base}.etnf");
    let mut suffix = 1usize;
    while !used.insert(candidate.clone()) {
        candidate = format!("{base}_{suffix}.etnf");
        suffix += 1;
    }
    candidate
}
