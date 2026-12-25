// SPDX-License-Identifier: Apache-2.0
use edge_runtime::{
    ExecutionResult, ExecutionStats, Model, NodeTiming, OnnxMetadata, ParallelJobTrace,
    ParallelTrace, TensorSpec, TensorSummary,
};
use std::fmt::Write as _;

pub(crate) fn quote(value: &str) -> String {
    let mut output = String::with_capacity(value.len() + 2);
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{0008}' => output.push_str("\\b"),
            '\u{000c}' => output.push_str("\\f"),
            control if control <= '\u{001f}' => {
                let _ = write!(output, "\\u{:04x}", control as u32);
            }
            other => output.push(other),
        }
    }
    output.push('"');
    output
}

fn specs(specs: &[TensorSpec]) -> String {
    let mut output = String::from("[");
    for (index, spec) in specs.iter().enumerate() {
        if index != 0 {
            output.push(',');
        }
        let _ = write!(
            output,
            "{{\"name\":{},\"dtype\":{},\"shape\":{}}}",
            quote(&spec.name),
            quote(spec.dtype.name()),
            quote(&spec.shape.to_string())
        );
    }
    output.push(']');
    output
}

fn summary(summary: &TensorSummary) -> String {
    format!(
        "{{\"name\":{},\"dtype\":{},\"shape\":{},\"bytes\":{}}}",
        quote(&summary.name),
        quote(summary.dtype.name()),
        quote(&summary.shape.to_string()),
        summary.bytes
    )
}

fn timing(timing: &NodeTiming) -> String {
    let inputs: Vec<String> = timing.inputs.iter().map(summary).collect();
    let outputs: Vec<String> = timing.outputs.iter().map(summary).collect();
    format!(
        "{{\"node_id\":{},\"node_name\":{},\"op_type\":{},\"elapsed_ns\":{},\"inputs\":[{}],\"outputs\":[{}]}}",
        timing.node_id,
        quote(&timing.node_name),
        quote(&timing.op_type),
        timing.elapsed_ns,
        inputs.join(","),
        outputs.join(",")
    )
}

pub(crate) fn stats(stats: &ExecutionStats) -> String {
    let timings: Vec<String> = stats.node_timings.iter().map(timing).collect();
    let parallel: Vec<String> = stats.parallel_traces.iter().map(parallel_job).collect();
    let workspace = &stats.workspace;
    format!(
        "{{\"total_elapsed_ns\":{},\"total_op_elapsed_ns\":{},\"nodes_executed\":{},\"noncontiguous_inputs\":{},\"output_copies\":{},\"profile_enabled\":{},\"threads\":{},\"worker_threads\":{},\"parallel_jobs\":{},\"workspace\":{{\"allocations\":{},\"reservations\":{},\"reuses\":{},\"peak_in_use_bytes\":{},\"in_use_bytes_at_end\":{},\"reserved_bytes\":{},\"limit_bytes\":{}}},\"parallel_traces\":[{}],\"node_timings\":[{}]}}",
        stats.total_elapsed_ns,
        stats.total_op_elapsed_ns,
        stats.nodes_executed,
        stats.noncontiguous_inputs,
        stats.output_copies,
        stats.profile_enabled,
        stats.threads,
        stats.worker_threads,
        stats.parallel_jobs,
        workspace.allocations,
        workspace.reservations,
        workspace.reuses,
        workspace.peak_in_use_bytes,
        workspace.in_use_bytes_at_end,
        workspace.reserved_bytes,
        workspace.limit_bytes,
        parallel.join(","),
        timings.join(",")
    )
}

fn parallel_trace(trace: &ParallelTrace) -> String {
    let spans: Vec<String> = trace
        .spans
        .iter()
        .map(|span| {
            format!(
                "{{\"task_index\":{},\"worker_id\":{},\"start_ns\":{},\"end_ns\":{}}}",
                span.task_index, span.worker_id, span.start_ns, span.end_ns
            )
        })
        .collect();
    format!(
        "{{\"tasks\":{},\"workers_used\":{},\"elapsed_ns\":{},\"spans\":[{}]}}",
        trace.tasks,
        trace.workers_used,
        trace.elapsed_ns,
        spans.join(",")
    )
}

fn parallel_job(job: &ParallelJobTrace) -> String {
    let calls: Vec<String> = job.calls.iter().map(parallel_trace).collect();
    format!(
        "{{\"job_id\":{},\"label\":{},\"worker_threads\":{},\"elapsed_ns\":{},\"calls\":[{}]}}",
        job.job_id,
        quote(&job.label),
        job.worker_threads,
        job.elapsed_ns,
        calls.join(",")
    )
}

fn onnx(metadata: Option<&OnnxMetadata>) -> String {
    match metadata {
        None => "null".into(),
        Some(metadata) => format!(
            "{{\"ir_version\":{},\"opset_version\":{},\"producer_name\":{},\"producer_version\":{},\"model_version\":{}}}",
            metadata.ir_version,
            metadata.opset_version,
            quote(&metadata.producer_name),
            quote(&metadata.producer_version),
            metadata.model_version
        ),
    }
}

pub(crate) fn model_json(model: &Model) -> String {
    let info = model.info();
    let mut nodes = Vec::new();
    for node in model.graph().nodes() {
        let inputs: Vec<String> = node
            .inputs()
            .iter()
            .filter_map(|id| model.graph().value(*id).ok())
            .map(|value| quote(value.name()))
            .collect();
        let outputs: Vec<String> = node
            .outputs()
            .iter()
            .filter_map(|id| model.graph().value(*id).ok())
            .map(|value| quote(value.name()))
            .collect();
        nodes.push(format!(
            "{{\"name\":{},\"op_type\":{},\"inputs\":[{}],\"outputs\":[{}]}}",
            quote(node.name()),
            quote(node.op_type()),
            inputs.join(","),
            outputs.join(",")
        ));
    }
    format!(
        "{{\"name\":{},\"format\":{},\"onnx\":{},\"inputs\":{},\"outputs\":{},\"node_count\":{},\"value_count\":{},\"constant_bytes\":{},\"nodes\":[{}]}}",
        quote(&info.name),
        quote(info.format),
        onnx(info.onnx.as_ref()),
        specs(&info.inputs),
        specs(&info.outputs),
        info.node_count,
        info.value_count,
        info.constant_bytes,
        nodes.join(",")
    )
}

pub(crate) fn result_json(
    model: &Model,
    runs: usize,
    warmup: usize,
    elapsed_ns: &[u64],
    result: &ExecutionResult,
    output_files: &[(String, String)],
) -> String {
    let mean = elapsed_ns.iter().copied().sum::<u64>() / elapsed_ns.len().max(1) as u64;
    let min = elapsed_ns.iter().copied().min().unwrap_or(0);
    let max = elapsed_ns.iter().copied().max().unwrap_or(0);
    let elapsed: Vec<String> = elapsed_ns.iter().map(u64::to_string).collect();
    let files: Vec<String> = output_files
        .iter()
        .map(|(name, path)| format!("{{\"name\":{},\"path\":{}}}", quote(name), quote(path)))
        .collect();
    format!(
        "{{\"status\":\"ok\",\"model\":{},\"runs\":{},\"warmup\":{},\"mean_elapsed_ns\":{},\"min_elapsed_ns\":{},\"max_elapsed_ns\":{},\"elapsed_ns\":[{}],\"output_files\":[{}],\"last_run\":{}}}",
        quote(model.info().name.as_str()),
        runs,
        warmup,
        mean,
        min,
        max,
        elapsed.join(","),
        files.join(","),
        stats(result.stats())
    )
}
