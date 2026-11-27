//! Differential test driver. Feed it the JSON scenarios from tests/parity/compare.py.

use emissary::checkpoint::MemoryCheckpointer;
use emissary::pregel::{Channel, Pregel};
use emissary::stategraph::{
    Destination, NodeOutput, RunConfig, RunInput, StateError, StateGraph, StateRuntime, StreamItem,
    StreamMode, END, START,
};
use futures::StreamExt;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::error::Error;
use std::io;
use std::num::NonZeroUsize;
use std::sync::Arc;

fn append(left: &Value, right: &Value) -> Result<Value, StateError> {
    let (Some(left), Some(right)) = (left.as_array(), right.as_array()) else {
        return Err(StateError::Graph("append requires arrays".into()));
    };
    Ok(Value::Array(left.iter().chain(right).cloned().collect()))
}

fn branches() -> Result<StateGraph, StateError> {
    let mut graph = StateGraph::new();
    graph.add_reducer("log", json!([]), append)?;
    for (name, tag) in [("alpha", "a"), ("beta", "b"), ("slow", "s")] {
        graph.add_node(name, move |state, _| async move {
            let count = state["log"].as_array().expect("fixture log").len();
            Ok(NodeOutput::update(
                json!({"log": [format!("{tag}{count}")]}),
            ))
        })?;
    }
    graph.add_node("finish", |state, _| async move {
        let count = state["log"].as_array().expect("fixture log").len();
        Ok(NodeOutput::update(json!({"joined": count})))
    })?;
    graph.add_edge(START, "beta")?;
    graph.add_edge(START, "alpha")?;
    graph.add_edge("beta", "slow")?;
    graph.add_join(["alpha", "slow"], "finish")?;
    graph.add_edge("finish", END)?;
    Ok(graph)
}

fn conflict() -> Result<StateGraph, StateError> {
    let mut graph = StateGraph::new();
    for name in ["left", "right"] {
        graph.add_node(name, |_, _| async {
            Ok(NodeOutput::update(json!({"value": "same"})))
        })?;
        graph.add_edge(START, name)?;
        graph.add_edge(name, END)?;
    }
    Ok(graph)
}

fn mapped() -> Result<StateGraph, StateError> {
    let mut graph = StateGraph::new();
    graph.add_reducer("squares", json!([]), append)?;
    graph.add_node("dispatch", |_, _| async { Ok(NodeOutput::default()) })?;
    graph.add_edge(START, "dispatch")?;
    graph.add_conditional_edges("dispatch", |state| {
        let numbers = state["numbers"].as_array().expect("fixture numbers");
        Ok(numbers
            .iter()
            .map(|n| Destination::send("square", json!({"n": n})))
            .collect())
    })?;
    graph.add_node("square", |input, _| async move {
        let n = input["n"].as_i64().expect("fixture number");
        Ok(NodeOutput::update(json!({"squares": [n * n]})))
    })?;
    graph.add_node("sum_values", |state, _| async move {
        let total: i64 = state["squares"]
            .as_array()
            .expect("fixture squares")
            .iter()
            .map(|n| n.as_i64().expect("square"))
            .sum();
        Ok(NodeOutput::update(json!({"total": total})))
    })?;
    graph.add_edge("square", "sum_values")?;
    graph.add_edge("sum_values", END)?;
    Ok(graph)
}

fn command() -> Result<StateGraph, StateError> {
    let mut graph = StateGraph::with_channels(["extra", "steps"]);
    graph.add_reducer("steps", json!([]), append)?;
    graph.add_node("decide", |state, _| async move {
        let next = if state["extra"].as_bool().expect("fixture flag") {
            "optional"
        } else {
            END
        };
        Ok(NodeOutput::command(
            json!({"steps": ["decide"]}),
            [Destination::node(next)],
        ))
    })?;
    for name in ["always", "optional"] {
        graph.add_node(name, move |_, _| async move {
            Ok(NodeOutput::update(json!({"steps": [name]})))
        })?;
        graph.add_edge(name, END)?;
    }
    graph.add_edge(START, "decide")?;
    graph.add_edge("decide", "always")?;
    Ok(graph)
}

fn values() -> Result<StateGraph, StateError> {
    let mut graph = StateGraph::with_channels(["value"]);
    graph.add_node("lower", |state, _| async move {
        let text = state["value"].as_str().expect("fixture text");
        Ok(NodeOutput::update(json!({"value": text.to_lowercase()})))
    })?;
    graph.add_node("suffix", |state, _| async move {
        let text = state["value"].as_str().expect("fixture text");
        Ok(NodeOutput::update(json!({"value": format!("{text}!")})))
    })?;
    graph.add_edge(START, "lower")?;
    graph.add_edge("lower", "suffix")?;
    graph.add_edge("suffix", END)?;
    Ok(graph)
}

fn approval() -> Result<StateGraph, StateError> {
    let mut graph = StateGraph::new();
    graph.add_node("prepare", |state, _| async move {
        let value = state["value"].as_str().expect("fixture text");
        Ok(NodeOutput::update(
            json!({"value": format!("{value}:ready")}),
        ))
    })?;
    graph.add_node("approve", |state, mut ctx| async move {
        let answer = ctx.interrupt(json!({"text": state["value"]}))?;
        Ok(NodeOutput::update(json!({"value": answer})))
    })?;
    graph.add_edge(START, "prepare")?;
    graph.add_edge("prepare", "approve")?;
    graph.add_edge("approve", END)?;
    Ok(graph)
}

async fn run(name: &str, input: Value) -> Result<Value, StateError> {
    if name == "channels" {
        let mut program = Pregel::new(["sample"], ["reading", "trail"]);
        program.add_channel("sample", Channel::EphemeralValue { guard: true })?;
        program.add_channel("reading", Channel::LastValue)?;
        program.add_channel("trail", Channel::Topic { accumulate: true })?;
        program.add_actor(
            "scale",
            ["sample"],
            ["reading", "trail"],
            |values, _| async move {
                let reading = values["sample"].as_i64().expect("sample") * 3;
                Ok(json!({"reading": reading, "trail": reading}))
            },
        )?;
        program.add_actor("adjust", ["reading"], ["trail"], |values, _| async move {
            let reading = values["reading"].as_i64().expect("reading");
            Ok(json!({"trail": reading + 1}))
        })?;
        let program = program.compile(Arc::new(MemoryCheckpointer::default()), "sensor-v1")?;
        return Ok(program.invoke("case", input).await?.state);
    }
    let graph = match name {
        "branches" => branches(),
        "conflict" => conflict(),
        "mapped" => mapped(),
        "command" => command(),
        "values" => values(),
        "approval" => approval(),
        other => return Err(StateError::Graph(format!("unknown scenario {other:?}"))),
    }?;
    let runtime = StateRuntime::new(
        graph.compile()?,
        Arc::new(MemoryCheckpointer::default()),
        "parity-v1",
    );
    if name == "values" {
        let mut stream = Box::pin(runtime.stream(
            "case",
            RunInput::Input(input),
            RunConfig::default(),
            [StreamMode::Values],
            NonZeroUsize::MIN,
        ));
        let mut snapshots = Vec::new();
        while let Some(item) = stream.next().await {
            if let StreamItem::Event(event) = item? {
                snapshots.push(event.data);
            }
        }
        return Ok(Value::Array(snapshots));
    }
    if name == "approval" {
        let paused = runtime.invoke("case", input["input"].clone()).await?;
        let [request] = paused.interrupts.as_slice() else {
            return Err(StateError::Graph("expected exactly one interrupt".into()));
        };
        let before = json!({"state": paused.state, "request": request.value});
        let answers = BTreeMap::from([(request.id.clone(), input["answer"].clone())]);
        let after = runtime.resume("case", answers).await?;
        return Ok(json!({"before": before, "after": after.state}));
    }
    match runtime.invoke("case", input).await {
        Err(StateError::ConcurrentUpdate(channel)) if name == "conflict" && channel == "value" => {
            Ok(json!({"error": "concurrent_update"}))
        }
        result => Ok(result?.state),
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let cases: Vec<(String, Value)> = serde_json::from_reader(io::stdin().lock())?;
    let mut results = Vec::with_capacity(cases.len());
    for (name, input) in cases {
        results.push(run(&name, input).await?);
    }
    serde_json::to_writer(io::stdout().lock(), &results)?;
    Ok(())
}
