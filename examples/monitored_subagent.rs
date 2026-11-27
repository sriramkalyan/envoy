//! Run with `cargo run --example monitored_subagent`.

use emissary::checkpoint::MemoryCheckpointer;
use emissary::stategraph::{
    NodeOutput, RunConfig, RunInput, RunStatus, StateGraph, StateRuntime, StreamItem, StreamMode,
    END, START,
};
use futures::StreamExt;
use serde_json::json;
use std::{error::Error, num::NonZeroUsize, sync::Arc};

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let store = Arc::new(MemoryCheckpointer::default());

    let mut child = StateGraph::new();
    child.add_node("worker", |_, _| async {
        Ok(NodeOutput::update(json!({"answer": 42})))
    })?;
    child.add_edge(START, "worker")?.add_edge("worker", END)?;
    let child = StateRuntime::new(child.compile()?, store.clone(), "worker-v1");

    let mut parent = StateGraph::new();
    parent.add_node("supervisor", move |_, mut ctx| {
        let child = child.clone();
        async move {
            let output = ctx.subgraph(&child, json!({})).await?;
            Ok(NodeOutput::update(output))
        }
    })?;
    parent
        .add_edge(START, "supervisor")?
        .add_edge("supervisor", END)?;
    let parent = StateRuntime::new(parent.compile()?, store, "supervisor-v1");

    let mut stream = Box::pin(parent.stream(
        "demo-thread",
        RunInput::Input(json!({})),
        RunConfig::default(),
        [StreamMode::Tasks],
        NonZeroUsize::MIN,
    ));
    while let Some(item) = stream.next().await {
        match item? {
            StreamItem::Event(event) => println!(
                "workflow={} thread={} namespace={} node={} task_id={} event={}",
                event.workflow,
                event.thread_id,
                event.namespace,
                event.node.as_deref().unwrap_or("-"),
                event.task_id.as_deref().unwrap_or("-"),
                event.data
            ),
            StreamItem::Outcome(snapshot) => {
                if snapshot.status != RunStatus::Complete {
                    return Err(format!("unexpected run status: {:?}", snapshot.status).into());
                }
                let answer = snapshot.state["answer"]
                    .as_i64()
                    .ok_or("child did not produce an integer answer")?;
                println!("answer={answer}");
                return Ok(());
            }
        }
    }
    Err("stream ended without a run outcome".into())
}
