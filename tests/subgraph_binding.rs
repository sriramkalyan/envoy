use emissary::checkpoint::MemoryCheckpointer;
use emissary::stategraph::{
    NodeOutput, RunConfig, RunInput, RunStatus, StateGraph, StateRuntime, StreamItem, StreamMode,
    END, START,
};
use futures::StreamExt;
use serde_json::{json, Value};
use std::num::NonZeroUsize;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

#[tokio::test]
async fn parent_replay_checks_child_input_and_workflow_before_reusing_results() {
    let store = Arc::new(MemoryCheckpointer::default());
    let calls = Arc::new(AtomicUsize::new(0));
    let child = |name: &str| {
        let mut graph = StateGraph::new();
        let calls = calls.clone();
        graph
            .add_node("lookup", move |_, _| {
                calls.fetch_add(1, Ordering::SeqCst);
                async { Ok(NodeOutput::default()) }
            })
            .unwrap();
        graph.add_edge(START, "lookup").unwrap();
        StateRuntime::new(graph.compile().unwrap(), store.clone(), name)
    };
    let alpha = child("alpha-v1");
    let beta = child("beta-v1");
    let mut parent = StateGraph::new();
    parent
        .add_node("supervisor", move |_, mut ctx| {
            let graph = if ctx.context()["workflow"] == "alpha" {
                alpha.clone()
            } else {
                beta.clone()
            };
            async move {
                let argument = ctx.context()["argument"].clone();
                let output = ctx.subgraph(&graph, json!({"argument":argument})).await?;
                ctx.interrupt(json!("approve"))?;
                Ok(NodeOutput::update(output))
            }
        })
        .unwrap();
    parent.add_edge(START, "supervisor").unwrap();
    let parent = StateRuntime::new(parent.compile().unwrap(), store, "parent-v1");
    let config = |context: Value| RunConfig {
        context,
        ..Default::default()
    };
    let original = json!({"workflow":"alpha","argument":"A"});
    for (thread, changed) in [
        ("input", json!({"workflow":"alpha","argument":"B"})),
        ("workflow", json!({"workflow":"beta","argument":"A"})),
    ] {
        let pause = parent
            .run(thread, RunInput::Input(json!({})), config(original.clone()))
            .await
            .unwrap();
        assert_eq!(pause.status, RunStatus::Interrupted);
        let answers = [(pause.interrupts[0].id.clone(), json!(true))].into();
        let error = parent
            .run(thread, RunInput::Resume(answers), config(changed))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("subgraph replay mismatch"));
        let recovered = parent
            .run(thread, RunInput::Recover, config(original.clone()))
            .await
            .unwrap();
        assert_eq!(recovered.status, RunStatus::Complete);
        assert_eq!(recovered.state["argument"], "A");
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn monitored_child_events() {
    let store = Arc::new(MemoryCheckpointer::default());
    let mut child = StateGraph::new();
    child
        .add_node("worker", |_, _| async {
            Ok(NodeOutput::update(json!({"answer": 42})))
        })
        .unwrap();
    child
        .add_edge(START, "worker")
        .unwrap()
        .add_edge("worker", END)
        .unwrap();
    let child = StateRuntime::new(child.compile().unwrap(), store.clone(), "child-v1");

    let mut parent = StateGraph::new();
    parent
        .add_node("supervisor", move |_, mut ctx| {
            let child = child.clone();
            async move {
                let output = ctx.subgraph(&child, json!({})).await?;
                Ok(NodeOutput::update(output))
            }
        })
        .unwrap();
    parent
        .add_edge(START, "supervisor")
        .unwrap()
        .add_edge("supervisor", END)
        .unwrap();
    let parent = StateRuntime::new(parent.compile().unwrap(), store, "parent-v1");

    let mut stream = Box::pin(parent.stream(
        "monitor",
        RunInput::Input(json!({})),
        RunConfig::default(),
        [StreamMode::Tasks],
        NonZeroUsize::MIN,
    ));
    let mut events = Vec::new();
    let mut outcomes = Vec::new();
    while let Some(item) = stream.next().await {
        match item.unwrap() {
            StreamItem::Event(event) => events.push(event),
            StreamItem::Outcome(outcome) => outcomes.push(outcome),
        }
    }

    assert!(events.iter().all(|event| event.thread_id == "monitor"));
    assert!(events.iter().any(|event| {
        event.workflow == "parent-v1"
            && event.namespace.is_empty()
            && event.node.as_deref() == Some("supervisor")
    }));
    assert!(events.iter().any(|event| {
        event.workflow == "child-v1"
            && !event.namespace.is_empty()
            && event.node.as_deref() == Some("worker")
            && event.task_id.as_ref().is_some_and(|id| !id.is_empty())
    }));
    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].status, RunStatus::Complete);
    assert_eq!(outcomes[0].state["answer"], 42);
}
