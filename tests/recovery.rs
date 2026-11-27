use emissary::checkpoint::{CheckpointStore, MemoryCheckpointer, SqliteCheckpointer};
use emissary::stategraph::{
    NodeOutput, RunConfig, RunInput, RunStatus, StateError, StateGraph, StateRuntime, StreamItem,
    StreamMode, END, START,
};
use futures::StreamExt;
use serde_json::json;
use std::collections::BTreeMap;
use std::future::pending;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Barrier;
use tokio::time::timeout;

#[path = "support/storage_file.rs"]
mod storage_file;
use storage_file::TempDb;

fn review_workflow(store: Arc<dyn CheckpointStore>, calls: Arc<[AtomicUsize; 3]>) -> StateRuntime {
    let mut graph = StateGraph::new();
    let counts = calls.clone();
    graph
        .add_node("record", move |_, _| {
            let counts = counts.clone();
            async move {
                counts[0].fetch_add(1, Ordering::SeqCst);
                Ok(NodeOutput::update(json!({"recorded": true})))
            }
        })
        .unwrap();
    for (index, name) in [(1, "finance"), (2, "policy")] {
        let counts = calls.clone();
        graph
            .add_node(name, move |_, mut ctx| {
                let counts = counts.clone();
                async move {
                    counts[index].fetch_add(1, Ordering::SeqCst);
                    let answer = ctx.interrupt(json!(name))?;
                    Ok(NodeOutput::update(json!({(name): answer})))
                }
            })
            .unwrap();
    }
    for name in ["record", "finance", "policy"] {
        graph.add_edge(START, name).unwrap();
        graph.add_edge(name, END).unwrap();
    }
    StateRuntime::new(graph.compile().unwrap(), store, "reviews-v1")
}

#[tokio::test]
async fn sqlite_reopens_between_partial_resumes_without_replaying_completed_siblings() {
    let db = TempDb::create();
    let calls = Arc::new(std::array::from_fn(|_| AtomicUsize::new(0)));
    let reopen = || async {
        let store = SqliteCheckpointer::open(&db.0).await.unwrap();
        review_workflow(Arc::new(store), calls.clone())
    };
    let initial = {
        let runtime = reopen().await;
        runtime
            .invoke("thread", json!({"case": "A"}))
            .await
            .unwrap()
    };
    assert_eq!(initial.status, RunStatus::Interrupted);
    assert_eq!(initial.interrupts.len(), 2);
    let by_name: BTreeMap<_, _> = initial
        .interrupts
        .iter()
        .map(|issue| (issue.value.as_str().unwrap(), issue.id.clone()))
        .collect();
    let partial = {
        let runtime = reopen().await;
        let restored = runtime.get_state("thread").await.unwrap().unwrap();
        assert_eq!(restored.interrupts, initial.interrupts);
        // The whole resume command must be validated before any answer is consumed.
        let invalid = BTreeMap::from([
            (by_name["finance"].clone(), json!("premature")),
            ("unknown".into(), json!(true)),
        ]);
        assert!(matches!(
            runtime.resume("thread", invalid).await,
            Err(StateError::Resume(_))
        ));
        assert_eq!(
            runtime.get_state("thread").await.unwrap().unwrap().version,
            initial.version
        );
        runtime
            .resume(
                "thread",
                BTreeMap::from([(by_name["finance"].clone(), json!("ok"))]),
            )
            .await
            .unwrap()
    };
    assert_eq!(partial.status, RunStatus::Interrupted);
    assert_eq!(partial.interrupts.len(), 1);
    assert_eq!(partial.interrupts[0].id, by_name["policy"]);
    let runtime = reopen().await;
    let final_state = runtime
        .resume(
            "thread",
            BTreeMap::from([(by_name["policy"].clone(), json!("rework"))]),
        )
        .await
        .unwrap();
    assert_eq!(final_state.status, RunStatus::Complete);
    assert_eq!(
        final_state.state,
        json!({"case": "A", "recorded": true, "finance": "ok", "policy": "rework"})
    );
    assert!(final_state.version > partial.version);
    assert_eq!(calls[0].load(Ordering::SeqCst), 1);
    assert_eq!(calls[1].load(Ordering::SeqCst), 2);
    assert_eq!(calls[2].load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn sqlite_resumes_child_interrupt() {
    let db = TempDb::create();
    let prepare_calls = Arc::new(AtomicUsize::new(0));
    let reopen = || async {
        let store = Arc::new(SqliteCheckpointer::open(&db.0).await.unwrap());

        let mut child = StateGraph::new();
        let calls = prepare_calls.clone();
        child
            .add_node("prepare", move |_, _| {
                let calls = calls.clone();
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(NodeOutput::update(
                        json!({"review": "Approve the release?"}),
                    ))
                }
            })
            .unwrap();
        child
            .add_node("decide", |state, mut ctx| async move {
                let approved = ctx.interrupt(state["review"].clone())?;
                Ok(NodeOutput::update(json!({"approved": approved})))
            })
            .unwrap();
        child
            .add_edge(START, "prepare")
            .unwrap()
            .add_edge("prepare", "decide")
            .unwrap()
            .add_edge("decide", END)
            .unwrap();
        let child = StateRuntime::new(child.compile().unwrap(), store.clone(), "child-review-v1");

        let mut parent = StateGraph::new();
        parent
            .add_node("review", move |_, mut ctx| {
                let child = child.clone();
                async move {
                    let result = ctx.subgraph(&child, json!({})).await?;
                    Ok(NodeOutput::update(json!({"approved": result["approved"]})))
                }
            })
            .unwrap();
        parent
            .add_edge(START, "review")
            .unwrap()
            .add_edge("review", END)
            .unwrap();
        StateRuntime::new(parent.compile().unwrap(), store, "parent-review-v1")
    };

    let paused = {
        let parent = reopen().await;
        parent.invoke("thread", json!({})).await.unwrap()
    };
    assert_eq!(paused.status, RunStatus::Interrupted);
    assert_eq!(paused.interrupts.len(), 1);
    assert_eq!(paused.interrupts[0].value, json!("Approve the release?"));
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 1);

    let parent = reopen().await;
    let restored = parent.get_state("thread").await.unwrap().unwrap();
    assert_eq!(restored.status, RunStatus::Interrupted);
    assert_eq!(restored.interrupts, paused.interrupts);
    let completed = parent
        .resume(
            "thread",
            BTreeMap::from([(paused.interrupts[0].id.clone(), json!(true))]),
        )
        .await
        .unwrap();
    assert_eq!(completed.status, RunStatus::Complete);
    assert_eq!(completed.state, json!({"approved": true}));
    assert!(completed.interrupts.is_empty());
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn dropping_stream_releases_run_and_recovers_only_the_unfinished_sibling() {
    let started = Arc::new(Barrier::new(2));
    let fast_calls = Arc::new(AtomicUsize::new(0));
    let ids = Arc::new(Mutex::new(Vec::new()));
    let mut graph = StateGraph::new();
    let ready = started.clone();
    let calls = fast_calls.clone();
    graph
        .add_node("fast", move |_, _| {
            let ready = ready.clone();
            let calls = calls.clone();
            async move {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    ready.wait().await;
                }
                Ok(NodeOutput::update(json!({"fast": true})))
            }
        })
        .unwrap();
    let attempts = ids.clone();
    graph
        .add_node("slow", move |_, ctx| {
            let ready = started.clone();
            let attempts = attempts.clone();
            async move {
                let first = {
                    let mut seen = attempts.lock().unwrap();
                    seen.push(ctx.task_id);
                    seen.len() == 1
                };
                if first {
                    ready.wait().await;
                    pending::<()>().await;
                }
                Ok(NodeOutput::update(json!({"slow": true})))
            }
        })
        .unwrap();
    for name in ["fast", "slow"] {
        graph.add_edge(START, name).unwrap();
        graph.add_edge(name, END).unwrap();
    }
    let runtime = StateRuntime::new(
        graph.compile().unwrap(),
        Arc::new(MemoryCheckpointer::default()),
        "cancel-v1",
    );
    let mut stream = Box::pin(runtime.stream(
        "thread",
        RunInput::Input(json!({})),
        RunConfig::default(),
        [StreamMode::Updates],
        NonZeroUsize::MIN,
    ));
    let event = timeout(Duration::from_secs(10), stream.next())
        .await
        .expect("both siblings must be polled")
        .expect("a completed task produces an update")
        .unwrap();
    assert!(matches!(event, StreamItem::Event(e) if e.node.as_deref() == Some("fast")));
    assert!(matches!(
        runtime.recover("thread").await,
        Err(StateError::Busy)
    ));
    drop(stream);
    let restored = timeout(Duration::from_secs(10), runtime.recover("thread"))
        .await
        .expect("dropping the stream must release its run")
        .unwrap();
    assert_eq!(restored.status, RunStatus::Complete);
    assert_eq!(restored.state, json!({"fast": true, "slow": true}));
    assert_eq!(fast_calls.load(Ordering::SeqCst), 1);
    let ids = ids.lock().unwrap();
    assert_eq!(ids.len(), 2);
    assert_eq!(ids[0], ids[1]);
}
