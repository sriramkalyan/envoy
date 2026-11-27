use emissary::checkpoint::MemoryCheckpointer;
use emissary::stategraph::{
    Destination, Frame, NodeCachePolicy, NodeError, NodeOutput, NodePolicy, RunConfig, RunInput,
    ScheduledTask, StateError, StateGraph, StateRuntime, END, START,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Barrier;

fn add_noops(graph: &mut StateGraph, names: &[&str]) {
    for name in names {
        graph
            .add_node(*name, |_, _| async { Ok(NodeOutput::default()) })
            .unwrap();
    }
}

fn outputs(values: impl IntoIterator<Item = Value>) -> BTreeMap<usize, NodeOutput> {
    values
        .into_iter()
        .map(NodeOutput::update)
        .enumerate()
        .collect()
}

fn scheduled(frame: &Frame) -> Vec<&str> {
    frame.tasks.iter().map(|task| task.node.as_str()).collect()
}

#[test]
fn duplicate_pulls_coalesce_and_send_null_stays_distinct_after_restore() {
    let mut graph = StateGraph::new();
    add_noops(&mut graph, &["worker"]);
    graph.add_edge(START, "worker").unwrap();
    graph
        .add_conditional_edges(START, |_| {
            Ok(vec![
                Destination::send("worker", Value::Null),
                Destination::node("worker"),
                Destination::send("worker", json!({"n": 2})),
            ])
        })
        .unwrap();
    let graph = graph.compile().unwrap();
    let frame = graph.initial(json!({})).unwrap();
    let restored: Frame = serde_json::from_slice(&serde_json::to_vec(&frame).unwrap()).unwrap();
    assert_eq!(frame, restored);
    assert_eq!(restored.tasks.len(), 3);
    assert_eq!(restored.tasks[0].input, None);
    assert_eq!(restored.tasks[1].input, Some(Value::Null));
    assert_eq!(restored.tasks[2].input, Some(json!({"n": 2})));
}

#[test]
fn a_waiting_edge_accumulates_across_steps_and_resets_when_it_fires() {
    let mut graph = StateGraph::new();
    add_noops(&mut graph, &["delay", "left", "right", "join"]);
    graph.add_edge(START, "left").unwrap();
    graph.add_edge(START, "delay").unwrap();
    graph.add_edge("delay", "right").unwrap();
    graph.add_join(["right", "left"], "join").unwrap();
    graph.add_edge("join", "delay").unwrap();
    graph.add_edge("join", "left").unwrap();
    let graph = graph.compile().unwrap();
    let mut frame = graph.initial(json!({})).unwrap();

    for _ in 0..2 {
        assert_eq!(scheduled(&frame), ["delay", "left"]);
        frame = graph
            .commit(&frame, &outputs([json!({}), json!({})]))
            .unwrap();
        assert_eq!(scheduled(&frame), ["right"]);
        frame = serde_json::from_slice(&serde_json::to_vec(&frame).unwrap()).unwrap();
        graph.validate_frame(&frame).unwrap();
        frame = graph.commit(&frame, &outputs([json!({})])).unwrap();
        assert_eq!(scheduled(&frame), ["join"]);
        assert!(frame.joins.is_empty());
        frame = graph.commit(&frame, &outputs([json!({})])).unwrap();
    }
}

#[test]
fn command_destinations_add_to_static_edges_and_last_value_conflicts_are_atomic() {
    let mut graph = StateGraph::new();
    add_noops(&mut graph, &["router", "a", "b"]);
    graph.add_edge(START, "router").unwrap();
    graph.add_edge("router", "a").unwrap();
    let graph = graph.compile().unwrap();
    let frame = graph.initial(json!({"x": 0})).unwrap();
    let frame = graph
        .commit(
            &frame,
            &BTreeMap::from([(
                0,
                NodeOutput::command(json!({}), [Destination::node("b"), Destination::node(END)]),
            )]),
        )
        .unwrap();
    assert_eq!(scheduled(&frame), ["a", "b"]);
    let failure = graph
        .commit(&frame, &outputs([json!({"x": 1}), json!({"x": 1})]))
        .unwrap_err();
    assert!(matches!(failure, StateError::ConcurrentUpdate(key) if key == "x"));
    assert_eq!(frame.state, json!({"x": 0}));
}

fn append_array(left: &Value, right: &Value) -> Result<Value, StateError> {
    let mut result = left.as_array().unwrap().clone();
    result.extend(right.as_array().unwrap().iter().cloned());
    Ok(Value::Array(result))
}

#[test]
fn declared_channels_filter_shared_state_and_a_single_overwrite_wins_at_the_barrier() {
    let mut graph = StateGraph::with_channels(["visible"]);
    graph.add_reducer("log", json!([]), append_array).unwrap();
    add_noops(&mut graph, &["a", "b", "c"]);
    for name in ["c", "b", "a"] {
        graph.add_edge(START, name).unwrap();
    }
    graph
        .add_conditional_edges(START, |view| {
            assert_eq!(view["transient"], 5);
            Ok(vec![])
        })
        .unwrap();
    let graph = graph.compile().unwrap();
    let frame = graph
        .initial(json!({"visible": 1, "transient": 5, "log": ["setup"]}))
        .unwrap();
    assert_eq!(frame.state, json!({"visible": 1, "log": ["setup"]}));
    let next = graph
        .commit(
            &frame,
            &outputs([
                json!({"log": ["a"], "debug": 42}),
                json!({"log": {"__overwrite__": []}}),
                json!({"log": ["c"]}),
            ]),
        )
        .unwrap();
    assert_eq!(next.state, json!({"visible": 1, "log": []}));
    let failure = graph
        .commit(
            &frame,
            &outputs([
                json!({"log": {"__overwrite__": []}}),
                json!({"log": {"__overwrite__": []}}),
                json!({}),
            ]),
        )
        .unwrap_err();
    assert!(matches!(failure, StateError::ConcurrentUpdate(key) if key == "log"));
}

#[test]
fn corrupt_task_slots_and_join_signals_are_rejected() {
    let mut graph = StateGraph::new();
    add_noops(&mut graph, &["worker"]);
    graph.add_edge(START, "worker").unwrap();
    let graph = graph.compile().unwrap();
    let frame = graph.initial(json!({})).unwrap();
    assert!(graph
        .commit(&frame, &BTreeMap::from([(9, NodeOutput::default())]))
        .is_err());
    let mut corrupt = frame.clone();
    corrupt.joins.insert(99, ["worker".to_owned()].into());
    assert!(graph.validate_frame(&corrupt).is_err());
    let mut corrupt = frame.clone();
    corrupt.tasks.push(ScheduledTask {
        node: "worker".to_owned(),
        input: None,
    });
    assert!(graph.validate_frame(&corrupt).is_err());
    let mut corrupt = frame;
    corrupt.tasks[0].node = "removed".to_owned();
    assert!(graph.validate_frame(&corrupt).is_err());
}

fn runtime(graph: StateGraph) -> StateRuntime {
    StateRuntime::new(
        graph.compile().unwrap(),
        Arc::new(MemoryCheckpointer::default()),
        "scheduler-v1",
    )
}

#[tokio::test]
async fn sibling_futures_overlap_up_to_the_limit_and_branches_see_only_local_writes() {
    let mut graph = StateGraph::new();
    graph.add_reducer("log", json!([]), append_array).unwrap();
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(2));
    for name in ["d", "c", "b", "a"] {
        let (active, peak, barrier) = (active.clone(), peak.clone(), barrier.clone());
        graph
            .add_node(name, move |state, _| {
                let (active, peak, barrier) = (active.clone(), peak.clone(), barrier.clone());
                async move {
                    assert_eq!(state["log"], json!(["seed"]));
                    let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(count, Ordering::SeqCst);
                    barrier.wait().await;
                    tokio::task::yield_now().await;
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok(NodeOutput::update(json!({"log": [name]})))
                }
            })
            .unwrap();
        graph.add_edge(START, name).unwrap();
        graph
            .add_conditional_edges(name, move |fresh| {
                assert_eq!(fresh["log"], json!(["seed", name]));
                Ok(vec![Destination::node(END)])
            })
            .unwrap();
    }
    let config = RunConfig {
        max_concurrency: NonZeroUsize::new(2).unwrap(),
        ..RunConfig::default()
    };
    let graph = runtime(graph);
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        graph.run(
            "parallel",
            RunInput::Input(json!({"log": ["seed"]})),
            config,
        ),
    )
    .await
    .expect("sibling futures should make progress together")
    .unwrap();
    assert_eq!(result.state["log"], json!(["seed", "a", "b", "c", "d"]));
    assert_eq!(peak.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_retryable_error_and_expired_attempt_retry_with_a_fresh_context() {
    let mut graph = StateGraph::new();
    graph
        .add_node("rpc", |_, ctx| async move {
            match ctx.attempt {
                1 => Err(NodeError::Retryable("try again".into())),
                2 => std::future::pending().await,
                n => Ok(NodeOutput::update(json!({"attempt": n}))),
            }
        })
        .unwrap();
    graph.add_edge(START, "rpc").unwrap();
    graph
        .node_policy(
            "rpc",
            NodePolicy {
                max_attempts: 3,
                timeout: Some(Duration::from_millis(10)),
                ..NodePolicy::default()
            },
        )
        .unwrap();
    let graph = runtime(graph);
    let result = graph.invoke("retry", json!({})).await.unwrap();
    assert_eq!(result.state["attempt"], 3);
}

#[tokio::test]
async fn cache_partitions_by_context_and_bounds_the_number_of_entries() {
    let mut graph = StateGraph::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let invoked = calls.clone();
    graph
        .add_node("costly", move |state, _| {
            invoked.fetch_add(1, Ordering::SeqCst);
            async move { Ok(NodeOutput::update(json!({"result": state["prompt"]}))) }
        })
        .unwrap();
    graph.add_edge(START, "costly").unwrap();
    graph
        .cache_node(
            "costly",
            NodeCachePolicy {
                max_entries: 2,
                ttl: Duration::from_secs(60),
            },
            |ctx| ctx.context()["tenant"].as_str().map(String::from),
        )
        .unwrap();
    let graph = runtime(graph);
    let cases = [
        ("x", "a", 1),
        ("y", "a", 2),
        ("x", "a", 2),
        ("x", "b", 3),
        ("y", "a", 4),
    ];
    for (index, (tenant, prompt, expected_calls)) in cases.into_iter().enumerate() {
        let config = RunConfig {
            context: json!({"tenant": tenant}),
            ..RunConfig::default()
        };
        let result = graph
            .run(
                &format!("call-{index}"),
                RunInput::Input(json!({"prompt":prompt})),
                config,
            )
            .await
            .unwrap();
        assert_eq!(result.state["result"], prompt);
        assert_eq!(calls.load(Ordering::SeqCst), expected_calls);
    }
    graph.graph().clear_node_cache("costly").unwrap();
    let config = RunConfig {
        context: json!({"tenant":"y"}),
        ..RunConfig::default()
    };
    graph
        .run(
            "after-clear",
            RunInput::Input(json!({"prompt":"a"})),
            config,
        )
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 5);
}
