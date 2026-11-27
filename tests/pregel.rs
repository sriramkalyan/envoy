use emissary::checkpoint::MemoryCheckpointer;
use emissary::pregel::{Channel, Pregel};
use emissary::stategraph::{NodeError, StateError};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[tokio::test]
async fn channel_writes_trigger_once_and_transient_channels_expire_at_the_barrier() {
    let mut graph = Pregel::new(
        ["input", "aux"],
        ["input", "mid", "summary", "per_step", "history", "total"],
    );
    graph
        .add_channel("input", Channel::EphemeralValue { guard: true })
        .unwrap();
    graph.add_channel("aux", Channel::LastValue).unwrap();
    graph.add_channel("mid", Channel::LastValue).unwrap();
    graph.add_channel("summary", Channel::LastValue).unwrap();
    graph
        .add_channel("per_step", Channel::Topic { accumulate: false })
        .unwrap();
    graph
        .add_channel("history", Channel::Topic { accumulate: true })
        .unwrap();
    graph
        .add_channel(
            "total",
            Channel::aggregate(json!(0), |sum, n| {
                Ok(json!(sum.as_i64().unwrap() + n.as_i64().unwrap()))
            }),
        )
        .unwrap();

    graph
        .add_actor(
            "first",
            ["input"],
            ["mid", "per_step", "history", "total"],
            |values, _| async move {
                assert_eq!(values, json!({"input": 2, "aux": 3}));
                Ok(json!({"mid": 5, "per_step": [1,2], "history": "a", "total": 5}))
            },
        )
        .unwrap();
    graph.read_from("first", ["aux"]).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let runs = calls.clone();
    graph
        .add_actor(
            "second",
            ["mid", "per_step"],
            ["summary", "history", "total"],
            move |values, _| {
                runs.fetch_add(1, Ordering::SeqCst);
                async move {
                    assert_eq!(values, json!({"mid":5, "per_step":[1,2], "history":["a"]}));
                    Ok(json!({"summary":true,"history":["b","c"],"total":4}))
                }
            },
        )
        .unwrap();
    graph.read_from("second", ["input", "history"]).unwrap();
    let graph = graph
        .compile(Arc::new(MemoryCheckpointer::default()), "channels")
        .unwrap();
    let result = graph
        .invoke("round", json!({"input":2,"aux":3,"ignored":10}))
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(result.step, 2);
    assert_eq!(
        result.state,
        json!({"mid":5,"summary":true,"history":["a","b","c"],"total":9})
    );

    // An auxiliary read alone cannot reactivate the first actor. Inputs are
    // merged into this thread and LastValue/aggregate values survive.
    let next = graph.invoke("round", json!({"aux":4})).await.unwrap();
    assert_eq!(next.step, 0);
    assert_eq!(next.state, result.state);
}

#[tokio::test]
async fn empty_nonaccumulating_topic_stops_a_cycle() {
    let mut graph = Pregel::new(["work"], ["visits"]);
    graph
        .add_channel("work", Channel::Topic { accumulate: false })
        .unwrap();
    graph
        .add_channel("visits", Channel::Topic { accumulate: true })
        .unwrap();
    graph
        .add_actor(
            "count",
            ["work"],
            ["work", "visits"],
            |state, _| async move {
                let n = state["work"][0].as_i64().unwrap();
                let next = if n > 0 { json!([n - 1]) } else { json!([]) };
                Ok(json!({"work": next, "visits": [n]}))
            },
        )
        .unwrap();
    let graph = graph
        .compile(Arc::new(MemoryCheckpointer::default()), "cycle")
        .unwrap();
    let result = graph.invoke("t", json!({"work":2})).await.unwrap();
    assert_eq!(result.state, json!({"visits":[2,1,0]}));
    assert_eq!(result.step, 3);
}

#[tokio::test]
async fn guarded_ephemeral_rejects_parallel_writes_while_unguarded_accepts_one() {
    for guard in [true, false] {
        let mut graph = Pregel::new(["start"], ["result"]);
        graph.add_channel("start", Channel::LastValue).unwrap();
        graph
            .add_channel("result", Channel::EphemeralValue { guard })
            .unwrap();
        for (name, id) in [("a", 1), ("b", 2)] {
            graph
                .add_actor(name, ["start"], ["result"], move |state, _| async move {
                    assert_eq!(state.get("start"), Some(&Value::Null));
                    Ok(json!({"result": id}))
                })
                .unwrap();
        }
        let graph = graph
            .compile(Arc::new(MemoryCheckpointer::default()), "guard")
            .unwrap();
        let result = graph.invoke("t", json!({"start":null})).await;
        if guard {
            assert!(matches!(result, Err(StateError::ConcurrentUpdate(name)) if name == "result"));
        } else {
            assert_eq!(result.unwrap().state, json!({"result":2}));
        }
    }
}

#[tokio::test]
async fn undeclared_actor_writes_do_not_commit() {
    let mut graph = Pregel::new(["x"], ["x"]);
    graph.add_channel("x", Channel::LastValue).unwrap();
    graph
        .add_actor("bad", ["x"], ["x"], |_, _| async {
            Ok::<_, NodeError>(json!({"other":1}))
        })
        .unwrap();
    let graph = graph
        .compile(Arc::new(MemoryCheckpointer::default()), "invalid")
        .unwrap();
    assert!(graph.invoke("t", json!({"x":1})).await.is_err());
    let saved = graph.runtime().get_state("t").await.unwrap().unwrap();
    assert_eq!(saved.state, json!({"x":1}));
}
