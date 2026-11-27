use emissary::agent::{
    add_messages, AgentBuilder, AssistantReply, ToolCall, ToolSpec, REMOVE_ALL_MESSAGES,
};
use emissary::checkpoint::MemoryCheckpointer;
use emissary::stategraph::{RunConfig, RunInput, RunStatus, StateRuntime};
use serde::Deserialize;
use serde_json::{json, Value};
use std::num::NonZeroUsize;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use std::time::Duration;
use tokio::sync::Barrier;

fn runtime(agent: AgentBuilder) -> StateRuntime {
    StateRuntime::new(
        agent.build().unwrap(),
        Arc::new(MemoryCheckpointer::default()),
        "test-agent",
    )
}

fn spec(name: &str) -> ToolSpec {
    ToolSpec::new(name, name, json!({"type":"object"}))
}

#[test]
fn message_edits_preserve_positions_and_delete_only_matching_ids() {
    let original = add_messages(
        &json!([]),
        &json!([
            {"type":"human","id":"first","content":"one"},
            {"role":"assistant","id":"second","content":"two"},
        ]),
    )
    .unwrap();
    let edited = add_messages(
        &original,
        &json!([
            {"type":"remove","id":"first"},
            {"role":"user","id":"first","content":"replacement"},
            {"type":"remove","id":"second"},
            "three",
        ]),
    )
    .unwrap();
    assert_eq!(edited[0]["id"], "first");
    assert_eq!(edited[0]["content"], "replacement");
    assert_eq!(edited[1]["role"], "user");
    assert!(uuid::Uuid::parse_str(edited[1]["id"].as_str().unwrap()).is_ok());
    assert_eq!(edited.as_array().unwrap().len(), 2);
    assert!(add_messages(&edited, &json!({"type":"remove","id":"missing"})).is_err());
    let reset = add_messages(
        &edited,
        &json!([
            {"type":"remove","id":"missing"},
            {"type":"remove","id":REMOVE_ALL_MESSAGES},
            {"role":"system","id":"policy","content":"new conversation"},
        ]),
    )
    .unwrap();
    assert_eq!(reset.as_array().unwrap().len(), 1);
    assert_eq!(reset[0]["id"], "policy");
}

#[derive(Deserialize)]
struct Double {
    n: i32,
}

#[tokio::test]
async fn parallel_calls_are_bounded_correlated_and_visible_as_one_model_turn() {
    let mut agent = AgentBuilder::new(|request, _| async move {
        if request.messages.len() == 1 {
            assert_eq!(request.tools[0].name, "double");
            return Ok(AssistantReply::calling((1..=4).map(|n| {
                ToolCall::new(format!("c{n}"), "double", json!({"n":n}))
            })));
        }
        for (n, result) in (1..=4).zip(&request.messages[2..]) {
            assert_eq!(result["tool_call_id"], format!("c{n}"));
            assert_eq!(result["content"], (n * 2).to_string());
        }
        Ok(AssistantReply::text("complete"))
    });
    let gate = Arc::new(Barrier::new(2));
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let measured = Arc::clone(&peak);
    agent
        .add_tool(spec("double"), move |args: Double, ctx| {
            let (gate, active, peak) = (gate.clone(), active.clone(), peak.clone());
            async move {
                assert_eq!(ctx.runtime.state()["messages"][1]["role"], "assistant");
                let running = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(running, Ordering::SeqCst);
                gate.wait().await;
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(json!(args.n * 2))
            }
        })
        .unwrap();
    let config = RunConfig {
        max_concurrency: NonZeroUsize::new(2).unwrap(),
        ..Default::default()
    };
    let runtime = runtime(agent);
    let result = tokio::time::timeout(
        Duration::from_secs(5),
        runtime.run(
            "parallel",
            RunInput::Input(json!({"messages":"double these"})),
            config,
        ),
    )
    .await
    .expect("two tool futures should make progress together")
    .unwrap();
    assert_eq!(measured.load(Ordering::SeqCst), 2);
    assert_eq!(result.status, RunStatus::Complete);
    assert_eq!(result.state["messages"].as_array().unwrap().len(), 7);
}

#[tokio::test]
async fn approval_replay_reuses_completed_tool_results() {
    let mut agent = AgentBuilder::new(|request, _| async move {
        if request.messages.len() == 1 {
            return Ok(AssistantReply::calling([
                ToolCall::new("lookup", "lookup", json!({})),
                ToolCall::new("review", "review", json!({})),
                ToolCall::new("mistyped", "lookup", json!(42)),
                ToolCall::new("unknown", "not-registered", json!({})),
            ]));
        }
        assert_eq!(request.messages[2]["tool_call_id"], "lookup");
        assert_eq!(request.messages[3]["content"], "approved");
        assert_eq!(request.messages[4]["status"], "error");
        assert_eq!(request.messages[5]["status"], "error");
        Ok(AssistantReply::text("done"))
    });
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    agent
        .add_tool(spec("lookup"), move |_args: Value, _| {
            counted.fetch_add(1, Ordering::SeqCst);
            async { Ok(json!("found")) }
        })
        .unwrap();
    agent
        .add_tool(spec("review"), |_args: Value, mut ctx| async move {
            ctx.runtime.interrupt(json!({"approve":ctx.call_id}))
        })
        .unwrap();
    let runtime = runtime(agent);
    let pause = runtime
        .invoke("approval", json!({"messages":"check this"}))
        .await
        .unwrap();
    assert_eq!(pause.status, RunStatus::Interrupted);
    assert_eq!(pause.interrupts[0].value, json!({"approve":"review"}));
    let result = runtime
        .resume(
            "approval",
            [(pause.interrupts[0].id.clone(), json!("approved"))].into(),
        )
        .await
        .unwrap();
    assert_eq!(result.status, RunStatus::Complete);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn duplicated_call_ids_fail_before_tools_can_run() {
    let agent = AgentBuilder::new(|_, _| async {
        Ok(AssistantReply::calling([
            ToolCall::new("same", "x", json!({})),
            ToolCall::new("same", "y", json!({})),
        ]))
    });
    let error = runtime(agent)
        .invoke("ids", json!({"messages":"hello"}))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("distinct nonempty ID"));
}
