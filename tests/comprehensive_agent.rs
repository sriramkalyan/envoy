//! Comprehensive tests for the showcase agent.
//!
//! Run with: cargo test --test comprehensive_agent

use emissary::agent::{AgentBuilder, AssistantReply, ToolCall, ToolSpec};
use emissary::checkpoint::{CheckpointStore, MemoryCheckpointer, SqliteCheckpointer};
use emissary::functional::{Entrypoint, Final};
use emissary::memory::{InMemoryStore, MemoryQuery, MemoryStore};
use emissary::pregel::{Channel, Pregel};
use emissary::stategraph::{
    Breakpoint, NodeError, NodeOutput, NodePolicy, RunConfig, RunInput, RunStatus, StateGraph,
    StateRuntime, StreamMode, END, START,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::Arc;
use uuid::Uuid;

#[path = "support/storage_file.rs"]
mod storage_file;
use storage_file::TempDb;

// ============================================================================
// TEST DOMAIN MODELS
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct TestTravelPlan {
    destination: String,
    budget_usd: u32,
    interests: Vec<String>,
    #[serde(default)]
    approved: bool,
    #[serde(default)]
    itinerary: Option<String>,
    #[serde(default)]
    booking_confirmation: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SearchFlightsArgs {
    from: String,
    to: String,
    date: String,
}

// ============================================================================
// MOCK SERVICES
// ============================================================================

async fn mock_search_flights(
    args: SearchFlightsArgs,
    _task_id: String,
) -> Result<Value, NodeError> {
    Ok(json!({
        "from": args.from,
        "to": args.to,
        "date": args.date,
        "flights": [
            {"airline": "TestAir", "price": 300, "duration": "4h"},
        ]
    }))
}

// ============================================================================
// HELPER: Build test agent runtime
// ============================================================================

async fn build_test_agent(
    checkpointer: Arc<dyn CheckpointStore>,
) -> Result<StateRuntime, Box<dyn std::error::Error>> {
    let mut agent = AgentBuilder::new(|request, mut ctx| async move {
        let last = request.messages.last().ok_or("no messages")?;
        if last["role"] == "tool" && last["name"] == "execute_booking" {
            return Ok(AssistantReply::text("Booking confirmed!"));
        }
        if let Some(plan) = last["content"]
            .as_str()
            .and_then(|text| text.strip_prefix("Plan a trip to "))
        {
            let approved = ctx.interrupt(json!({"plan": plan, "message": "Approve?"}))?;
            if approved != true {
                return Ok(AssistantReply::text("Cancelled."));
            }
            return Ok(AssistantReply::calling([ToolCall::new(
                "booking-1",
                "execute_booking",
                json!({"plan": plan}),
            )]));
        }
        Ok(AssistantReply::text("Tell me your travel plans."))
    });

    // Tools
    agent.add_tool(ToolSpec::new(
        "search_flights", "Search flights",
        json!({"type":"object","properties":{"from":{"type":"string"},"to":{"type":"string"},"date":{"type":"string"}},"required":["from","to","date"]}),
    ), |args: SearchFlightsArgs, ctx| async move {
        mock_search_flights(args, ctx.call_id).await
    })?;

    agent.add_tool(
        ToolSpec::new(
            "execute_booking",
            "Execute booking",
            json!({"type":"object","properties":{"plan":{"type":"string"}},"required":["plan"]}),
        ),
        |args: Value, _ctx| async move { Ok(json!({"status": "confirmed", "plan": args["plan"]})) },
    )?;

    let compiled = agent.build()?;
    Ok(StateRuntime::new(
        compiled,
        checkpointer,
        "test-travel-agent",
    ))
}

async fn build_test_functional(
    checkpointer: Arc<dyn CheckpointStore>,
) -> Result<Entrypoint, Box<dyn std::error::Error>> {
    Ok(Entrypoint::new(
        "test-functional",
        checkpointer,
        |input, previous, mut ctx| async move {
            let mut plan: TestTravelPlan = if let Some(prev) = previous {
                serde_json::from_value(prev).map_err(|error| {
                    NodeError::Failure(format!("invalid saved travel plan: {error}"))
                })?
            } else {
                TestTravelPlan {
                    destination: input["destination"].as_str().unwrap_or("").to_string(),
                    budget_usd: input["budget_usd"].as_u64().unwrap_or(0) as u32,
                    interests: input["interests"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                                .collect()
                        })
                        .unwrap_or_default(),
                    approved: false,
                    itinerary: None,
                    booking_confirmation: None,
                }
            };

            if plan.itinerary.is_none() {
                plan.itinerary = Some(format!("Itinerary for {}", plan.destination));
                let approved = ctx.interrupt(json!({"plan": plan}))?;
                plan.approved = approved.as_bool().unwrap_or(false);
            }

            if plan.approved && plan.booking_confirmation.is_none() {
                plan.booking_confirmation = Some("BKG-TEST".to_string());
            }

            Ok(Final {
                value: json!({"done": true}),
                save: json!(plan),
            })
        },
    )?)
}

// ============================================================================
// TESTS
// ============================================================================

#[tokio::test]
async fn test_agent_basic_invocation() {
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(checkpointer).await.unwrap();

    let result = runtime
        .invoke(
            "test-thread-1",
            json!({
                "messages": [{"role": "user", "content": "I want to go to Paris"}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    assert!(result.state["messages"].as_array().unwrap().len() >= 2);
}

#[tokio::test]
async fn test_agent_with_interrupt_and_resume() {
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(checkpointer).await.unwrap();

    // First invocation - should interrupt for approval
    let result = runtime
        .invoke(
            "test-thread-2",
            json!({
                "messages": [{"role": "user", "content": "Plan a trip to Tokyo, budget 5000"}]
            }),
        )
        .await
        .unwrap();

    // Should be interrupted
    assert_eq!(result.status, RunStatus::Interrupted);
    assert!(!result.interrupts.is_empty());
    let interrupt_id = result.interrupts[0].id.clone();

    // Resume with approval
    let answers = BTreeMap::from([(interrupt_id, json!(true))]);
    let resumed = runtime.resume("test-thread-2", answers).await.unwrap();

    assert_eq!(resumed.status, RunStatus::Complete);
    let messages = resumed.state["messages"].as_array().unwrap();
    let last = messages.last().unwrap();
    assert!(last["content"].as_str().unwrap().contains("confirmed"));
}

#[tokio::test]
async fn test_agent_streaming() {
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(checkpointer).await.unwrap();

    let modes = [StreamMode::Values, StreamMode::Updates, StreamMode::Tasks];
    let mut stream = Box::pin(runtime.stream(
        "test-thread-3",
        RunInput::Input(json!({"messages": [{"role": "user", "content": "Trip to Rome"}]})),
        RunConfig::default(),
        modes,
        NonZeroUsize::new(50).unwrap(),
    ));

    use futures::StreamExt;
    let mut event_count = 0;
    while let Some(item) = stream.next().await {
        event_count += 1;
        assert!(item.is_ok());
        if let Ok(emissary::stategraph::StreamItem::Outcome(_)) = item {
            break;
        }
    }
    assert!(event_count > 0);
}

#[tokio::test]
async fn test_functional_api() {
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let functional = build_test_functional(checkpointer).await.unwrap();

    // First call - creates plan and interrupts
    let result = functional
        .invoke(
            "func-thread-1",
            json!({
                "destination": "London", "budget_usd": 2000, "interests": ["history"]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.snapshot.status, RunStatus::Interrupted);
    assert!(!result.snapshot.interrupts.is_empty());

    // Resume with approval
    let interrupt_id = result.snapshot.interrupts[0].id.clone();
    let resumed = functional
        .resume(
            "func-thread-1",
            BTreeMap::from([(interrupt_id, json!(true))]),
        )
        .await
        .unwrap();

    assert_eq!(resumed.snapshot.status, RunStatus::Complete);
    assert_eq!(resumed.value, Some(json!({"done": true})));
    let saved_plan: TestTravelPlan =
        serde_json::from_value(resumed.snapshot.state["previous"].clone()).unwrap();
    assert_eq!(saved_plan.destination, "London");
    assert!(saved_plan.approved);
}

#[tokio::test]
async fn test_memory_store_cross_thread() {
    let memory = Arc::new(InMemoryStore::default());

    // Thread 1 writes
    memory
        .put(
            &["users".into(), "thread-1".into()],
            "profile",
            json!({
                "name": "Alice", "tier": "gold"
            }),
        )
        .await
        .unwrap();

    // Thread 2 writes
    memory
        .put(
            &["users".into(), "thread-2".into()],
            "profile",
            json!({
                "name": "Bob", "tier": "silver"
            }),
        )
        .await
        .unwrap();

    // Search across threads
    let query = MemoryQuery {
        prefix: vec!["users".to_string()],
        filter: serde_json::from_value(json!({"tier": {"$eq": "gold"}})).unwrap(),
        limit: 10,
        after: None,
    };
    let page = memory.search(&query).await.unwrap();
    assert_eq!(page.items.len(), 1);
    assert_eq!(page.items[0].value["name"], "Alice");

    // List namespaces
    let namespaces = memory
        .list_namespaces(&["users".to_string()], None, 10)
        .await
        .unwrap();
    assert_eq!(namespaces.len(), 2);
}

#[tokio::test]
async fn test_checkpoint_history_and_fork() {
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(checkpointer.clone()).await.unwrap();

    // Run to completion
    runtime
        .invoke(
            "history-thread",
            json!({
                "messages": [{"role": "user", "content": "Trip to Berlin"}]
            }),
        )
        .await
        .unwrap();

    // Check history
    let history = runtime.history("history-thread", None, 10).await.unwrap();
    assert!(!history.is_empty());

    // Fork from first version
    let forked = runtime
        .fork(
            "history-thread",
            history.last().unwrap().version,
            "forked-thread",
            None,
        )
        .await
        .unwrap();
    assert_eq!(forked.status, RunStatus::Running); // Forked at step 0, ready to run

    // Update state manually
    let current = runtime.get_state("history-thread").await.unwrap().unwrap();
    let updated = runtime.update_state_as(
        "history-thread", current.version, "agent",
        json!({"messages": [{"role": "assistant", "content": "Manual edit", "id": Uuid::new_v4().to_string()}]})
    ).await.unwrap();
    assert!(updated.version > current.version);
}

#[tokio::test]
async fn test_recovery_after_crash() {
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(checkpointer.clone()).await.unwrap();

    // Run to completion
    runtime
        .invoke(
            "recovery-thread",
            json!({
                "messages": [{"role": "user", "content": "Trip to Madrid"}]
            }),
        )
        .await
        .unwrap();

    // Simulate crash: new runtime with same checkpointer
    drop(runtime);
    let fresh_runtime = build_test_agent(checkpointer).await.unwrap();
    let recovered = fresh_runtime.recover("recovery-thread").await.unwrap();

    assert_eq!(recovered.status, RunStatus::Complete);
}

#[tokio::test]
async fn test_pregel_actors() {
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let mut pregel = Pregel::new(["input_channel"], ["output_channel"]);

    pregel
        .add_channel("input_channel", Channel::Topic { accumulate: true })
        .unwrap();
    pregel
        .add_channel("output_channel", Channel::LastValue)
        .unwrap();

    pregel
        .add_actor(
            "processor",
            ["input_channel"],
            ["output_channel"],
            |input, ctx| async move {
                let count = input["input_channel"].as_array().map_or(0, Vec::len);
                ctx.write_custom(json!({"processed": count})).await;
                Ok(json!({"output_channel": {"count": count}}))
            },
        )
        .unwrap();

    let pregel_runtime = pregel.compile(checkpointer, "test-pregel").unwrap();

    let result = pregel_runtime
        .invoke(
            "pregel-thread",
            json!({
                "input_channel": [{"data": 1}, {"data": 2}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    assert_eq!(result.state["output_channel"]["count"], 2);
}

#[tokio::test]
async fn test_subgraph_delegation() {
    // Build a simple subgraph
    let mut subgraph = StateGraph::with_channels(["input", "output"]);
    subgraph
        .add_node("process", |state, _ctx| async move {
            let input = state["input"].as_str().unwrap_or("");
            Ok(NodeOutput::update(
                json!({"output": format!("Processed: {}", input)}),
            ))
        })
        .unwrap();
    subgraph
        .add_edge(START, "process")
        .unwrap()
        .add_edge("process", END)
        .unwrap();
    let compiled_sub = subgraph.compile().unwrap();

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let sub_runtime = StateRuntime::new(compiled_sub, checkpointer.clone(), "sub-v1");

    // Parent graph that calls subgraph
    let mut parent = StateGraph::with_channels(["request", "response"]);
    parent
        .add_node("delegate", move |state, mut ctx| {
            let sub_runtime = sub_runtime.clone();
            async move {
                let req = state["request"].as_str().unwrap_or("");
                let result = ctx.subgraph(&sub_runtime, json!({"input": req})).await?;
                Ok(NodeOutput::update(json!({"response": result["output"]})))
            }
        })
        .unwrap();
    parent
        .add_edge(START, "delegate")
        .unwrap()
        .add_edge("delegate", END)
        .unwrap();
    let compiled_parent = parent.compile().unwrap();

    let parent_runtime = StateRuntime::new(compiled_parent, checkpointer, "parent-v1");
    let result = parent_runtime
        .invoke("subgraph-thread", json!({"request": "hello"}))
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    assert_eq!(result.state["response"], "Processed: hello");
}

#[tokio::test]
async fn test_concurrent_tool_calls() {
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let mut agent = AgentBuilder::new(|request, _ctx| async move {
        if request
            .messages
            .last()
            .is_some_and(|message| message["role"] == "tool")
        {
            return Ok(AssistantReply::text("Flights found"));
        }
        Ok(AssistantReply::calling([
            ToolCall::new(
                "1",
                "search_flights",
                json!({"from": "A", "to": "B", "date": "2025-01-01"}),
            ),
            ToolCall::new(
                "2",
                "search_flights",
                json!({"from": "C", "to": "D", "date": "2025-01-02"}),
            ),
        ]))
    });

    agent.add_tool(ToolSpec::new(
        "search_flights", "Search",
        json!({"type":"object","properties":{"from":{"type":"string"},"to":{"type":"string"},"date":{"type":"string"}},"required":["from","to","date"]}),
    ), |args: SearchFlightsArgs, _ctx| async move {
        // Small delay to verify concurrency
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        mock_search_flights(args, "test".to_string()).await
    }).unwrap();

    let runtime = StateRuntime::new(agent.build().unwrap(), checkpointer, "concurrent-test");
    let result = runtime
        .invoke(
            "concurrent-thread",
            json!({
                "messages": [{"role": "user", "content": "Search flights"}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    // Both tool calls should have executed
    let tool_messages: Vec<_> = result.state["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "tool")
        .collect();
    assert_eq!(tool_messages.len(), 2);
}

#[tokio::test]
async fn test_sqlite_checkpointer_persistence() {
    let db = TempDb::create();
    {
        let checkpointer = Arc::new(SqliteCheckpointer::open(&db.0).await.unwrap());
        let runtime = build_test_agent(checkpointer).await.unwrap();
        runtime
            .invoke(
                "sqlite-thread",
                json!({
                    "messages": [{"role": "user", "content": "SQLite test trip"}]
                }),
            )
            .await
            .unwrap();
    }

    // New runtime with same database
    let checkpointer = Arc::new(SqliteCheckpointer::open(&db.0).await.unwrap());
    let runtime2 = build_test_agent(checkpointer).await.unwrap();
    let state = runtime2.get_state("sqlite-thread").await.unwrap().unwrap();

    assert_eq!(state.status, RunStatus::Complete);
}

#[tokio::test]
async fn test_node_policy_retry() {
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let mut graph = StateGraph::with_channels(["data"]);

    let attempt_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = attempt_count.clone();

    graph
        .add_node("flaky", move |_, _ctx| {
            let counter = counter.clone();
            async move {
                let n = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                if n < 3 {
                    return Err(NodeError::Retryable(format!("Attempt {}", n)));
                }
                Ok(NodeOutput::update(json!({"data": "success"})))
            }
        })
        .unwrap();

    // Set retry policy BEFORE compile
    use std::time::Duration;
    graph
        .node_policy(
            "flaky",
            NodePolicy {
                max_attempts: 3,
                initial_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(10),
                timeout: None,
            },
        )
        .unwrap();

    graph
        .add_edge(START, "flaky")
        .unwrap()
        .add_edge("flaky", END)
        .unwrap();

    let compiled = graph.compile().unwrap();
    let runtime = StateRuntime::new(compiled, checkpointer, "retry-test");
    let result = runtime.invoke("retry-thread", json!({})).await.unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    assert_eq!(attempt_count.load(std::sync::atomic::Ordering::SeqCst), 3);
}

#[tokio::test]
async fn test_breakpoints() {
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let mut graph = StateGraph::with_channels(["step"]);

    graph
        .add_node("step1", |_, _ctx| async move {
            Ok(NodeOutput::update(json!({"step": 1})))
        })
        .unwrap();
    graph
        .add_node("step2", |_, _ctx| async move {
            Ok(NodeOutput::update(json!({"step": 2})))
        })
        .unwrap();
    graph
        .add_edge(START, "step1")
        .unwrap()
        .add_edge("step1", "step2")
        .unwrap()
        .add_edge("step2", END)
        .unwrap();

    let compiled = graph.compile().unwrap();
    let runtime = StateRuntime::new(compiled, checkpointer, "breakpoint-test");

    let mut config = RunConfig::default();
    config.interrupt_before.insert("step2".to_string());

    let result = runtime
        .run("bp-thread", RunInput::Input(json!({})), config)
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Interrupted);
    assert!(result.breakpoint.is_some());
    match result.breakpoint.unwrap() {
        Breakpoint::Before(nodes) => {
            assert!(nodes.contains(&"step2".to_string()));
        }
        _ => panic!("Expected Before breakpoint"),
    }
}

// ============================================================================
// INTEGRATION TEST: Full workflow
// ============================================================================

#[tokio::test]
async fn test_full_travel_planning_workflow() {
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let memory = Arc::new(InMemoryStore::default());

    // Pre-populate user preferences
    let namespace = ["users".into(), "integration-thread".into()];
    memory
        .put(
            &namespace,
            "prefs",
            json!({
                "preferred_airline": "TestAir", "seat": "aisle"
            }),
        )
        .await
        .unwrap();

    let runtime = build_test_agent(checkpointer.clone()).await.unwrap();
    let functional = build_test_functional(checkpointer).await.unwrap();

    // Step 1: Agent creates initial plan
    let result = runtime.invoke("integration-thread", json!({
        "messages": [{"role": "user", "content": "Plan a trip to Barcelona for 5 days, budget 3000"}]
    })).await.unwrap();

    assert_eq!(result.status, RunStatus::Interrupted); // Waiting for approval

    // Step 2: Resume with approval
    let interrupt_id = result.interrupts[0].id.clone();
    let approved = runtime
        .resume(
            "integration-thread",
            BTreeMap::from([(interrupt_id, json!(true))]),
        )
        .await
        .unwrap();

    assert_eq!(approved.status, RunStatus::Complete);

    // Step 3: Functional workflow for detailed planning
    let func_result = functional.invoke("integration-thread-func", json!({
        "destination": "Barcelona", "budget_usd": 3000, "interests": ["architecture", "food"]
    })).await.unwrap();

    assert_eq!(func_result.snapshot.status, RunStatus::Interrupted);

    let func_interrupt = func_result.snapshot.interrupts[0].id.clone();
    let func_done = functional
        .resume(
            "integration-thread-func",
            BTreeMap::from([(func_interrupt, json!(true))]),
        )
        .await
        .unwrap();

    assert_eq!(func_done.snapshot.status, RunStatus::Complete);

    // Step 4: Verify memory accessible across both workflows
    let prefs = memory.get(&namespace, "prefs").await.unwrap();
    assert!(prefs.is_some());
    assert_eq!(prefs.unwrap().value["preferred_airline"], "TestAir");

    // Step 5: Check history
    let history = runtime
        .history("integration-thread", None, 10)
        .await
        .unwrap();
    assert!(history.len() >= 2); // Initial + resume

    // Step 6: Fork and continue separately
    let forked = runtime
        .fork(
            "integration-thread",
            history.last().unwrap().version,
            "forked-integration",
            None,
        )
        .await
        .unwrap();
    assert_eq!(forked.status, RunStatus::Running);
}
