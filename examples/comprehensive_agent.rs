//! Comprehensive showcase agent demonstrating all emissary features.
//!
//! Run with:
//!   cargo run --example comprehensive_agent -- [memory|sqlite] [thread-id]
//!
//! This example demonstrates:
//! - StateGraph with channels, reducers, joins, conditional edges
//! - AgentBuilder with model callback + typed tools
//! - MemoryCheckpointer and SqliteCheckpointer
//! - Interrupts (human-in-the-loop) + resume
//! - Streaming (values, updates, tasks, checkpoints, custom, messages)
//! - Subgraphs (delegation)
//! - Pregel actors (channel-driven)
//! - Functional API (Entrypoint)
//! - Memory store (cross-thread key/value)
//! - Recovery, forking, update_state_as

use emissary::agent::{AgentBuilder, AssistantReply, ToolCall, ToolSpec};
use emissary::checkpoint::{CheckpointStore, MemoryCheckpointer, SqliteCheckpointer};
use emissary::functional::{Entrypoint, Final};
use emissary::memory::{InMemoryStore, MemoryQuery, MemoryStore};
use emissary::pregel::{Channel, Pregel, PregelRuntime};
use emissary::stategraph::{
    CompiledStateGraph, NodeError, NodeOutput, RunConfig, RunInput, StateGraph, StateRuntime,
    StreamEvent, StreamMode, END, START,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::error::Error;
use std::sync::Arc;
use uuid::Uuid;

// ============================================================================
// DOMAIN MODELS
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TravelPlan {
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

#[derive(Debug, Deserialize)]
struct BookHotelArgs {
    city: String,
    check_in: String,
    check_out: String,
    guests: u8,
}

#[derive(Debug, Deserialize)]
struct GetWeatherArgs {
    city: String,
    date: String,
}

// ============================================================================
// MOCK EXTERNAL SERVICES (with idempotency via task_id)
// ============================================================================

async fn mock_search_flights(args: SearchFlightsArgs, task_id: String) -> Result<Value, NodeError> {
    // Simulate external API call with idempotency key
    println!(
        "[Flight API] Searching {} -> {} on {} (idempotency: {})",
        args.from,
        args.to,
        args.date,
        &task_id[..8]
    );
    Ok(json!({
        "flights": [
            {"airline": "SkyHigh", "price": 450, "duration": "5h 30m"},
            {"airline": "BudgetAir", "price": 280, "duration": "7h 15m"},
        ]
    }))
}

async fn mock_book_hotel(args: BookHotelArgs, task_id: String) -> Result<Value, NodeError> {
    println!(
        "[Hotel API] Booking {} from {} to {} for {} guests (idempotency: {})",
        args.city,
        args.check_in,
        args.check_out,
        args.guests,
        &task_id[..8]
    );
    Ok(json!({
        "confirmation": format!("HTL-{}", Uuid::new_v4().to_string()[..8].to_uppercase()),
        "hotel": "Grand Plaza",
        "total": 1200,
    }))
}

async fn mock_get_weather(args: GetWeatherArgs, _task_id: String) -> Result<Value, NodeError> {
    println!("[Weather API] Forecast for {} on {}", args.city, args.date);
    Ok(json!({"forecast": "Sunny, 72°F", "humidity": 45}))
}

// ============================================================================
// SUBGRAPH: BOOKING WORKFLOW (can be reused)
// ============================================================================

fn build_booking_subgraph() -> Result<CompiledStateGraph, Box<dyn Error>> {
    let mut graph = StateGraph::with_channels([
        "booking_request",
        "flight_options",
        "hotel_confirmation",
        "booking_status",
    ]);

    graph.add_node("search_flights", |state, mut ctx| async move {
        let req = &state["booking_request"];
        let result = ctx
            .task(
                "search_flights",
                json!({
                    "from": req["from"], "to": req["to"], "date": req["date"]
                }),
                |task_id, input| async move {
                    let args = serde_json::from_value(input).map_err(|error| {
                        NodeError::Failure(format!("invalid flight request: {error}"))
                    })?;
                    mock_search_flights(args, task_id).await
                },
            )
            .await?;
        Ok(NodeOutput::update(json!({"flight_options": result})))
    })?;

    graph.add_node("book_hotel", |state, mut ctx| async move {
        let req = &state["booking_request"];
        let result = ctx
            .task(
                "book_hotel",
                json!({
                    "city": req["to"], "check_in": req["date"], "check_out": req["return_date"],
                    "guests": req["guests"]
                }),
                |task_id, input| async move {
                    let args = serde_json::from_value(input).map_err(|error| {
                        NodeError::Failure(format!("invalid hotel request: {error}"))
                    })?;
                    mock_book_hotel(args, task_id).await
                },
            )
            .await?;
        Ok(NodeOutput::update(
            json!({"hotel_confirmation": result, "booking_status": "confirmed"}),
        ))
    })?;

    graph.add_edge(START, "search_flights")?;
    graph.add_edge("search_flights", "book_hotel")?;
    graph.add_edge("book_hotel", END)?;

    Ok(graph.compile()?)
}

// ============================================================================
// PREGEL ACTORS: NOTIFICATION SYSTEM
// ============================================================================

fn build_notification_pregel() -> Result<PregelRuntime, Box<dyn Error>> {
    let mut pregel = Pregel::new(["user_notifications"], ["system_alerts"]);

    pregel.add_channel("user_notifications", Channel::Topic { accumulate: true })?;
    pregel.add_channel("system_alerts", Channel::LastValue)?;

    pregel.add_actor(
        "notify_user",
        ["user_notifications"],
        ["system_alerts"],
        |input, ctx| async move {
            let notifications = input["user_notifications"].as_array().map_or(&[][..], Vec::as_slice);
            let latest = notifications.last().cloned().unwrap_or(json!(null));
            ctx.write_custom(json!({"notification_sent": latest})).await;
            Ok(json!({"system_alerts": json!({"last_notification": latest, "count": notifications.len()})}))
        }
    )?;

    Ok(pregel.compile(Arc::new(MemoryCheckpointer::default()), "notifications")?)
}

// ============================================================================
// MAIN AGENT GRAPH
// ============================================================================

async fn build_main_agent(
    checkpointer: Arc<dyn CheckpointStore>,
) -> Result<StateRuntime, Box<dyn Error>> {
    // Build booking subgraph
    let booking_graph = build_booking_subgraph()?;
    let booking_runtime = StateRuntime::new(booking_graph, checkpointer.clone(), "booking-v1");

    // Model callback - simulates an LLM that decides actions
    let mut agent = AgentBuilder::new(move |request, mut ctx| {
        async move {
            let messages = request.messages.clone();
            let last = messages.last().ok_or("no messages")?;
            let role = last["role"].as_str().unwrap_or("");

            // Check if we're resuming from an interrupt
            if role == "tool" && last["name"].as_str() == Some("human_approval") {
                let approved = last["content"].as_bool().unwrap_or(false);
                if approved {
                    return Ok(AssistantReply::calling([ToolCall::new(
                        "booking-1",
                        "execute_booking",
                        json!({"approved": true}),
                    )]));
                } else {
                    return Ok(AssistantReply::text("Booking cancelled by user."));
                }
            }

            // Check if booking subgraph completed
            if role == "tool" && last["name"].as_str() == Some("execute_booking") {
                return Ok(AssistantReply::text(
                    "Your trip is booked! Check your email for confirmations.",
                ));
            }

            // First turn: ask for travel details or present plan for approval
            let state = ctx.state();
            let plan = state.get("travel_plan").cloned().unwrap_or(json!({}));

            if plan["approved"].as_bool().unwrap_or(false) && plan["itinerary"].is_null() {
                // Need to execute booking
                return Ok(AssistantReply::calling([ToolCall::new(
                    "booking-1",
                    "execute_booking",
                    json!({"approved": true}),
                )]));
            }

            if !plan["approved"].as_bool().unwrap_or(false) && !plan["destination"].is_null() {
                // Present plan for approval (INTERRUPT)
                let prompt = json!({
                    "plan": plan,
                    "message": "Please approve or modify this travel plan."
                });
                ctx.interrupt(prompt)?;
                return Ok(AssistantReply::text("")); // Will be replaced by resume
            }

            // Initial: ask for preferences
            Ok(AssistantReply::text(
                "I'll help you plan a trip! Tell me your destination, budget, dates, and interests."
            ))
        }
    });

    // Register tools
    agent.add_tool(ToolSpec::new(
        "search_flights", "Search for flights",
        json!({"type":"object","properties":{"from":{"type":"string"},"to":{"type":"string"},"date":{"type":"string"}},"required":["from","to","date"]}),
    ), |args: SearchFlightsArgs, ctx| async move {
        mock_search_flights(args, ctx.call_id).await
    })?;

    agent.add_tool(ToolSpec::new(
        "get_weather", "Get weather forecast",
        json!({"type":"object","properties":{"city":{"type":"string"},"date":{"type":"string"}},"required":["city","date"]}),
    ), |args: GetWeatherArgs, ctx| async move {
        mock_get_weather(args, ctx.call_id).await
    })?;

    agent.add_tool(ToolSpec::new(
        "execute_booking", "Execute the booking subgraph",
        json!({"type":"object","properties":{"approved":{"type":"boolean"}},"required":["approved"]}),
    ), move |args: Value, ctx| {
        let booking_runtime = booking_runtime.clone();
        async move {
            if !args["approved"].as_bool().unwrap_or(false) {
                return Ok(json!({"status": "cancelled"}));
            }
            let plan: TravelPlan = serde_json::from_value(ctx.runtime.state()["travel_plan"].clone())
                .map_err(|error| NodeError::Failure(format!("invalid travel plan: {error}")))?;
            let result = booking_runtime.invoke("booking-thread", json!({
                "booking_request": {
                    "from": "Home", "to": plan.destination, "date": plan.budget_usd.to_string(),
                    "return_date": "2025-07-15", "guests": 2
                }
            })).await?;
            Ok(json!({"status": "confirmed", "details": result.state}))
        }
    })?;

    // Human approval tool (for interrupt pattern)
    agent.add_tool(ToolSpec::new(
        "human_approval", "Human approves or rejects the plan",
        json!({"type":"object","properties":{"approved":{"type":"boolean"}},"required":["approved"]}),
    ), |args: Value, _ctx| async move {
        Ok(json!({"approved": args["approved"]}))
    })?;

    // Build the agent graph
    let compiled = agent.build()?;

    // Create runtime with memory store if provided
    Ok(StateRuntime::new(compiled, checkpointer, "travel-agent-v1"))
}

// ============================================================================
// FUNCTIONAL API ENTRYPOINT
// ============================================================================

async fn build_functional_workflow(
    checkpointer: Arc<dyn CheckpointStore>,
) -> Result<Entrypoint, Box<dyn Error>> {
    Ok(Entrypoint::new(
        "trip-planner",
        checkpointer,
        |input, previous, mut ctx| async move {
            let mut plan: TravelPlan = if let Some(prev) = previous {
                serde_json::from_value(prev).map_err(|error| {
                    NodeError::Failure(format!("invalid saved travel plan: {error}"))
                })?
            } else {
                TravelPlan {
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

            // Simulate planning step
            if plan.itinerary.is_none() {
                plan.itinerary = Some(format!(
                    "Day 1: Arrive in {}\nDay 2: Explore {}\nDay 3: Depart",
                    plan.destination, plan.destination
                ));
                // Ask for approval via interrupt
                let approved = ctx.interrupt(json!({
                    "plan": plan,
                    "message": "Approve this itinerary?"
                }))?;
                plan.approved = approved.as_bool().unwrap_or(false);
            }

            if plan.approved && plan.booking_confirmation.is_none() {
                plan.booking_confirmation = Some(format!(
                    "BKG-{}",
                    Uuid::new_v4().to_string()[..8].to_uppercase()
                ));
            }

            Ok(Final {
                value: json!({"status": "done"}),
                save: json!(plan),
            })
        },
    )?)
}

// ============================================================================
// DEMONSTRATION RUNNER
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum StorageMode {
    Memory,
    Sqlite,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let storage = args.first().map(|s| s.as_str()).unwrap_or("memory");
    let thread_id = args.get(1).map(|s| s.as_str()).unwrap_or("demo-thread-001");

    let mode = match storage {
        "sqlite" => StorageMode::Sqlite,
        _ => StorageMode::Memory,
    };

    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║  emissary Comprehensive Agent Showcase                ║");
    println!("║  Storage: {:<6}  Thread: {:<25} ║", storage, thread_id);
    println!("╚══════════════════════════════════════════════════════════════╝\n");

    // -----------------------------------------------------------------------
    // 1. SETUP CHECKPOINTER + MEMORY STORE
    // -----------------------------------------------------------------------
    let checkpointer: Arc<dyn CheckpointStore> = match mode {
        StorageMode::Memory => Arc::new(MemoryCheckpointer::default()),
        StorageMode::Sqlite => {
            let path = format!("/tmp/emissary_{}.sqlite", thread_id);
            Arc::new(SqliteCheckpointer::open(&path).await?)
        }
    };

    let memory_store: Arc<dyn MemoryStore> = Arc::new(InMemoryStore::default());

    // Pre-populate some cross-thread memory
    let user_namespace = ["users".into(), thread_id.into()];
    memory_store
        .put(
            &user_namespace,
            "profile",
            json!({
                "name": "Alex Traveler", "tier": "gold", "past_trips": 12
            }),
        )
        .await?;

    // -----------------------------------------------------------------------
    // 2. BUILD ALL COMPONENTS
    // -----------------------------------------------------------------------
    println!("▶ Building agent graph...");
    let agent_runtime = build_main_agent(checkpointer.clone()).await?;

    println!("▶ Building functional workflow...");
    let functional = build_functional_workflow(checkpointer.clone()).await?;

    println!("▶ Building Pregel notification system...");
    let _pregel = build_notification_pregel()?;

    // -----------------------------------------------------------------------
    // 3. DEMO: STREAMING EXECUTION
    // -----------------------------------------------------------------------
    println!("\n═══ STREAMING DEMO ═══");
    let modes = [
        StreamMode::Values,
        StreamMode::Updates,
        StreamMode::Tasks,
        StreamMode::Checkpoints,
        StreamMode::Custom,
        StreamMode::Messages,
    ];
    let mut stream = Box::pin(agent_runtime.stream(
        thread_id,
        RunInput::Input(json!({
            "messages": [{"role": "user", "content": "I want to go to Tokyo for a week in July, budget $3000"}]
        })),
        RunConfig::default(),
        modes,
        std::num::NonZeroUsize::new(100).unwrap(),
    ));

    use futures::StreamExt;
    println!("  Streaming events:");
    let mut event_count = 0;
    while let Some(item) = stream.next().await {
        event_count += 1;
        match item {
            Ok(emissary::stategraph::StreamItem::Event(e)) => print_event(&e),
            Ok(emissary::stategraph::StreamItem::Outcome(result)) => {
                println!("  └─ Final outcome: {:?}", result.status);
                break;
            }
            Err(e) => {
                println!("  Stream error: {e}");
                break;
            }
        }
    }
    println!("  Total events received: {event_count}");

    // -----------------------------------------------------------------------
    // 4. DEMO: INTERRUPT + RESUME
    // -----------------------------------------------------------------------
    println!("\n═══ INTERRUPT + RESUME DEMO ═══");
    let state = agent_runtime
        .get_state(thread_id)
        .await?
        .ok_or("no state")?;
    println!("  Status after stream: {:?}", state.status);
    println!("  Interrupts pending: {}", state.interrupts.len());

    if let Some(interrupt) = state.interrupts.first() {
        println!("  Interrupt ID: {}", interrupt.id);
        println!(
            "  Prompt: {}",
            serde_json::to_string_pretty(&interrupt.value)?
        );

        // Resume with approval
        let answers = BTreeMap::from([(interrupt.id.clone(), json!(true))]);
        let resumed = agent_runtime.resume(thread_id, answers).await?;
        println!("  Resumed status: {:?}", resumed.status);
        println!(
            "  Final messages: {}",
            resumed.state["messages"]
                .as_array()
                .map(|a| a.len())
                .unwrap_or(0)
        );
    }

    // -----------------------------------------------------------------------
    // 5. DEMO: FUNCTIONAL API
    // -----------------------------------------------------------------------
    println!("\n═══ FUNCTIONAL API DEMO ═══");
    let func_result = functional
        .invoke(
            "functional-thread",
            json!({
                "destination": "Paris", "budget_usd": 2500, "interests": ["museums", "food"]
            }),
        )
        .await?;
    println!("  Functional result: {:?}", func_result.value);
    println!(
        "  Saved plan: {}",
        serde_json::to_string_pretty(&func_result.snapshot.state)?
    );

    // Resume functional workflow
    let func_resumed = functional
        .resume(
            "functional-thread",
            BTreeMap::from([(func_result.snapshot.interrupts[0].id.clone(), json!(true))]),
        )
        .await?;
    println!("  After resume: {:?}", func_resumed.value);

    // -----------------------------------------------------------------------
    // 6. DEMO: MEMORY STORE (cross-thread)
    // -----------------------------------------------------------------------
    println!("\n═══ MEMORY STORE DEMO ═══");
    let profile = memory_store.get(&user_namespace, "profile").await?;
    println!("  Retrieved profile: {:?}", profile.map(|p| p.value));

    // Search with filter
    let query = MemoryQuery {
        prefix: vec!["users".to_string()],
        filter: serde_json::from_value(json!({"tier": {"$eq": "gold"}}))?,
        limit: 10,
        after: None,
    };
    let page = memory_store.search(&query).await?;
    println!("  Gold tier users found: {}", page.items.len());

    // -----------------------------------------------------------------------
    // 7. DEMO: CHECKPOINT HISTORY + FORK + UPDATE_STATE_AS
    // -----------------------------------------------------------------------
    println!("\n═══ CHECKPOINT ADVANCED DEMO ═══");
    let history = agent_runtime.history(thread_id, None, 10).await?;
    println!("  History entries: {}", history.len());
    for (i, snap) in history.iter().enumerate() {
        println!(
            "    [{}] v{} step={} status={:?} tasks={}",
            i,
            snap.version,
            snap.step,
            snap.status,
            snap.next.len()
        );
    }

    // Fork from version 1
    if history.len() > 1 {
        let forked = agent_runtime
            .fork(thread_id, 1, "forked-thread", None)
            .await?;
        println!("  Forked thread status: {:?}", forked.status);
    }

    // Manual state update
    let current = agent_runtime
        .get_state(thread_id)
        .await?
        .ok_or("no state")?;
    let updated = agent_runtime.update_state_as(
        thread_id, current.version, "agent",
        json!({"messages": [{"role": "assistant", "content": "Manual update!", "id": Uuid::new_v4().to_string()}]})
    ).await?;
    println!("  Manual update applied, new version: {}", updated.version);

    // -----------------------------------------------------------------------
    // 8. DEMO: RECOVERY
    // -----------------------------------------------------------------------
    println!("\n═══ RECOVERY DEMO ═══");
    // Simulate a crash by creating a fresh runtime with same checkpointer
    drop(stream);
    drop(agent_runtime);
    let fresh_runtime = build_main_agent(checkpointer.clone()).await?;
    let recovered = fresh_runtime.recover(thread_id).await?;
    println!("  Recovered status: {:?}", recovered.status);
    println!(
        "  Recovered state keys: {:?}",
        recovered
            .state
            .as_object()
            .map(|o| o.keys().collect::<Vec<_>>())
    );

    println!("\n✅ All demos completed successfully!");
    Ok(())
}

fn print_event(event: &StreamEvent) {
    let mode_str = match event.mode {
        StreamMode::Values => "VALUES",
        StreamMode::Updates => "UPDATES",
        StreamMode::Tasks => "TASKS",
        StreamMode::Checkpoints => "CHECKPOINTS",
        StreamMode::Custom => "CUSTOM",
        StreamMode::Messages => "MESSAGES",
    };
    let node = event.node.as_deref().unwrap_or("-");
    let task = event.task_id.as_deref().unwrap_or("-");
    let data_preview = serde_json::to_string(&event.data).unwrap_or_default();
    let preview = if data_preview.len() > 120 {
        &data_preview[..120]
    } else {
        &data_preview
    };
    println!(
        "    [{mode_str}] step={} node={} task={} data={}...",
        event.step, node, task, preview
    );
}
