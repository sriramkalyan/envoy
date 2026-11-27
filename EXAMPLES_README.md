ew w# Comprehensive Agent Example & Tests

This folder contains a full-featured showcase of `emissary` capabilities.

## Files

| File | Description |
|------|-------------|
| `examples/comprehensive_agent.rs` | Runnable example demonstrating all features |
| `tests/comprehensive_agent.rs` | Integration tests for all features |

## Features Demonstrated

1. **StateGraph** - Channels, reducers, joins, conditional edges
2. **AgentBuilder** - Model callback + typed tools with schemas
3. **Checkpointing** - `MemoryCheckpointer` & `SqliteCheckpointer` (WAL)
4. **Interrupts + Resume** - Human-in-the-loop approval pattern
5. **Streaming** - Values, Updates, Tasks, Checkpoints, Custom, Messages
6. **Subgraphs** - Delegation to child workflows
7. **Pregel Actors** - Channel-driven concurrent actors
8. **Functional API** - `Entrypoint` for durable function workflows
9. **Memory Store** - Cross-thread namespaced key/value with filtering
10. **Advanced Checkpoint Ops** - History, Fork, `update_state_as`, Recovery

## Running the Example

```bash
# With in-memory checkpointer (default)
cargo run --example comprehensive_agent

# With SQLite persistence (survives process restarts)
cargo run --example comprehensive_agent sqlite my-thread-123

# Arguments:
#   $1 = storage mode: "memory" | "sqlite"  (default: memory)
#   $2 = thread ID                           (default: demo-thread-001)
```

### Example Output

```
╔══════════════════════════════════════════════════════════════╗
║  emissary Comprehensive Agent Showcase                ║
║  Storage: memory  Thread: demo-thread-001                   ║
╚══════════════════════════════════════════════════════════════╝

▶ Building agent graph...
▶ Building functional workflow...
▶ Building Pregel notification system...

═══ STREAMING DEMO ═══
  Streaming events:
    [TASKS] step=1 node=agent task=abc123 data={"event":"start","attempt":1}...
    [UPDATES] step=1 node=agent task=abc123 data={"agent":{"update":{"messages":[...]}}...
    [VALUES] step=1 node=- task=- data={"messages":[...],"travel_plan":{...}}...
    [CHECKPOINTS] step=1 node=- task=- data={"version":1,"step":1,"status":"Interrupted",...}...
  └─ Final outcome: Some(Interrupted)
  Total events received: 12

═══ INTERRUPT + RESUME DEMO ═══
  Status after stream: Interrupted
  Interrupts pending: 1
  Interrupt ID: interrupt-xyz789
  Prompt: {
    "plan": {"destination": "Tokyo", "budget_usd": 3000, ...},
    "message": "Please approve or modify this travel plan."
  }
  Resumed status: Complete
  Final messages: 5

═══ FUNCTIONAL API DEMO ═══
  Functional result: Some({"done": true})
  Saved plan: {...}

═══ MEMORY STORE DEMO ═══
  Retrieved profile: Some({"name": "Alex Traveler", "tier": "gold", ...})
  Gold tier users found: 1

═══ CHECKPOINT ADVANCED DEMO ═══
  History entries: 3
    [0] v3 step=2 status=Complete tasks=0
    [1] v2 step=1 status=Interrupted tasks=1
    [2] v1 step=0 status=Running tasks=1
  Forked thread status: Running
  Manual update applied, new version: 4

═══ RECOVERY DEMO ═══
  Recovered status: Complete
  Recovered state keys: Some(["messages", "travel_plan"])

✅ All demos completed successfully!
```

## Running the Tests

```bash
# All tests (includes SQLite test which creates temp files in /tmp)
cargo test --test comprehensive_agent

# Specific test
cargo test --test comprehensive_agent test_agent_with_interrupt_and_resume

# With output
cargo test --test comprehensive_agent -- --nocapture
```

### Test Coverage

| Test | What it Verifies |
|------|------------------|
| `test_agent_basic_invocation` | Simple agent run to completion |
| `test_agent_with_interrupt_and_resume` | Interrupt → resume with approval |
| `test_agent_streaming` | All stream modes produce events |
| `test_functional_api` | Entrypoint with interrupt/resume |
| `test_memory_store_cross_thread` | Namespaced KV store with filter search |
| `test_checkpoint_history_and_fork` | History pagination, forking, manual update |
| `test_recovery_after_crash` | New runtime recovers from same checkpointer |
| `test_pregel_actors` | Channel-driven actor execution |
| `test_subgraph_delegation` | Parent calls child subgraph via `ctx.subgraph()` |
| `test_concurrent_tool_calls` | Multiple tool calls execute in parallel |
| `test_sqlite_checkpointer_persistence` | SQLite survives process restart |
| `test_node_policy_retry` | Retryable errors with backoff |
| `test_breakpoints` | Static `interrupt_before` / `interrupt_after` |
| `test_full_travel_planning_workflow` | End-to-end integration |

## Requirements

- Rust 1.85+
- For SQLite: C toolchain (MSVC build tools on Windows)

## Key Patterns Used

### Interrupt Pattern (Human-in-the-loop)
```rust
let answer = ctx.interrupt(json!({"question": "Approve?"})).await?;
// On resume, answer contains the supplied value
```

### Idempotent External Calls
```rust
let result = ctx.task("api_call", input, |task_id, input| async move {
    // task_id is stable across retries - use as idempotency key
    external_api.call(input, task_id).await
}).await?;
```

### Streaming
```rust
let mut stream = runtime.stream(thread, input, config, modes, capacity);
while let Some(item) = stream.next().await {
    match item {
        Ok(StreamItem::Event(e)) => handle_event(e),
        Ok(StreamItem::Outcome(result)) => break,
        Err(e) => handle_error(e),
    }
}
```

### Subgraph Delegation
```rust
let child_runtime = StateRuntime::new(child_graph, checkpointer, "child-v1");
// In parent node:
let result = ctx.subgraph(&child_runtime, input).await?;
```

### Forking for "What-if" Scenarios
```rust
let forked = runtime.fork("original-thread", version, "new-thread", Some(patch)).await?;
```

## Extending the Example

To add your own tools:

1. Define argument struct with `#[derive(Deserialize)]`
2. Add tool spec with JSON schema
3. Register handler with typed arguments:
```rust
agent.add_tool(ToolSpec::new("my_tool", "Description", schema), |args: MyArgs, ctx| async move {
    // args is already deserialized
    Ok(json!(result))
})?;
```

To use a real LLM:
```rust
let mut agent = AgentBuilder::new(|request, _ctx| async move {
    let response = my_llm_client.chat(request.messages, request.tools).await?;
    Ok(response) // Must return AssistantReply
});
```