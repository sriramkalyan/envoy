# NVIDIA Agent Edge Case Tests

Comprehensive test suite for the NVIDIA Nemotron agent integration with `emissary`.

## Test Coverage

| Test | Category | Description |
|------|----------|-------------|
| `test_basic_invocation_non_streaming` | Basic | Simple request/response |
| `test_basic_invocation_streaming` | Streaming | Reasoning + content deltas |
| `test_tool_calling_success` | Tools | Single tool call + result |
| `test_tool_calling_concurrent` | Tools | 3 parallel tool calls |
| `test_tool_calling_error_handling` | Tools | Tool returns error status |
| `test_tool_calling_retryable_error` | Tools | Retryable error → retry → success |
| `test_invalid_tool_arguments` | Tools | Malformed args handled gracefully |
| `test_unknown_tool` | Tools | Unknown tool name → error status |
| `test_interrupt_and_resume` | Interrupts | Human-in-the-loop pattern |
| `test_streaming_empty_chunks` | Streaming | Empty chunks filtered out |
| `test_streaming_reasoning_only` | Streaming | Reasoning tokens without content |
| `test_streaming_tool_calls_in_chunks` | Streaming | Tool calls appear in stream |
| `test_multi_thread_isolation` | Concurrency | Thread A ≠ Thread B state |
| `test_context_window_long_conversation` | Context | 10+ turn conversation |
| `test_checkpoint_persistence_and_recovery` | Persistence | SQLite survives restart |
| `test_recovery_after_crash` | Recovery | `recover()` continues from checkpoint |
| `test_fork_checkpoint` | Advanced | Fork from historical version |
| `test_update_state_as_manual_edit` | Advanced | Manual state edit via API |
| `test_memory_store_cross_thread` | Memory | Cross-thread KV access |
| `test_memory_store_filtered_search` | Memory | Filter + pagination |
| `test_temperature_variation` | Config | Runtime config via context |
| `test_empty_user_message` | Edge | Empty string handling |
| `test_very_long_tool_result` | Edge | Large tool output (100 items) |
| `test_concurrent_invocations_same_thread_busy_error` | Concurrency | Busy error on same thread |
| `test_batch_execution` | Batch | Multiple threads with concurrency limit |
| `test_recursion_limit` | Limits | Superstep limit enforcement |
| `test_stream_drop_cancels_execution` | Streaming | Drop stream = cancel run |
| `test_structured_output_parsing` | Tools | Nested object tool results |
| `test_unicode_and_special_characters` | Edge | Unicode/emoji in messages |
| `test_tool_result_as_array` | Tools | Array tool results |

## Running the Tests

### Prerequisites

```bash
# Set API key (required for integration tests with real API)
export NVIDIA_API_KEY="your-nvidia-api-key"

# Or run with mock client (no network) - default for unit tests
```

### Run All Tests

```bash
# With mock client (fast, no network)
cargo test --test nvidia_agent_edge_cases -- --nocapture

# Specific test
cargo test --test nvidia_agent_edge_cases test_tool_calling_concurrent -- --nocapture

# With output
cargo test --test nvidia_agent_edge_cases -- --nocapture 2>&1 | head -100
```

### Run with Real NVIDIA API (Integration)

Create a separate integration test file that uses the real `NvidiaClient`:

```bash
# Only runs if NVIDIA_API_KEY is set
cargo test --test nvidia_agent_integration -- --nocapture
```

## Test Architecture

### MockNvidiaClient

The tests use a `MockNvidiaClient` that:
- **No network calls** - fast, deterministic
- **Programmable responses** - queue responses per call
- **Streaming simulation** - chunk-by-chunk reasoning/content
- **Call counting** - tracks invocation order

```rust
let mock = MockNvidiaClient::new();

// Queue non-streaming responses
mock.add_response(MockResponse {
    content: Some("Hello".to_string()),
    tool_calls: vec![],
    reasoning: None,
});

// Queue streaming chunks
mock.add_stream_chunks(vec![
    MockChunk { reasoning: Some("Thinking".to_string()), content: None, tool_calls: None, is_done: false },
    MockChunk { reasoning: None, content: Some("Hello".to_string()), tool_calls: None, is_done: true },
]);
```

### Test Helpers

| Helper | Purpose |
|--------|---------|
| `build_test_agent()` | Creates agent with tools + runtime |
| `eval_simple()` | Basic math expression evaluator |
| `MockNvidiaClient` | Programmable mock for all scenarios |

### Tools Tested

| Tool | Schema | Edge Cases |
|------|--------|------------|
| `get_weather` | city, unit? | ERROR_CITY (failure), RETRY_CITY (retryable) |
| `calculate` | expression | Invalid expressions, concurrent calls |
| `search` | query, limit? | Large results (100 items) |
| `get_user_profile` | user_id, include_history? | Nested objects, optional fields |

## Key Patterns Tested

### 1. Streaming with Reasoning
```rust
let modes = [StreamMode::Messages, StreamMode::Custom];
let mut stream = runtime.stream(thread, input, config, modes, capacity);
while let Some(item) = stream.next().await {
    match item {
        Ok(StreamItem::Event(e)) if e.mode == StreamMode::Custom => {
            // e.data["reasoning"] - thinking tokens
        }
        Ok(StreamItem::Event(e)) if e.mode == StreamMode::Messages => {
            // e.data[0] - content deltas
        }
        Ok(StreamItem::Outcome(result)) => { /* final */ }
    }
}
```

### 2. Tool Calling Flow
```
User → Model → Tool Call → Tool Exec → Tool Result → Model → Final Response
```

### 3. Interrupt Pattern (Human-in-the-loop)
```rust
// In tool handler:
let answer = ctx.interrupt(json!({"question": "Approve?"})).await?;
// On resume, answer contains user's response
```

### 4. Checkpoint Recovery
```rust
// After crash/restart:
let runtime2 = StateRuntime::new(graph, same_checkpointer, "workflow");
let recovered = runtime2.recover(thread_id).await?;
```

### 5. Fork for What-If Analysis
```rust
let forked = runtime.fork("thread", version, "new-thread", Some(patch)).await?;
```

### 6. Memory Store Cross-Thread
```rust
let memory = Arc::new(InMemoryStore::default());
memory.put(&["users", thread_id], "prefs", json!({...})).await?;

let config = RunConfig { memory: Some(memory), .. };
runtime.run(thread, input, config).await?;
```

## Expected Test Output

```
running 28 tests
test test_basic_invocation_non_streaming ... ok
test test_basic_invocation_streaming ... ok
test test_tool_calling_success ... ok
test test_tool_calling_concurrent ... ok
test test_tool_calling_error_handling ... ok
test test_tool_calling_retryable_error ... ok
test test_invalid_tool_arguments ... ok
test test_unknown_tool ... ok
test test_interrupt_and_resume ... ok
test test_streaming_empty_chunks ... ok
test test_streaming_reasoning_only ... ok
test test_streaming_tool_calls_in_chunks ... ok
test test_multi_thread_isolation ... ok
test test_context_window_long_conversation ... ok
test test_checkpoint_persistence_and_recovery ... ok
test test_recovery_after_crash ... ok
test test_fork_checkpoint ... ok
test test_update_state_as_manual_edit ... ok
test test_memory_store_cross_thread ... ok
test test_memory_store_filtered_search ... ok
test test_temperature_variation ... ok
test test_empty_user_message ... ok
test test_very_long_tool_result ... ok
test test_concurrent_invocations_same_thread_busy_error ... ok
test test_batch_execution ... ok
test test_recursion_limit ... ok
test test_stream_drop_cancels_execution ... ok
test test_structured_output_parsing ... ok
test test_unicode_and_special_characters ... ok
test test_tool_result_as_array ... ok

test result: ok. 28 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

## Adding New Edge Cases

To add a new test:

1. Add test function with `#[tokio::test]`
2. Create `MockNvidiaClient` with expected responses
3. Build agent with `build_test_agent()`
4. Invoke/stream and assert behavior
5. Add to the table above

Example template:

```rust
#[tokio::test]
async fn test_my_new_edge_case() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse { ... });
    
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();
    
    let result = runtime.invoke("my-thread", json!({...})).await.unwrap();
    
    assert_eq!(result.status, RunStatus::Complete);
    // ... more assertions
}
```

## CI Integration

Add to `.github/workflows/ci.yml`:

```yaml
- name: Run NVIDIA agent edge case tests
  run: cargo test --test nvidia_agent_edge_cases
  env:
    NVIDIA_API_KEY: ${{ secrets.NVIDIA_API_KEY }}  # Optional for mock tests
```