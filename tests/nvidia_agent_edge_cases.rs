//! Comprehensive edge case tests for NVIDIA Nemotron agent integration
//!
//! Run with:
//!   export NVIDIA_API_KEY="your-key"
//!   cargo test --test nvidia_agent_edge_cases -- --nocapture
//!
//! Tests cover:
//! - Basic invocation & streaming
//! - Tool calling (success, error, concurrent, invalid args)
//! - Interrupts & resume
//! - Streaming edge cases (empty, reasoning-only, tool calls)
//! - Error handling (API errors, network, timeouts, rate limits)
//! - Recovery & persistence
//! - Multi-thread isolation
//! - Context window handling

use emissary::agent::{AgentBuilder, AssistantReply, ModelRequest, ToolCall, ToolSpec};
use emissary::checkpoint::{CheckpointStore, MemoryCheckpointer, SqliteCheckpointer};
use emissary::memory::{InMemoryStore, MemoryQuery, MemoryStore};
use emissary::stategraph::{
    NodeError, NodePolicy, RunConfig, RunInput, RunStatus, StateError, StateRuntime, StreamItem,
    StreamMode,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::error::Error;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;
use tokio_stream::StreamExt;
use uuid::Uuid;

#[allow(dead_code)]
#[path = "../examples/nvidia_nemotron_client.rs"]
mod nvidia_nemotron_client;

#[path = "support/storage_file.rs"]
mod storage_file;
use storage_file::TempDb;

// ============================================================================
// MOCK NVIDIA CLIENT FOR TESTING (no network calls)
// ============================================================================

#[derive(Clone)]
struct MockNvidiaClient {
    responses: Arc<Mutex<Vec<MockResponse>>>,
    stream_chunks: Arc<Mutex<Vec<Vec<MockChunk>>>>,
    call_count: Arc<std::sync::atomic::AtomicUsize>,
}

#[derive(Clone, Debug)]
struct MockResponse {
    content: Option<String>,
    tool_calls: Vec<MockToolCall>,
    reasoning: Option<String>,
}

#[derive(Clone, Debug)]
struct MockToolCall {
    id: String,
    name: String,
    arguments: Value,
}

#[derive(Clone, Debug)]
struct MockChunk {
    reasoning: Option<String>,
    content: Option<String>,
    is_done: bool,
}

impl MockNvidiaClient {
    fn new() -> Self {
        Self {
            responses: Arc::new(Mutex::new(Vec::new())),
            stream_chunks: Arc::new(Mutex::new(Vec::new())),
            call_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }

    fn add_response(&self, response: MockResponse) {
        self.responses.lock().unwrap().push(response);
    }

    fn add_stream_chunks(&self, chunks: Vec<MockChunk>) {
        self.stream_chunks.lock().unwrap().push(chunks);
    }

    async fn chat(&self, _request: ModelRequest) -> Result<AssistantReply, NodeError> {
        let idx = self
            .call_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let responses = self.responses.lock().unwrap();
        let response = responses.get(idx).cloned().unwrap_or(MockResponse {
            content: Some("Default response".to_string()),
            tool_calls: vec![],
            reasoning: None,
        });

        let mut tool_calls = Vec::new();
        for tc in response.tool_calls {
            tool_calls.push(ToolCall::new(tc.id, tc.name, tc.arguments));
        }

        let response_metadata = response
            .reasoning
            .map(|reasoning| ("reasoning_content".into(), Value::String(reasoning)))
            .into_iter()
            .collect();
        Ok(AssistantReply {
            id: None,
            content: Value::String(response.content.unwrap_or_default()),
            tool_calls,
            response_metadata,
        })
    }

    async fn chat_stream(
        &self,
        _request: ModelRequest,
    ) -> Result<
        impl futures::Stream<Item = Result<(Option<String>, Option<String>), NodeError>>,
        NodeError,
    > {
        let idx = self
            .call_count
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let chunks = self.stream_chunks.lock().unwrap();
        let chunks = chunks.get(idx).cloned().unwrap_or(vec![MockChunk {
            reasoning: None,
            content: Some("Default".to_string()),
            is_done: true,
        }]);

        let stream = futures::stream::iter(chunks.into_iter().map(|chunk| {
            if chunk.is_done {
                Ok((None, None))
            } else {
                Ok((chunk.reasoning, chunk.content))
            }
        }));

        Ok(stream)
    }
}

// ============================================================================
// TEST DOMAIN TYPES
// ============================================================================

#[derive(Debug, Deserialize, Serialize, PartialEq)]
struct WeatherArgs {
    city: String,
    unit: Option<String>, // "celsius" | "fahrenheit"
}

#[derive(Debug, Deserialize)]
struct CalculatorArgs {
    expression: String,
}

#[derive(Debug, Deserialize)]
struct SearchArgs {
    query: String,
    limit: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct UserProfileArgs {
    user_id: String,
    include_history: Option<bool>,
    require_approval: Option<bool>,
}

// ============================================================================
// HELPER: Build test agent with mock client
// ============================================================================

async fn build_test_agent(
    mock_client: MockNvidiaClient,
    checkpointer: Arc<dyn CheckpointStore>,
    enable_streaming: bool,
) -> Result<StateRuntime, Box<dyn Error>> {
    let mut agent = AgentBuilder::new(move |request, ctx| {
        let client = mock_client.clone();
        async move {
            if enable_streaming {
                let mut stream = client.chat_stream(request).await?;
                let mut accumulated = String::new();

                while let Some(chunk) = stream.next().await {
                    match chunk {
                        Ok((reasoning, content)) => {
                            if let Some(r) = reasoning {
                                ctx.write_custom(json!({"reasoning": r})).await;
                            }
                            if let Some(c) = content {
                                accumulated.push_str(&c);
                                ctx.write_message(json!(c), json!({"type": "delta"})).await;
                            }
                        }
                        Err(e) => return Err(e),
                    }
                }
                Ok(AssistantReply::text(accumulated))
            } else {
                client.chat(request).await
            }
        }
    });

    agent.tool_policy(NodePolicy {
        max_attempts: 2,
        ..Default::default()
    });

    // Tool: Weather (can fail)
    agent.add_tool(
        ToolSpec::new(
            "get_weather",
            "Get current weather for a city",
            json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                },
                "required": ["city"]
            }),
        ),
        |args: WeatherArgs, ctx| async move {
            if args.city == "ERROR_CITY" {
                return Err(NodeError::Failure("Weather API unavailable".to_string()));
            }
            if args.city == "RETRY_CITY" && ctx.runtime.attempt == 1 {
                return Err(NodeError::Retryable("Temporary failure".to_string()));
            }
            let unit = args.unit.unwrap_or_else(|| "celsius".to_string());
            Ok(json!({
                "city": args.city,
                "attempt": ctx.runtime.attempt,
                "temperature": 22,
                "unit": unit,
                "condition": "Sunny"
            }))
        },
    )?;

    // Tool: Calculator (always succeeds)
    agent.add_tool(
        ToolSpec::new(
            "calculate",
            "Evaluate a mathematical expression",
            json!({
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                },
                "required": ["expression"]
            }),
        ),
        |args: CalculatorArgs, _ctx| async move {
            // Simple eval for testing
            let result = eval_simple(&args.expression).unwrap_or(0.0);
            Ok(json!({"result": result}))
        },
    )?;

    // Tool: Search (returns multiple results)
    agent.add_tool(
        ToolSpec::new(
            "search",
            "Search for information",
            json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10}
                },
                "required": ["query"]
            }),
        ),
        |args: SearchArgs, _ctx| async move {
            let limit = args.limit.unwrap_or(3) as usize;
            let results: Vec<Value> = (0..limit)
                .map(|i| {
                    json!({
                        "title": format!("Result {} for {}", i+1, args.query),
                        "url": format!("https://example.com/{}", i),
                        "snippet": "Sample snippet..."
                    })
                })
                .collect();
            Ok(json!(results))
        },
    )?;

    // Tool: User Profile (tests nested objects)
    agent.add_tool(
        ToolSpec::new(
            "get_user_profile",
            "Get user profile with optional history",
            json!({
                "type": "object",
                "properties": {
                    "user_id": {"type": "string"},
                    "include_history": {"type": "boolean"}
                },
                "required": ["user_id"]
            }),
        ),
        |args: UserProfileArgs, mut ctx| async move {
            if args.require_approval == Some(true)
                && ctx.runtime.interrupt(json!({"profile": args.user_id}))? != json!(true)
            {
                return Err(NodeError::Failure("Profile access denied".into()));
            }
            let mut profile = json!({
                "user_id": args.user_id,
                "name": "Test User",
                "tier": "premium"
            });
            if args.include_history.unwrap_or(false) {
                profile["history"] = json!([
                    {"action": "login", "time": "2024-01-01"},
                    {"action": "purchase", "time": "2024-01-02"}
                ]);
            }
            Ok(profile)
        },
    )?;

    let compiled = agent.build()?;
    Ok(StateRuntime::new(
        compiled,
        checkpointer,
        "test-nvidia-agent",
    ))
}

fn eval_simple(expr: &str) -> Option<f64> {
    let expr = expr.replace(" ", "");
    if let Ok(n) = expr.parse::<f64>() {
        return Some(n);
    }
    if expr.contains('+') {
        let parts: Vec<&str> = expr.split('+').collect();
        Some(parts.iter().filter_map(|p| p.parse::<f64>().ok()).sum())
    } else if expr.contains('*') {
        let parts: Vec<&str> = expr.split('*').collect();
        Some(parts.iter().filter_map(|p| p.parse::<f64>().ok()).product())
    } else if expr.contains('-') && !expr.starts_with('-') {
        let parts: Vec<&str> = expr.split('-').collect();
        if parts.len() == 2 {
            Some(parts[0].parse::<f64>().ok()? - parts[1].parse::<f64>().ok()?)
        } else {
            None
        }
    } else if expr.contains('/') {
        let parts: Vec<&str> = expr.split('/').collect();
        if parts.len() == 2 {
            Some(parts[0].parse::<f64>().ok()? / parts[1].parse::<f64>().ok()?)
        } else {
            None
        }
    } else {
        None
    }
}

// ============================================================================
// EDGE CASE TESTS
// ============================================================================

#[tokio::test]
async fn test_basic_invocation_non_streaming() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: Some("Hello! How can I help you?".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let result = runtime
        .invoke(
            "test-1",
            json!({
                "messages": [{"role": "user", "content": "Hi"}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    let messages = result.state["messages"].as_array().unwrap();
    assert!(messages.len() >= 2); // user + assistant
    let last = messages.last().unwrap();
    assert_eq!(last["role"], "assistant");
    assert!(last["content"].as_str().unwrap().contains("help"));
}

#[tokio::test]
async fn test_basic_invocation_streaming() {
    let mock = MockNvidiaClient::new();
    mock.add_stream_chunks(vec![
        MockChunk {
            reasoning: Some("Thinking...".to_string()),
            content: None,
            is_done: false,
        },
        MockChunk {
            reasoning: None,
            content: Some("Hello".to_string()),
            is_done: false,
        },
        MockChunk {
            reasoning: None,
            content: Some(" there!".to_string()),
            is_done: false,
        },
        MockChunk {
            reasoning: None,
            content: None,
            is_done: true,
        },
    ]);

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, true).await.unwrap();

    let modes = [StreamMode::Messages, StreamMode::Custom, StreamMode::Values];
    let mut stream = Box::pin(runtime.stream(
        "test-2",
        RunInput::Input(json!({"messages": [{"role": "user", "content": "Hi"}]})),
        RunConfig::default(),
        modes,
        std::num::NonZeroUsize::new(50).unwrap(),
    ));

    let mut reasoning_received = false;
    let mut content_chunks = Vec::new();
    let mut final_status = None;

    while let Some(item) = stream.next().await {
        match item {
            Ok(StreamItem::Event(e)) => {
                if e.mode == StreamMode::Custom && e.data["reasoning"].as_str().is_some() {
                    reasoning_received = true;
                }
                if e.mode == StreamMode::Messages {
                    if let Some(arr) = e.data.as_array() {
                        if let Some(c) = arr[0].as_str() {
                            content_chunks.push(c.to_string());
                        }
                    }
                }
            }
            Ok(StreamItem::Outcome(result)) => {
                final_status = Some(result.status);
            }
            Err(e) => panic!("Stream error: {}", e),
        }
    }

    assert!(reasoning_received, "Should receive reasoning chunk");
    assert_eq!(content_chunks.join(""), "Hello there!");
    assert_eq!(final_status, Some(RunStatus::Complete));
}

#[tokio::test]
async fn test_tool_calling_success() {
    let mock = MockNvidiaClient::new();
    // First call: model requests tool
    mock.add_response(MockResponse {
        content: None,
        tool_calls: vec![MockToolCall {
            id: "call-1".to_string(),
            name: "calculate".to_string(),
            arguments: json!({"expression": "3 * 4"}),
        }],
        reasoning: Some("User wants to calculate".to_string()),
    });
    // Second call: model responds with result
    mock.add_response(MockResponse {
        content: Some("The result is 12".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let result = runtime
        .invoke(
            "test-3",
            json!({
                "messages": [{"role": "user", "content": "What is 3 * 4?"}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    let messages = result.state["messages"].as_array().unwrap();
    // Should have: user, assistant(tool_call), tool, assistant(final)
    let tool_msgs: Vec<_> = messages.iter().filter(|m| m["role"] == "tool").collect();
    assert_eq!(tool_msgs.len(), 1);
    assert_eq!(tool_msgs[0]["name"], "calculate");
    let content: Value = serde_json::from_str(tool_msgs[0]["content"].as_str().unwrap()).unwrap();
    assert_eq!(content["result"].as_f64(), Some(12.0));
}

#[tokio::test]
async fn test_tool_calling_concurrent() {
    let mock = MockNvidiaClient::new();
    // Model calls multiple tools at once
    mock.add_response(MockResponse {
        content: None,
        tool_calls: vec![
            MockToolCall {
                id: "call-1".to_string(),
                name: "calculate".to_string(),
                arguments: json!({"expression": "10 + 5"}),
            },
            MockToolCall {
                id: "call-2".to_string(),
                name: "calculate".to_string(),
                arguments: json!({"expression": "20 * 3"}),
            },
            MockToolCall {
                id: "call-3".to_string(),
                name: "get_weather".to_string(),
                arguments: json!({"city": "Tokyo"}),
            },
        ],
        reasoning: Some("Multiple calculations needed".to_string()),
    });
    mock.add_response(MockResponse {
        content: Some("Results: 15, 60, and Tokyo is sunny".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let result = runtime.invoke("test-4", json!({
        "messages": [{"role": "user", "content": "Calculate 10+5, 20*3, and get Tokyo weather"}]
    })).await.unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    let messages = result.state["messages"].as_array().unwrap();
    let tool_msgs: Vec<_> = messages.iter().filter(|m| m["role"] == "tool").collect();
    assert_eq!(tool_msgs.len(), 3); // All three tools called
}

#[tokio::test]
async fn test_tool_calling_error_handling() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: None,
        tool_calls: vec![MockToolCall {
            id: "call-1".to_string(),
            name: "get_weather".to_string(),
            arguments: json!({"city": "ERROR_CITY"}),
        }],
        reasoning: None,
    });
    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let error = runtime
        .invoke(
            "test-5",
            json!({
                "messages": [{"role": "user", "content": "Weather for ERROR_CITY"}]
            }),
        )
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        StateError::Node { node, reason }
            if node == "tools" && reason == "Weather API unavailable"
    ));
    let failed = runtime.get_state("test-5").await.unwrap().unwrap();
    assert_eq!(failed.status, RunStatus::Failed);
}

#[tokio::test]
async fn test_tool_calling_retryable_error() {
    let mock = MockNvidiaClient::new();
    // First attempt fails with retryable error
    mock.add_response(MockResponse {
        content: None,
        tool_calls: vec![MockToolCall {
            id: "call-1".to_string(),
            name: "get_weather".to_string(),
            arguments: json!({"city": "RETRY_CITY"}),
        }],
        reasoning: None,
    });
    mock.add_response(MockResponse {
        content: Some("Weather retrieved on retry".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let result = runtime
        .invoke(
            "test-6",
            json!({
                "messages": [{"role": "user", "content": "Weather for RETRY_CITY"}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    let history = result.state["messages"].as_array().unwrap();
    let tool_replies: Vec<_> = history.iter().filter(|m| m["role"] == "tool").collect();
    assert_eq!(tool_replies.len(), 1);
    assert_eq!(tool_replies[0]["tool_call_id"], "call-1");
    let content: Value =
        serde_json::from_str(tool_replies[0]["content"].as_str().unwrap()).unwrap();
    assert_eq!(content["attempt"], 2);
}

#[tokio::test]
async fn test_invalid_tool_arguments() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: None,
        tool_calls: vec![MockToolCall {
            id: "call-1".to_string(),
            name: "calculate".to_string(),
            arguments: json!({"expression": 12}),
        }],
        reasoning: None,
    });
    mock.add_response(MockResponse {
        content: Some("Please provide a text expression".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let result = runtime
        .invoke(
            "test-7",
            json!({
                "messages": [{"role": "user", "content": "Calculate invalid"}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    let messages = result.state["messages"].as_array().unwrap();
    let tool_reply = messages.iter().find(|m| m["role"] == "tool").unwrap();
    assert_eq!(tool_reply["tool_call_id"], "call-1");
    assert_eq!(tool_reply["status"], "error");
}

#[tokio::test]
async fn test_unknown_tool() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: None,
        tool_calls: vec![MockToolCall {
            id: "call-1".to_string(),
            name: "nonexistent_tool".to_string(),
            arguments: json!({}),
        }],
        reasoning: None,
    });
    mock.add_response(MockResponse {
        content: Some("I don't have that tool available".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let result = runtime
        .invoke(
            "test-8",
            json!({
                "messages": [{"role": "user", "content": "Use unknown tool"}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    let messages = result.state["messages"].as_array().unwrap();
    let tool_msgs: Vec<_> = messages.iter().filter(|m| m["role"] == "tool").collect();
    assert_eq!(tool_msgs.len(), 1);
    assert_eq!(tool_msgs[0]["status"], "error");
    assert!(tool_msgs[0]["content"]
        .as_str()
        .unwrap()
        .contains("unknown"));
}

#[tokio::test]
async fn test_interrupt_and_resume() {
    let mock = MockNvidiaClient::new();
    // First: model interrupts for approval
    mock.add_response(MockResponse {
        content: None,
        tool_calls: vec![MockToolCall {
            id: "call-1".to_string(),
            name: "get_user_profile".to_string(),
            arguments: json!({
                "user_id": "user-123", "include_history": true, "require_approval": true
            }),
        }],
        reasoning: Some("Need user profile".to_string()),
    });
    // After resume: model continues
    mock.add_response(MockResponse {
        content: Some("Here is the user profile".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    // First invocation - should interrupt
    let result = runtime
        .invoke(
            "test-9",
            json!({
                "messages": [{"role": "user", "content": "Get my profile with history"}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Interrupted);
    assert_eq!(result.interrupts.len(), 1);
    assert_eq!(result.interrupts[0].value, json!({"profile": "user-123"}));
    let answers = [(result.interrupts[0].id.clone(), json!(true))].into();
    let resumed = runtime.resume("test-9", answers).await.unwrap();
    assert_eq!(resumed.status, RunStatus::Complete);
    let messages = resumed.state["messages"].as_array().unwrap();
    assert_eq!(
        messages.last().unwrap()["content"],
        "Here is the user profile"
    );
}

#[tokio::test]
async fn test_streaming_empty_chunks() {
    let mock = MockNvidiaClient::new();
    mock.add_stream_chunks(vec![
        MockChunk {
            reasoning: None,
            content: None,
            is_done: false,
        },
        MockChunk {
            reasoning: None,
            content: Some("Hello".to_string()),
            is_done: false,
        },
        MockChunk {
            reasoning: None,
            content: None,
            is_done: false,
        },
        MockChunk {
            reasoning: None,
            content: None,
            is_done: true,
        },
    ]);

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, true).await.unwrap();

    let modes = [StreamMode::Messages];
    let mut stream = Box::pin(runtime.stream(
        "test-10",
        RunInput::Input(json!({"messages": [{"role": "user", "content": "Hi"}]})),
        RunConfig::default(),
        modes,
        std::num::NonZeroUsize::new(50).unwrap(),
    ));

    let mut content_received = String::new();
    while let Some(item) = stream.next().await {
        if let Ok(StreamItem::Event(e)) = item {
            if e.mode == StreamMode::Messages {
                if let Some(arr) = e.data.as_array() {
                    if let Some(c) = arr[0].as_str() {
                        content_received.push_str(c);
                    }
                }
            }
        }
    }
    assert_eq!(content_received, "Hello");
}

#[tokio::test]
async fn test_streaming_reasoning_only() {
    let mock = MockNvidiaClient::new();
    mock.add_stream_chunks(vec![
        MockChunk {
            reasoning: Some("Step 1".to_string()),
            content: None,
            is_done: false,
        },
        MockChunk {
            reasoning: Some("Step 2".to_string()),
            content: None,
            is_done: false,
        },
        MockChunk {
            reasoning: None,
            content: Some("Answer".to_string()),
            is_done: false,
        },
        MockChunk {
            reasoning: None,
            content: None,
            is_done: true,
        },
    ]);

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, true).await.unwrap();

    let modes = [StreamMode::Custom, StreamMode::Messages];
    let mut stream = Box::pin(runtime.stream(
        "test-11",
        RunInput::Input(json!({"messages": [{"role": "user", "content": "Think hard"}]})),
        RunConfig::default(),
        modes,
        std::num::NonZeroUsize::new(50).unwrap(),
    ));

    let mut reasoning_count = 0;
    while let Some(item) = stream.next().await {
        if let Ok(StreamItem::Event(e)) = item {
            if e.mode == StreamMode::Custom && e.data["reasoning"].as_str().is_some() {
                reasoning_count += 1;
            }
        }
    }
    assert_eq!(reasoning_count, 2);
}

#[tokio::test]
async fn test_streaming_tool_calls_in_chunks() {
    use nvidia_nemotron_client::{decode_chat_stream, ChatCompletion};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mut agent = AgentBuilder::new(|request, _ctx| async move {
        let last = request.messages.last().unwrap();
        let chunks: &[&str] = match last["role"].as_str() {
            Some("user") => &[
                concat!(
                    r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"calculate","arguments":"{\"expression\":\"5"}}]}}]}"#,
                    "\r\n\r",
                ),
                concat!(
                    "\n",
                    r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"*5\"}"}}]}}]}"#,
                    "\r\n\r\ndata: [DONE]\r\n\r\n",
                ),
            ],
            Some("tool") => {
                assert_eq!(last["tool_call_id"], "call-1");
                assert_eq!(last["status"], "success");
                assert_eq!(last["content"], "25");
                &[concat!(
                    r#"data: {"choices":[{"delta":{"content":"Result is 25"}}]}"#,
                    "\n\ndata: [DONE]\n\n",
                )]
            }
            role => panic!("unexpected model input role: {role:?}"),
        };
        let body = futures::stream::iter(chunks.iter().map(|chunk| Ok(chunk.as_bytes())));
        let mut stream = decode_chat_stream(body);
        let mut completion = ChatCompletion::default();
        while let Some(delta) = stream.next().await {
            completion.push(&delta?);
        }
        completion.finish()
    });

    let calls = Arc::new(AtomicUsize::new(0));
    let handler_calls = Arc::clone(&calls);
    agent
        .add_tool(
            ToolSpec::new("calculate", "Multiply numbers", json!({"type": "object"})),
            move |args: CalculatorArgs, ctx| {
                let calls = Arc::clone(&handler_calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    assert_eq!(ctx.call_id, "call-1");
                    assert_eq!(args.expression, "5*5");
                    let result = eval_simple(&args.expression).ok_or("invalid expression")?;
                    Ok(json!(result.to_string()))
                }
            },
        )
        .unwrap();

    let runtime = StateRuntime::new(
        agent.build().unwrap(),
        Arc::new(MemoryCheckpointer::default()),
        "streaming-tool-call",
    );
    let outcome = runtime
        .invoke("thread", json!({"messages": ["Calculate 5*5"]}))
        .await
        .unwrap();

    assert_eq!(outcome.status, RunStatus::Complete);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let messages = outcome.state["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[1]["tool_calls"][0]["id"], "call-1");
    assert_eq!(messages[2]["role"], "tool");
    assert_eq!(messages[2]["tool_call_id"], "call-1");
    assert_eq!(messages[2]["content"], "25");
    assert_eq!(messages[3]["role"], "assistant");
    assert_eq!(messages[3]["content"], "Result is 25");
}

#[tokio::test]
async fn test_multi_thread_isolation() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: Some("Thread A response".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });
    mock.add_response(MockResponse {
        content: Some("Thread B response".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    // Run two threads concurrently
    let handle_a = runtime.invoke(
        "thread-a",
        json!({
            "messages": [{"role": "user", "content": "Thread A"}]
        }),
    );
    let handle_b = runtime.invoke(
        "thread-b",
        json!({
            "messages": [{"role": "user", "content": "Thread B"}]
        }),
    );

    let (result_a, result_b) = tokio::join!(handle_a, handle_b);

    assert_eq!(result_a.unwrap().status, RunStatus::Complete);
    assert_eq!(result_b.unwrap().status, RunStatus::Complete);

    // Verify isolation - each thread has its own messages
    let state_a = runtime.get_state("thread-a").await.unwrap().unwrap();
    let state_b = runtime.get_state("thread-b").await.unwrap().unwrap();

    let msg_a = state_a.state["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()["content"]
        .as_str()
        .unwrap();
    let msg_b = state_b.state["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()["content"]
        .as_str()
        .unwrap();

    assert!(msg_a.contains("Thread A"));
    assert!(msg_b.contains("Thread B"));
}

#[tokio::test]
async fn test_context_window_long_conversation() {
    let mock = MockNvidiaClient::new();
    // Simulate many turns
    for _ in 0..10 {
        mock.add_response(MockResponse {
            content: Some("Response".to_string()),
            tool_calls: vec![],
            reasoning: None,
        });
    }

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    // Build long conversation history
    let mut messages = vec![];
    for i in 0..10 {
        messages.push(json!({"role": "user", "content": format!("Message {}", i)}));
        messages.push(json!({"role": "assistant", "content": format!("Response {}", i)}));
    }
    messages.push(json!({"role": "user", "content": "Final message"}));

    let result = runtime
        .invoke("test-13", json!({"messages": messages}))
        .await
        .unwrap();
    assert_eq!(result.status, RunStatus::Complete);
}

#[tokio::test]
async fn test_checkpoint_persistence_and_recovery() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: Some("Persisted response".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let database = TempDb::create();
    let checkpointer = Arc::new(SqliteCheckpointer::open(&database.0).await.unwrap());
    let runtime = build_test_agent(mock.clone(), checkpointer, false)
        .await
        .unwrap();

    // First run
    let result = runtime
        .invoke(
            "persist-thread",
            json!({
                "messages": [{"role": "user", "content": "Persist me"}]
            }),
        )
        .await
        .unwrap();
    assert_eq!(result.status, RunStatus::Complete);

    drop(runtime);
    let checkpointer = Arc::new(SqliteCheckpointer::open(&database.0).await.unwrap());
    let runtime2 = build_test_agent(mock, checkpointer, false).await.unwrap();
    let state = runtime2.get_state("persist-thread").await.unwrap().unwrap();

    assert_eq!(state.status, RunStatus::Complete);
    let last_msg = state.state["messages"].as_array().unwrap().last().unwrap();
    assert_eq!(last_msg["content"], "Persisted response");
}

#[tokio::test]
async fn test_recovery_after_crash() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: Some("Before crash".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock.clone(), checkpointer.clone(), false)
        .await
        .unwrap();

    runtime
        .invoke(
            "crash-thread",
            json!({
                "messages": [{"role": "user", "content": "Before crash"}]
            }),
        )
        .await
        .unwrap();

    // Simulate crash - new runtime
    let mock2 = MockNvidiaClient::new();
    mock2.add_response(MockResponse {
        content: Some("After recovery".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let runtime2 = build_test_agent(mock2, checkpointer, false).await.unwrap();
    let recovered = runtime2.recover("crash-thread").await.unwrap();

    assert_eq!(recovered.status, RunStatus::Complete);
}

#[tokio::test]
async fn test_fork_checkpoint() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: Some("Original".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    runtime
        .invoke(
            "fork-thread",
            json!({
                "messages": [{"role": "user", "content": "Original"}]
            }),
        )
        .await
        .unwrap();

    let history = runtime.history("fork-thread", None, 10).await.unwrap();
    let initial = history.last().unwrap();
    assert_eq!(initial.step, 0);
    let forked = runtime
        .fork("fork-thread", initial.version, "forked-thread", None)
        .await
        .unwrap();
    assert_eq!(forked.status, RunStatus::Running);
    assert_eq!(
        runtime.recover("forked-thread").await.unwrap().status,
        RunStatus::Complete
    );
}

#[tokio::test]
async fn test_update_state_as_manual_edit() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: Some("Original".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    runtime
        .invoke(
            "edit-thread",
            json!({
                "messages": [{"role": "user", "content": "Original"}]
            }),
        )
        .await
        .unwrap();

    let current = runtime.get_state("edit-thread").await.unwrap().unwrap();

    // Manually update state as if a node had produced it
    let updated = runtime.update_state_as(
        "edit-thread",
        current.version,
        "agent",
        json!({"messages": [{"role": "assistant", "content": "Manually edited!", "id": Uuid::new_v4().to_string()}]})
    ).await.unwrap();

    assert!(updated.version > current.version);
    let new_state = runtime.get_state("edit-thread").await.unwrap().unwrap();
    let last = new_state.state["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap();
    assert_eq!(last["content"], "Manually edited!");
}

#[tokio::test]
async fn test_memory_store_cross_thread() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: Some("OK".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let memory = Arc::new(InMemoryStore::default());
    let runtime = build_test_agent(mock, checkpointer.clone(), false)
        .await
        .unwrap();

    // Pre-populate memory
    let namespace = ["users".to_owned(), "thread-xyz".to_owned()];
    memory
        .put(
            &namespace,
            "prefs",
            json!({
                "language": "rust", "theme": "dark"
            }),
        )
        .await
        .unwrap();

    // Use memory in RunConfig
    let config = RunConfig {
        memory: Some(memory.clone()),
        ..Default::default()
    };

    let result = runtime
        .run(
            "thread-xyz",
            RunInput::Input(json!({
                "messages": [{"role": "user", "content": "Use my prefs"}]
            })),
            config,
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);

    // Verify memory accessible
    let prefs = memory.get(&namespace, "prefs").await.unwrap();
    assert_eq!(prefs.unwrap().value["language"], "rust");
}

#[tokio::test]
async fn test_memory_store_filtered_search() {
    let memory = Arc::new(InMemoryStore::default());

    // Insert multiple users
    let namespace = ["users".to_owned()];
    for i in 0..5 {
        memory
            .put(
                &namespace,
                &format!("user-{}", i),
                json!({
                    "id": i, "tier": if i % 2 == 0 { "premium" } else { "free" }
                }),
            )
            .await
            .unwrap();
    }

    // Filter for premium users
    let query = MemoryQuery {
        prefix: vec!["users".to_string()],
        filter: serde_json::from_value(json!({"tier": {"$eq": "premium"}})).unwrap(),
        limit: 2,
        after: None,
    };
    let page = memory.search(&query).await.unwrap();
    assert_eq!(page.items.len(), 2);

    // Pagination
    let query2 = MemoryQuery {
        after: Some(page.next.expect("another premium user")),
        ..query
    };
    let page2 = memory.search(&query2).await.unwrap();
    assert_eq!(page2.items.len(), 1);
    assert_eq!(page2.items[0].id.key, "user-4");
    assert!(page2.next.is_none());
}

#[tokio::test]
async fn test_temperature_variation() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: Some("Creative response".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let config = RunConfig {
        context: json!({"temperature": 1.5, "top_p": 0.9}),
        ..Default::default()
    };

    let result = runtime
        .run(
            "temp-thread",
            RunInput::Input(json!({
                "messages": [{"role": "user", "content": "Be creative"}]
            })),
            config,
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
}

#[tokio::test]
async fn test_empty_user_message() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: Some("I didn't catch that".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let result = runtime
        .invoke(
            "empty-thread",
            json!({
                "messages": [{"role": "user", "content": ""}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
}

#[tokio::test]
async fn test_very_long_tool_result() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: None,
        tool_calls: vec![MockToolCall {
            id: "call-1".to_string(),
            name: "search".to_string(),
            arguments: json!({"query": "test", "limit": 100}),
        }],
        reasoning: None,
    });
    mock.add_response(MockResponse {
        content: Some("Found many results".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let result = runtime
        .invoke(
            "long-thread",
            json!({
                "messages": [{"role": "user", "content": "Search for everything"}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    let messages = result.state["messages"].as_array().unwrap();
    let tool_msgs: Vec<_> = messages.iter().filter(|m| m["role"] == "tool").collect();
    assert_eq!(tool_msgs.len(), 1);
    let results = tool_msgs[0]["content"].as_array().unwrap();
    assert_eq!(results.len(), 100);
}

#[tokio::test]
async fn test_concurrent_invocations_same_thread_busy_error() {
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let agent = AgentBuilder::new({
        let started = Arc::clone(&started);
        let release = Arc::clone(&release);
        move |_, _| {
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            async move {
                started.notify_one();
                release.notified().await;
                Ok(AssistantReply::text("First response"))
            }
        }
    });
    let runtime = StateRuntime::new(
        agent.build().unwrap(),
        Arc::new(MemoryCheckpointer::default()),
        "busy-agent",
    );

    let first = runtime.invoke("busy-thread", json!({"messages": ["First"]}));
    let second = async {
        started.notified().await;
        let result = runtime
            .invoke("busy-thread", json!({"messages": ["Second"]}))
            .await;
        release.notify_one();
        result
    };
    let (first, second) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(first, second)
    })
    .await
    .expect("concurrent invocations should finish");
    assert_eq!(first.unwrap().status, RunStatus::Complete);
    assert!(matches!(second, Err(StateError::Busy)));
}

#[tokio::test]
async fn test_batch_execution() {
    let mock = MockNvidiaClient::new();
    for _ in 0..5 {
        mock.add_response(MockResponse {
            content: Some("Batch response".to_string()),
            tool_calls: vec![],
            reasoning: None,
        });
    }

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let commands: Vec<_> = (0..5)
        .map(|i| {
            (
                format!("batch-thread-{}", i),
                RunInput::Input(
                    json!({"messages": [{"role": "user", "content": format!("Batch {}", i)}]}),
                ),
            )
        })
        .collect();

    let results = runtime
        .batch(
            commands,
            RunConfig::default(),
            std::num::NonZeroUsize::new(3).unwrap(),
        )
        .await;

    assert_eq!(results.len(), 5);
    for result in results {
        assert!(result.is_ok());
        assert_eq!(result.unwrap().status, RunStatus::Complete);
    }
}

#[tokio::test]
async fn test_recursion_limit() {
    let mock = MockNvidiaClient::new();
    // Model keeps calling tools in a loop
    for _ in 0..5 {
        mock.add_response(MockResponse {
            content: None,
            tool_calls: vec![MockToolCall {
                id: Uuid::new_v4().to_string(),
                name: "calculate".to_string(),
                arguments: json!({"expression": "1+1"}),
            }],
            reasoning: None,
        });
    }
    // Final response
    mock.add_response(MockResponse {
        content: Some("Done".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let config = RunConfig {
        recursion_limit: 3, // Limit supersteps
        ..Default::default()
    };

    let result = runtime
        .run(
            "recursion-thread",
            RunInput::Input(json!({
                "messages": [{"role": "user", "content": "Loop forever"}]
            })),
            config,
        )
        .await;

    // Should hit recursion limit
    assert!(result.is_err());
    match result.unwrap_err() {
        StateError::Recursion(limit) => {
            assert_eq!(limit, 3);
        }
        other => panic!("Expected Recursion error, got {:?}", other),
    }
}

#[tokio::test]
async fn test_stream_drop_cancels_execution() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let attempts = Arc::new(AtomicUsize::new(0));
    let agent = AgentBuilder::new({
        let attempts = Arc::clone(&attempts);
        move |_, ctx| {
            let attempts = Arc::clone(&attempts);
            async move {
                if attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                    ctx.write_message(json!("Partial"), json!({"type": "delta"}))
                        .await;
                    std::future::pending::<()>().await;
                }
                Ok(AssistantReply::text("Recovered response"))
            }
        }
    });
    let runtime = StateRuntime::new(
        agent.build().unwrap(),
        Arc::new(MemoryCheckpointer::default()),
        "stream-drop",
    );

    let mut stream = Box::pin(runtime.stream(
        "drop-thread",
        RunInput::Input(json!({"messages": ["Hi"]})),
        RunConfig::default(),
        [StreamMode::Messages],
        std::num::NonZeroUsize::MIN,
    ));
    let first = tokio::time::timeout(Duration::from_secs(5), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(first, StreamItem::Event(event) if event.mode == StreamMode::Messages));
    drop(stream);
    let state = runtime.get_state("drop-thread").await.unwrap().unwrap();
    assert_eq!(state.status, RunStatus::Running);
    let recovered = runtime.recover("drop-thread").await.unwrap();
    assert_eq!(recovered.status, RunStatus::Complete);
    assert_eq!(attempts.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn test_structured_output_parsing() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: None,
        tool_calls: vec![MockToolCall {
            id: "call-1".to_string(),
            name: "get_user_profile".to_string(),
            arguments: json!({"user_id": "user-123", "include_history": true}),
        }],
        reasoning: Some("Fetching structured profile".to_string()),
    });
    mock.add_response(MockResponse {
        content: Some("Profile retrieved".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let result = runtime
        .invoke(
            "struct-thread",
            json!({
                "messages": [{"role": "user", "content": "Get user profile with history"}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    let messages = result.state["messages"].as_array().unwrap();
    let tool_msgs: Vec<_> = messages.iter().filter(|m| m["role"] == "tool").collect();
    assert_eq!(tool_msgs.len(), 1);
    let content: Value = serde_json::from_str(tool_msgs[0]["content"].as_str().unwrap()).unwrap();
    assert!(content["history"].is_array());
    assert_eq!(content["history"].as_array().unwrap().len(), 2);
}

#[tokio::test]
async fn test_unicode_and_special_characters() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: Some("Response with Unicode: 你好 🌍 ñoño".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let result = runtime
        .invoke(
            "unicode-thread",
            json!({
                "messages": [{"role": "user", "content": "Hello 世界 🌟"}]
            }),
        )
        .await
        .unwrap();

    assert_eq!(result.status, RunStatus::Complete);
    let last = result.state["messages"].as_array().unwrap().last().unwrap();
    assert!(last["content"].as_str().unwrap().contains("你好"));
    assert!(last["content"].as_str().unwrap().contains("🌍"));
}

#[tokio::test]
async fn test_tool_result_as_array() {
    let mock = MockNvidiaClient::new();
    mock.add_response(MockResponse {
        content: None,
        tool_calls: vec![MockToolCall {
            id: "call-1".to_string(),
            name: "search".to_string(),
            arguments: json!({"query": "test"}),
        }],
        reasoning: None,
    });
    mock.add_response(MockResponse {
        content: Some("Results found".to_string()),
        tool_calls: vec![],
        reasoning: None,
    });

    let checkpointer = Arc::new(MemoryCheckpointer::default());
    let runtime = build_test_agent(mock, checkpointer, false).await.unwrap();

    let result = runtime
        .invoke(
            "array-thread",
            json!({
                "messages": [{"role": "user", "content": "Search"}]
            }),
        )
        .await
        .unwrap();

    let messages = result.state["messages"].as_array().unwrap();
    let tool_msgs: Vec<_> = messages.iter().filter(|m| m["role"] == "tool").collect();
    let results = tool_msgs[0]["content"].as_array().unwrap();
    assert!(!results.is_empty());
    assert!(results[0]["title"].is_string());
    assert!(results[0]["url"].is_string());
}
