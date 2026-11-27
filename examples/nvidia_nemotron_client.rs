//! NVIDIA Nemotron 3 Ultra client for envoy
//!
//! Uses the OpenAI-compatible API at https://integrate.api.nvidia.com/v1
//! Supports streaming with reasoning_content (thinking) tokens.
//!
//! Run with:
//!   export NVIDIA_API_KEY="your-key"
//!   cargo run --example nvidia_nemotron_client

use envoy::agent::{AgentBuilder, AssistantReply, ToolCall, ToolSpec, ModelRequest};
use envoy::checkpoint::MemoryCheckpointer;
use envoy::stategraph::{NodeError, RunConfig, RunInput, StateRuntime, StreamMode};
use envoy::memory::InMemoryStore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::error::Error;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use uuid::Uuid;

#[derive(Default)]
struct SseDecoder {
    line: Vec<u8>,
    data: Vec<u8>,
}

impl SseDecoder {
    // Each fragment ends at the first LF or the end of this network read.
    fn push_fragment(&mut self, fragment: &[u8]) -> Option<Vec<u8>> {
        self.line.extend_from_slice(fragment);
        if self.line.last() != Some(&b'\n') {
            return None;
        }

        self.line.pop();
        let line = self.line.strip_suffix(b"\r").unwrap_or(&self.line);
        let event = if line.is_empty() && !self.data.is_empty() {
            self.data.pop(); // Remove the LF appended to the final data field.
            Some(std::mem::take(&mut self.data))
        } else {
            if let Some(value) = line.strip_prefix(b"data:") {
                self.data
                    .extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
                self.data.push(b'\n');
            } else if line == b"data" {
                self.data.push(b'\n');
            }
            None
        };
        self.line.clear();
        event
    }

    fn has_pending_data(&self) -> bool {
        !self.line.is_empty() || !self.data.is_empty()
    }
}

#[derive(Debug, Default, PartialEq)]
pub struct ChatDelta {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    tool_calls: Vec<ToolCallDelta>,
}

#[derive(Debug, Deserialize, PartialEq)]
struct ToolCallDelta {
    index: u64,
    id: Option<String>,
    function: Option<FunctionDelta>,
}

#[derive(Debug, Deserialize, PartialEq)]
struct FunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Default)]
struct ToolCallParts {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
pub(crate) struct ChatCompletion {
    content: String,
    calls: BTreeMap<u64, ToolCallParts>,
}

impl ChatCompletion {
    pub(crate) fn push(&mut self, delta: &ChatDelta) {
        self.content
            .push_str(delta.content.as_deref().unwrap_or(""));
        for fragment in &delta.tool_calls {
            let call = self.calls.entry(fragment.index).or_default();
            call.id.push_str(fragment.id.as_deref().unwrap_or(""));
            if let Some(function) = &fragment.function {
                call.name.push_str(function.name.as_deref().unwrap_or(""));
                call.arguments
                    .push_str(function.arguments.as_deref().unwrap_or(""));
            }
        }
    }

    pub(crate) fn finish(self) -> Result<AssistantReply, NodeError> {
        let mut reply = AssistantReply::text(self.content);
        for (index, call) in self.calls {
            if call.id.trim().is_empty() || call.name.trim().is_empty() {
                return Err(NodeError::Failure(format!(
                    "NVIDIA stream tool call {index} is missing its ID or function name"
                )));
            }
            let arguments: Value = serde_json::from_str(&call.arguments).map_err(|error| {
                NodeError::Failure(format!(
                    "Invalid JSON arguments for NVIDIA stream tool call {index} at line {}, column {}",
                    error.line(),
                    error.column()
                ))
            })?;
            if !arguments.is_object() {
                return Err(NodeError::Failure(format!(
                    "NVIDIA stream tool call {index} arguments must be a JSON object"
                )));
            }
            reply
                .tool_calls
                .push(ToolCall::new(call.id, call.name, arguments));
        }
        Ok(reply)
    }
}

fn provider_messages(mut messages: Vec<Value>) -> Vec<Value> {
    for message in messages.iter_mut().filter_map(Value::as_object_mut) {
        message.remove("id");
        message.remove("response_metadata");
        if message.get("role").and_then(Value::as_str) == Some("tool") {
            message.remove("name");
            message.remove("status");
        }
        if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for call in calls {
                if let Some(arguments) = call.get("args") {
                    *call = json!({
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": arguments.to_string(),
                        },
                    });
                }
            }
        }
    }
    messages
}

pub(crate) fn decode_chat_stream<B: AsRef<[u8]>>(
    body: impl futures::Stream<Item = Result<B, NodeError>>,
) -> impl futures::Stream<Item = Result<ChatDelta, NodeError>> + Unpin {
    Box::pin(async_stream::try_stream! {
        futures::pin_mut!(body);
        let mut decoder = SseDecoder::default();

        'body: while let Some(chunk) = body.next().await {
            let chunk = chunk?;
            for fragment in chunk.as_ref().split_inclusive(|byte| *byte == b'\n') {
                let Some(data) = decoder.push_fragment(fragment) else {
                    continue;
                };
                if data == b"[DONE]" {
                    break 'body;
                }
                let value = serde_json::from_slice(&data).map_err(|error| {
                    NodeError::Failure(format!(
                        "Invalid JSON in NVIDIA stream event at line {}, column {}",
                        error.line(),
                        error.column()
                    ))
                })?;
                yield NvidiaClient::parse_stream_chunk(value)?;
            }
        }

        if decoder.has_pending_data() {
            Err(NodeError::Failure("Incomplete NVIDIA stream event".into()))?;
        }
    })
}

// ============================================================================
// NVIDIA OPENAI-COMPATIBLE CLIENT
// ============================================================================

#[derive(Clone)]
pub struct NvidiaClient {
    client: reqwest::Client,
    api_key: String,
    base_url: String,
    model: String,
    default_temperature: f32,
    default_top_p: f32,
    default_max_tokens: u32,
    enable_thinking: bool,
}

impl NvidiaClient {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            api_key: api_key.into(),
            base_url: "https://integrate.api.nvidia.com/v1".to_string(),
            model: "nvidia/nemotron-3-ultra-550b-a55b".to_string(),
            default_temperature: 1.0,
            default_top_p: 0.95,
            default_max_tokens: 16384,
            enable_thinking: true,
        }
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    pub fn with_temperature(mut self, temp: f32) -> Self {
        self.default_temperature = temp;
        self
    }

    pub fn with_thinking(mut self, enabled: bool) -> Self {
        self.enable_thinking = enabled;
        self
    }

    /// Non-streaming chat completion
    pub async fn chat(&self, request: ModelRequest) -> Result<AssistantReply, NodeError> {
        let tools: Vec<Value> = request.tools.iter().map(|t| json!({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            }
        })).collect();

        let body = json!({
            "model": self.model,
            "messages": provider_messages(request.messages),
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.default_temperature,
            "top_p": self.default_top_p,
            "max_tokens": self.default_max_tokens,
            "stream": false,
            "extra_body": {
                "chat_template_kwargs": { "enable_thinking": self.enable_thinking }
            }
        });

        let resp = self.client
            .post(&format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|e| NodeError::Failure(format!("Request failed: {}", e)))?;

        if !resp.status().is_success() {
            let err_text = resp.text().await.unwrap_or_default();
            return Err(NodeError::Failure(format!("API error: {}", err_text)));
        }

        let data: Value = resp.json().await.map_err(|e| NodeError::Failure(e.to_string()))?;
        self.parse_response(data)
    }

    /// Streaming chat completion - yields (reasoning_delta, content_delta)
    pub async fn chat_stream(
        &self,
        request: ModelRequest,
    ) -> Result<impl futures::Stream<Item = Result<ChatDelta, NodeError>> + Unpin, NodeError> {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    }
                })
            })
            .collect();

        let body = json!({
            "model": self.model,
            "messages": provider_messages(request.messages),
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.default_temperature,
            "top_p": self.default_top_p,
            "max_tokens": self.default_max_tokens,
            "stream": true,
            "extra_body": {
                "chat_template_kwargs": { "enable_thinking": self.enable_thinking }
            }
        });

        let resp = self
            .client
            .post(&format!("{}/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
            .map_err(|error| {
                NodeError::Failure(format!("Request failed: {}", error.without_url()))
            })?;

        let status = resp.status();
        if !status.is_success() {
            return Err(NodeError::Failure(format!(
                "NVIDIA stream request returned HTTP {status}"
            )));
        }

        let body = resp.bytes_stream().map(|chunk| {
            chunk.map_err(|error| {
                NodeError::Failure(format!("Stream error: {}", error.without_url()))
            })
        });
        Ok(decode_chat_stream(body))
    }

    fn parse_stream_chunk(data: Value) -> Result<ChatDelta, NodeError> {
        let delta = &data["choices"][0]["delta"];
        let tool_calls = match delta.get("tool_calls") {
            None | Some(Value::Null) => Vec::new(),
            Some(calls) => serde_json::from_value(calls.clone()).map_err(|_| {
                NodeError::Failure("Invalid tool call delta in NVIDIA stream event".into())
            })?,
        };
        Ok(ChatDelta {
            reasoning: delta["reasoning_content"].as_str().map(str::to_owned),
            content: delta["content"].as_str().map(str::to_owned),
            tool_calls,
        })
    }

    fn parse_response(&self, data: Value) -> Result<AssistantReply, NodeError> {
        let choice = &data["choices"][0]["message"];
        
        let mut tool_calls = Vec::new();
        if let Some(calls) = choice["tool_calls"].as_array() {
            for call in calls {
                let args_str = call["function"]["arguments"].as_str().unwrap_or("{}");
                let args: Value = serde_json::from_str(args_str).unwrap_or(json!({}));
                tool_calls.push(ToolCall::new(
                    call["id"].as_str().unwrap_or(&Uuid::new_v4().to_string()),
                    call["function"]["name"].as_str().unwrap_or(""),
                    args,
                ));
            }
        }

        Ok(AssistantReply {
            id: None,
            content: if choice["content"].is_null() && !tool_calls.is_empty() {
                Value::String(String::new())
            } else {
                choice["content"].clone()
            },
            tool_calls,
            response_metadata: data["usage"].clone().as_object().cloned().unwrap_or_default().into_iter().collect(),
        })
    }
}

// ============================================================================
// AGENT INTEGRATION: Streaming Model Callback
// ============================================================================

/// Wraps NvidiaClient for use in AgentBuilder with streaming support
pub struct StreamingModel {
    client: NvidiaClient,
    /// Channel to emit reasoning/content chunks as custom stream events
    event_tx: Option<mpsc::Sender<(Option<String>, Option<String>)>>,
}

impl StreamingModel {
    pub fn new(client: NvidiaClient) -> Self {
        Self { client, event_tx: None }
    }

    pub fn with_event_sender(mut self, tx: mpsc::Sender<(Option<String>, Option<String>)>) -> Self {
        self.event_tx = Some(tx);
        self
    }
}

// ============================================================================
// EXAMPLE: Simple Streaming Demo
// ============================================================================

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    // Load API key from environment
    let api_key = std::env::var("NVIDIA_API_KEY")
        .expect("Set NVIDIA_API_KEY environment variable");

    let client = NvidiaClient::new(api_key);

    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║  NVIDIA Nemotron 3 Ultra - Streaming Demo                    ║");
    println!("╚══════════════════════════════════════════════════════════════╝\n");

    // ─────────────────────────────────────────────
    // Demo 1: Non-streaming with reasoning
    // ─────────────────────────────────────────────
    println!("▶ Demo 1: Non-streaming request with thinking enabled\n");

    let request = ModelRequest {
        messages: vec![json!({
            "role": "user",
            "content": "Write a limerick about the wonders of GPU computing."
        })],
        tools: Arc::new([]),
    };

    let response = client.chat(request).await?;
    
    println!("┌─ Response ────────────────────────────────────────────────┐");
    if let Some(content) = response.content.as_str() {
        println!("│ {}", content);
    }
    println!("└────────────────────────────────────────────────────────────┘\n");

    // ─────────────────────────────────────────────
    // Demo 2: Streaming with reasoning tokens
    // ─────────────────────────────────────────────
    println!("▶ Demo 2: Streaming with reasoning (thinking) tokens\n");

    let request = ModelRequest {
        messages: vec![json!({
            "role": "user",
            "content": "Explain why GPUs are better than CPUs for matrix multiplication in 2 sentences."
        })],
        tools: Arc::new([]),
    };

    println!("┌─ Streaming response ──────────────────────────────────────┐");
    let mut stream = client.chat_stream(request).await?;
    
    let mut full_reasoning = String::new();
    let mut full_content = String::new();

    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(delta) => {
                if let Some(r) = delta.reasoning {
                    print!("{}", r);
                    full_reasoning.push_str(&r);
                }
                if let Some(c) = delta.content {
                    print!("{}", c);
                    full_content.push_str(&c);
                }
                // Flush stdout for real-time display
                use std::io::{self, Write};
                io::stdout().flush()?;
            }
            Err(e) => eprintln!("\nStream error: {}", e),
        }
    }
    println!("\n└────────────────────────────────────────────────────────────┘\n");

    // ─────────────────────────────────────────────
    // Demo 3: Integration with envoy AgentBuilder
    // ─────────────────────────────────────────────
    println!("▶ Demo 3: AgentBuilder integration with tools\n");

    let client_for_agent = client.clone();
    let mut agent = AgentBuilder::new(move |request, ctx| {
        let client = client_for_agent.clone();
        async move {
            let mut stream = client.chat_stream(request).await?;
            let mut completion = ChatCompletion::default();

            while let Some(chunk) = stream.next().await {
                let delta = chunk?;
                completion.push(&delta);
                if let Some(reasoning) = delta.reasoning {
                    ctx.write_custom(json!({"reasoning": reasoning})).await;
                }
                if let Some(content) = delta.content {
                    ctx.write_message(json!(content), json!({"type": "delta"}))
                        .await;
                }
            }
            completion.finish()
        }
    });

    // Add a sample tool
    #[derive(Deserialize)]
    struct CalculatorArgs {
        expression: String,
    }

    agent.add_tool(
        ToolSpec::new(
            "calculate",
            "Evaluate a mathematical expression",
            json!({
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression like '2 + 3 * 4'"}
                },
                "required": ["expression"]
            }),
        ),
        |args: CalculatorArgs, _ctx| async move {
            let result = eval_expression(&args.expression)
                .map_err(|e| NodeError::Failure(e.to_string()))?;
            Ok(json!({"result": result}))
        },
    )?;

    let runtime = StateRuntime::new(
        agent.build()?,
        Arc::new(MemoryCheckpointer::default()),
        "nvidia-agent-v1",
    );

    // Run with streaming
    let modes = [StreamMode::Messages, StreamMode::Custom, StreamMode::Values];
    let mut stream = Box::pin(runtime.stream(
        "demo-thread",
        RunInput::Input(json!({
            "messages": [{"role": "user", "content": "What is 15 * 23? Use the calculator tool."}]
        })),
        RunConfig::default(),
        modes,
        std::num::NonZeroUsize::new(100).unwrap(),
    ));

    println!("┌─ Agent streaming events ──────────────────────────────────┐");
    while let Some(item) = stream.next().await {
        match item {
            Ok(envoy::stategraph::StreamItem::Event(e)) => {
                match e.mode {
                    StreamMode::Messages => {
                        if let Some(arr) = e.data.as_array() {
                            if let Some(content) = arr[0].as_str() {
                                print!("{}", content);
                                use std::io::{self, Write};
                                io::stdout().flush()?;
                            }
                        }
                    }
                    StreamMode::Custom => {
                        if let Some(r) = e.data["reasoning"].as_str() {
                            print!("[thinking: {}]", r);
                        }
                    }
                    _ => {}
                }
            }
            Ok(envoy::stategraph::StreamItem::Outcome(result)) => {
                println!("\n└─ Final status: {:?}", result.status);
            }
            Err(e) => println!("\nError: {}", e),
        }
    }
    println!("└────────────────────────────────────────────────────────────┘");

    Ok(())
}

// ============================================================================
// EXTENSION: Simple expression evaluator for the calculator tool
// ============================================================================

fn eval_expression(expr: &str) -> Result<f64, String> {
    // Very basic eval - in production use `meval` crate
    let expr = expr.replace(" ", "");
    expr.parse::<f64>()
        .or_else(|_| {
            // Try to evaluate basic expressions
            if expr.contains('+') {
                let parts: Vec<&str> = expr.split('+').collect();
                Ok(parts.iter().filter_map(|p| p.parse::<f64>().ok()).sum())
            } else if expr.contains('*') {
                let parts: Vec<&str> = expr.split('*').collect();
                Ok(parts.iter().filter_map(|p| p.parse::<f64>().ok()).product())
            } else if expr.contains('-') && !expr.starts_with('-') {
                let parts: Vec<&str> = expr.split('-').collect();
                if parts.len() == 2 {
                    Ok(parts[0].parse::<f64>().unwrap_or(0.0) - parts[1].parse::<f64>().unwrap_or(0.0))
                } else { Err("complex expr".to_string()) }
            } else if expr.contains('/') {
                let parts: Vec<&str> = expr.split('/').collect();
                if parts.len() == 2 {
                    Ok(parts[0].parse::<f64>().unwrap_or(0.0) / parts[1].parse::<f64>().unwrap_or(1.0))
                } else { Err("complex expr".to_string()) }
            } else {
                Err("unsupported".to_string())
            }
        })
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(chunks: Vec<&[u8]>) -> Vec<Result<ChatDelta, NodeError>> {
        let body = futures::stream::iter(chunks.into_iter().map(Ok));
        futures::executor::block_on(decode_chat_stream(body).collect())
    }

    #[test]
    fn decodes_all_events_in_one_read() {
        let chunks = b"data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n\
                       : keepalive\n\
                       data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"second\"}}]}\n\n";
        let events = decode(vec![chunks])
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(
            events,
            [
                ChatDelta {
                    content: Some("first".into()),
                    ..Default::default()
                },
                ChatDelta {
                    reasoning: Some("second".into()),
                    ..Default::default()
                },
            ]
        );
    }

    #[test]
    fn preserves_unicode_and_crlf_at_every_split() {
        let frame = "data: {\"choices\":[{\"delta\":{\"content\":\"café\"}}]}\r\n\r\n".as_bytes();
        for split in 0..=frame.len() {
            let events = decode(vec![&frame[..split], &frame[split..]])
                .into_iter()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            assert_eq!(events.len(), 1, "split at {split}");
            assert_eq!(
                events[0].content.as_deref(),
                Some("café"),
                "split at {split}"
            );
        }
    }

    #[test]
    fn done_ends_the_stream_before_following_data() {
        let first = b"data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n\
                      data: [DO";
        let second = b"NE]\n\ndata: invalid data in the same read\n\n";
        let third = b"data: invalid data in a later read\n\n";
        let events = decode(vec![first, second, third])
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].content.as_deref(), Some("first"));
    }

    #[test]
    fn malformed_json_surfaces_a_contextual_error() {
        let chunk = b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n\
                      data: {private payload}\n\n";
        let events = decode(vec![chunk]);
        let [Ok(delta), Err(NodeError::Failure(message))] = events.as_slice() else {
            panic!("expected a delta followed by a malformed event error");
        };
        assert_eq!(delta.content.as_deref(), Some("ok"));
        assert!(message.contains("Invalid JSON in NVIDIA stream event"));
        assert!(!message.contains("private payload"));
    }

    #[test]
    fn reports_truncated_event_at_eof() {
        let events = decode(vec![b"data: {\"choices\":[]}\n"]);
        assert!(matches!(
            events.as_slice(),
            [Err(NodeError::Failure(message))] if message == "Incomplete NVIDIA stream event"
        ));
    }

    fn event(delta: Value) -> String {
        format!("data: {}\n\n", json!({"choices": [{"delta": delta}]}))
    }

    fn complete(chunks: Vec<&[u8]>) -> Result<AssistantReply, NodeError> {
        let mut completion = ChatCompletion::default();
        for delta in decode(chunks) {
            completion.push(&delta?);
        }
        completion.finish()
    }

    #[test]
    fn reconstructs_interleaved_tool_calls() {
        let first = event(json!({
            "content": "Using tools",
            "tool_calls": [{
                "index": 1,
                "id": "call-1",
                "function": {"name": "calculate", "arguments": "{\"expression\":\""}
            }]
        }));
        let second = event(json!({
            "content": ".",
            "tool_calls": [{
                "index": 0,
                "id": "call-0",
                "function": {"name": "lookup", "arguments": "{\"city\":\""}
            }]
        }));
        let third = event(json!({
            "tool_calls": [
                {"index": 1, "function": {"arguments": "5*5\"}"}},
                {"index": 0, "function": {"arguments": "Paris\"}"}},
            ]
        }));
        let reply = complete(vec![
            first.as_bytes(),
            second.as_bytes(),
            third.as_bytes(),
            b"data: [DONE]\n\n",
        ])
        .unwrap();
        assert_eq!(reply.content, json!("Using tools."));
        assert_eq!(
            reply.tool_calls,
            [
                ToolCall::new("call-0", "lookup", json!({"city": "Paris"})),
                ToolCall::new("call-1", "calculate", json!({"expression": "5*5"})),
            ]
        );
    }

    #[test]
    fn rejects_malformed_or_non_object_tool_arguments() {
        for (arguments, error_text) in [
            ("{\"private\":", "Invalid JSON arguments"),
            ("[]", "arguments must be a JSON object"),
        ] {
            let data = event(json!({
                "tool_calls": [{
                    "index": 7,
                    "id": "call-7",
                    "function": {"name": "lookup", "arguments": arguments},
                }],
            }));
            let Err(NodeError::Failure(message)) =
                complete(vec![data.as_bytes(), b"data: [DONE]\n\n"])
            else {
                panic!("expected an error for malformed tool arguments");
            };
            assert!(message.contains(error_text));
            assert!(message.contains("tool call 7"));
            assert!(!message.contains("private"));
        }
    }

    #[test]
    fn encodes_sdk_tool_history_for_provider_requests() {
        let history = provider_messages(vec![
            json!({"id":"sdk-1", "role":"user", "content":"what is 5*5?"}),
            json!({
                "id": "sdk-2", "role": "assistant", "content": "",
                "tool_calls": [{"id":"call-1", "name":"calculate", "args":{"expression":"5*5"}}],
                "response_metadata": {}
            }),
            json!({
                "id": "sdk-3", "role": "tool", "name":"calculate", "status": "success",
                "tool_call_id": "call-1", "content": "25"
            }),
        ]);
        assert_eq!(
            history,
            [
                json!({"role":"user", "content":"what is 5*5?"}),
                json!({
                    "role":"assistant", "content":"",
                    "tool_calls":[{
                        "id":"call-1", "type":"function",
                        "function": {"name":"calculate", "arguments":"{\"expression\":\"5*5\"}"},
                    }],
                }),
                json!({"role":"tool", "tool_call_id":"call-1", "content":"25"}),
            ]
        );
    }

    #[test]
    fn accepts_null_content_when_provider_requests_a_tool() {
        let reply = NvidiaClient::new("fixture")
            .parse_response(json!({
                "choices": [{"message": {
                    "content": null,
                    "tool_calls": [{
                        "id": "call-1",
                        "function": {"name": "calculate", "arguments": "{\"expression\":\"5*5\"}"},
                    }],
                }}]
            }))
            .unwrap();
        assert_eq!(reply.content, json!(""));
        assert_eq!(
            reply.tool_calls,
            [ToolCall::new("call-1", "calculate", json!({"expression": "5*5"}))]
        );
    }
}
