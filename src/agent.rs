//! A provider-independent chat agent built on state graph supersteps.
//! Register a model callback and typed tools, then run the compiled graph with
//! a `StateRuntime`. Each requested tool call gets its own checkpointable Send
//! task. The next model invocation sees all replies in the request's call order.

use crate::stategraph::{
    CompiledStateGraph, Destination, NodeContext, NodeError, NodeOutput, NodePolicy, StateError,
    StateGraph, END, START,
};
use futures::future::BoxFuture;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::Arc;
use uuid::Uuid;

/// ID used by LangGraph's RemoveMessage to clear all previous history.
pub const REMOVE_ALL_MESSAGES: &str = "__remove_all__";

fn canonical_role(role: &str) -> Result<&'static str, StateError> {
    match role {
        "ai" | "assistant" => Ok("assistant"),
        "human" | "user" => Ok("user"),
        "system" => Ok("system"),
        "tool" => Ok("tool"),
        "function" => Ok("function"),
        "remove" => Ok("remove"),
        _ => Err(StateError::Graph(format!("unsupported chat role {role:?}"))),
    }
}

fn normalize(message: &Value) -> Result<Value, StateError> {
    let mut value = match message {
        Value::Object(_) => message.clone(),
        Value::String(_) => json!({"role": "user", "content": message}),
        Value::Array(pair) if pair.len() == 2 && pair[0].is_string() => {
            json!({"role": pair[0], "content": pair[1]})
        }
        _ => return Err(StateError::Graph("invalid chat message".into())),
    };
    let role = value
        .get("role")
        .or_else(|| value.get("type"))
        .and_then(Value::as_str)
        .ok_or_else(|| StateError::Graph("message requires a role or type".into()))?;
    let role = canonical_role(role)?;
    value["role"] = json!(role);
    if role != "remove" {
        if value["content"].is_null() {
            value["content"] = json!("");
        }
        validate_content(&value["content"])?;
    }
    match &value["id"] {
        Value::String(_) => {}
        Value::Null if role != "remove" => value["id"] = json!(Uuid::new_v4().to_string()),
        _ => return Err(StateError::Graph("message ID must be a string".into())),
    }
    Ok(value)
}

fn normalize_all(messages: &Value) -> Result<Vec<Value>, StateError> {
    match messages {
        Value::Array(list) => list.iter().map(normalize).collect(),
        single => Ok(vec![normalize(single)?]),
    }
}

fn validate_content(content: &Value) -> Result<(), StateError> {
    let blocks = content.as_array().is_some_and(|items| {
        items
            .iter()
            .all(|item| item.is_string() || item.is_object())
    });
    if content.is_string() || blocks {
        Ok(())
    } else {
        Err(StateError::Graph(
            "message content must be text or content blocks".into(),
        ))
    }
}

/// Merge chat messages by ID. Accepts message objects with role or type, plain
/// user text, and lists of messages. An existing ID is replaced in place.
/// Remove messages can delete IDs or clear history with `REMOVE_ALL_MESSAGES`.
/// The native JSON representation uses canonical user/assistant role names.
/// Missing IDs get UUIDs. Supply IDs in node writes if they must also appear
/// in raw update events. The prebuilt model and tool nodes do so automatically.
pub fn add_messages(left: &Value, right: &Value) -> Result<Value, StateError> {
    let mut merged = normalize_all(left)?;
    let mut incoming = normalize_all(right)?;
    if let Some(last_reset) = incoming
        .iter()
        .rposition(|msg| msg["role"] == "remove" && msg["id"] == REMOVE_ALL_MESSAGES)
    {
        return Ok(Value::Array(incoming.split_off(last_reset + 1)));
    }
    let mut indices: BTreeMap<String, usize> = merged
        .iter()
        .enumerate()
        .map(|(index, msg)| (msg["id"].as_str().expect("normalized ID").to_owned(), index))
        .collect();
    let mut removed = BTreeSet::new();
    for message in incoming {
        let id = message["id"].as_str().expect("normalized ID");
        if message["role"] == "remove" {
            if !indices.contains_key(id) {
                return Err(StateError::Graph(format!(
                    "cannot remove unknown message {id:?}"
                )));
            }
            removed.insert(id.to_owned());
        } else if let Some(index) = indices.get(id) {
            removed.remove(id);
            merged[*index] = message;
        } else {
            indices.insert(id.to_owned(), merged.len());
            merged.push(message);
        }
    }
    merged.retain(|msg| !removed.contains(msg["id"].as_str().expect("normalized ID")));
    Ok(Value::Array(merged))
}

fn last_message(state: &Value) -> Result<&Value, StateError> {
    let messages = state.as_array().or_else(|| state["messages"].as_array());
    messages
        .and_then(|items| items.last())
        .ok_or_else(|| StateError::Graph("expected a nonempty message history".into()))
}

/// Select the tool node or END from the last message of a state object or list.
pub fn tools_condition(state: &Value) -> Result<&'static str, StateError> {
    let calls = &last_message(state)?["tool_calls"];
    Ok(if calls.as_array().is_some_and(|items| !items.is_empty()) {
        "tools"
    } else {
        END
    })
}

/// Describes a tool to the model. The handler separately deserializes each
/// call's arguments into the application's Rust type.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

impl ToolSpec {
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub args: Value,
}

impl ToolCall {
    pub fn new(id: impl Into<String>, name: impl Into<String>, args: Value) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            args,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelRequest {
    pub messages: Vec<Value>,
    pub tools: Arc<[ToolSpec]>,
}

/// A complete assistant response. Model adapters can stream token deltas with
/// `NodeContext::write_message` before returning this final message.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AssistantReply {
    pub id: Option<String>,
    pub content: Value,
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default)]
    pub response_metadata: Map<String, Value>,
}

impl AssistantReply {
    pub fn text(content: impl Into<String>) -> Self {
        Self {
            id: None,
            content: Value::String(content.into()),
            tool_calls: Vec::new(),
            response_metadata: Map::new(),
        }
    }

    pub fn calling(calls: impl IntoIterator<Item = ToolCall>) -> Self {
        Self {
            tool_calls: calls.into_iter().collect(),
            ..Self::text("")
        }
    }
}

/// The model's call ID accompanies the execution context. Its graph state
/// contains the assistant message that dispatched this tool.
pub struct ToolContext {
    pub call_id: String,
    pub runtime: NodeContext,
}

type Model = dyn Fn(ModelRequest, NodeContext) -> BoxFuture<'static, Result<AssistantReply, NodeError>>
    + Send
    + Sync;
type Handler =
    dyn Fn(Value, ToolContext) -> BoxFuture<'static, Result<ToolReply, NodeError>> + Send + Sync;

struct Tool {
    spec: ToolSpec,
    handler: Box<Handler>,
}

struct ToolReply {
    content: Value,
    status: &'static str,
}

impl ToolReply {
    fn error(message: String) -> Self {
        Self {
            content: Value::String(message),
            status: "error",
        }
    }

    fn success(value: Value) -> Self {
        // Structured outputs are represented as JSON text for chat clients.
        let content = match value {
            Value::String(_) => value,
            Value::Array(ref list) if list.iter().all(|v| v.is_string() || v.is_object()) => value,
            _ => Value::String(value.to_string()),
        };
        Self {
            content,
            status: "success",
        }
    }
}

/// Build a chat model / parallel tools loop. Unknown tool names and argument
/// decoding failures become correlated error replies the model can correct.
/// Errors and interrupts from the application handler propagate to the runtime.
pub struct AgentBuilder {
    model: Arc<Model>,
    tools: BTreeMap<String, Tool>,
    call_limit: NonZeroUsize,
    model_policy: NodePolicy,
    tool_policy: NodePolicy,
}

impl AgentBuilder {
    pub fn new<F, Fut>(model: F) -> Self
    where
        F: Fn(ModelRequest, NodeContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<AssistantReply, NodeError>> + Send + 'static,
    {
        Self {
            model: Arc::new(move |request, ctx| Box::pin(model(request, ctx))),
            tools: BTreeMap::new(),
            call_limit: NonZeroUsize::new(64).expect("positive constant"),
            model_policy: NodePolicy::default(),
            tool_policy: NodePolicy::default(),
        }
    }

    /// Bound the number of tool tasks a single model response may schedule.
    /// RunConfig.max_concurrency separately bounds active calls per superstep.
    pub fn max_tool_calls_per_turn(&mut self, limit: NonZeroUsize) -> &mut Self {
        self.call_limit = limit;
        self
    }

    /// Configure per-attempt timeouts and retries for model invocations.
    pub fn model_policy(&mut self, policy: NodePolicy) -> &mut Self {
        self.model_policy = policy;
        self
    }

    /// Configure tool timeouts and retries. Retried side effects should use
    /// the stable runtime task ID as an external idempotency key.
    pub fn tool_policy(&mut self, policy: NodePolicy) -> &mut Self {
        self.tool_policy = policy;
        self
    }

    pub fn add_tool<A, F, Fut>(
        &mut self,
        spec: ToolSpec,
        handler: F,
    ) -> Result<&mut Self, StateError>
    where
        A: DeserializeOwned + Send + 'static,
        F: Fn(A, ToolContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Value, NodeError>> + Send + 'static,
    {
        if spec.name.trim().is_empty() || !spec.input_schema.is_object() {
            return Err(StateError::Graph(
                "tool requires a name and JSON schema object".into(),
            ));
        }
        if self.tools.contains_key(&spec.name) {
            return Err(StateError::Graph(format!("duplicate tool {:?}", spec.name)));
        }
        let handler = Arc::new(handler);
        self.tools.insert(
            spec.name.clone(),
            Tool {
                spec,
                handler: Box::new(move |args, context| {
                    let handler = Arc::clone(&handler);
                    Box::pin(async move {
                        if !args.is_object() {
                            return Ok(ToolReply::error("tool arguments must be an object".into()));
                        }
                        let arguments = match serde_json::from_value::<A>(args) {
                            Ok(parsed) => parsed,
                            Err(error) => {
                                return Ok(ToolReply::error(format!(
                                    "invalid tool arguments: {error}"
                                )))
                            }
                        };
                        handler(arguments, context).await.map(ToolReply::success)
                    })
                }),
            },
        );
        Ok(self)
    }

    pub fn build(self) -> Result<CompiledStateGraph, StateError> {
        let model = self.model;
        let call_limit = self.call_limit.get();
        let specs: Arc<[ToolSpec]> = self.tools.values().map(|tool| tool.spec.clone()).collect();
        let tools = Arc::new(self.tools);
        let mut graph = StateGraph::new();
        graph.add_reducer("messages", json!([]), add_messages)?;
        graph.add_node("agent", move |mut state, ctx| {
            let model = Arc::clone(&model);
            let tools = Arc::clone(&specs);
            async move {
                let messages = state["messages"]
                    .as_array_mut()
                    .map(std::mem::take)
                    .ok_or_else(|| NodeError::from("messages must be an array"))?;
                validate_transcript(&messages)?;
                let default_id = ctx.task_id.clone();
                let reply = model(ModelRequest { messages, tools }, ctx).await?;
                validate_content(&reply.content)?;
                let message = json!({
                    "role": "assistant",
                    "id": reply.id.unwrap_or(default_id),
                    "content": reply.content,
                    "tool_calls": reply.tool_calls,
                    "response_metadata": reply.response_metadata,
                });
                Ok(NodeOutput::update(json!({"messages":[message]})))
            }
        })?;
        graph.add_node("tools", move |input, ctx| {
            let tools = Arc::clone(&tools);
            async move {
                let call: ToolCall = serde_json::from_value(input)
                    .map_err(|e| NodeError::from(format!("invalid saved tool call: {e}")))?;
                let id = ctx.task_id.clone();
                let reply = match tools.get(&call.name) {
                    Some(tool) => {
                        (tool.handler)(
                            call.args,
                            ToolContext {
                                call_id: call.id.clone(),
                                runtime: ctx,
                            },
                        )
                        .await?
                    }
                    None => ToolReply::error(format!("unknown tool {:?}", call.name)),
                };
                Ok(NodeOutput::update(json!({"messages":[{
                    "role":"tool", "id":id, "name":call.name,
                    "tool_call_id":call.id, "status":reply.status, "content":reply.content
                }]})))
            }
        })?;
        graph.node_policy("agent", self.model_policy)?;
        graph.node_policy("tools", self.tool_policy)?;
        graph.add_edge(START, "agent")?;
        // Route on the updated history, including after a manual update_state_as
        // from the agent. A reused message ID must not dispatch stale tool calls.
        graph.add_conditional_edges("agent", move |state| {
            let last = last_message(state)?;
            if last["role"] != "assistant" {
                return Err(StateError::Graph(
                    "model reply did not end the message history".into(),
                ));
            }
            if tools_condition(state)? == END {
                return Ok(Vec::new());
            }
            let calls: Vec<ToolCall> = serde_json::from_value(last["tool_calls"].clone())
                .map_err(|e| StateError::Graph(format!("invalid model tool call: {e}")))?;
            verify_calls(&calls, call_limit).map_err(|e| StateError::Graph(e.to_string()))?;
            Ok(calls
                .into_iter()
                .map(|call| Destination::send("tools", json!(call)))
                .collect())
        })?;
        graph.add_edge("tools", "agent")?;
        graph.compile()
    }
}

fn verify_calls(calls: &[ToolCall], limit: usize) -> Result<(), NodeError> {
    if calls.len() > limit {
        return Err(NodeError::from(format!(
            "tool call count exceeds limit {limit}"
        )));
    }
    let mut ids = BTreeSet::new();
    for call in calls {
        if call.id.trim().is_empty() || call.name.trim().is_empty() || !ids.insert(&call.id) {
            return Err(NodeError::from(
                "each tool call requires a name and distinct nonempty ID",
            ));
        }
    }
    Ok(())
}

fn validate_transcript(messages: &[Value]) -> Result<(), NodeError> {
    let mut pending = BTreeSet::new();
    for message in messages {
        if message["role"] == "tool" {
            let id = message["tool_call_id"].as_str().unwrap_or_default();
            if !pending.remove(id) {
                return Err(NodeError::from(format!(
                    "unexpected reply to tool call {id:?}"
                )));
            }
        } else {
            if !pending.is_empty() {
                return Err(NodeError::from("missing tool replies in chat history"));
            }
            if message["role"] == "assistant" {
                if let Some(raw) = message.get("tool_calls") {
                    let calls: Vec<ToolCall> =
                        serde_json::from_value(raw.clone()).map_err(|e| {
                            NodeError::from(format!("invalid tool call in history: {e}"))
                        })?;
                    verify_calls(&calls, usize::MAX)?;
                    pending.extend(calls.into_iter().map(|call| call.id));
                }
            }
        }
    }
    if !pending.is_empty() {
        return Err(NodeError::from("missing tool replies in chat history"));
    }
    Ok(())
}
