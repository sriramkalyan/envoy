use super::{NodeContext, NodeError, StateError};
use futures::future::BoxFuture;
use futures::stream::{self, BoxStream, StreamExt};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

#[path = "cache.rs"]
mod cache;
pub use cache::NodeCachePolicy;

/// Virtual entry and exit nodes for static and conditional edges.
pub const START: &str = "__start__";
pub const END: &str = "__end__";

/// A normal activation reads the graph state. A Send creates a distinct task
/// with a caller-supplied argument, even if another Send targets the same node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Destination {
    Node(String),
    Send { node: String, input: Value },
}

impl Destination {
    pub fn node(name: impl Into<String>) -> Self {
        Self::Node(name.into())
    }

    pub fn send(name: impl Into<String>, input: Value) -> Self {
        Self::Send {
            node: name.into(),
            input,
        }
    }
}

/// A partial object update and optional dynamic destinations. Dynamic
/// destinations are scheduled alongside the node's static edges.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeOutput {
    pub update: Value,
    pub goto: Vec<Destination>,
}

impl NodeOutput {
    pub fn update(update: Value) -> Self {
        Self {
            update,
            goto: Vec::new(),
        }
    }

    pub fn command(update: Value, goto: impl IntoIterator<Item = Destination>) -> Self {
        Self {
            update,
            goto: goto.into_iter().collect(),
        }
    }
}

impl Default for NodeOutput {
    fn default() -> Self {
        Self::update(Value::Object(Map::new()))
    }
}

/// Task slots are stable until a whole superstep commits. A missing argument
/// reads the frame's state. An explicit JSON null is a valid Send argument.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScheduledTask {
    pub node: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_argument"
    )]
    pub input: Option<Value>,
}

fn deserialize_argument<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Value>, D::Error> {
    Value::deserialize(deserializer).map(Some)
}

/// A checkpointable barrier between supersteps. A frame with no runnable
/// tasks is terminal. Incomplete join signals may outlive a single step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub state: Value,
    pub tasks: Vec<ScheduledTask>,
    pub step: usize,
    pub joins: BTreeMap<usize, BTreeSet<String>>,
}

/// Applied separately to each invocation of a node. Backoff doubles after
/// each retry and is capped by `max_backoff`. Interrupts and ordinary errors
/// are returned immediately. Timers require a Tokio runtime with time enabled.
#[derive(Clone, Debug)]
pub struct NodePolicy {
    pub max_attempts: usize,
    pub initial_backoff: Duration,
    pub max_backoff: Duration,
    pub timeout: Option<Duration>,
}

impl Default for NodePolicy {
    fn default() -> Self {
        Self {
            max_attempts: 1,
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
            timeout: None,
        }
    }
}

type Handler =
    dyn Fn(Value, NodeContext) -> BoxFuture<'static, Result<NodeOutput, NodeError>> + Send + Sync;
type Router = dyn Fn(&Value) -> Result<Vec<Destination>, StateError> + Send + Sync;
type Reduce = dyn Fn(&Value, &Value) -> Result<Value, StateError> + Send + Sync;

struct Node {
    handler: Arc<Handler>,
    policy: NodePolicy,
    cache: Option<cache::Cache>,
}

struct Reducer {
    identity: Value,
    combine: Box<Reduce>,
}

#[derive(Eq, Ord, PartialEq, PartialOrd)]
struct Join {
    sources: BTreeSet<String>,
    target: String,
}

/// Additional channel lifecycles used by the low-level Pregel API.
#[derive(Clone, Copy)]
pub(crate) enum ChannelLifecycle {
    Topic { accumulate: bool },
    Ephemeral { guard: bool },
}

#[derive(Default)]
pub(crate) struct ChannelSchedule {
    pub subscribers: BTreeMap<String, BTreeSet<String>>,
    pub lifecycle: BTreeMap<String, ChannelLifecycle>,
}

/// Build a graph over JSON object state. The default channel stores the last
/// value and rejects two writes in one step. Register a reducer for channels
/// that accept parallel writes.
#[derive(Default)]
pub struct StateGraph {
    channels: Option<BTreeSet<String>>,
    channel_schedule: Option<ChannelSchedule>,
    nodes: BTreeMap<String, Node>,
    edges: BTreeMap<String, BTreeSet<String>>,
    joins: BTreeSet<Join>,
    routers: BTreeMap<String, Vec<Box<Router>>>,
    reducers: BTreeMap<String, Reducer>,
}

impl StateGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn set_channel_schedule(&mut self, schedule: ChannelSchedule) {
        self.channel_schedule = Some(schedule);
    }

    /// Declare the state channels explicitly. As with a TypedDict StateGraph,
    /// writes to other keys are omitted from the shared state. Registering a
    /// reducer declares its channel as well.
    pub fn with_channels<I, S>(channels: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            channels: Some(channels.into_iter().map(Into::into).collect()),
            ..Self::default()
        }
    }

    pub fn add_node<F, Fut>(
        &mut self,
        name: impl Into<String>,
        handler: F,
    ) -> Result<&mut Self, StateError>
    where
        F: Fn(Value, NodeContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<NodeOutput, NodeError>> + Send + 'static,
    {
        let name = name.into();
        if name.trim().is_empty()
            || matches!(name.as_str(), START | END)
            || name.contains(['|', ':'])
        {
            return Err(StateError::Graph(format!("invalid node name {name:?}")));
        }
        if self.nodes.contains_key(&name) {
            return Err(StateError::Graph(format!("duplicate node {name:?}")));
        }
        self.nodes.insert(
            name,
            Node {
                handler: Arc::new(move |state, context| Box::pin(handler(state, context))),
                policy: NodePolicy::default(),
                cache: None,
            },
        );
        Ok(self)
    }

    pub fn node_policy(&mut self, name: &str, policy: NodePolicy) -> Result<&mut Self, StateError> {
        if policy.max_attempts == 0
            || policy.initial_backoff > policy.max_backoff
            || policy.timeout == Some(Duration::ZERO)
        {
            return Err(StateError::Graph(format!(
                "invalid policy for node {name:?}"
            )));
        }
        let node = self.nodes.get_mut(name).ok_or_else(|| unknown_node(name))?;
        node.policy = policy;
        Ok(self)
    }

    /// Cache successful writes and routing decisions for a pure node.
    /// Return a partition key (for example a tenant ID) from `scope`, or
    /// return `None` to bypass caching. The key also covers runtime context,
    /// the node argument, and shared state read by any conditional edge.
    /// Replayed interrupts bypass the cache. Concurrent misses can execute
    /// independently, so cacheable nodes must tolerate duplicate calls.
    pub fn cache_node<F>(
        &mut self,
        name: &str,
        policy: NodeCachePolicy,
        scope: F,
    ) -> Result<&mut Self, StateError>
    where
        F: Fn(&NodeContext) -> Option<String> + Send + Sync + 'static,
    {
        if policy.max_entries == 0 || policy.ttl.is_zero() {
            return Err(StateError::Graph(format!(
                "cache for node {name:?} requires a positive capacity and TTL"
            )));
        }
        let node = self.nodes.get_mut(name).ok_or_else(|| unknown_node(name))?;
        node.cache = Some(cache::Cache::new(policy, Box::new(scope)));
        Ok(self)
    }

    pub fn add_edge(
        &mut self,
        source: impl Into<String>,
        target: impl Into<String>,
    ) -> Result<&mut Self, StateError> {
        let source = source.into();
        let target = target.into();
        if source == END || target == START {
            return Err(StateError::Graph(format!(
                "invalid edge {source:?} -> {target:?}"
            )));
        }
        self.edges.entry(source).or_default().insert(target);
        Ok(self)
    }

    /// Activate the target once all sources have completed since the last
    /// activation. Sources may finish on different supersteps.
    pub fn add_join<I, S>(
        &mut self,
        sources: I,
        target: impl Into<String>,
    ) -> Result<&mut Self, StateError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let sources: BTreeSet<String> = sources.into_iter().map(Into::into).collect();
        let target = target.into();
        if sources.is_empty() || sources.contains(START) || sources.contains(END) || target == START
        {
            return Err(StateError::Graph(format!(
                "invalid joining edge to {target:?}"
            )));
        }
        self.joins.insert(Join { sources, target });
        Ok(self)
    }

    /// A router on START sees the initial state. A router on an ordinary
    /// node sees the snapshot updated by this task alone, after its node
    /// succeeds. Routers and reducers should be pure.
    pub fn add_conditional_edges<F>(
        &mut self,
        source: impl Into<String>,
        router: F,
    ) -> Result<&mut Self, StateError>
    where
        F: Fn(&Value) -> Result<Vec<Destination>, StateError> + Send + Sync + 'static,
    {
        let source = source.into();
        if source == END {
            return Err(StateError::Graph("an END node cannot route".into()));
        }
        self.routers
            .entry(source)
            .or_default()
            .push(Box::new(router));
        Ok(self)
    }

    /// Initialize a channel with the supplied identity. The reducer receives
    /// its accumulated value and one update at a time in stable task order.
    pub fn add_reducer<F>(
        &mut self,
        key: impl Into<String>,
        identity: Value,
        combine: F,
    ) -> Result<&mut Self, StateError>
    where
        F: Fn(&Value, &Value) -> Result<Value, StateError> + Send + Sync + 'static,
    {
        let key = key.into();
        if self.reducers.contains_key(&key) {
            return Err(StateError::Graph(format!(
                "duplicate reducer on channel {key:?}"
            )));
        }
        if let Some(channels) = &mut self.channels {
            channels.insert(key.clone());
        }
        self.reducers.insert(
            key,
            Reducer {
                identity,
                combine: Box::new(combine),
            },
        );
        Ok(self)
    }

    /// Validate the declared edges and freeze the workflow for sharing
    /// between independent runs.
    pub fn compile(self) -> Result<CompiledStateGraph, StateError> {
        if self.channel_schedule.is_none()
            && !self.edges.contains_key(START)
            && !self.routers.contains_key(START)
        {
            return Err(StateError::Graph(
                "graph has no entry edge from START".into(),
            ));
        }
        for source in self.edges.keys().chain(self.routers.keys()) {
            if source != START && !self.nodes.contains_key(source) {
                return Err(unknown_node(source));
            }
        }
        for target in self.edges.values().flatten() {
            if target != END && !self.nodes.contains_key(target) {
                return Err(unknown_node(target));
            }
        }
        for join in &self.joins {
            for source in &join.sources {
                if !self.nodes.contains_key(source) {
                    return Err(unknown_node(source));
                }
            }
            if join.target != END && !self.nodes.contains_key(&join.target) {
                return Err(unknown_node(&join.target));
            }
        }
        Ok(CompiledStateGraph {
            channels: self.channels,
            channel_schedule: self.channel_schedule,
            nodes: self.nodes,
            edges: self.edges,
            joins: self.joins.into_iter().collect(),
            routers: self.routers,
            reducers: self.reducers,
        })
    }
}

fn unknown_node(name: &str) -> StateError {
    StateError::Graph(format!("unknown node {name:?}"))
}

/// Declared topology, suitable for inspecting a deployed graph. Each join is
/// a group of source names and a target. Dynamic routers expose their source.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GraphTopology {
    pub nodes: Vec<String>,
    pub edges: Vec<(String, String)>,
    pub joins: Vec<(Vec<String>, String)>,
    pub conditional_sources: Vec<String>,
}

impl GraphTopology {
    /// Render a Mermaid flowchart. The "all" diamonds represent join barriers.
    /// A dotted edge to a "route" diamond indicates a dynamic target.
    pub fn mermaid(&self) -> String {
        let names = [START]
            .into_iter()
            .chain(self.nodes.iter().map(String::as_str))
            .chain([END]);
        let mut ids = BTreeMap::new();
        let mut lines = vec!["flowchart TD".to_owned()];
        for (id, name) in names.enumerate() {
            ids.insert(name, id);
            let mut label = String::new();
            for character in name.chars() {
                if character.is_alphanumeric() || matches!(character, ' ' | '_' | '-') {
                    label.push(character);
                } else {
                    label.push_str(&format!("#{};", u32::from(character)));
                }
            }
            lines.push(format!("  n{id}[\"{label}\"]"));
        }
        for (source, target) in &self.edges {
            if let (Some(from), Some(to)) = (ids.get(source.as_str()), ids.get(target.as_str())) {
                lines.push(format!("  n{from} --> n{to}"));
            }
        }
        for (id, (sources, target)) in self.joins.iter().enumerate() {
            lines.push(format!("  j{id}{{all}}"));
            for source in sources {
                if let Some(from) = ids.get(source.as_str()) {
                    lines.push(format!("  n{from} --> j{id}"));
                }
            }
            if let Some(to) = ids.get(target.as_str()) {
                lines.push(format!("  j{id} --> n{to}"));
            }
        }
        for (id, source) in self.conditional_sources.iter().enumerate() {
            if let Some(from) = ids.get(source.as_str()) {
                lines.push(format!("  n{from} -.-> r{id}{{route}}"));
            }
        }
        lines.join("\n")
    }
}

/// An immutable, concurrently reusable workflow.
pub struct CompiledStateGraph {
    channels: Option<BTreeSet<String>>,
    channel_schedule: Option<ChannelSchedule>,
    nodes: BTreeMap<String, Node>,
    edges: BTreeMap<String, BTreeSet<String>>,
    joins: Vec<Join>,
    routers: BTreeMap<String, Vec<Box<Router>>>,
    reducers: BTreeMap<String, Reducer>,
}

impl CompiledStateGraph {
    pub fn contains_node(&self, name: &str) -> bool {
        self.nodes.contains_key(name)
    }

    /// Invalidate cached results and outstanding admissions. Tasks already
    /// executing may finish, but their writes cannot refill a cleared cache.
    pub fn clear_node_cache(&self, name: &str) -> Result<(), StateError> {
        let node = self.nodes.get(name).ok_or_else(|| unknown_node(name))?;
        if let Some(cache) = &node.cache {
            cache.clear();
        }
        Ok(())
    }

    /// Describe the compiled graph. Conditional targets and Command/Send
    /// destinations are decided by application code at runtime.
    pub fn topology(&self) -> GraphTopology {
        GraphTopology {
            nodes: self.nodes.keys().cloned().collect(),
            edges: self
                .edges
                .iter()
                .flat_map(|(source, targets)| {
                    targets
                        .iter()
                        .map(move |target| (source.clone(), target.clone()))
                })
                .collect(),
            joins: self
                .joins
                .iter()
                .map(|join| (join.sources.iter().cloned().collect(), join.target.clone()))
                .collect(),
            conditional_sources: self.routers.keys().cloned().collect(),
        }
    }

    pub fn initial(&self, input: Value) -> Result<Frame, StateError> {
        self.restart(&Value::Object(Map::new()), &input)
    }

    /// Start a new invocation, merging its input into a prior thread state.
    pub fn restart(&self, current: &Value, input: &Value) -> Result<Frame, StateError> {
        let (state, mut next) = self.apply_updates(current, std::iter::once(input), false)?;
        self.static_edges(START, &mut next);
        for destination in self.route(START, &state, input)? {
            next.add(destination);
        }
        Ok(Frame {
            state,
            tasks: next.finish(),
            step: 0,
            joins: BTreeMap::new(),
        })
    }

    pub fn apply_input(&self, current: &Value, update: &Value) -> Result<Value, StateError> {
        Ok(self
            .apply_updates(current, std::iter::once(update), false)?
            .0)
    }

    /// Treat an update as a completed task, including its outgoing static,
    /// conditional, and waiting edges. The new frame supersedes the old
    /// schedule. Callers control checkpoint lineage and pending-write policy.
    pub(crate) fn update_as(
        &self,
        frame: &Frame,
        node: &str,
        update: Value,
    ) -> Result<Frame, StateError> {
        self.validate_frame(frame)?;
        if !self.contains_node(node) {
            return Err(unknown_node(node));
        }
        let mut output = NodeOutput::update(update);
        if self.routers.contains_key(node) {
            let local = self.apply_input(&frame.state, &output.update)?;
            output.goto = self.route(node, &local, &output.update)?;
        }
        let synthetic = Frame {
            state: frame.state.clone(),
            tasks: vec![ScheduledTask {
                node: node.to_owned(),
                input: None,
            }],
            step: frame.step,
            joins: frame.joins.clone(),
        };
        self.commit(&synthetic, &BTreeMap::from([(0, output)]))
    }

    pub fn validate_frame(&self, frame: &Frame) -> Result<(), StateError> {
        let state = require_object(&frame.state)?;
        if let Some(channels) = &self.channels {
            if let Some(key) = state.keys().find(|key| !channels.contains(*key)) {
                return Err(StateError::Graph(format!(
                    "checkpoint contains undeclared channel {key:?}"
                )));
            }
        }
        if let Some(schedule) = &self.channel_schedule {
            for (key, lifecycle) in &schedule.lifecycle {
                if matches!(lifecycle, ChannelLifecycle::Topic { .. }) {
                    if let Some(value) = state.get(key) {
                        if !value.as_array().is_some_and(|values| !values.is_empty()) {
                            return Err(StateError::Graph(format!(
                                "checkpoint topic {key:?} must hold a nonempty array"
                            )));
                        }
                    }
                }
            }
        }
        if frame.step == usize::MAX && !frame.tasks.is_empty() {
            return Err(StateError::Graph("superstep counter overflow".into()));
        }
        let mut previous_pull: Option<&str> = None;
        let mut has_send = false;
        for task in &frame.tasks {
            if !self.nodes.contains_key(&task.node) {
                return Err(unknown_node(&task.node));
            }
            if task.input.is_some() {
                has_send = true;
            } else {
                if has_send || previous_pull.is_some_and(|prev| prev >= task.node.as_str()) {
                    return Err(StateError::Graph("invalid checkpoint task order".into()));
                }
                previous_pull = Some(&task.node);
            }
        }
        for (id, seen) in &frame.joins {
            let join = self.joins.get(*id).ok_or_else(|| {
                StateError::Graph(format!("checkpoint references unknown join {id}"))
            })?;
            if seen.is_empty() || !seen.is_subset(&join.sources) || *seen == join.sources {
                return Err(StateError::Graph(format!(
                    "invalid checkpoint signals for join {id}"
                )));
            }
        }
        Ok(())
    }

    /// Poll at most `concurrency` node futures at once. Yields results in
    /// completion order so each can be journaled before the barrier. Skipped
    /// slots already have durable successful results.
    pub(crate) fn tasks<'a, C>(
        &'a self,
        frame: &'a Frame,
        skip: &BTreeSet<usize>,
        concurrency: NonZeroUsize,
        context: C,
    ) -> BoxStream<'a, (usize, Result<NodeOutput, NodeError>)>
    where
        C: Fn(usize, &ScheduledTask, usize) -> NodeContext + Send + Sync + 'a,
    {
        let context = Arc::new(context);
        let skip = skip.clone();
        let active = frame
            .tasks
            .iter()
            .enumerate()
            .filter(move |(slot, _)| !skip.contains(slot));
        stream::iter(active)
            .map(move |(slot, task)| {
                let context = Arc::clone(&context);
                async move {
                    let result = self
                        .execute_task(frame, task, |attempt| context(slot, task, attempt))
                        .await;
                    (slot, result)
                }
            })
            .buffer_unordered(concurrency.get())
            .boxed()
    }

    async fn execute_task<C>(
        &self,
        frame: &Frame,
        task: &ScheduledTask,
        context: C,
    ) -> Result<NodeOutput, NodeError>
    where
        C: Fn(usize) -> NodeContext,
    {
        let node = self
            .nodes
            .get(&task.node)
            .ok_or_else(|| NodeError::from(format!("unknown node {:?}", task.node)))?;
        let policy = &node.policy;
        let input = task.input.as_ref().unwrap_or(&frame.state);
        let mut backoff = policy.initial_backoff;
        let mut attempt = 1;
        let mut admission = None;
        loop {
            let ctx = context(attempt);
            if attempt == 1 {
                if let Some(cache) = &node.cache {
                    let extra_state = task.input.is_some().then_some(&frame.state);
                    match cache.lookup(input, extra_state, &ctx) {
                        cache::Lookup::Bypass => {}
                        cache::Lookup::Hit(output) => {
                            ctx.cached().await;
                            return Ok((*output).clone());
                        }
                        cache::Lookup::Miss(ticket) => admission = Some((cache, ticket)),
                    }
                }
            }
            ctx.started().await;
            let future = (node.handler)(input.clone(), ctx);
            let result = match policy.timeout {
                Some(timeout) => tokio::time::timeout(timeout, future)
                    .await
                    .unwrap_or(Err(NodeError::Timeout)),
                None => future.await,
            };
            match result {
                Ok(mut output) => {
                    if !output.update.is_null() {
                        require_object(&output.update)
                            .map_err(|err| NodeError::from(err.to_string()))?;
                    }
                    if self.routers.contains_key(&task.node) {
                        let view = self
                            .apply_input(&frame.state, &output.update)
                            .map_err(|err| NodeError::from(err.to_string()))?;
                        let routed = self
                            .route(&task.node, &view, &output.update)
                            .map_err(|err| NodeError::from(err.to_string()))?;
                        output.goto.extend(routed);
                    }
                    for destination in &output.goto {
                        self.validate_destination(destination)
                            .map_err(|err| NodeError::from(err.to_string()))?;
                    }
                    if let Some((cache, ticket)) = admission {
                        cache.store(ticket, &output);
                    }
                    return Ok(output);
                }
                Err(NodeError::Retryable(_) | NodeError::Timeout)
                    if attempt < policy.max_attempts =>
                {
                    if !backoff.is_zero() {
                        tokio::time::sleep(backoff).await;
                    }
                    backoff = backoff.saturating_mul(2).min(policy.max_backoff);
                    attempt += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Merge the writes of exactly one complete superstep. The input frame
    /// remains unchanged on conflicts, invalid routes, or reducer failure.
    pub fn commit(
        &self,
        frame: &Frame,
        outputs: &BTreeMap<usize, NodeOutput>,
    ) -> Result<Frame, StateError> {
        self.validate_frame(frame)?;
        if frame.tasks.is_empty() {
            return Err(StateError::Graph("cannot commit a terminal frame".into()));
        }
        if outputs.len() != frame.tasks.len() || outputs.keys().copied().ne(0..frame.tasks.len()) {
            return Err(StateError::Graph(
                "superstep output slots do not match its scheduled tasks".into(),
            ));
        }
        // Frames produced by the scheduler store pull tasks by name, followed
        // by send tasks in emission order. Neither completion timing nor a
        // partial checkpoint changes this order.
        let (state, mut next) =
            self.apply_updates(&frame.state, outputs.values().map(|out| &out.update), true)?;
        let mut completed = BTreeSet::new();
        for (task, output) in frame.tasks.iter().zip(outputs.values()) {
            completed.insert(task.node.as_str());
            self.static_edges(&task.node, &mut next);
            for destination in &output.goto {
                self.validate_destination(destination)?;
                next.add(destination.clone());
            }
        }
        let mut joins = frame.joins.clone();
        for (id, join) in self.joins.iter().enumerate() {
            if join.target == END {
                continue;
            }
            for source in &join.sources {
                if completed.contains(source.as_str()) {
                    joins.entry(id).or_default().insert(source.clone());
                }
            }
            if joins.get(&id) == Some(&join.sources) {
                joins.remove(&id);
                next.pull.insert(join.target.clone());
            }
        }
        Ok(Frame {
            state,
            step: frame.step + 1,
            tasks: next.finish(),
            joins,
        })
    }

    fn apply_updates<'a>(
        &self,
        current: &Value,
        updates: impl Iterator<Item = &'a Value>,
        advance: bool,
    ) -> Result<(Value, NextTasks), StateError> {
        let mut state = require_object(current)?.clone();
        let mut next = NextTasks::default();
        if let Some(channels) = &self.channels {
            state.retain(|key, _| channels.contains(key));
        }
        for (key, reducer) in &self.reducers {
            if !state.contains_key(key) {
                state.insert(key.clone(), reducer.identity.clone());
            }
        }
        if let Some(schedule) = self.channel_schedule.as_ref().filter(|_| advance) {
            for (key, lifecycle) in &schedule.lifecycle {
                if !matches!(lifecycle, ChannelLifecycle::Topic { accumulate: true }) {
                    state.remove(key);
                }
            }
        }
        let mut assigned = BTreeSet::new();
        let mut overwritten = BTreeSet::new();
        for update in updates {
            if update.is_null() {
                continue;
            }
            for (key, value) in require_object(update)? {
                if self
                    .channels
                    .as_ref()
                    .is_some_and(|channels| !channels.contains(key))
                {
                    continue;
                }
                let lifecycle = self
                    .channel_schedule
                    .as_ref()
                    .and_then(|schedule| schedule.lifecycle.get(key));
                if let Some(ChannelLifecycle::Topic { accumulate }) = lifecycle {
                    if !accumulate && assigned.insert(key) {
                        state.remove(key);
                    }
                    if !append_topic(&mut state, key, value)? {
                        continue;
                    }
                } else if let Some(reducer) = self.reducers.get(key) {
                    if let Some(replacement) = overwrite_value(value) {
                        if !overwritten.insert(key) {
                            return Err(StateError::ConcurrentUpdate(key.clone()));
                        }
                        state.insert(key.clone(), replacement.clone());
                    } else if !overwritten.contains(key) {
                        let previous = state.get(key).unwrap_or(&reducer.identity);
                        state.insert(key.clone(), (reducer.combine)(previous, value)?);
                    }
                } else {
                    if !assigned.insert(key)
                        && !matches!(
                            lifecycle,
                            Some(ChannelLifecycle::Ephemeral { guard: false })
                        )
                    {
                        return Err(StateError::ConcurrentUpdate(key.clone()));
                    }
                    state.insert(key.clone(), value.clone());
                }
                if let Some(subscribers) = self
                    .channel_schedule
                    .as_ref()
                    .and_then(|schedule| schedule.subscribers.get(key))
                {
                    next.pull.extend(subscribers.iter().cloned());
                }
            }
        }
        Ok((Value::Object(state), next))
    }

    fn route(
        &self,
        source: &str,
        view: &Value,
        raw: &Value,
    ) -> Result<Vec<Destination>, StateError> {
        let mut targets = Vec::new();
        if let Some(routers) = self.routers.get(source) {
            // A branch can consume transient details from the source's object
            // return. Declared channel values take precedence over raw writes.
            let extended;
            let view = if let (Some(channels), Some(patch)) = (&self.channels, raw.as_object()) {
                if patch.keys().any(|key| !channels.contains(key)) {
                    let mut values = require_object(view)?.clone();
                    for (key, value) in patch {
                        if !channels.contains(key) {
                            values.insert(key.clone(), value.clone());
                        }
                    }
                    extended = Value::Object(values);
                    &extended
                } else {
                    view
                }
            } else {
                view
            };
            for router in routers {
                for target in router(view)? {
                    self.validate_destination(&target)?;
                    targets.push(target);
                }
            }
        }
        Ok(targets)
    }

    fn static_edges(&self, source: &str, next: &mut NextTasks) {
        if let Some(edges) = self.edges.get(source) {
            next.pull.extend(
                edges
                    .iter()
                    .filter(|target| target.as_str() != END)
                    .cloned(),
            );
        }
    }

    fn validate_destination(&self, target: &Destination) -> Result<(), StateError> {
        match target {
            Destination::Node(name) if name == END => Ok(()),
            Destination::Node(name) | Destination::Send { node: name, .. } => {
                if self.nodes.contains_key(name) {
                    Ok(())
                } else {
                    Err(unknown_node(name))
                }
            }
        }
    }
}

fn require_object(state: &Value) -> Result<&Map<String, Value>, StateError> {
    state
        .as_object()
        .ok_or_else(|| StateError::Graph("expected a JSON state object".into()))
}

fn append_topic(
    state: &mut Map<String, Value>,
    key: &str,
    update: &Value,
) -> Result<bool, StateError> {
    let values = match update {
        Value::Array(list) => list.as_slice(),
        item => std::slice::from_ref(item),
    };
    if values.is_empty() {
        return Ok(false);
    }
    let topic = state
        .entry(key.to_owned())
        .or_insert_with(|| Value::Array(Vec::new()));
    topic
        .as_array_mut()
        .ok_or_else(|| StateError::Graph(format!("topic {key:?} must hold an array")))?
        .extend_from_slice(values);
    Ok(true)
}

fn overwrite_value(value: &Value) -> Option<&Value> {
    let object = value.as_object()?;
    if object.len() == 1 {
        object.get("__overwrite__")
    } else if object.get("type").and_then(Value::as_str) == Some("__overwrite__") {
        object.get("value")
    } else {
        None
    }
}

#[derive(Default)]
struct NextTasks {
    pull: BTreeSet<String>,
    send: Vec<ScheduledTask>,
}

impl NextTasks {
    fn add(&mut self, target: Destination) {
        match target {
            Destination::Node(name) if name != END => {
                self.pull.insert(name);
            }
            Destination::Node(_) => {}
            Destination::Send { node, input } => self.send.push(ScheduledTask {
                node,
                input: Some(input),
            }),
        }
    }

    fn finish(self) -> Vec<ScheduledTask> {
        self.pull
            .into_iter()
            .map(|node| ScheduledTask { node, input: None })
            .chain(self.send)
            .collect()
    }
}
