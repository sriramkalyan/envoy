use super::context::Scope;
use super::stream::EventSink;
use super::{
    CompiledStateGraph, Frame, Interrupt, NodeContext, NodeError, NodeOutput, ScheduledTask,
    StateError, StreamItem, StreamMode,
};
use crate::checkpoint::{CheckpointKey, CheckpointStore, Snapshot, StoreError, MAX_HISTORY_PAGE};
use crate::memory::MemoryStore;
use futures::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, Weak};
use tokio::sync::{mpsc, OwnedSemaphorePermit, Semaphore};

#[derive(Clone)]
pub struct RunConfig {
    /// Maximum supersteps per invocation (including a recovery invocation).
    pub recursion_limit: usize,
    pub max_concurrency: NonZeroUsize,
    pub max_tasks_per_step: NonZeroUsize,
    pub max_subgraph_depth: usize,
    /// Static breakpoints on the outer graph. "*" matches every node.
    pub interrupt_before: BTreeSet<String>,
    pub interrupt_after: BTreeSet<String>,
    /// Supplied anew on invoke/resume and deliberately excluded from storage.
    pub context: Value,
    pub memory: Option<Arc<dyn MemoryStore>>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            recursion_limit: 128,
            max_concurrency: NonZeroUsize::new(16).unwrap(),
            max_tasks_per_step: NonZeroUsize::new(4096).unwrap(),
            max_subgraph_depth: 32,
            interrupt_before: BTreeSet::new(),
            interrupt_after: BTreeSet::new(),
            context: Value::Null,
            memory: None,
        }
    }
}

#[derive(Clone, Debug)]
pub enum RunInput {
    Input(Value),
    Resume(BTreeMap<String, Value>),
    Recover,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunStatus {
    Running,
    Interrupted,
    Failed,
    Complete,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Breakpoint {
    Before(Vec<String>),
    After(Vec<String>),
}

fn matches_breakpoint(nodes: &[ScheduledTask], names: &BTreeSet<String>) -> Vec<String> {
    if names.is_empty() {
        return vec![];
    }
    nodes
        .iter()
        .map(|t| &t.node)
        .filter(|n| names.contains(*n) || names.contains("*"))
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StateSnapshot {
    pub version: u64,
    pub step: usize,
    pub status: RunStatus,
    pub state: Value,
    pub next: Vec<String>,
    pub interrupts: Vec<Interrupt>,
    pub breakpoint: Option<Breakpoint>,
    pub errors: Vec<String>,
}

/// The frame is the last committed barrier. All other fields describe
/// in-flight work and may be restored without applying a partial state update.
#[derive(Serialize, Deserialize)]
struct Journal {
    format: u32,
    generation: u64,
    frame: Frame,
    done: BTreeMap<usize, NodeOutput>,
    waiting: BTreeMap<usize, Vec<Interrupt>>,
    answers: BTreeMap<usize, BTreeMap<String, Value>>,
    failures: BTreeMap<usize, String>,
    barrier_failure: Option<String>,
    #[serde(default)]
    breakpoint: Option<Breakpoint>,
    #[serde(default)]
    before_checked: bool,
}

impl Journal {
    fn fresh(generation: u64, frame: Frame) -> Self {
        Self {
            format: 1,
            generation,
            frame,
            done: BTreeMap::new(),
            waiting: BTreeMap::new(),
            answers: BTreeMap::new(),
            failures: BTreeMap::new(),
            barrier_failure: None,
            breakpoint: None,
            before_checked: false,
        }
    }

    fn status(&self) -> RunStatus {
        if self.barrier_failure.is_some() || !self.failures.is_empty() {
            RunStatus::Failed
        } else if !self.waiting.is_empty() || self.breakpoint.is_some() {
            RunStatus::Interrupted
        } else if self.frame.tasks.is_empty() {
            RunStatus::Complete
        } else {
            RunStatus::Running
        }
    }

    fn snapshot(&self, version: u64) -> StateSnapshot {
        StateSnapshot {
            version,
            step: self.frame.step,
            state: self.frame.state.clone(),
            status: self.status(),
            next: self
                .frame
                .tasks
                .iter()
                .enumerate()
                .filter(|(index, _)| !self.done.contains_key(index))
                .map(|(_, task)| task.node.clone())
                .collect(),
            interrupts: self.waiting.values().flatten().cloned().collect(),
            breakpoint: self.breakpoint.clone(),
            errors: self
                .failures
                .values()
                .chain(self.barrier_failure.iter())
                .cloned()
                .collect(),
        }
    }

    fn answer(&mut self, supplied: BTreeMap<String, Value>) -> Result<(), StateError> {
        if supplied.is_empty() {
            return Err(StateError::Resume(
                "supply at least one interrupt ID".into(),
            ));
        }
        let owners: BTreeMap<_, _> = self
            .waiting
            .iter()
            .flat_map(|(&slot, interrupts)| interrupts.iter().map(move |i| (i.id.clone(), slot)))
            .collect();
        // Validate the entire command before consuming any answers.
        for id in supplied.keys() {
            if !owners.contains_key(id) {
                return Err(StateError::Resume(format!(
                    "unknown or already answered ID {id}"
                )));
            }
        }
        for (id, value) in supplied {
            let slot = owners[&id];
            self.answers.entry(slot).or_default().insert(id, value);
            // Reenter the owner once. It will surface any unanswered child IDs.
            self.waiting.remove(&slot);
        }
        Ok(())
    }
}

type Gates = Arc<Mutex<HashMap<CheckpointKey, Weak<Semaphore>>>>;

fn valid_interrupt_ids<'a>(
    mut waiting: impl Iterator<Item = &'a Interrupt>,
    answers: &BTreeMap<usize, BTreeMap<String, Value>>,
) -> bool {
    let mut ids: BTreeSet<&str> = answers
        .values()
        .flat_map(|map| map.keys().map(String::as_str))
        .collect();
    waiting.all(|i| !i.id.is_empty() && ids.insert(i.id.as_str()))
}

/// A compiled graph and a checkpoint backend. Use a versioned workflow name
/// when changing task ordering, channel semantics, or the persisted state schema.
#[derive(Clone)]
pub struct StateRuntime {
    graph: Arc<CompiledStateGraph>,
    store: Arc<dyn CheckpointStore>,
    pub(super) workflow: String,
    namespace: String,
    gates: Gates,
}

impl StateRuntime {
    pub fn new(
        graph: CompiledStateGraph,
        store: Arc<dyn CheckpointStore>,
        workflow: impl Into<String>,
    ) -> Self {
        Self {
            graph: Arc::new(graph),
            store,
            workflow: workflow.into(),
            namespace: String::new(),
            gates: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn graph(&self) -> &CompiledStateGraph {
        &self.graph
    }

    pub(super) fn with_store(&self, store: Arc<dyn CheckpointStore>) -> Self {
        Self {
            store,
            ..self.clone()
        }
    }

    fn key(&self, thread: &str) -> CheckpointKey {
        CheckpointKey::new(&self.workflow, thread, &self.namespace)
    }

    fn enter(&self, key: &CheckpointKey) -> Result<OwnedSemaphorePermit, StateError> {
        let mut gates = self.gates.lock().unwrap_or_else(|e| e.into_inner());
        gates.retain(|_, gate| gate.strong_count() != 0);
        let gate = match gates.get(key).and_then(Weak::upgrade) {
            Some(gate) => gate,
            None => {
                let gate = Arc::new(Semaphore::new(1));
                gates.insert(key.clone(), Arc::downgrade(&gate));
                gate
            }
        };
        gate.try_acquire_owned().map_err(|_| StateError::Busy)
    }

    fn decode(&self, bytes: &[u8]) -> Result<Journal, StateError> {
        let journal: Journal =
            serde_json::from_slice(bytes).map_err(|err| StateError::Checkpoint(err.to_string()))?;
        let slots = journal.frame.tasks.len();
        if journal.format != 1
            || journal.generation == 0
            || journal
                .done
                .keys()
                .chain(journal.waiting.keys())
                .chain(journal.answers.keys())
                .chain(journal.failures.keys())
                .any(|slot| *slot >= slots)
            || journal.done.keys().any(|slot| {
                journal.waiting.contains_key(slot) || journal.failures.contains_key(slot)
            })
            || journal.waiting.values().any(Vec::is_empty)
            || journal
                .waiting
                .keys()
                .any(|slot| journal.failures.contains_key(slot))
            || !valid_interrupt_ids(journal.waiting.values().flatten(), &journal.answers)
        {
            return Err(StateError::Checkpoint(
                "invalid journal version or task slots".into(),
            ));
        }
        self.graph.validate_frame(&journal.frame)?;
        Ok(journal)
    }

    async fn persist(
        &self,
        key: &CheckpointKey,
        version: &mut Option<u64>,
        journal: &Journal,
    ) -> Result<u64, StateError> {
        let bytes =
            serde_json::to_vec(journal).map_err(|e| StateError::Checkpoint(e.to_string()))?;
        let next = self.store.append(key, *version, bytes).await?;
        *version = Some(next);
        Ok(next)
    }

    pub(super) async fn read_scope(
        &self,
        key: &CheckpointKey,
    ) -> Result<Option<StateSnapshot>, StateError> {
        self.store
            .latest(key)
            .await?
            .map(|s| Ok(self.decode(&s.bytes)?.snapshot(s.version)))
            .transpose()
    }

    pub async fn get_state(&self, thread: &str) -> Result<Option<StateSnapshot>, StateError> {
        self.read_scope(&self.key(thread)).await
    }

    /// Inspect a nested invocation using the namespace in its stream events.
    pub async fn get_state_in_namespace(
        &self,
        thread: &str,
        namespace: &str,
    ) -> Result<Option<StateSnapshot>, StateError> {
        self.read_scope(&CheckpointKey::new(&self.workflow, thread, namespace))
            .await
    }

    pub async fn get_state_at(
        &self,
        thread: &str,
        version: u64,
    ) -> Result<Option<StateSnapshot>, StateError> {
        self.store
            .get(&self.key(thread), version)
            .await?
            .map(|s| Ok(self.decode(&s.bytes)?.snapshot(s.version)))
            .transpose()
    }

    /// Return the newest revision of each superstep, newest first. Paginate
    /// with the final returned version as the exclusive cursor.
    pub async fn history(
        &self,
        thread: &str,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<StateSnapshot>, StateError> {
        let limit = limit.min(MAX_HISTORY_PAGE);
        let key = self.key(thread);
        let mut out = Vec::new();
        let mut cursor = before;
        let mut previous = None;
        if let Some(v) = before {
            if let Some(snapshot) = self.store.get(&key, v).await? {
                let journal = self.decode(&snapshot.bytes)?;
                previous = Some((journal.generation, journal.frame.step));
            }
        }
        while out.len() < limit {
            let batch = self.store.history(&key, cursor, 32).await?;
            if batch.is_empty() {
                break;
            }
            for s in batch {
                cursor = Some(s.version);
                let journal = self.decode(&s.bytes)?;
                let identity = Some((journal.generation, journal.frame.step));
                if previous != identity {
                    out.push(journal.snapshot(s.version));
                    previous = identity;
                    if out.len() == limit {
                        break;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Fork at the beginning of the selected superstep into an unused thread.
    /// Its tasks execute with new IDs. The source thread is unchanged.
    pub async fn fork(
        &self,
        source: &str,
        version: u64,
        target: &str,
        update: Option<Value>,
    ) -> Result<StateSnapshot, StateError> {
        let key = self.key(target);
        let _permit = self.enter(&key)?;
        let saved = self
            .store
            .get(&self.key(source), version)
            .await?
            .ok_or(StateError::NotFound)?;
        let mut frame = self.decode(&saved.bytes)?.frame;
        if let Some(patch) = update {
            frame.state = self.graph.apply_input(&frame.state, &patch)?;
        }
        let journal = Journal::fresh(1, frame);
        let version = self.persist(&key, &mut None, &journal).await?;
        Ok(journal.snapshot(version))
    }

    /// Apply a manual write as a named node and schedule its successors.
    /// The caller must address the current revision. Uncommitted siblings
    /// must first be recovered or forked so their writes cannot be lost.
    pub async fn update_state_as(
        &self,
        thread: &str,
        expected: u64,
        node: &str,
        patch: Value,
    ) -> Result<StateSnapshot, StateError> {
        let key = self.key(thread);
        let _permit = self.enter(&key)?;
        let saved = self.store.latest(&key).await?.ok_or(StateError::NotFound)?;
        if saved.version != expected {
            return Err(StoreError::Conflict {
                expected: Some(expected),
                actual: Some(saved.version),
            }
            .into());
        }
        let mut journal = self.decode(&saved.bytes)?;
        if !journal.done.is_empty()
            || !journal.waiting.is_empty()
            || !journal.answers.is_empty()
            || !journal.failures.is_empty()
            || journal.barrier_failure.is_some()
        {
            return Err(StateError::Unfinished);
        }
        journal = Journal::fresh(
            journal.generation,
            self.graph.update_as(&journal.frame, node, patch)?,
        );
        let version = self.persist(&key, &mut Some(expected), &journal).await?;
        Ok(journal.snapshot(version))
    }

    pub async fn invoke(&self, thread: &str, input: Value) -> Result<StateSnapshot, StateError> {
        self.run(thread, RunInput::Input(input), RunConfig::default())
            .await
    }

    /// Run independent thread commands with bounded concurrency. Results
    /// retain submission order and each carries its own error.
    pub async fn batch(
        &self,
        commands: Vec<(String, RunInput)>,
        config: RunConfig,
        concurrency: NonZeroUsize,
    ) -> Vec<Result<StateSnapshot, StateError>> {
        futures::stream::iter(commands)
            .map(|(thread, input)| {
                let config = config.clone();
                async move { self.run(&thread, input, config).await }
            })
            .buffered(concurrency.get())
            .collect()
            .await
    }

    pub async fn resume(
        &self,
        thread: &str,
        answers: BTreeMap<String, Value>,
    ) -> Result<StateSnapshot, StateError> {
        self.run(thread, RunInput::Resume(answers), RunConfig::default())
            .await
    }

    pub async fn recover(&self, thread: &str) -> Result<StateSnapshot, StateError> {
        self.run(thread, RunInput::Recover, RunConfig::default())
            .await
    }

    fn scope(&self, thread: &str, config: RunConfig, sink: Option<EventSink>) -> Arc<Scope> {
        Arc::new(Scope {
            key: self.key(thread),
            checkpoints: self.store.clone(),
            config,
            sink,
            depth: 0,
        })
    }

    pub async fn run(
        &self,
        thread: &str,
        input: RunInput,
        config: RunConfig,
    ) -> Result<StateSnapshot, StateError> {
        self.run_scope(self.scope(thread, config, None), input)
            .await
    }

    /// A bounded stream drives execution when polled. Dropping it drops the
    /// run future. A later recovery continues from the latest persisted writes.
    pub fn stream(
        &self,
        thread: &str,
        input: RunInput,
        config: RunConfig,
        modes: impl IntoIterator<Item = StreamMode>,
        capacity: NonZeroUsize,
    ) -> impl Stream<Item = Result<StreamItem, StateError>> + Send + '_ {
        let (sender, mut receiver) = mpsc::channel(capacity.get());
        let sink = EventSink {
            sender,
            modes: Arc::new(modes.into_iter().collect()),
        };
        let scope = self.scope(thread, config, Some(sink));
        async_stream::try_stream! {
            let run = self.run_scope(scope, input);
            futures::pin_mut!(run);
            let result = loop {
                let event = tokio::select! {
                    biased;
                    event = receiver.recv() => event,
                    result = &mut run => break result,
                };
                match event {
                    Some(event) => yield StreamItem::Event(event),
                    None => break run.as_mut().await,
                }
            };
            while let Ok(event) = receiver.try_recv() {
                yield StreamItem::Event(event);
            }
            yield StreamItem::Outcome(result?);
        }
    }

    pub(super) async fn run_scope(
        &self,
        scope: Arc<Scope>,
        input: RunInput,
    ) -> Result<StateSnapshot, StateError> {
        let _permit = self.enter(&scope.key)?;
        for name in scope
            .config
            .interrupt_before
            .iter()
            .chain(&scope.config.interrupt_after)
        {
            if name != "*" && !self.graph.contains_node(name) {
                return Err(StateError::Graph(format!(
                    "breakpoint references unknown node {name:?}"
                )));
            }
        }
        let saved = self.store.latest(&scope.key).await?;
        let mut version = saved.as_ref().map(|s| s.version);
        let prior = saved.map(|s: Snapshot| self.decode(&s.bytes)).transpose()?;
        let (mut journal, write) = match input {
            RunInput::Input(input) => {
                let frame = match prior {
                    Some(previous) if previous.status() == RunStatus::Complete => {
                        self.graph.restart(&previous.frame.state, &input)?
                    }
                    Some(_) => return Err(StateError::Unfinished),
                    None => self.graph.initial(input)?,
                };
                let generation = version
                    .unwrap_or(0)
                    .checked_add(1)
                    .ok_or_else(|| StateError::Checkpoint("generation exhausted".into()))?;
                (Journal::fresh(generation, frame), true)
            }
            RunInput::Resume(answers) => {
                let mut journal = prior.ok_or(StateError::NotFound)?;
                journal.answer(answers)?;
                (journal, true)
            }
            RunInput::Recover => {
                let mut journal = prior.ok_or(StateError::NotFound)?;
                let released = journal.breakpoint.take().is_some();
                (journal, released)
            }
        };
        if write {
            self.persist(&scope.key, &mut version, &journal).await?;
        }
        let start_step = journal.frame.step;
        let mut head = version.ok_or(StateError::NotFound)?;
        emit_barrier(&scope, &journal, head).await;
        while !journal.frame.tasks.is_empty() {
            if journal.frame.tasks.len() > scope.config.max_tasks_per_step.get() {
                return Err(StateError::TaskLimit(scope.config.max_tasks_per_step.get()));
            }
            if !journal.before_checked {
                let hits = matches_breakpoint(&journal.frame.tasks, &scope.config.interrupt_before);
                journal.before_checked = true;
                if !hits.is_empty() {
                    journal.breakpoint = Some(Breakpoint::Before(hits));
                    head = self.persist(&scope.key, &mut version, &journal).await?;
                    emit_barrier(&scope, &journal, head).await;
                    return Ok(journal.snapshot(head));
                }
            }
            if journal.frame.step - start_step >= scope.config.recursion_limit {
                return Err(StateError::Recursion(scope.config.recursion_limit));
            }
            let skip: BTreeSet<_> = journal
                .done
                .keys()
                .chain(journal.waiting.keys())
                .copied()
                .collect();
            let answers = &journal.answers;
            let step = journal.frame.step;
            let generation = journal.generation;
            let snapshot = Arc::new(journal.frame.state.clone());
            let mut pending = self.graph.tasks(
                &journal.frame,
                &skip,
                scope.config.max_concurrency,
                |slot, task: &ScheduledTask, attempt| {
                    NodeContext::new(
                        scope.clone(),
                        snapshot.clone(),
                        scope.task_id(generation, step, slot),
                        task.node.clone(),
                        step,
                        attempt,
                        answers.get(&slot).cloned().unwrap_or_default(),
                    )
                },
            );
            while let Some((slot, result)) = pending.next().await {
                let node = &journal.frame.tasks[slot].node;
                let task_id = scope.task_id(generation, step, slot);
                journal.failures.remove(&slot);
                let result = match result {
                    Err(NodeError::Interrupt(i)) => Err(NodeError::SubgraphInterrupts(vec![i])),
                    other => other,
                };
                let event = match result {
                    Ok(output) => {
                        journal.done.insert(slot, output);
                        "finish"
                    }
                    Err(NodeError::SubgraphInterrupts(interrupts)) => {
                        let all = journal.waiting.values().flatten().chain(&interrupts);
                        if interrupts.is_empty() || !valid_interrupt_ids(all, answers) {
                            journal
                                .failures
                                .insert(slot, "empty, duplicate or answered interrupt ID".into());
                            "error"
                        } else {
                            journal.waiting.insert(slot, interrupts);
                            "interrupt"
                        }
                    }
                    Err(error) => {
                        journal.failures.insert(slot, error.to_string());
                        "error"
                    }
                };
                head = self.persist(&scope.key, &mut version, &journal).await?;
                let task = Some((node.as_str(), task_id.as_str()));
                scope.emit(StreamMode::Tasks, step, task, || {
                    json!({"event":event,"error":journal.failures.get(&slot),"interrupts":journal.waiting.get(&slot)})
                }).await;
                if let Some(out) = journal.done.get(&slot) {
                    scope
                        .emit(
                            StreamMode::Updates,
                            step,
                            task,
                            || json!({(node):out.update}),
                        )
                        .await;
                } else if let Some(interrupts) = journal.waiting.get(&slot) {
                    scope
                        .emit(
                            StreamMode::Updates,
                            step,
                            task,
                            || json!({"__interrupt__":interrupts}),
                        )
                        .await;
                }
            }
            drop(pending);
            if let Some((&slot, reason)) = journal.failures.first_key_value() {
                return Err(StateError::Node {
                    node: journal.frame.tasks[slot].node.clone(),
                    reason: reason.clone(),
                });
            }
            if !journal.waiting.is_empty() {
                return Ok(journal.snapshot(head));
            }
            let next = match self.graph.commit(&journal.frame, &journal.done) {
                Ok(next) => next,
                Err(error) => {
                    journal.barrier_failure = Some(error.to_string());
                    self.persist(&scope.key, &mut version, &journal).await?;
                    return Err(error);
                }
            };
            let hits = matches_breakpoint(&journal.frame.tasks, &scope.config.interrupt_after);
            journal = Journal::fresh(generation, next);
            if !hits.is_empty() {
                journal.breakpoint = Some(Breakpoint::After(hits));
            }
            head = self.persist(&scope.key, &mut version, &journal).await?;
            emit_barrier(&scope, &journal, head).await;
            if journal.breakpoint.is_some() {
                return Ok(journal.snapshot(head));
            }
        }
        Ok(journal.snapshot(head))
    }
}

async fn emit_barrier(scope: &Scope, journal: &Journal, version: u64) {
    scope
        .emit(StreamMode::Values, journal.frame.step, None, || {
            journal.frame.state.clone()
        })
        .await;
    scope
        .emit(StreamMode::Checkpoints, journal.frame.step, None, || {
            json!(journal.snapshot(version))
        })
        .await;
}
