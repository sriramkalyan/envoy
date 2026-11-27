use super::stream::EventSink;
use super::{RunConfig, RunInput, RunStatus, StateError, StateRuntime, StreamEvent, StreamMode};
use crate::checkpoint::{CheckpointKey, CheckpointStore, StoreError};
use crate::memory::MemoryStore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use thiserror::Error;
use uuid::Uuid;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Interrupt {
    pub id: String,
    pub value: Value,
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum NodeError {
    #[error("{0}")]
    Failure(String),
    #[error("{0}")]
    Retryable(String),
    #[error("node attempt timed out")]
    Timeout,
    #[error("interrupt {0:?}")]
    Interrupt(Interrupt),
    #[error("subgraph interrupted")]
    SubgraphInterrupts(Vec<Interrupt>),
    #[error(transparent)]
    Runtime(#[from] StateError),
}

impl From<String> for NodeError {
    fn from(message: String) -> Self {
        Self::Failure(message)
    }
}

impl From<&str> for NodeError {
    fn from(message: &str) -> Self {
        Self::Failure(message.to_owned())
    }
}

pub(super) fn stable_id(parts: Value) -> String {
    Uuid::new_v5(&Uuid::NAMESPACE_OID, parts.to_string().as_bytes()).to_string()
}

pub(super) struct Scope {
    pub key: CheckpointKey,
    pub config: RunConfig,
    pub checkpoints: Arc<dyn CheckpointStore>,
    pub sink: Option<EventSink>,
    pub depth: usize,
}

impl Scope {
    pub async fn emit(
        &self,
        mode: StreamMode,
        step: usize,
        task: Option<(&str, &str)>,
        data: impl FnOnce() -> Value,
    ) {
        if let Some(sink) = &self.sink {
            sink.send(mode, || StreamEvent {
                mode,
                workflow: self.key.workflow.clone(),
                thread_id: self.key.thread_id.clone(),
                namespace: self.key.namespace.clone(),
                step,
                node: task.map(|(node, _)| node.to_owned()),
                task_id: task.map(|(_, id)| id.to_owned()),
                data: data(),
            })
            .await;
        }
    }

    pub fn task_id(&self, generation: u64, step: usize, slot: usize) -> String {
        stable_id(json!([
            self.key.workflow,
            self.key.thread_id,
            self.key.namespace,
            generation,
            step,
            slot
        ]))
    }
}

/// Execution-scoped context passed to a node on every attempt. The task ID
/// stays stable across retries and recovery and can be used for idempotency.
pub struct NodeContext {
    scope: Arc<Scope>,
    snapshot: Arc<Value>,
    pub task_id: String,
    pub node: String,
    pub step: usize,
    pub attempt: usize,
    answers: BTreeMap<String, Value>,
    interrupt_index: usize,
    call_index: usize,
}

impl NodeContext {
    pub(super) fn new(
        scope: Arc<Scope>,
        snapshot: Arc<Value>,
        task_id: String,
        node: String,
        step: usize,
        attempt: usize,
        answers: BTreeMap<String, Value>,
    ) -> Self {
        Self {
            scope,
            snapshot,
            task_id,
            node,
            step,
            attempt,
            answers,
            interrupt_index: 0,
            call_index: 0,
        }
    }

    pub fn thread_id(&self) -> &str {
        &self.scope.key.thread_id
    }

    /// Full committed state for this superstep, including in Send-dispatched
    /// tasks whose ordinary input is a custom argument.
    pub fn state(&self) -> &Value {
        &self.snapshot
    }

    pub fn context(&self) -> &Value {
        &self.scope.config.context
    }

    pub(crate) fn is_replaying(&self) -> bool {
        !self.answers.is_empty()
    }

    pub fn store(&self) -> Option<&dyn MemoryStore> {
        self.scope.config.memory.as_deref()
    }

    pub(crate) async fn started(&self) {
        self.emit(
            StreamMode::Tasks,
            || json!({"event":"start","attempt":self.attempt}),
        )
        .await;
    }

    pub(crate) async fn cached(&self) {
        self.emit(StreamMode::Tasks, || json!({"event":"cache_hit"}))
            .await;
    }

    async fn emit(&self, mode: StreamMode, data: impl FnOnce() -> Value) {
        self.scope
            .emit(mode, self.step, Some((&self.node, &self.task_id)), data)
            .await;
    }

    /// Emit caller-defined progress or a model message chunk with backpressure.
    pub async fn write_custom(&self, value: Value) {
        self.emit(StreamMode::Custom, || value).await;
    }

    pub async fn write_message(&self, chunk: Value, metadata: Value) {
        self.emit(StreamMode::Messages, || json!([chunk, metadata]))
            .await;
    }

    /// Suspend the task, or return its supplied answer on replay. Call interrupt
    /// in a deterministic order and propagate the error with the question mark.
    pub fn interrupt(&mut self, prompt: Value) -> Result<Value, NodeError> {
        let id = stable_id(json!([self.task_id, "interrupt", self.interrupt_index]));
        self.interrupt_index += 1;
        match self.answers.get(&id) {
            Some(answer) => Ok(answer.clone()),
            None => Err(NodeError::Interrupt(Interrupt { id, value: prompt })),
        }
    }

    fn next_call(&mut self, kind: &str) -> String {
        let id = stable_id(json!([self.task_id, kind, self.call_index]));
        self.call_index += 1;
        id
    }

    /// Persist the successful result of a named operation before continuing the
    /// node. On replay, load its result. Supply the stable operation ID to
    /// external services to cover a crash between their effect and our write.
    pub async fn task<F, Fut>(
        &mut self,
        name: &str,
        input: Value,
        operation: F,
    ) -> Result<Value, NodeError>
    where
        F: FnOnce(String, Value) -> Fut,
        Fut: Future<Output = Result<Value, NodeError>>,
    {
        #[derive(Serialize, Deserialize)]
        struct SavedTask {
            format: u32,
            name: String,
            input: Value,
            output: Value,
        }
        let id = self.next_call("task");
        let mut key = self.scope.key.clone();
        key.namespace = format!("task/{id}");
        let store = &self.scope.checkpoints;
        if let Some(saved) = store.latest(&key).await.map_err(StateError::from)? {
            let record: SavedTask = serde_json::from_slice(&saved.bytes)
                .map_err(|err| StateError::Checkpoint(err.to_string()))?;
            if record.format != 1 || record.name != name || record.input != input {
                return Err(NodeError::Failure(format!(
                    "task replay mismatch at {name:?}"
                )));
            }
            return Ok(record.output);
        }
        let output = operation(id, input.clone()).await?;
        let record = SavedTask {
            format: 1,
            name: name.into(),
            input,
            output,
        };
        let bytes =
            serde_json::to_vec(&record).map_err(|err| StateError::Checkpoint(err.to_string()))?;
        store
            .append(&key, None, bytes)
            .await
            .map_err(StateError::from)?;
        Ok(record.output)
    }

    /// Bind a child call before it can execute. Its address belongs to the
    /// parent, so changing to a different child workflow also hits this check.
    async fn bind_subgraph(
        &self,
        call_id: &str,
        child: &CheckpointKey,
        input: &Value,
    ) -> Result<(), NodeError> {
        #[derive(Serialize)]
        struct Binding<'a> {
            format: u32,
            workflow: &'a str,
            input: &'a Value,
        }

        #[derive(Deserialize)]
        struct Saved {
            format: u32,
            workflow: String,
            input: Value,
        }

        let mut key = self.scope.key.clone();
        key.namespace = format!("subgraph-call/{call_id}");
        let store = &self.scope.checkpoints;
        let saved = match store.latest(&key).await.map_err(StateError::from)? {
            Some(record) => record,
            None => {
                let bytes = serde_json::to_vec(&Binding {
                    format: 1,
                    workflow: &child.workflow,
                    input,
                })
                .map_err(|err| StateError::Checkpoint(err.to_string()))?;
                match store.append(&key, None, bytes).await {
                    Ok(_) => return Ok(()),
                    Err(StoreError::Conflict { .. }) => store
                        .latest(&key)
                        .await
                        .map_err(StateError::from)?
                        .ok_or_else(|| {
                            StateError::Checkpoint("missing child call binding".into())
                        })?,
                    Err(err) => return Err(StateError::from(err).into()),
                }
            }
        };
        let saved: Saved = serde_json::from_slice(&saved.bytes)
            .map_err(|err| StateError::Checkpoint(err.to_string()))?;
        if saved.format != 1 || saved.workflow != child.workflow || saved.input != *input {
            return Err(NodeError::from(
                "subgraph replay mismatch in child workflow or input",
            ));
        }
        Ok(())
    }

    /// Invoke a durable child. Its namespace, checkpoints and interrupts survive
    /// a parent restart. Reusing a call with different input or a different
    /// child workflow returns an error before executing the child. Include
    /// values that determine its output in the input. Runtime context can change
    /// on resume and is excluded from this binding.
    pub async fn subgraph(
        &mut self,
        runtime: &StateRuntime,
        input: Value,
    ) -> Result<Value, NodeError> {
        if self.scope.depth >= self.scope.config.max_subgraph_depth {
            return Err(NodeError::Failure("subgraph nesting limit reached".into()));
        }
        let call_id = self.next_call("subgraph");
        let key = CheckpointKey::new(
            &runtime.workflow,
            self.thread_id(),
            format!("child/{call_id}"),
        );
        self.bind_subgraph(&call_id, &key, &input).await?;
        let child = runtime.with_store(self.scope.checkpoints.clone());
        let mut config = self.scope.config.clone();
        config.interrupt_before.clear();
        config.interrupt_after.clear();
        let child_scope = Arc::new(Scope {
            key,
            config,
            checkpoints: self.scope.checkpoints.clone(),
            sink: self.scope.sink.clone(),
            depth: self.scope.depth + 1,
        });
        let mut snapshot = child.read_scope(&child_scope.key).await?;
        loop {
            let input = match &snapshot {
                None => RunInput::Input(input.clone()),
                Some(s) if s.status == RunStatus::Complete => return Ok(s.state.clone()),
                Some(s) if s.status == RunStatus::Interrupted => {
                    let answers: BTreeMap<_, _> = s
                        .interrupts
                        .iter()
                        .filter_map(|i| self.answers.get(&i.id).map(|a| (i.id.clone(), a.clone())))
                        .collect();
                    if answers.is_empty() {
                        return Err(NodeError::SubgraphInterrupts(s.interrupts.clone()));
                    }
                    RunInput::Resume(answers)
                }
                Some(_) => RunInput::Recover,
            };
            snapshot = Some(Box::pin(child.run_scope(child_scope.clone(), input)).await?);
        }
    }
}
