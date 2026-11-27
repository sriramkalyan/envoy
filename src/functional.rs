//! Durable function-style workflows. The entrypoint runs again after an
//! interrupt; successful calls to `NodeContext::task` replay their saved results.

use crate::checkpoint::CheckpointStore;
use crate::stategraph::{
    NodeContext, NodeError, NodeOutput, RunConfig, RunInput, RunStatus, StateError, StateGraph,
    StateRuntime, StateSnapshot, END, START,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;

/// Return one value to the caller and save another as `previous` for the next
/// input on this thread.
pub struct Final {
    pub value: Value,
    pub save: Value,
}

impl From<Value> for Final {
    fn from(value: Value) -> Self {
        Self {
            save: value.clone(),
            value,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FunctionResult {
    /// Present only on completion. A JSON null result is `Some(Value::Null)`.
    pub value: Option<Value>,
    pub snapshot: StateSnapshot,
}

impl From<StateSnapshot> for FunctionResult {
    fn from(snapshot: StateSnapshot) -> Self {
        let value =
            (snapshot.status == RunStatus::Complete).then(|| snapshot.state["result"].clone());
        Self { value, snapshot }
    }
}

#[derive(Clone)]
pub struct Entrypoint {
    runtime: StateRuntime,
}

impl Entrypoint {
    pub fn new<F, Fut>(
        workflow: impl Into<String>,
        store: Arc<dyn CheckpointStore>,
        body: F,
    ) -> Result<Self, StateError>
    where
        F: Fn(Value, Option<Value>, NodeContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Final, NodeError>> + Send + 'static,
    {
        let mut graph = StateGraph::with_channels(["input", "result", "previous"]);
        graph.add_node("entrypoint", move |state, ctx| {
            let call = body(state["input"].clone(), state.get("previous").cloned(), ctx);
            async move {
                let result = call.await?;
                Ok(NodeOutput::update(
                    json!({"result":result.value, "previous":result.save}),
                ))
            }
        })?;
        graph
            .add_edge(START, "entrypoint")?
            .add_edge("entrypoint", END)?;
        Ok(Self {
            runtime: StateRuntime::new(graph.compile()?, store, workflow),
        })
    }

    pub async fn invoke(&self, thread: &str, input: Value) -> Result<FunctionResult, StateError> {
        self.run(thread, RunInput::Input(input), RunConfig::default())
            .await
    }

    pub async fn resume(
        &self,
        thread: &str,
        answers: BTreeMap<String, Value>,
    ) -> Result<FunctionResult, StateError> {
        self.run(thread, RunInput::Resume(answers), RunConfig::default())
            .await
    }

    pub async fn run(
        &self,
        thread: &str,
        input: RunInput,
        config: RunConfig,
    ) -> Result<FunctionResult, StateError> {
        let request = match input {
            RunInput::Input(value) => RunInput::Input(json!({"input":value})),
            command => command,
        };
        Ok(self.runtime.run(thread, request, config).await?.into())
    }

    pub fn runtime(&self) -> &StateRuntime {
        &self.runtime
    }
}
