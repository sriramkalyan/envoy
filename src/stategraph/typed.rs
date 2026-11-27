use super::{
    NodeContext, NodeError, NodeOutput, StateError, StateGraph, StateRuntime, StateSnapshot,
};
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::future::Future;
use std::sync::Arc;

impl StateGraph {
    /// Decode the scheduled input as a Rust type and serialize the returned
    /// struct as a partial update. Field-level reducers still run at the
    /// barrier. Use serde's skip attributes to distinguish absence from null.
    pub fn add_typed_node<I, U, F, Fut>(
        &mut self,
        name: impl Into<String>,
        handler: F,
    ) -> Result<&mut Self, StateError>
    where
        I: DeserializeOwned + Send + 'static,
        U: Serialize + Send + 'static,
        F: Fn(I, NodeContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<U, NodeError>> + Send + 'static,
    {
        let handler = Arc::new(handler);
        self.add_node(name, move |input, ctx| {
            let handler = handler.clone();
            async move {
                let input = serde_json::from_value(input)
                    .map_err(|error| NodeError::Failure(format!("invalid node input: {error}")))?;
                let update = handler(input, ctx).await?;
                let update = serde_json::to_value(update)
                    .map_err(|error| NodeError::Failure(format!("invalid node output: {error}")))?;
                Ok(NodeOutput::update(update))
            }
        })
    }
}

impl StateRuntime {
    pub async fn invoke_typed<T: Serialize + Sync>(
        &self,
        thread: &str,
        input: &T,
    ) -> Result<StateSnapshot, StateError> {
        let input =
            serde_json::to_value(input).map_err(|error| StateError::Graph(error.to_string()))?;
        self.invoke(thread, input).await
    }
}

impl StateSnapshot {
    pub fn decode_state<T: DeserializeOwned>(&self) -> Result<T, serde_json::Error> {
        serde_json::from_value(self.state.clone())
    }
}
