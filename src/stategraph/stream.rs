use super::StateSnapshot;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::sync::Arc;
use tokio::sync::mpsc;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StreamMode {
    Values,
    Updates,
    Tasks,
    Checkpoints,
    Custom,
    Messages,
}

/// A stream event identifies its originating workflow and subgraph namespace.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamEvent {
    pub mode: StreamMode,
    pub workflow: String,
    pub thread_id: String,
    pub namespace: String,
    pub step: usize,
    pub node: Option<String>,
    pub task_id: Option<String>,
    pub data: Value,
}

#[derive(Clone, Debug)]
pub enum StreamItem {
    Event(StreamEvent),
    Outcome(StateSnapshot),
}

#[derive(Clone)]
pub(super) struct EventSink {
    pub sender: mpsc::Sender<StreamEvent>,
    pub modes: Arc<BTreeSet<StreamMode>>,
}

impl EventSink {
    pub async fn send(&self, mode: StreamMode, event: impl FnOnce() -> StreamEvent) {
        if self.modes.contains(&mode) {
            // The receiving stream owns the run future. Dropping it cancels
            // the producer as well, including awaits blocked on channel space.
            let _ = self.sender.send(event()).await;
        }
    }
}
