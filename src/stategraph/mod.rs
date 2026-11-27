//! Durable workflows over JSON object state. Each superstep reads a single
//! snapshot. The scheduler commits a new snapshot after all tasks succeed.

mod context;
mod engine;
mod graph;
mod stream;
mod typed;

pub use context::{Interrupt, NodeContext, NodeError};
pub use engine::{Breakpoint, RunConfig, RunInput, RunStatus, StateRuntime, StateSnapshot};
pub use graph::*;
pub use stream::{StreamEvent, StreamItem, StreamMode};

use crate::checkpoint::StoreError;
use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum StateError {
    #[error("invalid graph or state: {0}")]
    Graph(String),
    #[error("more than one update to channel {0:?} in one superstep")]
    ConcurrentUpdate(String),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error("invalid checkpoint: {0}")]
    Checkpoint(String),
    #[error("thread has no matching checkpoint")]
    NotFound,
    #[error("another invocation is active on this thread")]
    Busy,
    #[error("thread has unfinished work; recover it or resume its interrupts")]
    Unfinished,
    #[error("invalid resume: {0}")]
    Resume(String),
    #[error("recursion limit of {0} supersteps reached")]
    Recursion(usize),
    #[error("superstep exceeds the configured limit of {0} tasks")]
    TaskLimit(usize),
    #[error("node {node:?} failed: {reason}")]
    Node { node: String, reason: String },
}
