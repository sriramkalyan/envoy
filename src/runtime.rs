use crate::graph::{Action, Graph, Route};
use std::{error::Error, fmt, future::Future, pin::Pin};

/// Error returned by an application node.
pub type BoxError = Box<dyn Error + Send + Sync + 'static>;

/// Owned, executor-independent future used to erase node implementation types.
pub type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send + 'static>>;

/// Per-invocation limits shared across every nested graph.
#[derive(Debug, Clone, Copy)]
pub struct RunOptions {
    /// Maximum number of node invocations, including subgraph mounts.
    pub max_steps: usize,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self { max_steps: 128 }
    }
}

/// Run or node boundary observed by a monitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    RunStarted,
    NodeStarted,
    NodeFinished,
    NodeFailed,
    RunFinished,
    RunFailed,
}

/// Owned metadata. Application state is never included in a monitor event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub kind: EventKind,
    /// Node names from the root to the current node. Empty for run events.
    pub path: Vec<String>,
    /// Node admission number. Run terminal events report the total admitted.
    pub step: usize,
    /// Display text from a failure, which may include application error details.
    pub error: Option<String>,
}

/// Runtime failure with the path of the node that caused it.
#[derive(Debug)]
#[non_exhaustive]
pub enum RunError {
    StepLimit {
        path: Vec<String>,
        limit: usize,
    },
    InvalidBranch {
        path: Vec<String>,
        index: usize,
        choices: usize,
    },
    Node {
        path: Vec<String>,
        source: BoxError,
    },
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StepLimit { path, limit } => {
                write!(f, "step limit {limit} reached before {}", path.join("/"))
            }
            Self::InvalidBranch {
                path,
                index,
                choices,
            } => write!(
                f,
                "{} selected branch {index} among {choices} choices",
                path.join("/")
            ),
            Self::Node { path, source } => write!(f, "{} failed: {source}", path.join("/")),
        }
    }
}

impl Error for RunError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Node { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

struct Invocation<'a> {
    monitor: &'a mut (dyn FnMut(Event) + Send),
    steps: usize,
    limit: usize,
    path: Vec<String>,
}

impl Invocation<'_> {
    fn emit(&mut self, kind: EventKind, step: usize, error: Option<&RunError>) {
        (self.monitor)(Event {
            kind,
            step,
            path: self.path.clone(),
            error: error.map(ToString::to_string),
        });
    }
}

impl<S: Send + 'static> Graph<S> {
    /// Execute with default limits, returning the last node's state.
    pub async fn run(&self, state: S) -> Result<S, RunError> {
        self.run_monitored(state, RunOptions::default(), |_| {})
            .await
    }

    /// Execute with an invocation-local monitor. The callback runs inline.
    /// Dropping the future drops the active node future. A dropped run or
    /// panicking callback does not produce a terminal event.
    pub async fn run_monitored(
        &self,
        state: S,
        options: RunOptions,
        mut monitor: impl FnMut(Event) + Send,
    ) -> Result<S, RunError> {
        let mut run = Invocation {
            monitor: &mut monitor,
            steps: 0,
            limit: options.max_steps,
            path: Vec::new(),
        };
        run.emit(EventKind::RunStarted, 0, None);
        let result = self.execute(state, &mut run).await;
        let kind = if result.is_ok() {
            EventKind::RunFinished
        } else {
            EventKind::RunFailed
        };
        run.emit(kind, run.steps, result.as_ref().err());
        result
    }

    fn execute<'a>(
        &'a self,
        mut state: S,
        run: &'a mut Invocation<'_>,
    ) -> Pin<Box<dyn Future<Output = Result<S, RunError>> + Send + 'a>> {
        Box::pin(async move {
            let mut current = self.entry.as_str();
            loop {
                run.path.push(current.to_owned());
                if run.steps == run.limit {
                    let error = RunError::StepLimit {
                        path: run.path.clone(),
                        limit: run.limit,
                    };
                    run.path.pop();
                    return Err(error);
                }
                run.steps += 1;
                let step = run.steps;
                run.emit(EventKind::NodeStarted, step, None);
                // Compilation validates the entry and all route targets.
                let (action, route) = &self.nodes[current];
                let outcome = match action {
                    Action::Task(task) => task(state).await.map_err(|source| RunError::Node {
                        path: run.path.clone(),
                        source,
                    }),
                    Action::Subgraph(graph) => graph.execute(state, run).await,
                };
                let outcome = outcome.and_then(|updated| {
                    let next = match route {
                        Route::End => None,
                        Route::Next(name) => Some(name.as_str()),
                        Route::Branch { targets, select } => {
                            let index = select(&updated);
                            let target =
                                targets.get(index).ok_or_else(|| RunError::InvalidBranch {
                                    path: run.path.clone(),
                                    index,
                                    choices: targets.len(),
                                })?;
                            Some(target.as_str())
                        }
                    };
                    Ok((updated, next))
                });
                let kind = if outcome.is_ok() {
                    EventKind::NodeFinished
                } else {
                    EventKind::NodeFailed
                };
                run.emit(kind, step, outcome.as_ref().err());
                run.path.pop();
                let (updated, next) = outcome?;
                state = updated;
                match next {
                    Some(name) => current = name,
                    None => return Ok(state),
                }
            }
        })
    }
}
