use crate::runtime::{BoxError, BoxFuture};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::future::Future;

/// A node's outgoing edges. Branch selectors return a zero-based target index.
pub enum Route<S> {
    End,
    Next(String),
    Branch {
        targets: Vec<String>,
        select: Box<dyn Fn(&S) -> usize + Send + Sync>,
    },
}

impl<S> Route<S> {
    pub fn next(name: impl Into<String>) -> Self {
        Self::Next(name.into())
    }

    pub fn branch<I, T, F>(targets: I, select: F) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<String>,
        F: Fn(&S) -> usize + Send + Sync + 'static,
    {
        Self::Branch {
            targets: targets.into_iter().map(Into::into).collect(),
            select: Box::new(select),
        }
    }
}

type Task<S> = Box<dyn Fn(S) -> BoxFuture<Result<S, BoxError>> + Send + Sync>;

pub(crate) enum Action<S> {
    Task(Task<S>),
    Subgraph(Graph<S>),
}

/// An immutable graph that can be shared by concurrent runs.
pub struct Graph<S> {
    pub(crate) entry: String,
    pub(crate) nodes: BTreeMap<String, (Action<S>, Route<S>)>,
}

/// Constructs a graph and checks its declared destinations before execution.
pub struct GraphBuilder<S> {
    graph: Graph<S>,
}

#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BuildError {
    EmptyName,
    DuplicateNode(String),
    MissingEntry(String),
    MissingTarget { from: String, target: String },
    EmptyBranch(String),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => write!(f, "node name must contain a non-whitespace character"),
            Self::DuplicateNode(n) => write!(f, "node {n:?} already exists"),
            Self::MissingEntry(n) => write!(f, "entry node {n:?} is missing"),
            Self::MissingTarget { from, target } => {
                write!(f, "{from:?} routes to unknown node {target:?}")
            }
            Self::EmptyBranch(n) => write!(f, "branch at {n:?} has no destinations"),
        }
    }
}
impl Error for BuildError {}

impl<S> GraphBuilder<S> {
    pub fn new(entry: impl Into<String>) -> Self {
        Self {
            graph: Graph {
                entry: entry.into(),
                nodes: BTreeMap::new(),
            },
        }
    }

    /// Register an async state transition. The future owns its input state.
    pub fn task<F, Fut>(
        &mut self,
        name: impl Into<String>,
        task: F,
        route: Route<S>,
    ) -> Result<&mut Self, BuildError>
    where
        F: Fn(S) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<S, BoxError>> + Send + 'static,
    {
        let action = Action::Task(Box::new(move |state| Box::pin(task(state))));
        self.insert(name.into(), action, route)
    }

    /// Execute a child graph on the current state before following the parent route.
    pub fn subgraph(
        &mut self,
        name: impl Into<String>,
        graph: Graph<S>,
        route: Route<S>,
    ) -> Result<&mut Self, BuildError> {
        self.insert(name.into(), Action::Subgraph(graph), route)
    }

    fn insert(
        &mut self,
        name: String,
        action: Action<S>,
        route: Route<S>,
    ) -> Result<&mut Self, BuildError> {
        if name.trim().is_empty() {
            return Err(BuildError::EmptyName);
        }
        if self.graph.nodes.contains_key(&name) {
            return Err(BuildError::DuplicateNode(name));
        }
        self.graph.nodes.insert(name, (action, route));
        Ok(self)
    }

    pub fn build(self) -> Result<Graph<S>, BuildError> {
        if !self.graph.nodes.contains_key(&self.graph.entry) {
            return Err(BuildError::MissingEntry(self.graph.entry));
        }
        for (name, (_, route)) in &self.graph.nodes {
            let targets = match route {
                Route::End => continue,
                Route::Next(target) => std::slice::from_ref(target),
                Route::Branch { targets, .. } if targets.is_empty() => {
                    return Err(BuildError::EmptyBranch(name.clone()))
                }
                Route::Branch { targets, .. } => targets.as_slice(),
            };
            for target in targets {
                if !self.graph.nodes.contains_key(target) {
                    return Err(BuildError::MissingTarget {
                        from: name.clone(),
                        target: target.clone(),
                    });
                }
            }
        }
        Ok(self.graph)
    }
}
