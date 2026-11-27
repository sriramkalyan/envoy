//! Opt-in bindings to the reference implementation. Graphs, iterators, Python
//! awaitables, callbacks, channels and checkpoint adapters retain their Python
//! types. The application supplies CPython and the pinned LangGraph package.

pub use pyo3;
use pyo3::exceptions::{PyImportError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

pub const LANGGRAPH_VERSION: &str = "1.2.24";

/// Constructing this handle checks the package actually loaded by the
/// interpreter. No package installation or network access happens at runtime.
pub struct ReferenceRuntime {
    _private: (),
}

impl ReferenceRuntime {
    pub fn load(py: Python<'_>) -> PyResult<Self> {
        let version: String = py
            .import("importlib.metadata")?
            .call_method1("version", ("langgraph",))?
            .extract()?;
        if version != LANGGRAPH_VERSION {
            return Err(PyImportError::new_err(format!(
                "expected Python langgraph {LANGGRAPH_VERSION}, found {version}"
            )));
        }
        Ok(Self { _private: () })
    }

    /// Create the upstream StateGraph builder. Schemas and keyword arguments
    /// are passed through, including reducers, input/output schemas and context.
    pub fn builder<'py>(
        &self,
        py: Python<'py>,
        schema: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        py.import("langgraph.graph")?
            .getattr("StateGraph")?
            .call((schema,), options)
    }

    pub fn compile<'py>(
        &self,
        builder: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<ReferenceGraph> {
        self.bind(builder.call_method("compile", (), options)?)
    }

    /// Bind a compiled graph or a Functional API entrypoint from an existing
    /// application. Errors and interrupts keep their upstream semantics.
    pub fn from_module(
        &self,
        py: Python<'_>,
        module: &str,
        name: &str,
    ) -> PyResult<ReferenceGraph> {
        self.bind(py.import(module)?.getattr(name)?)
    }

    fn bind(&self, graph: Bound<'_, PyAny>) -> PyResult<ReferenceGraph> {
        if !graph.getattr("invoke")?.is_callable() {
            return Err(PyTypeError::new_err(
                "expected a compiled LangGraph workflow",
            ));
        }
        Ok(ReferenceGraph(graph.unbind()))
    }
}

pub struct ReferenceGraph(Py<PyAny>);

impl ReferenceGraph {
    /// Use any upstream method, including astream_events, batch, bulk updates,
    /// subgraph inspection and checkpointer-specific operations.
    pub fn bind<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.0.clone_ref(py).into_bound(py)
    }

    pub fn invoke<'py>(
        &self,
        py: Python<'py>,
        input: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.bind(py).call_method("invoke", (input,), options)
    }

    pub fn stream<'py>(
        &self,
        py: Python<'py>,
        input: &Bound<'py, PyAny>,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.bind(py).call_method("stream", (input,), options)
    }

    /// Returns the original Python result, which may be an iterator or awaitable.
    pub fn call<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        args: &Bound<'py, PyTuple>,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.bind(py).call_method(method, args, options)
    }
}
