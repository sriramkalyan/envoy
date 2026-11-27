#![cfg(feature = "upstream-python")]

use emissary::upstream::{pyo3, ReferenceRuntime};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
fn rust_node(state: &Bound<'_, PyDict>) -> PyResult<Py<PyDict>> {
    let count: i64 = state.get_item("count")?.unwrap().extract()?;
    let out = PyDict::new(state.py());
    out.set_item("count", count + 1)?;
    Ok(out.unbind())
}

#[test]
fn upstream_stategraph_invokes_rust_node_and_streams_its_updates() -> PyResult<()> {
    Python::attach(|py| {
        let runtime = ReferenceRuntime::load(py)?;
        let fields = PyDict::new(py);
        fields.set_item("count", py.import("builtins")?.getattr("int")?)?;
        let schema = py
            .import("typing")?
            .getattr("TypedDict")?
            .call1(("State", fields))?;
        let builder = runtime.builder(py, &schema, None)?;
        let node = pyo3::wrap_pyfunction!(rust_node, py)?;
        builder.call_method1("add_node", ("increment", node))?;
        builder.call_method1("add_edge", ("__start__", "increment"))?;
        builder.call_method1("add_edge", ("increment", "__end__"))?;
        let graph = runtime.compile(&builder, None)?;
        let input = PyDict::new(py);
        input.set_item("count", 41)?;
        let result = graph.invoke(py, input.as_any(), None)?;
        assert_eq!(result.get_item("count")?.extract::<i64>()?, 42);
        let kwargs = PyDict::new(py);
        kwargs.set_item("stream_mode", "updates")?;
        let mut updates = graph
            .stream(py, input.as_any(), Some(&kwargs))?
            .try_iter()?;
        let update = updates.next().expect("one update")?;
        assert_eq!(
            update
                .get_item("increment")?
                .get_item("count")?
                .extract::<i64>()?,
            42
        );
        assert!(updates.next().is_none());
        Ok(())
    })
}
