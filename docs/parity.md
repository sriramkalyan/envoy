# LangGraph compatibility

The comparison target is the [Python 1.2.24 source tree](https://github.com/langchain-ai/langgraph/tree/58a6e1cc5b7dfc3619fc6e7e7573b040d554649b/libs/langgraph). The native SDK has its own Rust types and on-disk format. The `upstream-python` feature offers a second execution path through the reference package in CPython.

| Area | Native Rust behavior | Scope of the comparison |
| --- | --- | --- |
| [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) | Static edges, conditional edges, waiting joins, dynamic destinations, per-Send inputs, partial state updates and reducers | Parallel tasks read the previous barrier. Conflicting writes to a last-value channel fail the step. State uses JSON objects or Serde structs. Python schema inference, all schema combinations and parent-directed Command routing require the reference backend. |
| [Pregel](https://docs.langchain.com/oss/python/langgraph/pregel) | Actors with channel triggers, additional reads, declared writes, LastValue, aggregate, Topic and EphemeralValue | The native API supports a defined set of channel implementations. Use upstream for arbitrary Python channels and DeltaChannel. |
| [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) | Thread and subgraph namespaces, step barriers, pending sibling writes, history, recovery, manual edits and forks. Memory, SQLite and optional PostgreSQL checkpoint backends | Native checkpointers commit synchronously at durable boundaries and use their own tables, revision numbers and payloads. An existing Python checkpointer database belongs to the upstream backend. Forking restarts the selected superstep under new task IDs. |
| [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) | Durable dynamic interrupts, resumption by ID, partial answers to concurrent prompts, and static breakpoints before/after nodes | Interrupted Rust nodes rerun from the beginning. Prompt order must remain deterministic. Runtime configuration is supplied again on resume. Native interrupt ID strings and snapshot envelopes differ from Python. |
| [Functional API](https://docs.langchain.com/oss/python/langgraph/functional-api) | Entrypoints, saved previous values, distinct returned/saved values, and checkpointed task results | Native functional workflows use explicit async calls and a positional task journal. Workflow code can use Rust control flow. Python task decorators and their future API run in the reference backend. |
| [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming) | Bounded Rust streams for values, updates, tasks, checkpoints, custom events and explicit model-message chunks | Native event envelopes identify the task, workflow, thread, and namespace. Upstream token callback integration, Python event versions and debug projections use the reference backend. |
| Fault handling and memory | Bounded task concurrency and supersteps, explicit retryable errors, attempt timeouts, capped backoff, scoped TTL node caches, namespaced persistent memory | Native caches are local to the compiled graph. Native memory supports key/value and filtered search. Semantic vector search, distributed cache adapters, heartbeat-based idle timeouts and upstream serializer plugins use upstream integrations. |
| Chat and tools | A model callback, a message reducer, typed tool arguments, independent tool-call tasks, child workflows, and return to the model after the tool barrier | Native JSON messages preserve tool-call correlation. LangChain message object coercion, provider callbacks and the full Python prebuilt integration surface use the reference backend. |

## Differential tests

`tests/parity/compare.py` constructs reference graphs using the pinned package. It runs the same inputs through the Rust `parity` example and compares JSON values. The cases cover parallel reads and reducers, a join across steps, a write conflict, repeated and empty Send dispatches, static edges alongside Command routing, streaming committed values, low-level channel behavior, and interrupt/resume. Random IDs are compared by using them to resume the correct task. Differences in the actual state, event sequence being tested, or expected error cause a failure.

```sh
python -m pip install -r tests/parity/requirements.txt
cargo build --example parity
python tests/parity/compare.py target/debug/examples/parity
cargo test --features upstream-python --test reference_runtime
```

On Windows, append `.exe` to the example binary path. Select the same Python environment for PyO3 and the comparison script. The suite covers these contracts and cannot certify equivalence of every method or establish a production performance envelope. LangSmith hosting, authentication, Studio and remote Agent Server operations have separate services and lifecycles.
