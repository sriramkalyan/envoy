# emissary

Build a checkpointed agent workflow in Rust. Parallel nodes read a common snapshot. Their partial updates merge at the next superstep. A failed branch can be retried while completed siblings retain their saved outputs. The native SDK runs on Tokio and uses Serde at the state and tool boundaries.

The reference release is [Python LangGraph 1.2.24](https://github.com/langchain-ai/langgraph/tree/58a6e1cc5b7dfc3619fc6e7e7573b040d554649b). The optional `upstream-python` feature calls that implementation directly when an application requires its exact channels, Python integrations, or checkpoint behavior. [Compatibility and validation](docs/parity.md)

## Use the native SDK

This checkout targets Rust 1.85 or newer. The default build compiles bundled SQLite and needs a C toolchain. On Windows with the MSVC Rust target, install the MSVC C++ build tools and Windows SDK.

The crates.io package is named `emissary-workflow` and the Rust import is `emissary`. To use a published version, add these dependencies to a binary project.

```toml
[dependencies]
emissary = { package = "emissary-workflow", version = "0.2" }
serde_json = "1"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

To use a local checkout, replace the `emissary` line with `emissary = { package = "emissary-workflow", path = "../emissary" }` and set the path to the directory containing the SDK's `Cargo.toml`.

Use this code in `src/main.rs` and run `cargo run` from your binary project. It pauses a review, resumes the original node, and prints the approved state.

```rust
use emissary::checkpoint::MemoryCheckpointer;
use emissary::stategraph::{NodeOutput, RunStatus, StateGraph, StateRuntime, END, START};
use serde_json::{json, Value};
use std::{collections::BTreeMap, error::Error, sync::Arc};

async fn review() -> Result<Value, Box<dyn Error>> {
    let mut graph = StateGraph::with_channels(["draft", "approved"]);
    graph.add_node("review", |state, mut ctx| async move {
        let approved = ctx.interrupt(json!({"review": state["draft"]}))?;
        Ok(NodeOutput::update(json!({"approved": approved})))
    })?;
    graph.add_edge(START, "review")?.add_edge("review", END)?;

    let app = StateRuntime::new(
        graph.compile()?,
        Arc::new(MemoryCheckpointer::default()),
        "review-v1",
    );
    let paused = app
        .invoke("thread-42", json!({"draft": "Release notes"}))
        .await?;
    assert_eq!(paused.status, RunStatus::Interrupted);
    let answers = BTreeMap::from([(paused.interrupts[0].id.clone(), json!(true))]);
    Ok(app.resume("thread-42", answers).await?.state)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let state = review().await?;
    assert_eq!(state["approved"], json!(true));
    println!("{state}");
    Ok(())
}
```

Try the persistent example from the repository. Copy the interrupt ID from the first command into the last command. Each command launches a separate process.

```sh
cargo run --example approval -- review.sqlite thread-42 start "Release notes"
cargo run --example approval -- review.sqlite thread-42 status
cargo run --example approval -- review.sqlite thread-42 answer INTERRUPT_ID yes
```

## Choose an API

| Task | Rust entry point |
| --- | --- |
| Build a graph with branching, parallel work, joins, or loops | `stategraph::StateGraph`. Use `add_typed_node` for Rust input/update structs, `add_reducer` for combined writes, and `Destination::send` for independent task arguments. |
| Connect a chat model to Rust tools | `agent::AgentBuilder`. Provide a model callback and register each tool with a schema and deserializable Rust arguments. Try `cargo run --example tool_agent` without credentials. |
| Write a workflow as an async function | `functional::Entrypoint`. A function receives input, its previously saved value, and a `NodeContext`. Wrap replayable work in `ctx.task`. |
| Work with actors and channels directly | `pregel::Pregel`. Subscribe actors to channels and declare their outputs. Available channels include last value, aggregate, ephemeral value, and topic. |
| Delegate work to a child graph | `NodeContext::subgraph`. Child events carry a namespace. The parent presents the child's interrupt IDs to its caller. Run `cargo run --example monitored_subagent` to see parent and child task events. |
| Keep the original typed, sequential programming model | The crate root exports `GraphBuilder<S>`, `Graph<S>`, `Route`, and `RunOptions`. See `cargo run --example monitored`. |

## Persist and recover a run

Choose a `CheckpointStore` when constructing a `StateRuntime`. `MemoryCheckpointer` is process-local. `SqliteCheckpointer::open(path).await` uses a durable database. The `postgres` Cargo feature adds `PostgresCheckpointer::new(client).await`. The application owns its PostgreSQL connection driver, TLS, and credentials. A versioned workflow name, thread ID, and subgraph namespace identify each checkpoint history.

Emissary retains the original versioned table names so existing SQLite and PostgreSQL data stays readable after the crate rename.

- Call `get_state` to inspect the last committed state, pending nodes, interrupts and errors. Call `recover` after cancellation, a node error, or a static breakpoint. Supply dynamic interrupt answers with `resume`. Unknown or stale IDs reject the whole command.
- Use `history` and `get_state_at` for inspection. Use `fork` to replay a historical superstep in a new thread. `update_state_as` applies an edit as a named node and schedules its successors, conditioned on the revision the caller read.
- Checkpoint writes compare the expected head with the current head. Clones of a runtime also prevent simultaneous runs on the same thread. Across independent processes, assign a single active worker per thread. A successful external operation can precede the checkpoint recording it. Pass `ctx.task_id` or the operation ID from `ctx.task` to services that accept idempotency keys.
- Put cross-thread application data in `RunConfig.memory` and access it through `ctx.store()`. In-memory and SQLite stores support namespaced items, filtered search, and paginated reads. Application code owns tenant authorization, database retention, and migrations between workflow versions.

## Monitor and limit execution

`StateRuntime::stream` yields selected event modes followed by the final outcome. Select values, task updates, task lifecycle events, checkpoints, custom data, or message chunks. Providers can publish progress from inside a Rust node with `ctx.write_custom` and `ctx.write_message`. Consumers poll a bounded stream. Dropping it cancels in-flight Rust futures; `recover` continues from the persisted journal.

`RunConfig` controls concurrent tasks, per-invocation supersteps, maximum tasks per step, and nesting depth. Node policies configure attempt limits, backoff and a deadline per attempt. Opt-in caches belong on pure nodes and require an explicit scope for reuse. A subgraph uses its parent's checkpointer. Runtime context such as an authenticated user is supplied per invocation and must be supplied again when resuming.

## Call the pinned upstream implementation

Install `langgraph==1.2.24` in the Python environment used by PyO3 and enable the Cargo feature `upstream-python`. `upstream::ReferenceRuntime::load` checks that version. `builder` and `compile` construct an original Python StateGraph from Rust. `from_module` loads a compiled workflow or Functional API entrypoint. `ReferenceGraph::bind` exposes the upstream object, including its Python async iterators, state APIs and third-party adapters. Installed adapter packages and services are still required for their respective integrations. [Rust callback integration test](tests/reference_runtime.rs)

## Run the checks

```sh
cargo test --all-targets
cargo test --doc
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
```

The CI matrix includes stable Linux and Windows, the minimum supported compiler, a PostgreSQL service, an embedded Python integration test, and a differential suite against the pinned release. [CI configuration](.github/workflows/ci.yml)

## License

Emissary is available under either the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.
