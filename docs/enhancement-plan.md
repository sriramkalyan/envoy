# Emissary SDK enhancement plan

Hand one numbered task at a time to the implementation model. Use the manager handoff to choose the next eligible task. The first milestone is a Rust application that can import the SDK, run a parent and child agent, observe both, and recover their work after restart. A second milestone tracks native behavior against the repository's pinned Python LangGraph 1.2.24 reference.

| Task | Status | Evidence and next step |
| --- | --- | --- |
| 01 | Passed | The NVIDIA example constructor now consumes `api_key`. A filename-only search for NVIDIA credential-shaped literals across the checkout returned no matches. |
| 02 | Pending | The account owner needs to confirm revocation or confirm the value was never issued. |
| 03 | Passed | `cargo check --lib --offline` passed with Rust 1.100.0, the installed MSVC toolchain and the workspace cache at `target/cargo-home`. |
| 04 | Passed | The NVIDIA and comprehensive examples compile, and both corresponding integration targets pass. `cargo test --offline --all-targets --quiet` passed all 93 tests on Windows. |
| 05 | Passed | The comprehensive example builds and runs in memory mode. All 14 tests in the comprehensive target pass after adapting callbacks and fixtures to the current SDK APIs. |
| 06 | Passed | The comprehensive and NVIDIA examples and both corresponding integration targets compile with pinned native streams and snapshot outcomes. The NVIDIA example and integration test targets pass. |
| 07 | Failed | All 93 default-target tests and one doctest passed on Windows. The repository-wide formatting check reported differences, and strict Clippy failed on warnings including unused imports and a cloned reference in a memory test. The CI matrix remains open. |
| 08 | Passed | All four tests in the agent suite passed, including the remove-and-re-add message regression. |
| 09 | Passed | Removed the repeated validation in `CompiledStateGraph::commit`. All eight superstep tests passed, including the corruption checks. |
| 10–11 | Passed | `cargo test --offline --test recovery --test subgraph_binding` passed all three recovery tests and both subgraph tests, including partial resume, dropped-stream recovery and changed child replay binding. |
| 12 | Passed | Both checkpoint tests passed, including the memory and SQLite contract and independent SQLite writers. |
| 13 | Blocked | `cargo check --offline --features postgres` passed. This shell has no configured `EMISSARY_TEST_POSTGRES` URL or local PostgreSQL client. The ignored contract needs a disposable PostgreSQL instance. |
| 14 | Passed | Both memory tests passed, covering the in-memory and SQLite implementations. |
| 15 | Passed | The agent, Pregel and functional suites passed with 4, 4 and 1 tests respectively. |
| 16–17 | Passed | `cargo run --offline --example monitored_subagent` printed start and finish events for `supervisor-v1` and `worker-v1` on the same thread, with distinct task IDs and a nonempty child namespace. The final output was `answer=42`. |
| 18 | Passed | `monitored_child_events` passed in the subgraph binding suite. It checks events from both workflows and the final answer with stream capacity one. |
| 19 | Passed | `sqlite_resumes_child_interrupt` passed in the recovery suite. It rebuilds both graphs after reopening SQLite, restores the prompt and ID, and verifies approval with no pending prompts and one preparation call. |
| 20–21 | Passed | A fresh external Cargo application built from the README printed `{"approved":true,"draft":"Release notes"}`. The documented monitored example passed in 16–17. Three separate approval processes used one fresh SQLite file. The first paused, the second saw the same interrupt ID, and the third resumed to `Complete` with `approved=true` and zero pending prompts. |
| 22–24 | Passed | The NVIDIA example buffers SSE data across reads and ends at `[DONE]`. Its test target passed all nine fixtures, including coalesced events, split Unicode and delimiters, clean termination, malformed JSON and truncated EOF. |
| 25 | Passed | The NVIDIA tests verified interleaved tool-call fragments, invalid arguments, provider-bound tool history and null assistant content with tool calls. |
| 26 | Passed | All 39 tests in the NVIDIA integration target passed, including `test_streaming_tool_calls_in_chunks`. It verifies one calculator call, result 25 correlated with `call-1`, and the final assistant reply through the shared decoder. The suite uses offline fixtures. |
| 27–28 | Blocked | The comparison script parses and `cargo check --offline --features upstream-python` passed. System Python has no LangGraph package. The previous temporary environment has LangGraph 1.2.11, and these runtime checks require the pinned 1.2.24 environment. |

The five legacy workflow tests now run and pass with the native Windows toolchain and workspace dependency cache.

## Manager handoff

`enhancement_manager` owns this progress table for the SDK plan. The installed MSVC toolchain and workspace dependency cache cleared the Windows build blocker. To reuse the populated cache from PowerShell in this checkout, run this before the offline Cargo commands.

```powershell
$env:CARGO_HOME = (Resolve-Path -LiteralPath 'target/cargo-home').Path
```

1. Close the formatting, strict Clippy and platform gates in 07. The Windows baseline is 93 default-target tests and one doctest.
2. Run tasks 13 and 27–28 when a disposable PostgreSQL service and the pinned Python environment are available. Both optional features compile.
3. Continue parity coverage, performance measurements and release qualification using the remaining task prerequisites and pass conditions.

The account owner can close 02 by confirming revocation or confirming the value was never issued.

## How to use this plan

Copy this prompt and one task into a fresh model session.

> Work on task [ID] in docs/enhancement-plan.md. Read its named files and the public signatures it uses. Run the stated check. If the behavior already passes, report the evidence and leave the source alone. For an implementation task, make the smallest change that satisfies the pass condition and rerun the check. Report the files changed, command, observed result, and next eligible task. If you hit an unrelated error, record the target and first compiler diagnostic as a separate task. Redact credentials from all output.

Use **passed**, **failed**, or **blocked** for each result. A filtered Rust test counts only if its output shows the intended test actually ran. On a failing target, give the next worker one diagnostic or failing assertion, its file, and its reproduction command. A missing dependency, runner, or service is a blocker for the affected check. Independent tasks can continue. Keep the initial failure and the passing rerun in the handoff.

| Desired outcome | Pick tasks in this order |
| --- | --- |
| First working session | Do 01. Hand 02 to the account owner. Run 03, then the first command in 04. Stop that session after recording its result. |
| Runnable SDK for another Rust developer | Finish 04–07. Run 08–15 for the runtime contracts. Complete 16–21 for delegation, monitoring and the external application. |
| Release candidate | Verify the shipped provider example in 22–26, establish the comparison baseline in 27–31, then collect 35–39 on the release revision. |
| Full native compatibility | Continue 29 and 32–34 against the pinned source until every in-scope upstream behavior has a native result. |

Use this one-line handoff after each session.

```text
Task <ID> | <passed/failed/blocked> | files <paths> | command <command> | observed <test count, output or first diagnostic> | next <ID>
```

## A. Remove the exposed credential and get an honest build baseline

**01 · Remove the hardcoded provider credential**  
Open `examples/nvidia_nemotron_client.rs`, function `main`. It reads `NVIDIA_API_KEY` and then constructs the client with a credential-shaped literal. Pass the variable already read to `NvidiaClient::new`. Check the checkout with `rg --hidden -l -g '!.git/**' -g '!target/**' 'nvapi-[A-Za-z0-9_-]{20,}' .`. **Pass** when the search returns no paths (exit 1) and the constructor consumes the variable. The command prints filenames only.

**02 · Revoke the exposed value if issued**  
This is an account-owner task and can run alongside 01. If NVIDIA issued the credential, revoke it through the account that owns it. Check whether source archives, published examples or CI logs distributed it. Record only the revocation status and affected locations. **Pass** when the owner confirms revocation or confirms the value was never issued. Source cleanup alone leaves this task open. Development and mock tests can proceed without a replacement credential.

**03 · Compile the library in isolation**  
Read `Cargo.toml` and the `test` job in `.github/workflows/ci.yml`. Record `rustc -Vv` and `cargo -V`. Run `cargo check --lib` from the repository root on a machine with Cargo registry access or cached dependencies and a C toolchain for bundled SQLite. **Pass** on exit 0. If compilation fails, capture the first diagnostic and fix only that cause before rerunning. If dependency download fails, use the existing CI runner or a populated cache and record which environment supplied the result.

**04 · Compile each consumer target separately**  
After 03, run the commands below one at a time. Record a result for each target. For a red target, split the diagnostics by root cause into tasks like 05 and 06. **Pass** when each command exits 0. The provider example only needs to compile here.

```sh
cargo check --example nvidia_nemotron_client
cargo check --example comprehensive_agent
cargo test --test comprehensive_agent --no-run
cargo test --test nvidia_agent_edge_cases --no-run
cargo test --all-targets --no-run
```

**05 · Fix callback API mismatches at the caller**  
Use this card once per target and diagnostic family from 04. Read `src/agent.rs` for `ToolContext` and `src/stategraph/context.rs` for `NodeContext`. For example, the booking tool in `tests/comprehensive_agent.rs` calls `ctx.state()` on a tool context. Its graph state is available through `ctx.runtime.state()`. The model callback that calls `interrupt` needs a mutable node context. Use the compiler span to select one fix, then rerun that target's command from 04. **Pass** when that diagnostic is gone and the existing callback contract is preserved. Track remaining diagnostics separately.

**06 · Fix stream API mismatches at the caller**  
Use this card for a stream diagnostic from 04. For native workflow streams, copy the `Box::pin(runtime.stream(...))` polling pattern in `examples/parity.rs`. For the provider example, inspect `chat_stream` and `parse_stream_chunk` together. The current call supplies one JSON argument to a method also taking `&self`. If the parser reads no client state, make it an associated function. Resolve one diagnostic family per pass. **Check** with the affected 04 command. **Pass** when the corrected call compiles. Stream data integrity has separate tests in section D.

**07 · Run the default test suite and tooling**  
After 04 is green, run `cargo test --all-targets`, `cargo test --doc`, `cargo fmt --all -- --check`, and `cargo clippy --all-targets -- -D warnings` separately. Use the existing CI jobs for Linux stable, Windows stable, Rust 1.85, and rustdoc warnings. **Pass** when the configured jobs are green on the same revision and the handoff names that revision. For failures, hand off one target and one cause at a time. Do not disable an example or weaken an assertion to obtain a passing run.

## B. Verify the native execution guarantees

The checks in this section can start after 03 whenever their individual targets compile. An existing test that proves the pass condition completes its task.

**08 · Verify message replacement**  
Read `src/agent.rs::add_messages` and run `cargo test --test agent message_edits_preserve_positions_and_delete_only_matching_ids -- --exact`. The test removes ID `first`, re-adds it, removes `second`, and checks both order and length. The existing code clears the removal marker when the ID is re-added. **Pass** when this test passes. An earlier review incorrectly reported this sequence as a duplicate-ID bug.

**09 · Remove one redundant frame validation**  
In `src/stategraph/graph.rs`, find `CompiledStateGraph::commit`. It calls `self.validate_frame(frame)?` twice in succession. Delete one call. Preserve the terminal-frame, output-slot and step-overflow checks. **Pass** when `cargo test --test supersteps` succeeds, including `corrupt_task_slots_and_join_signals_are_rejected`, and inspection shows one validation call at this entry point.

**10 · Verify recovery after reopening SQLite**  
Run `cargo test --test recovery sqlite_reopens_between_partial_resumes_without_replaying_completed_siblings -- --exact`. Read the assertions in `tests/recovery.rs`. **Pass** when an invalid answer preserves the checkpoint revision, the second prompt survives reopening, and the completed sibling's execution counter stays at one.

**11 · Verify cancellation and child replay**  
Run `cargo test --test recovery dropping_stream_releases_run_and_recovers_only_the_unfinished_sibling -- --exact`, then `cargo test --test subgraph_binding`. **Pass** when dropping the stream allows recovery and changing a child call's input or workflow is detected before a stale child result can be reused. Record each result separately.

**12 · Verify checkpoint writers agree on the winner**  
Read `tests/support/checkpoint_contract.rs` and run `cargo test --test checkpoint`. **Pass** when memory and SQLite satisfy the shared log contract and an independent SQLite connection can reopen the winning revision after a stale write. This test establishes which checkpoint persists. External operations performed by nodes need their own idempotency keys.

**13 · Run the PostgreSQL contract against a real database**  
Use the `postgres` job in `.github/workflows/ci.yml`. It provisions PostgreSQL 16 and supplies `EMISSARY_TEST_POSTGRES`. Run its command, `cargo test --features postgres --test postgres -- --ignored`. **Pass** when the named test uses two database clients, observes a conflict and reopens the winning revision. Record the job link or the redacted local result. A default test run skips this case.

**14 · Verify memory pagination and isolation**  
Run `cargo test --test memory`. Inspect `sparse_pages` and the shared contract in `tests/memory.rs`. **Pass** when both the memory and SQLite stores return the expected filtered results across cursor boundaries, enforce the namespace bounds covered there, and coexist with checkpoint tables. If only one backend fails, keep the shared assertions and fix that backend first.

**15 · Verify agent, channel and functional behavior**  
Run `cargo test --test agent`, `cargo test --test pregel`, and `cargo test --test functional` independently. **Pass** when tool results retain their call IDs under parallel execution, undeclared actor writes fail before commit, and replay returns the journaled task value. A failure in one suite becomes its own task with the exact test name.

## C. Deliver a monitored subagent that a Rust consumer can actually use

**16 · Build one durable parent/child example**  
After 03, add `examples/monitored_subagent.rs`. Use `tests/subgraph_binding.rs` for the native parent/child setup. Give the parent node the name `supervisor` and the child node `worker`. Use a deterministic child that returns `{"answer":42}`. Call it with `ctx.subgraph(...)` and put the returned answer in parent state. Use a memory checkpointer and the public crate imports. **Pass** when `cargo run --example monitored_subagent` exits 0 and the parent reports 42. The existing `examples/monitored.rs` exercises the other, synchronous graph API.

**17 · Show where each monitored event came from**  
After 16, change its driver to `StateRuntime::stream` with `StreamMode::Tasks` and a positive capacity. Follow the polling loop in `examples/parity.rs`. For task events print workflow, thread, namespace, node and task ID. Read the final state from `StreamItem::Outcome`. **Pass** when running the example once shows a parent and a child on the same thread with distinct workflow/namespace identities, and one successful parent outcome. Drive the workflow once through the stream.

**18 · Turn the monitor behavior into a regression test**  
After 17, add one case to `tests/subgraph_binding.rs` using a capacity of one. Collect structured events and the final outcome in memory. Assert both workflows appear, the child task has a nonempty namespace and task ID, and the outcome contains 42. Avoid assertions about interleaving between independent tasks. **Pass** when `cargo test --test subgraph_binding monitored_child_events -- --exact` executes the new test named `monitored_child_events` and passes.

**19 · Resume a child prompt after reopening SQLite**  
Reuse the test database helper used by `tests/recovery.rs`. In a new test named `sqlite_resumes_child_interrupt`, let the child call `ctx.interrupt` with a review prompt. Capture the interrupt ID from the parent, drop both runtimes, reopen the same file, rebuild the same workflow names, and resume the parent with that ID. **Pass** when `cargo test --test recovery sqlite_resumes_child_interrupt -- --exact` produces the approved value in parent state with no outstanding prompts. The fresh runtime is essential to this assertion.

**20 · Prove installation from a clean application**  
After 16, create a temporary Cargo binary outside the SDK tree. Use the checkout's absolute path in a `emissary` path dependency and declare `serde_json = "1"` and `tokio = { version = "1", features = ["macros", "rt-multi-thread"] }` in that consumer. Use `README.md`'s public approval example and call `review().await` from an async main. Assert the returned `approved` field is true. **Pass** when `cargo run --manifest-path <consumer>/Cargo.toml` succeeds without workspace-only imports. Use an actual path in the command.

**21 · Make the README quickstart runnable as printed**  
After 17 and 20, update only the dependency block, entry point and example links in `README.md`. Give a complete minimal `Cargo.toml` dependency block and `main.rs`. Include the monitored subagent command. **Pass** when copying the printed blocks into a second empty consumer reproduces 20, and the example command from the SDK checkout reproduces 17. For a separate process-level smoke check, run the three existing `approval` example commands in the README using a fresh temporary database. Record that the middle process observes the pending prompt and the last process resumes the ID printed by the first.

## D. Make provider streaming trustworthy

These tasks concern `examples/nvidia_nemotron_client.rs`. The core SDK accepts a model callback. Use local byte fixtures and offline model responses throughout. The original parser decoded each network chunk independently and returned after its first parseable line. The tool-stream test originally checked only the task event count.

**22 · Reproduce the two framing failures**  
After the example compiles, extract its byte-to-event decoding into an example-local helper that the example actually calls. Add two unit tests beside it. Feed two complete SSE events in one byte buffer. Then feed one event split across buffers inside a multibyte UTF-8 character. **Check** with `cargo test --example nvidia_nemotron_client`. **Pass for this test-writing task** when both fixtures exercise the real parser and expose the lost or damaged events. Keep 22 and 23 together before merge.

**23 · Buffer across reads and drain complete events**  
After 22, keep undecoded bytes across network reads, process every complete event, and carry the unfinished suffix into the next read. Decode UTF-8 after assembling complete event data. Handle both LF and CRLF delimiters. Add a fixture in which a delimiter crosses reads. **Pass** when the 22 command returns all expected events in order for every fixture, with the Unicode payload intact.

**24 · Test end-of-stream and malformed data**  
After 23, add a `[DONE]` fixture and one malformed JSON data event. Make the completion marker terminate the stream and surface malformed provider data as a typed or contextual error. **Pass** when the same example test command proves a completion marker yields no extra event and malformed input yields an error visible to the consumer. Avoid printing request credentials or complete provider response bodies in errors.

**25 · Preserve streamed tool calls through the final answer**  
After 23, extend the example-local parsed delta to carry a tool-call index, ID, function name and argument fragments when present. Test two interleaved indexes. Join fragments per index and decode arguments once each call is complete. Pass the reconstructed calls into `AssistantReply.tool_calls`. **Pass** when the example unit tests assert the exact two IDs, names and JSON arguments in the final reply and reject malformed final arguments. Split decoder and accumulation changes into separate handoffs if needed.

**26 · Prove the streamed tool actually ran**  
After 25, strengthen `tests/nvidia_agent_edge_cases.rs::test_streaming_tool_calls_in_chunks`. Use the same tested parsing/assembly path for the fixture where practical. Supply a first model turn requesting `calculate` and a second turn after the tool reply. Count handler executions and inspect the message history. **Pass** when `cargo test --test nvidia_agent_edge_cases test_streaming_tool_calls_in_chunks -- --exact` proves one execution, a result of 25 correlated with `call-1`, and a final assistant reply. A count of task events cannot satisfy this condition.

## E. Turn LangGraph compatibility into independently checkable work

**27 · Establish the pinned comparison baseline**  
Use `tests/parity/requirements.txt`, `tests/parity/compare.py`, and the `parity` CI job. In a clean Python 3.12 environment run `python -m pip install -r tests/parity/requirements.txt`, `cargo build --example parity`, then `python tests/parity/compare.py target/debug/examples/parity` (append `.exe` on Windows). **Pass** when the current 11 input cases match. If the suite grows, record the actual case count and the pin.

**28 · Verify the optional Python bridge independently**  
In the environment from 27, set `PYO3_PYTHON` to that environment's Python executable. Run `cargo test --features upstream-python --test reference_runtime`. **Pass** when the upstream integration test invokes a Rust node and streams its update. Record this in the bridge column of the compatibility ledger.

**29 · Build a behavior-level coverage ledger**  
In `docs/parity.md`, expand one area per handoff. Use the exact source revision linked there. For each user-observable upstream operation list its upstream symbol or test, sample input, expected output/error, Rust entry point, test name and status. Use **native verified**, **native unverified**, **bridge verified**, or **open** with independent native/bridge entries where appropriate. Start with routing, subgraphs, checkpoints, interrupts, streaming, channels, functional tasks, memory, and tool messages. Track external hosted services separately. **Pass per area** when each listed behavior has evidence or an explicit open row and the remaining upstream surface is listed for inventory. A row needs a passing test before it can be marked verified.

**30 · Add one differential interrupt case**  
After 27, extend `tests/parity/compare.py` and `examples/parity.rs` with the same two independent interrupt nodes. Resume one prompt, inspect the remaining prompt, then resume it. Match prompts by their payload and use each backend's actual IDs. Compare the pending prompt payloads and final state. **Pass** when all old cases plus this new case match. Keep any semantic mismatch visible and file it under the precise ledger row.

**31 · Add one differential child-workflow case**  
After 27, implement a parent that calls a child returning a deterministic update in both runners. Compare child output as consumed by the parent and the final parent state. **Pass** when the comparison command from 27 includes the named case and all existing cases remain green. Link the case in the subgraph row of `docs/parity.md`.

**32 · Specify parent-directed Command routing before editing the runtime**  
Use the routing row from 29. In the pinned Python environment, build the smallest child that issues a parent-directed `Command` carrying a state update and destination. Capture observable results for a valid parent destination and invocation without a parent. Record the fixture, state visible at the destination, scheduling behavior and error category. **Pass** when both reference cases run deterministically and another worker can reproduce the expected results. The checkout currently documents this as a reference-backend capability.

**33 · Close one native parity gap at a time**  
Use 32 as the first worked case. Give each letter to a separate session on the same feature branch. If the capture in 32 exposes a different boundary, revise the affected card using that evidence.

- **33a · Capture the native failure.** Add the valid reference fixture to `tests/subgraph_binding.rs`. Assert the final parent state and destination execution count from 32. Record the missing API or failed assertion from `cargo test --test subgraph_binding`.
- **33b · Agree on the public representation.** Inspect how `src/stategraph/graph.rs` represents destinations and outputs. Write a small design note in the handoff showing one existing call, one proposed call, and how old serialized outputs decode. If the change would break existing callers or stored checkpoints, flag the specific break for a maintainer before implementing it.
- **33c · Represent the outgoing route.** Implement the agreed representation with one serde round-trip test and one test for an existing serialized output. Run the relevant test target. Pass when both old and new representations decode as designed.
- **33d · Propagate the child result.** In the subgraph execution path in `src/stategraph/context.rs`, carry the requested route and state update back to the caller. Use a focused test at that boundary. Pass when the parent receives the destination and payload captured in 32.
- **33e · Schedule the parent destination.** Apply the child update at the parent barrier in the scheduling code. Pass when the unmodified 33a assertion succeeds and the destination runs the expected number of times.
- **33f · Verify the error and replay boundaries.** Add the root-without-parent reference case. Add or reuse a recovery test that resumes across the routing boundary and checks the final state. Run `cargo test --test subgraph_binding --test supersteps --test recovery`.
- **33g · Verify parity.** Wire the fixtures into the two runners from 27. Pass when both match the pinned upstream run. Update only the associated ledger row.

**34 · Expand the remaining upstream surface using the same recipe**  
After 29, pick exactly one open row per handoff. Examples already called out in `docs/parity.md` include DeltaChannel behavior, debug stream projections, and semantic memory search. For a channel, record writes, values visible on each step and restart behavior. For a stream mode, record event order constraints and fields. For semantic search, provide a deterministic embedding fixture and expected order. For each row, assign separate reference-fixture, native-test, implementation, and differential-verification tasks as in 32–33. **Pass per row** when the pinned fixture reproduces and both runners agree on its observable contract. Leave adapter, wire-format and hosted-service differences explicit. Full native parity is a separate milestone that requires closing the complete native inventory.

## F. Collect production and release evidence

**35 · Preserve a readable checkpoint from the current format**  
After 10, capture one small format-1 paused journal produced by the unmodified native runtime using synthetic data. Use `tests/recovery.rs` and the public checkpoint store contract to load that fixed fixture into a fresh store. **Pass** when a test named `reads_format_one_checkpoint` can open and resume it using `cargo test --test recovery reads_format_one_checkpoint -- --exact`. Keep the fixture fixed across future format changes so it detects compatibility regressions.

**36 · Measure the cost of a wide superstep**  
After 10, write a small repeatable workload using the `CheckpointStore::append` boundary in `src/checkpoint.rs`. Count append calls and payload bytes accepted by an in-memory store wrapper for 1, 8, 32 and 128 sibling tasks, each returning the same-sized 1 KiB payload. Set the per-step task limit high enough. Use a fresh thread for each size, record total bytes, maximum append size, elapsed time, build mode and machine. **Pass** when another worker can rerun the command and obtain a result for all four widths. `engine.rs` serializes a journal containing completed siblings at successive writes. The measurement determines its impact.

**37 · Qualify the intended deployment**  
Use the workload from 36 and the application's expected fan-out, thread count, backend, and latency/storage budgets. Record these inputs explicitly. Repeat with the deployment backend, concurrent independent threads, and a restart while work is pending. Report throughput, p95 latency, bytes per run and recovery outcome. **Pass** when results meet the deployment owner's stated budgets and reopened work completes correctly. If targets are unavailable, report measured capacity and leave deployment qualification pending. If write volume misses budget, open a focused storage-design task with the measurements and require 10, 12, 13 for supported backends, and 35 to pass after any format change.

**38 · Verify the crate can be packaged**  
After 01 and 07, inspect `Cargo.toml`, `README.md`, and `cargo package --list` from a clean release checkout. Confirm all referenced build inputs are present and local databases, secrets and test outputs are absent. Run `cargo package` to verify the generated crate. If crates.io distribution is intended, the owner supplies the actual license or license file and release metadata before publication. **Pass** when local package verification compiles the archive and its contents match the reviewed list. Publishing is a separate owner action.

**39 · Record the release verdict**  
Collect the revision, platform results from 07, backend results from 12–14, monitored consumer results from 17–21, provider results from 22–26 if shipping that example, parity pin and case results from 27–31, checkpoint compatibility from 35, measured workload from 36–37, and package verification from 38. Report each as passed, failed or blocked with evidence. **Pass** when someone can identify which deployment and native behaviors have been verified, reproduce the checks, and see every open release blocker. Keep the feature backlog visible even after a release candidate passes.
