#[path = "../examples/support/mod.rs"]
mod support;

use emissary::{EventKind, GraphBuilder, Route, RunError, RunOptions};
use support::block_on;

#[test]
fn conditional_cycle_routes_on_updated_state_and_can_run_again() {
    let mut builder = GraphBuilder::<usize>::new("increment");
    builder
        .task(
            "increment",
            |state| async move { Ok(state + 1) },
            Route::branch(["increment", "finish"], |state: &usize| {
                (*state >= 3) as usize
            }),
        )
        .unwrap();
    builder
        .task("finish", |state| async move { Ok(state * 10) }, Route::End)
        .unwrap();
    let graph = builder.build().unwrap();
    assert_eq!(block_on(graph.run(0)).unwrap(), 30);
    assert_eq!(block_on(graph.run(10)).unwrap(), 110);
}

#[test]
fn a_nested_cycle_shares_the_parent_budget_and_reports_its_path() {
    let mut child = GraphBuilder::<()>::new("again");
    child
        .task("again", |_| async { Ok(()) }, Route::next("again"))
        .unwrap();
    let mut parent = GraphBuilder::new("worker");
    parent
        .subgraph("worker", child.build().unwrap(), Route::End)
        .unwrap();
    let graph = parent.build().unwrap();
    let mut events = Vec::new();
    let failure =
        block_on(graph.run_monitored((), RunOptions { max_steps: 2 }, |event| events.push(event)))
            .unwrap_err();
    assert!(
        matches!(failure, RunError::StepLimit { path, limit: 2 } if path == ["worker", "again"])
    );
    assert_eq!(
        events.iter().map(|event| event.kind).collect::<Vec<_>>(),
        [
            EventKind::RunStarted,
            EventKind::NodeStarted,
            EventKind::NodeStarted,
            EventKind::NodeFinished,
            EventKind::NodeFailed,
            EventKind::RunFailed,
        ]
    );
    assert_eq!(events[2].path, ["worker", "again"]);
    assert_eq!(events[5].step, 2);
}

#[test]
fn bad_route_target_is_rejected_before_execution() {
    let mut builder = GraphBuilder::<()>::new("review");
    builder
        .task("review", |_| async { Ok(()) }, Route::next("missing"))
        .unwrap();
    assert!(matches!(
        builder.build(),
        Err(emissary::BuildError::MissingTarget { from, target })
            if from == "review" && target == "missing"
    ));
}

#[test]
fn application_failure_retains_the_original_error() {
    use std::{error::Error, io};

    let mut builder = GraphBuilder::<()>::new("lookup");
    builder
        .task(
            "lookup",
            |_| async { Err(io::Error::from(io::ErrorKind::TimedOut).into()) },
            Route::End,
        )
        .unwrap();
    let error = block_on(builder.build().unwrap().run(())).unwrap_err();
    assert!(matches!(&error, RunError::Node { path, .. } if path.as_slice() == ["lookup"]));
    let cause = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
    assert_eq!(cause.kind(), io::ErrorKind::TimedOut);
}

#[test]
fn invalid_branch_selection_returns_a_contextual_error() {
    let mut builder = GraphBuilder::<()>::new("choose");
    builder
        .task(
            "choose",
            |_| async { Ok(()) },
            Route::branch(["end"], |_| 1),
        )
        .unwrap();
    builder
        .task("end", |_| async { Ok(()) }, Route::End)
        .unwrap();
    let graph = builder.build().unwrap();
    let failure = block_on(graph.run(())).unwrap_err();
    assert!(
        matches!(failure, RunError::InvalidBranch { path, index: 1, choices: 1 } if path == ["choose"])
    );
}
