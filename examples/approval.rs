use emissary::checkpoint::SqliteCheckpointer;
use emissary::stategraph::{NodeOutput, StateGraph, StateRuntime, END, START};
use serde_json::json;
use std::collections::BTreeMap;
use std::error::Error;
use std::sync::Arc;

// Separate invocations deliberately open a new connection and rebuild the
// graph. All run state, including interrupt IDs, lives in the database.
#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, thread, command, rest @ ..] = args.as_slice() else {
        return Err(
            "usage: approval DATABASE THREAD start TEXT | status | answer ID yes|no".into(),
        );
    };
    let mut graph = StateGraph::with_channels(["draft", "approved"]);
    graph.add_node("review", |state, mut ctx| async move {
        let answer = ctx.interrupt(json!({"approve":state["draft"]}))?;
        Ok(NodeOutput::update(json!({"approved":answer})))
    })?;
    graph.add_edge(START, "review")?.add_edge("review", END)?;
    let db = SqliteCheckpointer::open(path).await?;
    let app = StateRuntime::new(graph.compile()?, Arc::new(db), "editor-v1");
    let result = match (command.as_str(), rest) {
        ("start", [draft]) => app.invoke(thread, json!({"draft":draft})).await?,
        ("status", []) => app.get_state(thread).await?.ok_or("thread not found")?,
        ("answer", [id, answer]) if matches!(answer.as_str(), "yes" | "no") => {
            app.resume(
                thread,
                BTreeMap::from([(id.clone(), json!(answer == "yes"))]),
            )
            .await?
        }
        _ => return Err("expected start TEXT, status, or answer ID yes|no".into()),
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
