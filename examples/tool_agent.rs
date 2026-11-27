//! Run with `cargo run --example tool_agent`. The local model callback requests
//! a typed tool on the first turn and reads its correlated reply on the second.
use emissary::agent::{AgentBuilder, AssistantReply, ToolCall, ToolSpec};
use emissary::checkpoint::MemoryCheckpointer;
use emissary::stategraph::{NodeError, StateRuntime};
use serde::Deserialize;
use serde_json::json;
use std::error::Error;
use std::sync::Arc;

#[derive(Deserialize)]
struct CountWords {
    text: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut agent = AgentBuilder::new(|request, _ctx| async move {
        let last = request.messages.last().ok_or("supply a user message")?;
        if last["role"] == "tool" {
            let count = last["content"]
                .as_str()
                .ok_or("expected a text tool result")?;
            return Ok(AssistantReply::text(format!(
                "The passage has {count} words."
            )));
        }
        let text = last["content"].as_str().ok_or("expected a text passage")?;
        Ok(AssistantReply::calling([ToolCall::new(
            "count-1",
            "word_count",
            json!({"text":text}),
        )]))
    });
    agent.add_tool(
        ToolSpec::new(
            "word_count",
            "Count the words in a passage.",
            json!({"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}),
        ),
        |args: CountWords, ctx| async move {
            ctx.runtime
                .write_custom(json!({"counting":ctx.call_id}))
                .await;
            Ok::<_, NodeError>(json!(args.text.split_whitespace().count()))
        },
    )?;
    let runtime = StateRuntime::new(
        agent.build()?,
        Arc::new(MemoryCheckpointer::default()),
        "editor-v1",
    );
    let result = runtime
        .invoke("demo", json!({"messages":["Rust keeps state explicit."]}))
        .await?;
    let reply = result.state["messages"]
        .as_array()
        .and_then(|history| history.last())
        .and_then(|message| message["content"].as_str())
        .ok_or("expected a final assistant message")?;
    println!("{reply}");
    Ok(())
}
