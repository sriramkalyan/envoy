mod support;

use emissary::{GraphBuilder, Route, RunOptions};
use std::error::Error;

#[derive(Default)]
struct Draft {
    text: String,
    revisions: usize,
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut editor = GraphBuilder::<Draft>::new("revise");
    editor.task(
        "revise",
        |mut draft| async move {
            draft.text = draft.text.trim().to_owned();
            draft.text.push('.');
            draft.revisions += 1;
            Ok(draft)
        },
        Route::End,
    )?;

    let mut workflow = GraphBuilder::<Draft>::new("review");
    workflow.task(
        "review",
        |draft| async move { Ok(draft) },
        Route::branch(["editor", "deliver"], |draft: &Draft| {
            draft.text.ends_with('.') as usize
        }),
    )?;
    workflow.subgraph("editor", editor.build()?, Route::next("review"))?;
    workflow.task("deliver", |draft| async move { Ok(draft) }, Route::End)?;

    let graph = workflow.build()?;
    let input = Draft {
        text: "  Rust agents can delegate  ".into(),
        ..Default::default()
    };
    let draft = support::block_on(graph.run_monitored(
        input,
        RunOptions { max_steps: 10 },
        |event| eprintln!("{event:?}"),
    ))?;
    println!("{} ({} revision)", draft.text, draft.revisions);
    Ok(())
}
