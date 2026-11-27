use emissary::checkpoint::MemoryCheckpointer;
use emissary::functional::{Entrypoint, Final};
use emissary::stategraph::{NodeError, RunStatus};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[tokio::test]
async fn replay_reuses_task_result_and_preserves_distinct_previous_value() {
    let counter = Arc::new(AtomicUsize::new(0));
    let invocations = counter.clone();
    let app = Entrypoint::new(
        "review-v1",
        Arc::new(MemoryCheckpointer::default()),
        move |input, previous, mut ctx| {
            let counter = counter.clone();
            async move {
                let result = ctx
                    .task("draft", input, |id, prompt| async move {
                        assert!(!id.is_empty());
                        counter.fetch_add(1, Ordering::SeqCst);
                        Ok(prompt)
                    })
                    .await?;
                let approved = ctx.interrupt(result.clone())?;
                if approved != json!(true) {
                    return Err(NodeError::from("rejected"));
                }
                Ok(Final {
                    value: result,
                    save: json!(previous.and_then(|v| v.as_u64()).unwrap_or(0) + 1),
                })
            }
        },
    )
    .unwrap();
    for n in 1..=2 {
        let paused = app.invoke("session", json!("draft")).await.unwrap();
        assert_eq!(paused.value, None);
        assert_eq!(paused.snapshot.status, RunStatus::Interrupted);
        let id = paused.snapshot.interrupts[0].id.clone();
        let result = app
            .resume("session", BTreeMap::from([(id, Value::Bool(true))]))
            .await
            .unwrap();
        assert_eq!(result.value, Some(json!("draft")));
        assert_eq!(result.snapshot.state["previous"], json!(n));
        assert_eq!(invocations.load(Ordering::SeqCst), n);
    }
}
