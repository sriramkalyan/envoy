use emissary::checkpoint::{
    CheckpointKey, CheckpointStore, MemoryCheckpointer, Snapshot, SqliteCheckpointer, StoreError,
};
use std::sync::Arc;
use tokio::runtime::Builder;
use tokio::sync::Barrier;

#[path = "support/storage_file.rs"]
mod storage_file;
use storage_file::TempDb;

#[path = "support/checkpoint_contract.rs"]
mod checkpoint_contract;
use checkpoint_contract::check_contract;

#[test]
fn memory_and_sqlite_obey_the_same_log_contract() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            check_contract(&MemoryCheckpointer::default()).await;
            let sqlite = SqliteCheckpointer::open(":memory:").await.unwrap();
            check_contract(&sqlite).await;
        });
}

#[test]
fn independent_writers_conflict_and_a_new_connection_recovers_the_winner() {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            let db = TempDb::create();
            let key = CheckpointKey::new("decision", "thread", "");
            let first = SqliteCheckpointer::open(&db.0).await.unwrap();
            let second = SqliteCheckpointer::open(&db.0).await.unwrap();
            first.append(&key, None, vec![0]).await.unwrap();

            let gate = Arc::new(Barrier::new(2));
            let mut workers = Vec::new();
            for (store, value) in [(first, 11), (second, 22)] {
                let (gate, key) = (gate.clone(), key.clone());
                workers.push(tokio::spawn(async move {
                    gate.wait().await;
                    (value, store.append(&key, Some(1), vec![value]).await)
                }));
            }
            let mut winners = Vec::new();
            for worker in workers {
                let (value, result) = worker.await.unwrap();
                match result {
                    Ok(2) => winners.push(value),
                    Err(StoreError::Conflict {
                        expected: Some(1),
                        actual: Some(2),
                    }) => {}
                    other => panic!("unexpected append result: {other:?}"),
                }
            }
            assert_eq!(winners.len(), 1);

            let reopened = SqliteCheckpointer::open(&db.0).await.unwrap();
            assert_eq!(
                reopened.latest(&key).await.unwrap().unwrap(),
                Snapshot {
                    version: 2,
                    bytes: winners
                }
            );
            assert_eq!(reopened.get(&key, 1).await.unwrap().unwrap().bytes, [0]);
        });
}
