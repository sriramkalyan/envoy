#![cfg(feature = "postgres")]

use emissary::checkpoint::{CheckpointKey, CheckpointStore, PostgresCheckpointer, StoreError};
use tokio::task::JoinHandle;
use tokio_postgres::{Client, NoTls};
use uuid::Uuid;

#[path = "support/checkpoint_contract.rs"]
mod checkpoint_contract;

async fn connect(url: &str) -> (Client, JoinHandle<Result<(), tokio_postgres::Error>>) {
    let (client, connection) = tokio_postgres::connect(url, NoTls).await.unwrap();
    (client, tokio::spawn(connection))
}

async fn select_schema(client: &Client, schema: &str) {
    client
        .query_one("SELECT set_config('search_path', $1, false)", &[&schema])
        .await
        .unwrap();
}

#[tokio::test]
#[ignore = "requires EMISSARY_TEST_POSTGRES pointing to a disposable PostgreSQL database"]
async fn separate_clients_obey_the_log_contract_and_reopen_the_winning_revision() {
    let url = std::env::var("EMISSARY_TEST_POSTGRES").expect("test database URL");
    let (admin, admin_worker) = connect(&url).await;
    // Only a locally generated UUID enters these two DDL identifiers.
    let schema = format!("emissary_test_{}", Uuid::new_v4().simple());
    admin
        .batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let (first, first_worker) = connect(&url).await;
    let (second, second_worker) = connect(&url).await;
    select_schema(&first, &schema).await;
    select_schema(&second, &schema).await;
    let (first, second) = tokio::try_join!(
        PostgresCheckpointer::new(first),
        PostgresCheckpointer::new(second)
    )
    .unwrap();
    checkpoint_contract::check_contract(&first).await;

    let key = CheckpointKey::new("race", "separate clients", "");
    for (expected, next) in [(None, 1), (Some(1), 2)] {
        let (a, b) = tokio::join!(
            first.append(&key, expected, vec![11]),
            second.append(&key, expected, vec![22])
        );
        let mut winner = None;
        let mut losers = 0;
        for (result, value) in [(a, 11), (b, 22)] {
            match result {
                Ok(version) => {
                    assert_eq!(version, next);
                    assert!(winner.replace(value).is_none());
                }
                Err(StoreError::Conflict {
                    expected: e,
                    actual,
                }) => {
                    assert_eq!(e, expected);
                    assert_eq!(actual, Some(next));
                    losers += 1;
                }
                other => panic!("unexpected result: {other:?}"),
            }
        }
        assert_eq!(losers, 1);
        assert_eq!(
            first.get(&key, next).await.unwrap().unwrap().bytes,
            [winner.unwrap()]
        );
    }
    let committed = first.latest(&key).await.unwrap().unwrap();
    drop(first);
    drop(second);
    first_worker.await.unwrap().unwrap();
    second_worker.await.unwrap().unwrap();

    let (client, worker) = connect(&url).await;
    select_schema(&client, &schema).await;
    let reopened = PostgresCheckpointer::from_client(client);
    assert_eq!(reopened.latest(&key).await.unwrap(), Some(committed));
    assert!(matches!(
        reopened.append(&key, Some(4), vec![99]).await,
        Err(StoreError::Conflict {
            actual: Some(2),
            ..
        })
    ));
    assert!(reopened.get(&key, 5).await.unwrap().is_none());
    drop(reopened);
    worker.await.unwrap().unwrap();
    admin
        .batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    drop(admin);
    admin_worker.await.unwrap().unwrap();
}
