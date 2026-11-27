#[path = "support/storage_file.rs"]
mod storage_file;

use emissary::checkpoint::{CheckpointKey, CheckpointStore, SqliteCheckpointer};
use emissary::memory::{InMemoryStore, MemoryQuery, MemoryStore, SqliteMemoryStore};
use serde_json::json;
use storage_file::TempDb;

async fn namespaces_and_filters(store: &dyn MemoryStore) {
    let ns = vec!["users".to_owned(), "x%_".to_owned()];
    let mut child = ns.clone();
    child.push("settings".into());
    let neighbor = vec!["users".to_owned(), "x%_y".to_owned()];
    let large = 9_007_199_254_740_993_u64;
    let doc = json!({"id": large, "settings":{"theme":"dark", "lang":"en"}});
    for key in ["a", "a\0", "aa"] {
        store.put(&ns, key, doc.clone()).await.unwrap();
    }
    store.put(&child, "a", doc.clone()).await.unwrap();
    store.put(&neighbor, "a", doc.clone()).await.unwrap();
    let mut search = MemoryQuery {
        prefix: ns.clone(),
        filter: json!({"id":{"$gt":9_007_199_254_740_992.0_f64}, "settings":{"theme":"dark"}})
            .as_object()
            .unwrap()
            .clone(),
        limit: 1,
        ..Default::default()
    };
    let first = store.search(&search).await.unwrap();
    assert_eq!(first.items[0].id.key, "a");
    assert_eq!(first.items[0].id.namespace, ns);
    // Removing the cursor item cannot hide the key starting with its text.
    assert!(store.delete(&ns, "a").await.unwrap());
    assert!(!store.delete(&ns, "a").await.unwrap());
    search.after = first.next;
    search.limit = 20;
    let tail = store.search(&search).await.unwrap();
    assert!(tail.next.is_none());
    let keys: Vec<_> = tail.items.iter().map(|item| item.id.key.as_str()).collect();
    assert_eq!(keys, ["a\0", "aa", "a"]);
    assert_eq!(tail.items[2].id.namespace, child);

    let item = store.get(&ns, "aa").await.unwrap().unwrap();
    store
        .put(&ns, "aa", json!({"theme": "light"}))
        .await
        .unwrap();
    let updated = store.get(&ns, "aa").await.unwrap().unwrap();
    assert_eq!(updated.value, json!({"theme": "light"}));
    assert_eq!(updated.created_at_ms, item.created_at_ms);
    assert!(updated.updated_at_ms >= item.updated_at_ms);
    assert_eq!(
        store.list_namespaces(&ns, None, 1).await.unwrap(),
        std::slice::from_ref(&ns)
    );
    assert_eq!(
        store.list_namespaces(&ns, Some(&ns), 1).await.unwrap(),
        [child.clone()]
    );
    store.delete(&child, "a").await.unwrap();
    assert!(store
        .list_namespaces(&ns, Some(&ns), 1)
        .await
        .unwrap()
        .is_empty());
    assert!(store.put(&[], "bad", doc.clone()).await.is_err());
    assert!(store.put(&["a.b".into()], "bad", doc).await.is_err());
    assert!(store.put(&ns, "scalar", json!(7)).await.is_err());

    let invalid = MemoryQuery {
        filter: json!({"x": {"$unknown": "foo"}})
            .as_object()
            .unwrap()
            .clone(),
        ..Default::default()
    };
    assert!(store.search(&invalid).await.is_err());
}

async fn sparse_pages(store: &dyn MemoryStore) {
    let ns = vec!["sparse".to_owned()];
    for index in 0..513 {
        store
            .put(&ns, &format!("{index:03}"), json!({"index":index}))
            .await
            .unwrap();
    }
    let mut query = MemoryQuery {
        prefix: ns.clone(),
        filter: json!({"index": 512}).as_object().unwrap().clone(),
        ..Default::default()
    };
    let first = store.search(&query).await.unwrap();
    assert!(first.items.is_empty());
    query.after = Some(first.next.expect("more candidates after scan budget"));
    let last = store.search(&query).await.unwrap();
    assert_eq!(last.items.len(), 1);
    assert_eq!(last.items[0].id.key, "512");
    assert!(last.next.is_none());
}

#[tokio::test]
async fn memory_backends_agree_on_filters_cursors_and_namespace_bounds() {
    let memory = InMemoryStore::default();
    namespaces_and_filters(&memory).await;
    sparse_pages(&memory).await;
    let sqlite = SqliteMemoryStore::open(":memory:").await.unwrap();
    namespaces_and_filters(&sqlite).await;
    sparse_pages(&sqlite).await;
}

#[tokio::test]
async fn durable_memory_can_share_a_file_with_thread_checkpoints() {
    let file = TempDb::create();
    let ns = vec!["user".into(), "42".into()];
    let key = CheckpointKey::new("workflow", "thread", "");
    {
        let memory = SqliteMemoryStore::open(&file.0).await.unwrap();
        let checkpoints = SqliteCheckpointer::open(&file.0).await.unwrap();
        memory.put(&ns, "profile", json!({"a": 1})).await.unwrap();
        checkpoints.append(&key, None, vec![3]).await.unwrap();
    }
    let memory = SqliteMemoryStore::open(&file.0).await.unwrap();
    let checkpoints = SqliteCheckpointer::open(&file.0).await.unwrap();
    assert_eq!(
        memory.get(&ns, "profile").await.unwrap().unwrap().value,
        json!({"a": 1})
    );
    assert_eq!(checkpoints.latest(&key).await.unwrap().unwrap().bytes, [3]);
}
