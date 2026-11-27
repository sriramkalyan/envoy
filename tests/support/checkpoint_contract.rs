use emissary::checkpoint::{
    CheckpointKey, CheckpointStore, Snapshot, StoreError, MAX_HISTORY_PAGE,
};

pub async fn check_contract(store: &dyn CheckpointStore) {
    let key = CheckpointKey::new("document workflow", "user's 漢字 thread", "");
    assert!(store.latest(&key).await.unwrap().is_none());
    let first = vec![0, 255, 1];
    assert_eq!(store.append(&key, None, first.clone()).await.unwrap(), 1);
    assert!(matches!(
        store.append(&key, None, vec![99]).await,
        Err(StoreError::Conflict {
            expected: None,
            actual: Some(1)
        })
    ));
    assert_eq!(store.append(&key, Some(1), vec![2]).await.unwrap(), 2);
    assert!(matches!(
        store.append(&key, Some(1), vec![99]).await,
        Err(StoreError::Conflict {
            expected: Some(1),
            actual: Some(2)
        })
    ));
    assert_eq!(
        store.get(&key, 1).await.unwrap().unwrap(),
        Snapshot {
            version: 1,
            bytes: first
        }
    );
    assert!(store.get(&key, u64::MAX).await.unwrap().is_none());
    assert!(store.get(&key, 0).await.unwrap().is_none());
    assert!(store.history(&key, Some(1), 1).await.unwrap().is_empty());
    assert!(store.history(&key, None, 0).await.unwrap().is_empty());

    let isolated_keys = [
        CheckpointKey::new("another workflow", &key.thread_id, ""),
        CheckpointKey::new(&key.workflow, "another thread", ""),
        CheckpointKey::new(&key.workflow, &key.thread_id, "editor/notes"),
    ];
    for isolated in &isolated_keys {
        assert!(store.latest(isolated).await.unwrap().is_none());
        assert_eq!(store.append(isolated, None, Vec::new()).await.unwrap(), 1);
    }
    let end = MAX_HISTORY_PAGE as u64 + 2;
    for version in 3..=end {
        store.append(&key, Some(version - 1), vec![]).await.unwrap();
    }
    let newest = store
        .history(&key, Some(u64::MAX), usize::MAX)
        .await
        .unwrap();
    assert_eq!(newest.len(), MAX_HISTORY_PAGE);
    assert_eq!(newest.first().unwrap().version, end);
    assert_eq!(newest.last().unwrap().version, 3);
    assert_eq!(store.latest(&key).await.unwrap().unwrap(), newest[0]);
    let rest = store.history(&key, Some(3), 10).await.unwrap();
    assert_eq!(rest.iter().map(|s| s.version).collect::<Vec<_>>(), [2, 1]);
}
