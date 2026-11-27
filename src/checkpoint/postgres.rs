use super::{next_version, CheckpointKey, CheckpointStore, Snapshot, StoreError, MAX_HISTORY_PAGE};
use async_trait::async_trait;
use std::io;
use std::sync::Arc;
use tokio_postgres::{Client, Row};

/// An append-only checkpoint log backed by PostgreSQL. Supply a connected
/// client and drive its connection future for the lifetime of the store.
/// The caller configures TLS, timeouts, and a trusted schema search path.
/// Use short text identifiers suitable for a composite PostgreSQL B-tree key.
/// A transport error after dispatch leaves the commit status unknown. Read
/// the head before retrying an append with externally visible effects.
#[derive(Clone)]
pub struct PostgresCheckpointer {
    client: Arc<Client>,
}

impl PostgresCheckpointer {
    /// Run this migration separately when the application's database role only
    /// has permission to SELECT and INSERT. Clones share one pipelined client.
    pub const SCHEMA: &'static str = "
        CREATE TABLE IF NOT EXISTS rust_langgraph_checkpoints_v1 (
            workflow TEXT COLLATE \"C\" NOT NULL,
            thread_id TEXT COLLATE \"C\" NOT NULL,
            namespace TEXT COLLATE \"C\" NOT NULL,
            version BIGINT NOT NULL CHECK (version > 0),
            payload BYTEA NOT NULL,
            PRIMARY KEY (workflow, thread_id, namespace, version)
        )";

    /// Initialize the schema and use this client. The transaction-level
    /// advisory lock serializes first-time initialization by independent workers.
    pub async fn new(mut client: Client) -> Result<Self, StoreError> {
        let transaction = client.transaction().await?;
        transaction
            .query_one("SELECT pg_advisory_xact_lock(1723904521, 1)", &[])
            .await?;
        transaction.batch_execute(Self::SCHEMA).await?;
        transaction.commit().await?;
        Ok(Self::from_client(client))
    }

    /// Attach to an existing schema without performing DDL or spawning tasks.
    pub fn from_client(client: Client) -> Self {
        Self {
            client: Arc::new(client),
        }
    }

    async fn head_version(&self, key: &CheckpointKey) -> Result<Option<u64>, StoreError> {
        self.client
            .query_opt(
                "SELECT version FROM rust_langgraph_checkpoints_v1
                 WHERE workflow = $1 AND thread_id = $2 AND namespace = $3
                 ORDER BY version DESC LIMIT 1",
                &[&key.workflow, &key.thread_id, &key.namespace],
            )
            .await?
            .map(|row| decode_version(row.try_get(0)?))
            .transpose()
    }
}

fn decode_version(version: i64) -> Result<u64, StoreError> {
    if version > 0 {
        Ok(version as u64)
    } else {
        Err(StoreError::Backend(Box::new(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a positive PostgreSQL checkpoint version",
        ))))
    }
}

fn decode_snapshot(row: Row) -> Result<Snapshot, StoreError> {
    Ok(Snapshot {
        version: decode_version(row.try_get(0)?)?,
        bytes: row.try_get(1)?,
    })
}

#[async_trait]
impl CheckpointStore for PostgresCheckpointer {
    async fn get(&self, key: &CheckpointKey, version: u64) -> Result<Option<Snapshot>, StoreError> {
        key.validate()?;
        let Ok(version) = i64::try_from(version) else {
            return Ok(None);
        };
        self.client
            .query_opt(
                "SELECT version, payload FROM rust_langgraph_checkpoints_v1
                 WHERE workflow = $1 AND thread_id = $2 AND namespace = $3 AND version = $4",
                &[&key.workflow, &key.thread_id, &key.namespace, &version],
            )
            .await?
            .map(decode_snapshot)
            .transpose()
    }

    async fn history(
        &self,
        key: &CheckpointKey,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<Snapshot>, StoreError> {
        key.validate()?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let ceiling = before
            .and_then(|v| i64::try_from(v.saturating_sub(1)).ok())
            .unwrap_or(i64::MAX);
        let limit = limit.min(MAX_HISTORY_PAGE) as i64;
        self.client
            .query(
                "SELECT version, payload FROM rust_langgraph_checkpoints_v1
                 WHERE workflow = $1 AND thread_id = $2 AND namespace = $3 AND version <= $4
                 ORDER BY version DESC LIMIT $5",
                &[
                    &key.workflow,
                    &key.thread_id,
                    &key.namespace,
                    &ceiling,
                    &limit,
                ],
            )
            .await?
            .into_iter()
            .map(decode_snapshot)
            .collect()
    }

    async fn append(
        &self,
        key: &CheckpointKey,
        expected: Option<u64>,
        bytes: Vec<u8>,
    ) -> Result<u64, StoreError> {
        key.validate()?;
        let Some(candidate) = expected
            .unwrap_or(0)
            .checked_add(1)
            .and_then(|v| i64::try_from(v).ok())
        else {
            return next_version(expected, self.head_version(key).await?);
        };
        let previous = expected.map(|v| v as i64);
        // The comparison rejects gaps; the composite unique index arbitrates
        // concurrent writers that observed the same head (including no head).
        let row = self
            .client
            .query_one(
                "WITH head AS (
                    SELECT MAX(version) AS previous FROM rust_langgraph_checkpoints_v1
                    WHERE workflow = $1 AND thread_id = $2 AND namespace = $3
                 ), inserted AS (
                    INSERT INTO rust_langgraph_checkpoints_v1
                        (workflow, thread_id, namespace, version, payload)
                    SELECT $1::text, $2::text, $3::text, $4::bigint, $5::bytea FROM head
                    WHERE head.previous IS NOT DISTINCT FROM $6::bigint
                    ON CONFLICT (workflow, thread_id, namespace, version) DO NOTHING
                    RETURNING version
                 )
                 SELECT (SELECT version FROM inserted), head.previous FROM head",
                &[
                    &key.workflow,
                    &key.thread_id,
                    &key.namespace,
                    &candidate,
                    &bytes,
                    &previous,
                ],
            )
            .await?;
        if let Some(version) = row.try_get::<_, Option<i64>>(0)? {
            return decode_version(version);
        }
        let observed = row
            .try_get::<_, Option<i64>>(1)?
            .map(decode_version)
            .transpose()?;
        // ON CONFLICT can see the winning row before the read snapshot of the
        // statement can. A fresh statement can report that committed version.
        let actual = if observed == expected {
            self.head_version(key).await?
        } else {
            observed
        };
        Err(StoreError::Conflict { expected, actual })
    }
}
