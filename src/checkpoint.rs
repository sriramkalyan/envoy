//! Versioned, append-only checkpoint storage.
//!
//! Versions are local to a workflow, thread, and checkpoint namespace. An append
//! atomically compares the caller's expected head with the current head and
//! commits the new snapshot only when they match. Each version is immutable.

#[cfg(feature = "postgres")]
mod postgres;
#[cfg(feature = "postgres")]
pub use postgres::PostgresCheckpointer;

use async_trait::async_trait;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension, Row, TransactionBehavior};
use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio::runtime::Handle;
use tokio::sync::{Mutex, RwLock};

/// Maximum snapshots returned in one history page. Use the oldest returned
/// version as the next exclusive cursor to read further.
pub const MAX_HISTORY_PAGE: usize = 256;

/// Identity of an independent checkpoint log. An empty namespace selects the root.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CheckpointKey {
    pub workflow: String,
    pub thread_id: String,
    pub namespace: String,
}

impl CheckpointKey {
    pub fn new(
        workflow: impl Into<String>,
        thread_id: impl Into<String>,
        namespace: impl Into<String>,
    ) -> Self {
        Self {
            workflow: workflow.into(),
            thread_id: thread_id.into(),
            namespace: namespace.into(),
        }
    }

    fn validate(&self) -> Result<(), StoreError> {
        if self.workflow.is_empty() {
            return Err(StoreError::InvalidKey("workflow must be nonempty"));
        }
        if self.thread_id.is_empty() {
            return Err(StoreError::InvalidKey("thread_id must be nonempty"));
        }
        Ok(())
    }
}

/// Opaque application bytes in one immutable checkpoint.
#[derive(Clone, PartialEq, Eq)]
pub struct Snapshot {
    pub version: u64,
    pub bytes: Vec<u8>,
}

impl fmt::Debug for Snapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Snapshot")
            .field("version", &self.version)
            .field("byte_length", &self.bytes.len())
            .finish()
    }
}

/// Checkpoint operations distinguish stale writes from execution and database errors.
#[derive(Debug)]
#[non_exhaustive]
pub enum StoreError {
    #[cfg(feature = "postgres")]
    Postgres(tokio_postgres::Error),
    Conflict {
        expected: Option<u64>,
        actual: Option<u64>,
    },
    InvalidKey(&'static str),
    VersionExhausted,
    NoRuntime,
    JournalMode(String),
    Database(rusqlite::Error),
    Worker(tokio::task::JoinError),
    /// Error from an application-provided storage implementation.
    Backend(Box<dyn Error + Send + Sync>),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(feature = "postgres")]
            Self::Postgres(error) => write!(f, "Postgres checkpoint error: {error}"),
            Self::Conflict { expected, actual } => {
                write!(f, "expected checkpoint head {expected:?}, found {actual:?}")
            }
            Self::InvalidKey(reason) => write!(f, "invalid checkpoint key: {reason}"),
            Self::VersionExhausted => f.write_str("checkpoint version limit reached"),
            Self::NoRuntime => f.write_str("SQLite storage requires a Tokio runtime"),
            Self::JournalMode(mode) => write!(f, "SQLite could not enable WAL (mode {mode:?})"),
            Self::Database(error) => write!(f, "SQLite storage error: {error}"),
            Self::Worker(error) => write!(f, "storage worker failed: {error}"),
            Self::Backend(error) => write!(f, "checkpoint backend failed: {error}"),
        }
    }
}

impl Error for StoreError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            #[cfg(feature = "postgres")]
            Self::Postgres(error) => Some(error),
            Self::Database(error) => Some(error),
            Self::Worker(error) => Some(error),
            Self::Backend(error) => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl From<rusqlite::Error> for StoreError {
    fn from(value: rusqlite::Error) -> Self {
        Self::Database(value)
    }
}

#[cfg(feature = "postgres")]
impl From<tokio_postgres::Error> for StoreError {
    fn from(value: tokio_postgres::Error) -> Self {
        Self::Postgres(value)
    }
}

impl From<tokio::task::JoinError> for StoreError {
    fn from(value: tokio::task::JoinError) -> Self {
        Self::Worker(value)
    }
}

/// Thread-safe storage shared by graph runs. Payload encoding belongs to the caller.
#[async_trait]
pub trait CheckpointStore: Send + Sync {
    /// Return the newest committed snapshot, if any.
    async fn latest(&self, key: &CheckpointKey) -> Result<Option<Snapshot>, StoreError> {
        Ok(self.history(key, None, 1).await?.into_iter().next())
    }

    /// Return one immutable version. Unknown versions yield `None`.
    async fn get(&self, key: &CheckpointKey, version: u64) -> Result<Option<Snapshot>, StoreError>;

    /// Return snapshots newest first with version strictly less than `before`.
    /// The page contains at most `min(limit, MAX_HISTORY_PAGE)` items.
    async fn history(
        &self,
        key: &CheckpointKey,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<Snapshot>, StoreError>;

    /// Atomically append if the head matches `expected`. Use `None` to create
    /// a log. The first version is 1. On conflict, no bytes are committed.
    async fn append(
        &self,
        key: &CheckpointKey,
        expected: Option<u64>,
        bytes: Vec<u8>,
    ) -> Result<u64, StoreError>;
}

fn next_version(expected: Option<u64>, actual: Option<u64>) -> Result<u64, StoreError> {
    if actual != expected {
        return Err(StoreError::Conflict { expected, actual });
    }
    // SQLite INTEGER is signed. Use the same ceiling for all backends.
    actual
        .unwrap_or(0)
        .checked_add(1)
        .filter(|next| *next <= i64::MAX as u64)
        .ok_or(StoreError::VersionExhausted)
}

/// Process-local storage. Clones share the same histories.
#[derive(Default, Clone)]
pub struct MemoryCheckpointer {
    logs: Arc<RwLock<HashMap<CheckpointKey, Vec<Snapshot>>>>,
}

#[async_trait]
impl CheckpointStore for MemoryCheckpointer {
    async fn get(&self, key: &CheckpointKey, version: u64) -> Result<Option<Snapshot>, StoreError> {
        key.validate()?;
        let index = version.checked_sub(1).and_then(|v| usize::try_from(v).ok());
        let logs = self.logs.read().await;
        Ok(index.and_then(|i| logs.get(key)?.get(i)).cloned())
    }

    async fn history(
        &self,
        key: &CheckpointKey,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<Snapshot>, StoreError> {
        key.validate()?;
        let logs = self.logs.read().await;
        let Some(entries) = logs.get(key) else {
            return Ok(Vec::new());
        };
        let count = before
            .and_then(|cursor| usize::try_from(cursor.saturating_sub(1)).ok())
            .unwrap_or(usize::MAX)
            .min(entries.len());
        Ok(entries[..count]
            .iter()
            .rev()
            .take(limit.min(MAX_HISTORY_PAGE))
            .cloned()
            .collect())
    }

    async fn append(
        &self,
        key: &CheckpointKey,
        expected: Option<u64>,
        bytes: Vec<u8>,
    ) -> Result<u64, StoreError> {
        key.validate()?;
        let mut logs = self.logs.write().await;
        let actual = logs.get(key).and_then(|log| log.last()).map(|s| s.version);
        let version = next_version(expected, actual)?;
        logs.entry(key.clone())
            .or_default()
            .push(Snapshot { version, bytes });
        Ok(version)
    }
}

/// SQLite checkpoints on a local filesystem. Clones share a connection. Independent
/// connections and processes coordinate through SQLite write transactions.
///
/// Open the database and perform all operations inside a Tokio runtime. Calls
/// queue asynchronously on the connection and perform disk I/O on blocking
/// workers. Dropping an append future after dispatch can still commit its write.
/// Read the current head before attempting recovery after cancellation.
#[derive(Clone)]
pub struct SqliteCheckpointer {
    db: SqliteDatabase,
}

impl SqliteCheckpointer {
    /// Open or initialize a database, using WAL journaling and full commit sync
    /// on disk. SQLite's in-memory database path is also supported.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
        let db = SqliteDatabase::open(
            path,
            "CREATE TABLE IF NOT EXISTS rust_langgraph_checkpoints_v1 (
                 workflow TEXT NOT NULL,
                 thread_id TEXT NOT NULL,
                 namespace TEXT NOT NULL,
                 version INTEGER NOT NULL CHECK (version > 0),
                 payload BLOB NOT NULL,
                 PRIMARY KEY (workflow, thread_id, namespace, version)
             ) WITHOUT ROWID;",
        )
        .await?;
        Ok(Self { db })
    }
}

// Both SQLite stores use an asynchronous admission queue before dispatching a
// blocking worker, so waiting for the connection cannot exhaust the blocking pool.
#[derive(Clone)]
pub(crate) struct SqliteDatabase {
    connection: Arc<Mutex<Connection>>,
}

impl SqliteDatabase {
    pub(crate) async fn open(
        path: impl AsRef<Path>,
        schema: &'static str,
    ) -> Result<Self, StoreError> {
        let path = path.as_ref().to_path_buf();
        let handle = Handle::try_current().map_err(|_| StoreError::NoRuntime)?;
        let connection = handle
            .spawn_blocking(move || -> Result<Connection, StoreError> {
                let memory = path == Path::new(":memory:");
                let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
                    | OpenFlags::SQLITE_OPEN_CREATE
                    | OpenFlags::SQLITE_OPEN_NO_MUTEX;
                let conn = Connection::open_with_flags(path, flags)?;
                conn.busy_timeout(Duration::from_secs(5))?;
                let mode: String =
                    conn.query_row("PRAGMA journal_mode = WAL", [], |row| row.get(0))?;
                if mode != "wal" && !(memory && mode == "memory") {
                    return Err(StoreError::JournalMode(mode));
                }
                conn.execute_batch("PRAGMA synchronous = FULL;")?;
                conn.execute_batch(schema)?;
                Ok(conn)
            })
            .await??;
        Ok(Self {
            connection: Arc::new(Mutex::new(connection)),
        })
    }

    pub(crate) async fn with_connection<T, E, F>(&self, operation: F) -> Result<T, E>
    where
        F: FnOnce(&mut Connection) -> Result<T, E> + Send + 'static,
        T: Send + 'static,
        E: From<StoreError> + Send + 'static,
    {
        let handle = Handle::try_current().map_err(|_| E::from(StoreError::NoRuntime))?;
        let mut connection = self.connection.clone().lock_owned().await;
        handle
            .spawn_blocking(move || operation(&mut connection))
            .await
            .map_err(|error| E::from(StoreError::Worker(error)))?
    }
}

fn read_version(row: &Row<'_>) -> rusqlite::Result<u64> {
    let version: i64 = row.get(0)?;
    if version < 1 {
        return Err(rusqlite::Error::IntegralValueOutOfRange(0, version));
    }
    Ok(version as u64)
}

fn read_snapshot(row: &Row<'_>) -> rusqlite::Result<Snapshot> {
    Ok(Snapshot {
        version: read_version(row)?,
        bytes: row.get(1)?,
    })
}

#[async_trait]
impl CheckpointStore for SqliteCheckpointer {
    async fn get(&self, key: &CheckpointKey, version: u64) -> Result<Option<Snapshot>, StoreError> {
        key.validate()?;
        let Ok(version) = i64::try_from(version) else {
            return Ok(None);
        };
        let key = key.clone();
        self.db
            .with_connection(move |connection| {
                let snapshot = connection
                    .query_row(
                        "SELECT version, payload FROM rust_langgraph_checkpoints_v1
                     WHERE workflow = ?1 AND thread_id = ?2 AND namespace = ?3 AND version = ?4",
                        params![key.workflow, key.thread_id, key.namespace, version],
                        read_snapshot,
                    )
                    .optional()?;
                Ok(snapshot)
            })
            .await
    }

    async fn history(
        &self,
        key: &CheckpointKey,
        before: Option<u64>,
        limit: usize,
    ) -> Result<Vec<Snapshot>, StoreError> {
        key.validate()?;
        let key = key.clone();
        let ceiling = before
            .and_then(|v| i64::try_from(v.saturating_sub(1)).ok())
            .unwrap_or(i64::MAX);
        let page_size = limit.min(MAX_HISTORY_PAGE) as i64;
        self.db
            .with_connection(move |connection| {
                let mut stmt = connection.prepare_cached(
                    "SELECT version, payload FROM rust_langgraph_checkpoints_v1
                 WHERE workflow = ?1 AND thread_id = ?2 AND namespace = ?3 AND version <= ?4
                 ORDER BY version DESC LIMIT ?5",
                )?;
                let rows = stmt.query_map(
                    params![
                        key.workflow,
                        key.thread_id,
                        key.namespace,
                        ceiling,
                        page_size
                    ],
                    read_snapshot,
                )?;
                Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
            })
            .await
    }

    async fn append(
        &self,
        key: &CheckpointKey,
        expected: Option<u64>,
        bytes: Vec<u8>,
    ) -> Result<u64, StoreError> {
        key.validate()?;
        let key = key.clone();
        self.db
            .with_connection(move |connection| {
                // Obtain the write reservation before reading the head. A writer on
                // another connection must commit or roll back before this read.
                let transaction =
                    connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
                let actual = transaction
                    .query_row(
                        "SELECT version FROM rust_langgraph_checkpoints_v1
                     WHERE workflow = ?1 AND thread_id = ?2 AND namespace = ?3
                     ORDER BY version DESC LIMIT 1",
                        params![key.workflow, key.thread_id, key.namespace],
                        read_version,
                    )
                    .optional()?;
                let version = next_version(expected, actual)?;
                transaction.execute(
                    "INSERT INTO rust_langgraph_checkpoints_v1
                 (workflow, thread_id, namespace, version, payload) VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![
                        key.workflow,
                        key.thread_id,
                        key.namespace,
                        version as i64,
                        bytes
                    ],
                )?;
                transaction.commit()?;
                Ok(version)
            })
            .await
    }
}
