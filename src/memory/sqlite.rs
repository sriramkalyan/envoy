use super::{
    collect_page, now_ms, validate_address, validate_cursor, validate_document, MemoryError,
    MemoryId, MemoryItem, MemoryPage, MemoryQuery, MemoryStore, MAX_PAGE_SIZE, MAX_SCAN_SIZE,
};
use crate::checkpoint::SqliteDatabase;
use async_trait::async_trait;
use rusqlite::{params, types::Type, OptionalExtension, Row};
use serde_json::Value;
use std::io;
use std::path::Path;

const SCHEMA: &str = "
    BEGIN IMMEDIATE;
    CREATE TABLE IF NOT EXISTS rust_langgraph_memory_items_v1 (
        namespace BLOB NOT NULL,
        key TEXT NOT NULL,
        value TEXT NOT NULL CHECK (json_valid(value) AND json_type(value) = 'object'),
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL CHECK (updated_at >= created_at),
        PRIMARY KEY (namespace, key)
    ) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS rust_langgraph_memory_namespaces_v1 (
        namespace BLOB PRIMARY KEY
    ) WITHOUT ROWID;
    CREATE TRIGGER IF NOT EXISTS rust_langgraph_memory_insert_v1
        AFTER INSERT ON rust_langgraph_memory_items_v1 BEGIN
          INSERT OR IGNORE INTO rust_langgraph_memory_namespaces_v1 VALUES (NEW.namespace);
        END;
    CREATE TRIGGER IF NOT EXISTS rust_langgraph_memory_delete_v1
        AFTER DELETE ON rust_langgraph_memory_items_v1
        WHEN NOT EXISTS (SELECT 1 FROM rust_langgraph_memory_items_v1 WHERE namespace = OLD.namespace)
        BEGIN
          DELETE FROM rust_langgraph_memory_namespaces_v1 WHERE namespace = OLD.namespace;
        END;
    COMMIT;";

/// Indexed, persistent JSON memory for a local SQLite database. May use the
/// same file as a checkpointer. Clones share a connection and worker queue.
#[derive(Clone)]
pub struct SqliteMemoryStore {
    db: SqliteDatabase,
}

impl SqliteMemoryStore {
    pub async fn open(path: impl AsRef<Path>) -> Result<Self, MemoryError> {
        Ok(Self {
            db: SqliteDatabase::open(path, SCHEMA).await?,
        })
    }
}

// Every label is nonempty UTF-8 and excludes NUL. A NUL terminator preserves
// tuple lexicographic order and makes whole-label prefix ranges unambiguous.
fn encode(namespace: &[String]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for label in namespace {
        bytes.extend_from_slice(label.as_bytes());
        bytes.push(0);
    }
    bytes
}

fn upper_bound(prefix: &[String]) -> Vec<u8> {
    let mut bound = encode(prefix);
    if let Some(terminator) = bound.last_mut() {
        *terminator = 1;
    } else {
        bound.push(255); // Larger than the first byte of any UTF-8 string.
    }
    bound
}

fn decode(bytes: &[u8]) -> rusqlite::Result<Vec<String>> {
    let fail = |error| rusqlite::Error::FromSqlConversionFailure(0, Type::Blob, Box::new(error));
    let labels = bytes.strip_suffix(&[0]).ok_or_else(|| {
        fail(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid namespace encoding",
        ))
    })?;
    let mut namespace = Vec::new();
    for label in labels.split(|b| *b == 0) {
        let text = std::str::from_utf8(label)
            .map_err(|e| fail(io::Error::new(io::ErrorKind::InvalidData, e)))?;
        namespace.push(text.to_owned());
    }
    validate_address(&namespace)
        .map_err(|e| fail(io::Error::new(io::ErrorKind::InvalidData, e)))?;
    Ok(namespace)
}

fn read_item(row: &Row<'_>) -> rusqlite::Result<MemoryItem> {
    let encoded: Vec<u8> = row.get(0)?;
    let json: String = row.get(2)?;
    let value = serde_json::from_str(&json)
        .map_err(|e| rusqlite::Error::FromSqlConversionFailure(2, Type::Text, Box::new(e)))?;
    Ok(MemoryItem {
        id: MemoryId {
            namespace: decode(&encoded)?,
            key: row.get(1)?,
        },
        value,
        created_at_ms: row.get(3)?,
        updated_at_ms: row.get(4)?,
    })
}

#[async_trait]
impl MemoryStore for SqliteMemoryStore {
    async fn get(
        &self,
        namespace: &[String],
        key: &str,
    ) -> Result<Option<MemoryItem>, MemoryError> {
        validate_address(namespace)?;
        let (namespace, key) = (encode(namespace), key.to_owned());
        self.db
            .with_connection(move |conn| {
                Ok(conn
                    .query_row(
                        "SELECT namespace, key, value, created_at, updated_at
                         FROM rust_langgraph_memory_items_v1 WHERE namespace = ?1 AND key = ?2",
                        params![namespace, key],
                        read_item,
                    )
                    .optional()?)
            })
            .await
    }

    async fn put(&self, namespace: &[String], key: &str, value: Value) -> Result<(), MemoryError> {
        validate_document(namespace, &value)?;
        let (namespace, key) = (encode(namespace), key.to_owned());
        self.db
            .with_connection(move |conn| {
                let json = serde_json::to_string(&value)?;
                conn.execute(
                    "INSERT INTO rust_langgraph_memory_items_v1
                       (namespace, key, value, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?4)
                     ON CONFLICT(namespace, key) DO UPDATE SET
                       value = excluded.value,
                       updated_at = max(updated_at, excluded.updated_at)",
                    params![namespace, key, json, now_ms()?],
                )?;
                Ok(())
            })
            .await
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<bool, MemoryError> {
        validate_address(namespace)?;
        let (namespace, key) = (encode(namespace), key.to_owned());
        self.db
            .with_connection(move |conn| {
                let count = conn.execute(
                    "DELETE FROM rust_langgraph_memory_items_v1 WHERE namespace = ?1 AND key = ?2",
                    params![namespace, key],
                )?;
                Ok(count > 0)
            })
            .await
    }

    async fn search(&self, query: &MemoryQuery) -> Result<MemoryPage, MemoryError> {
        query.validate()?;
        let query = query.clone();
        self.db
            .with_connection(move |conn| {
                let (lower, key) = match &query.after {
                    Some(cursor) => {
                        // NUL is the smallest possible extension of a UTF-8 key.
                        let mut next = cursor.key.clone();
                        next.push('\0');
                        (encode(&cursor.namespace), next)
                    }
                    None => (encode(&query.prefix), String::new()),
                };
                let upper = upper_bound(&query.prefix);
                let mut stmt = conn.prepare_cached(
                    "SELECT namespace, key, value, created_at, updated_at
                     FROM rust_langgraph_memory_items_v1
                     WHERE (namespace, key) >= (?1, ?2) AND namespace < ?3
                     ORDER BY namespace, key LIMIT ?4",
                )?;
                let candidates = stmt.query_map(
                    params![lower, key, upper, MAX_SCAN_SIZE as i64 + 1],
                    read_item,
                )?;
                collect_page(&query, candidates.map(|row| row.map_err(MemoryError::from)))
            })
            .await
    }

    async fn list_namespaces(
        &self,
        prefix: &[String],
        after: Option<&[String]>,
        limit: usize,
    ) -> Result<Vec<Vec<String>>, MemoryError> {
        validate_cursor(prefix, after)?;
        let upper = upper_bound(prefix);
        let mut lower = encode(after.unwrap_or(prefix));
        if after.is_some() {
            lower.push(0); // Exclude the cursor and include its descendants.
        }
        let limit = limit.min(MAX_PAGE_SIZE) as i64;
        self.db
            .with_connection(move |conn| {
                let mut stmt = conn.prepare_cached(
                    "SELECT namespace FROM rust_langgraph_memory_namespaces_v1
                     WHERE namespace >= ?1 AND namespace < ?2 ORDER BY namespace LIMIT ?3",
                )?;
                let result = stmt.query_map(params![lower, upper, limit], |row| {
                    let bytes: Vec<u8> = row.get(0)?;
                    decode(&bytes)
                })?;
                Ok(result.collect::<rusqlite::Result<Vec<_>>>()?)
            })
            .await
    }
}
