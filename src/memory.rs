//! Long-term JSON memory shared across workflow threads. A namespace is a
//! sequence of labels, so prefix searches match whole labels. Items are
//! ordered by namespace, then key. Use the returned cursor for the next page,
//! including when a sparse filter returns an empty page.
//!
//! Both stores return at most 256 items and examine at most 512 candidates per
//! search (plus one lookahead). Cursors remain valid if the cursor item is
//! deleted. Each page reflects the data present at the time it is read.

mod filter;
mod sqlite;

pub use sqlite::SqliteMemoryStore;

use crate::checkpoint::StoreError;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::RwLock;

pub const MAX_PAGE_SIZE: usize = 256;
pub const MAX_SCAN_SIZE: usize = 512;

/// Stable address of a document and exclusive search cursor.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct MemoryId {
    pub namespace: Vec<String>,
    pub key: String,
}

impl MemoryId {
    fn from_parts(namespace: &[String], key: &str) -> Self {
        Self {
            namespace: namespace.to_owned(),
            key: key.to_owned(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryItem {
    pub id: MemoryId,
    pub value: Value,
    /// Unix time in milliseconds. Replacing a document preserves this time.
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryQuery {
    pub prefix: Vec<String>,
    /// A conjunction of field conditions. Nested objects match by subset.
    /// Comparison operators are $eq, $ne, $gt, $gte, $lt, and $lte.
    /// Ordering operators accept numbers. Missing fields compare as null.
    pub filter: Map<String, Value>,
    /// Exclusive cursor from a previous page under the same prefix and filter.
    pub after: Option<MemoryId>,
    pub limit: usize,
}

impl Default for MemoryQuery {
    fn default() -> Self {
        Self {
            prefix: Vec::new(),
            filter: Map::new(),
            after: None,
            limit: 10,
        }
    }
}

impl MemoryQuery {
    fn validate(&self) -> Result<(), MemoryError> {
        validate_cursor(
            &self.prefix,
            self.after.as_ref().map(|id| id.namespace.as_slice()),
        )?;
        filter::validate(&self.filter)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryPage {
    pub items: Vec<MemoryItem>,
    /// Last examined item when more candidates exist. This can identify an
    /// item excluded by the filter.
    pub next: Option<MemoryId>,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum MemoryError {
    Invalid(&'static str),
    UnknownOperator(String),
    Storage(StoreError),
    Encoding(serde_json::Error),
    Clock,
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => f.write_str(reason),
            Self::UnknownOperator(op) => write!(f, "unsupported memory filter operator {op:?}"),
            Self::Storage(error) => fmt::Display::fmt(error, f),
            Self::Encoding(error) => write!(f, "invalid memory JSON: {error}"),
            Self::Clock => f.write_str("system clock cannot be expressed in Unix milliseconds"),
        }
    }
}

impl Error for MemoryError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Encoding(error) => Some(error),
            _ => None,
        }
    }
}

impl From<StoreError> for MemoryError {
    fn from(error: StoreError) -> Self {
        Self::Storage(error)
    }
}

impl From<rusqlite::Error> for MemoryError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Storage(StoreError::Database(error))
    }
}

impl From<serde_json::Error> for MemoryError {
    fn from(error: serde_json::Error) -> Self {
        Self::Encoding(error)
    }
}

#[async_trait]
pub trait MemoryStore: Send + Sync {
    async fn get(&self, namespace: &[String], key: &str)
        -> Result<Option<MemoryItem>, MemoryError>;

    /// Insert or atomically replace a JSON object at this address.
    async fn put(&self, namespace: &[String], key: &str, value: Value) -> Result<(), MemoryError>;

    /// Remove one document and return whether it existed.
    async fn delete(&self, namespace: &[String], key: &str) -> Result<bool, MemoryError>;

    async fn search(&self, query: &MemoryQuery) -> Result<MemoryPage, MemoryError>;

    /// Return distinct, populated namespaces in ascending order. Supply the last
    /// namespace from a page as the exclusive cursor to read the next page.
    async fn list_namespaces(
        &self,
        prefix: &[String],
        after: Option<&[String]>,
        limit: usize,
    ) -> Result<Vec<Vec<String>>, MemoryError>;
}

fn validate_labels(namespace: &[String]) -> Result<(), MemoryError> {
    if namespace
        .iter()
        .any(|label| label.is_empty() || label.contains('.') || label.contains('\0'))
    {
        return Err(MemoryError::Invalid(
            "namespace labels must be nonempty and cannot contain a period or NUL",
        ));
    }
    Ok(())
}

fn validate_address(namespace: &[String]) -> Result<(), MemoryError> {
    validate_labels(namespace)?;
    if namespace.is_empty() || namespace[0] == "langgraph" {
        return Err(MemoryError::Invalid(
            "namespace must be nonempty and its root cannot be langgraph",
        ));
    }
    Ok(())
}

fn validate_cursor(prefix: &[String], after: Option<&[String]>) -> Result<(), MemoryError> {
    validate_labels(prefix)?;
    if let Some(namespace) = after {
        validate_address(namespace)?;
        if !namespace.starts_with(prefix) {
            return Err(MemoryError::Invalid(
                "memory cursor is outside the search prefix",
            ));
        }
    }
    Ok(())
}

fn validate_document(namespace: &[String], value: &Value) -> Result<(), MemoryError> {
    validate_address(namespace)?;
    if !value.is_object() {
        return Err(MemoryError::Invalid("memory value must be a JSON object"));
    }
    Ok(())
}

fn now_ms() -> Result<i64, MemoryError> {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| MemoryError::Clock)?;
    i64::try_from(elapsed.as_millis()).map_err(|_| MemoryError::Clock)
}

fn collect_page(
    query: &MemoryQuery,
    candidates: impl Iterator<Item = Result<MemoryItem, MemoryError>>,
) -> Result<MemoryPage, MemoryError> {
    let limit = query.limit.min(MAX_PAGE_SIZE);
    let mut items = Vec::new();
    let mut last = None;
    if limit > 0 {
        for (index, candidate) in candidates.enumerate() {
            if index == MAX_SCAN_SIZE || items.len() == limit {
                return Ok(MemoryPage { items, next: last });
            }
            let item = candidate?;
            last = Some(item.id.clone());
            if filter::matches(&query.filter, &item.value) {
                items.push(item);
            }
        }
    }
    Ok(MemoryPage { items, next: None })
}

#[derive(Default)]
struct Index {
    items: BTreeMap<MemoryId, MemoryItem>,
    namespace_counts: BTreeMap<Vec<String>, usize>,
}

/// Process-local store. Clones operate on the same document collection.
#[derive(Clone, Default)]
pub struct InMemoryStore {
    index: Arc<RwLock<Index>>,
}

#[async_trait]
impl MemoryStore for InMemoryStore {
    async fn get(
        &self,
        namespace: &[String],
        key: &str,
    ) -> Result<Option<MemoryItem>, MemoryError> {
        validate_address(namespace)?;
        let id = MemoryId::from_parts(namespace, key);
        Ok(self.index.read().await.items.get(&id).cloned())
    }

    async fn put(&self, namespace: &[String], key: &str, value: Value) -> Result<(), MemoryError> {
        validate_document(namespace, &value)?;
        let id = MemoryId::from_parts(namespace, key);
        let mut index = self.index.write().await;
        let now = now_ms()?;
        if let Some(item) = index.items.get_mut(&id) {
            item.value = value;
            item.updated_at_ms = item.updated_at_ms.max(now);
        } else {
            *index
                .namespace_counts
                .entry(namespace.to_owned())
                .or_default() += 1;
            index.items.insert(
                id.clone(),
                MemoryItem {
                    id,
                    value,
                    created_at_ms: now,
                    updated_at_ms: now,
                },
            );
        }
        Ok(())
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<bool, MemoryError> {
        validate_address(namespace)?;
        let mut index = self.index.write().await;
        if index
            .items
            .remove(&MemoryId::from_parts(namespace, key))
            .is_none()
        {
            return Ok(false);
        }
        if let Some(count) = index.namespace_counts.get_mut(namespace) {
            *count -= 1;
            if *count == 0 {
                index.namespace_counts.remove(namespace);
            }
        }
        Ok(true)
    }

    async fn search(&self, query: &MemoryQuery) -> Result<MemoryPage, MemoryError> {
        query.validate()?;
        let index = self.index.read().await;
        let lower = match &query.after {
            Some(after) => Excluded(after.clone()),
            None => Included(MemoryId::from_parts(&query.prefix, "")),
        };
        let candidates = index
            .items
            .range((lower, Unbounded))
            .take_while(|(id, _)| id.namespace.starts_with(&query.prefix))
            .map(|(_, item)| Ok(item.clone()));
        collect_page(query, candidates)
    }

    async fn list_namespaces(
        &self,
        prefix: &[String],
        after: Option<&[String]>,
        limit: usize,
    ) -> Result<Vec<Vec<String>>, MemoryError> {
        validate_cursor(prefix, after)?;
        let lower = match after {
            Some(cursor) => Excluded(cursor.to_owned()),
            None => Included(prefix.to_owned()),
        };
        Ok(self
            .index
            .read()
            .await
            .namespace_counts
            .range((lower, Unbounded))
            .take_while(|(ns, _)| ns.starts_with(prefix))
            .take(limit.min(MAX_PAGE_SIZE))
            .map(|(ns, _)| ns.clone())
            .collect())
    }
}
