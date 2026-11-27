use super::{NodeContext, NodeOutput};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Maximum resident entries and lifetime of a successful node result.
/// Each compiled node owns its cache.
#[derive(Clone, Copy, Debug)]
pub struct NodeCachePolicy {
    pub max_entries: usize,
    pub ttl: Duration,
}

impl Default for NodeCachePolicy {
    fn default() -> Self {
        Self {
            max_entries: 1024,
            ttl: Duration::from_secs(300),
        }
    }
}

type Key = Arc<[u8]>;
type Scope = dyn Fn(&NodeContext) -> Option<String> + Send + Sync;

pub(super) struct Cache {
    policy: NodeCachePolicy,
    scope: Box<Scope>,
    entries: Mutex<Entries>,
}

struct Entry {
    created: Instant,
    recency: u64,
    output: Arc<NodeOutput>,
}

#[derive(Default)]
struct Entries {
    values: HashMap<Key, Entry>,
    order: BTreeMap<u64, Key>,
    tick: u64,
    generation: Arc<()>,
}

impl Entries {
    fn remove(&mut self, key: &[u8]) {
        if let Some(entry) = self.values.remove(key) {
            self.order.remove(&entry.recency);
        }
    }

    fn next_tick(&mut self) -> u64 {
        if self.tick == u64::MAX {
            *self = Self::default();
        }
        self.tick += 1;
        self.tick
    }
}

pub(super) struct Admission {
    key: Key,
    generation: Arc<()>,
}

pub(super) enum Lookup {
    Bypass,
    Hit(Arc<NodeOutput>),
    Miss(Admission),
}

impl Cache {
    pub(super) fn new(policy: NodeCachePolicy, scope: Box<Scope>) -> Self {
        Self {
            policy,
            scope,
            entries: Mutex::default(),
        }
    }

    pub(super) fn lookup(
        &self,
        input: &Value,
        router_state: Option<&Value>,
        ctx: &NodeContext,
    ) -> Lookup {
        if ctx.is_replaying() {
            return Lookup::Bypass;
        }
        let Some(scope) = (self.scope)(ctx) else {
            return Lookup::Bypass;
        };
        // Keep full canonical JSON keys; a hash collision cannot substitute
        // another customer's output. Share key bytes between the two indices.
        let Ok(key) = serde_json::to_vec(&(scope, ctx.context(), input, router_state)) else {
            return Lookup::Bypass;
        };
        let Ok(mut entries) = self.entries.lock() else {
            return Lookup::Bypass;
        };
        let tick = entries.next_tick();
        if let Some(entry) = entries.values.get_mut(key.as_slice()) {
            if entry.created.elapsed() < self.policy.ttl {
                let previous = entry.recency;
                let output = Arc::clone(&entry.output);
                entry.recency = tick;
                if let Some(key) = entries.order.remove(&previous) {
                    entries.order.insert(tick, key);
                }
                return Lookup::Hit(output);
            }
            entries.remove(&key);
        }
        Lookup::Miss(Admission {
            key: key.into(),
            generation: Arc::clone(&entries.generation),
        })
    }

    pub(super) fn store(&self, admission: Admission, output: &NodeOutput) {
        // Copy potentially large JSON outside the mutex. Never hold a lock
        // while running user code, serializing input, or awaiting a task.
        let copy = Arc::new(output.clone());
        let Ok(mut entries) = self.entries.lock() else {
            return;
        };
        if !Arc::ptr_eq(&admission.generation, &entries.generation) {
            return;
        }
        if entries.values.contains_key(&admission.key) {
            return;
        }
        if entries.values.len() >= self.policy.max_entries {
            if let Some((_, oldest)) = entries.order.pop_first() {
                entries.values.remove(&oldest);
            }
        }
        let tick = entries.next_tick();
        entries.order.insert(tick, Arc::clone(&admission.key));
        entries.values.insert(
            admission.key,
            Entry {
                created: Instant::now(),
                recency: tick,
                output: copy,
            },
        );
    }

    pub(super) fn clear(&self) {
        if let Ok(mut entries) = self.entries.lock() {
            *entries = Entries::default();
        }
    }
}
