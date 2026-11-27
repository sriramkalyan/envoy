//! Channel-driven actors on the same checkpointed scheduler as StateGraph.
//! A write activates subscribers on the next superstep. Multiple triggers
//! activate an actor once, and it reads the last committed channel values.

use crate::checkpoint::CheckpointStore;
use crate::stategraph::{
    ChannelLifecycle, ChannelSchedule, NodeContext, NodeError, NodeOutput, RunConfig, RunInput,
    StateError, StateGraph, StateRuntime, StateSnapshot,
};
use futures::future::BoxFuture;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;

pub type BinaryOperator = dyn Fn(&Value, &Value) -> Result<Value, StateError> + Send + Sync;

/// Storage and write semantics for a declared JSON channel. A missing key
/// represents an unavailable channel; JSON null is an available value.
pub enum Channel {
    LastValue,
    EphemeralValue {
        guard: bool,
    },
    Topic {
        accumulate: bool,
    },
    BinaryOperatorAggregate {
        identity: Value,
        combine: Box<BinaryOperator>,
    },
}

impl Channel {
    pub fn aggregate<F>(identity: Value, combine: F) -> Self
    where
        F: Fn(&Value, &Value) -> Result<Value, StateError> + Send + Sync + 'static,
    {
        Self::BinaryOperatorAggregate {
            identity,
            combine: Box::new(combine),
        }
    }
}

type Action =
    dyn Fn(Value, NodeContext) -> BoxFuture<'static, Result<Value, NodeError>> + Send + Sync;

struct Actor {
    triggers: BTreeSet<String>,
    reads: BTreeSet<String>,
    writes: BTreeSet<String>,
    action: Box<Action>,
}

/// Assembles channels, their subscribers, and the allowed input/output keys.
pub struct Pregel {
    channels: BTreeMap<String, Channel>,
    actors: BTreeMap<String, Actor>,
    inputs: BTreeSet<String>,
    outputs: BTreeSet<String>,
}

impl Pregel {
    pub fn new<I, O, S, T>(input_channels: I, output_channels: O) -> Self
    where
        I: IntoIterator<Item = S>,
        O: IntoIterator<Item = T>,
        S: Into<String>,
        T: Into<String>,
    {
        Self {
            channels: BTreeMap::new(),
            actors: BTreeMap::new(),
            inputs: input_channels.into_iter().map(Into::into).collect(),
            outputs: output_channels.into_iter().map(Into::into).collect(),
        }
    }

    pub fn add_channel(
        &mut self,
        name: impl Into<String>,
        channel: Channel,
    ) -> Result<&mut Self, StateError> {
        let name = name.into();
        if name.trim().is_empty() || self.channels.contains_key(&name) {
            return Err(StateError::Graph(format!(
                "invalid or duplicate channel {name:?}"
            )));
        }
        self.channels.insert(name, channel);
        Ok(self)
    }

    /// The actor reads an object containing its available subscribed channels.
    /// Return an object of writes, or null for no writes. Send several items to
    /// one Topic by writing an array to that channel.
    pub fn add_actor<I, O, S, T, F, Fut>(
        &mut self,
        name: impl Into<String>,
        subscriptions: I,
        writes: O,
        action: F,
    ) -> Result<&mut Self, StateError>
    where
        I: IntoIterator<Item = S>,
        O: IntoIterator<Item = T>,
        S: Into<String>,
        T: Into<String>,
        F: Fn(Value, NodeContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Value, NodeError>> + Send + 'static,
    {
        let name = name.into();
        if self.actors.contains_key(&name) {
            return Err(StateError::Graph(format!("duplicate actor {name:?}")));
        }
        let triggers: BTreeSet<String> = subscriptions.into_iter().map(Into::into).collect();
        if triggers.is_empty() {
            return Err(StateError::Graph(format!(
                "actor {name:?} has no subscriptions"
            )));
        }
        self.actors.insert(
            name,
            Actor {
                reads: triggers.clone(),
                triggers,
                writes: writes.into_iter().map(Into::into).collect(),
                action: Box::new(move |values, ctx| Box::pin(action(values, ctx))),
            },
        );
        Ok(self)
    }

    /// Also expose these channels when the actor runs. Changes to these
    /// channels alone do not schedule the actor.
    pub fn read_from<I, S>(&mut self, actor: &str, channels: I) -> Result<&mut Self, StateError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.actors
            .get_mut(actor)
            .ok_or_else(|| StateError::Graph(format!("unknown actor {actor:?}")))?
            .reads
            .extend(channels.into_iter().map(Into::into));
        Ok(self)
    }

    pub fn compile(
        self,
        store: Arc<dyn CheckpointStore>,
        workflow: impl Into<String>,
    ) -> Result<PregelRuntime, StateError> {
        let mut builder = StateGraph::with_channels(self.channels.keys().cloned());
        let mut schedule = ChannelSchedule::default();
        self.validate_channels(self.inputs.iter().chain(&self.outputs))?;
        for actor in self.actors.values() {
            self.validate_channels(actor.reads.iter().chain(&actor.writes))?;
        }
        for (name, actor) in self.actors {
            for channel in actor.triggers {
                schedule
                    .subscribers
                    .entry(channel)
                    .or_default()
                    .insert(name.clone());
            }
            let reads = actor.reads;
            let writes = Arc::new(actor.writes);
            let action = actor.action;
            builder.add_node(name, move |state, ctx| {
                let input = project(&state, &reads);
                let pending = action(input, ctx);
                let writes = Arc::clone(&writes);
                async move {
                    let output = pending.await?;
                    if !output.is_null() {
                        let patch = output.as_object().ok_or_else(|| {
                            NodeError::from(
                                "an actor must return an object of channel writes or null",
                            )
                        })?;
                        if let Some(key) = patch.keys().find(|key| !writes.contains(*key)) {
                            return Err(NodeError::from(format!(
                                "actor wrote to undeclared output {key:?}"
                            )));
                        }
                    }
                    Ok(NodeOutput::update(output))
                }
            })?;
        }
        if !self
            .inputs
            .iter()
            .any(|chan| schedule.subscribers.contains_key(chan))
        {
            return Err(StateError::Graph(
                "no actor subscribes to an input channel".into(),
            ));
        }
        for (name, channel) in self.channels {
            match channel {
                Channel::LastValue => {}
                Channel::EphemeralValue { guard } => {
                    schedule
                        .lifecycle
                        .insert(name, ChannelLifecycle::Ephemeral { guard });
                }
                Channel::Topic { accumulate } => {
                    schedule
                        .lifecycle
                        .insert(name, ChannelLifecycle::Topic { accumulate });
                }
                Channel::BinaryOperatorAggregate { identity, combine } => {
                    builder.add_reducer(name, identity, combine)?;
                }
            }
        }
        builder.set_channel_schedule(schedule);
        Ok(PregelRuntime {
            inner: StateRuntime::new(builder.compile()?, store, workflow),
            inputs: self.inputs,
            outputs: self.outputs,
        })
    }

    fn validate_channels<'a>(
        &self,
        channels: impl Iterator<Item = &'a String>,
    ) -> Result<(), StateError> {
        for name in channels {
            if !self.channels.contains_key(name) {
                return Err(StateError::Graph(format!("unknown channel {name:?}")));
            }
        }
        Ok(())
    }
}

fn project(value: &Value, keys: &BTreeSet<String>) -> Value {
    let mut result = Map::new();
    if let Some(state) = value.as_object() {
        for key in keys {
            if let Some(item) = state.get(key) {
                result.insert(key.clone(), item.clone());
            }
        }
    }
    Value::Object(result)
}

/// Threaded execution with projected inputs and outputs. Use the underlying
/// runtime to inspect all channels and task checkpoints.
#[derive(Clone)]
pub struct PregelRuntime {
    inner: StateRuntime,
    inputs: BTreeSet<String>,
    outputs: BTreeSet<String>,
}

impl PregelRuntime {
    pub fn runtime(&self) -> &StateRuntime {
        &self.inner
    }

    pub async fn invoke(&self, thread: &str, input: Value) -> Result<StateSnapshot, StateError> {
        self.run(thread, RunInput::Input(input), RunConfig::default())
            .await
    }

    pub async fn run(
        &self,
        thread: &str,
        input: RunInput,
        config: RunConfig,
    ) -> Result<StateSnapshot, StateError> {
        let input = match input {
            RunInput::Input(value) => {
                let channels = value.as_object().ok_or_else(|| {
                    StateError::Graph("Pregel input must be a channel object".into())
                })?;
                if !channels.keys().any(|channel| self.inputs.contains(channel)) {
                    return Err(StateError::Graph(
                        "input contains no declared input channels".into(),
                    ));
                }
                RunInput::Input(project(&value, &self.inputs))
            }
            resume => resume,
        };
        let mut snapshot = self.inner.run(thread, input, config).await?;
        snapshot.state = project(&snapshot.state, &self.outputs);
        Ok(snapshot)
    }
}
