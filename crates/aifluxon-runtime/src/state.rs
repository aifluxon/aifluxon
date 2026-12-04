use aifluxon_core::{Message, ProviderId, RunId, RunState, SessionId};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

pub type TimestampMillis = u64;

pub fn now_millis() -> TimestampMillis {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct SessionRecord {
    pub id: SessionId,
    pub revision: u64,
    pub created_at: TimestampMillis,
    pub updated_at: TimestampMillis,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub metadata: HashMap<String, Value>,
}

impl SessionRecord {
    pub fn new(id: SessionId) -> Self {
        let now = now_millis();
        Self {
            id,
            revision: 0,
            created_at: now,
            updated_at: now,
            messages: Vec::new(),
            metadata: HashMap::new(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SessionSummary {
    pub id: SessionId,
    pub revision: u64,
    pub created_at: TimestampMillis,
    pub updated_at: TimestampMillis,
    pub message_count: usize,
}

impl From<&SessionRecord> for SessionSummary {
    fn from(record: &SessionRecord) -> Self {
        Self {
            id: record.id,
            revision: record.revision,
            created_at: record.created_at,
            updated_at: record.updated_at,
            message_count: record.messages.len(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct ProviderStateRecord {
    pub session_id: SessionId,
    pub provider_id: ProviderId,
    pub state: Value,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct RunCheckpoint {
    pub run_id: RunId,
    pub session_id: Option<SessionId>,
    pub state: RunState,
    pub messages: Vec<Message>,
    pub provider_state: Option<Value>,
    pub updated_at: TimestampMillis,
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum StoreError {
    #[error("The state store is unavailable: {0}")]
    Unavailable(String),
    #[error("The session revision is stale.")]
    Conflict,
    #[error("The stored record was corrupt and quarantined: {0}")]
    CorruptQuarantined(String),
    #[error("The state identifier is invalid.")]
    InvalidId,
}

#[async_trait::async_trait]
pub trait SessionStore: Send + Sync {
    async fn load(&self, id: &SessionId) -> Result<Option<SessionRecord>, StoreError>;
    async fn save(&self, record: SessionRecord) -> Result<SessionRecord, StoreError>;
    async fn delete(&self, id: &SessionId) -> Result<(), StoreError>;
    async fn list(&self) -> Result<Vec<SessionSummary>, StoreError>;
}

#[async_trait::async_trait]
pub trait ProviderStateStore: Send + Sync {
    async fn load(
        &self,
        session_id: &SessionId,
        provider_id: &ProviderId,
    ) -> Result<Option<ProviderStateRecord>, StoreError>;
    async fn save(&self, record: ProviderStateRecord) -> Result<(), StoreError>;
    async fn delete(
        &self,
        session_id: &SessionId,
        provider_id: &ProviderId,
    ) -> Result<(), StoreError>;
}

#[async_trait::async_trait]
pub trait RunCheckpointStore: Send + Sync {
    async fn load(&self, run_id: &RunId) -> Result<Option<RunCheckpoint>, StoreError>;
    async fn save(&self, checkpoint: RunCheckpoint) -> Result<(), StoreError>;
    async fn delete(&self, run_id: &RunId) -> Result<(), StoreError>;
}

#[derive(Clone, Default)]
pub struct InMemorySessionStore {
    records: Arc<RwLock<HashMap<SessionId, SessionRecord>>>,
}

#[async_trait::async_trait]
impl SessionStore for InMemorySessionStore {
    async fn load(&self, id: &SessionId) -> Result<Option<SessionRecord>, StoreError> {
        Ok(self.records.read().map_err(lock_error)?.get(id).cloned())
    }

    async fn save(&self, mut record: SessionRecord) -> Result<SessionRecord, StoreError> {
        let mut records = self.records.write().map_err(lock_error)?;
        match records.get(&record.id) {
            Some(existing) if existing.revision != record.revision => {
                return Err(StoreError::Conflict)
            }
            None if record.revision != 0 => return Err(StoreError::Conflict),
            _ => {}
        }
        record.revision = record.revision.checked_add(1).ok_or(StoreError::Conflict)?;
        record.updated_at = now_millis();
        records.insert(record.id, record.clone());
        Ok(record)
    }

    async fn delete(&self, id: &SessionId) -> Result<(), StoreError> {
        self.records.write().map_err(lock_error)?.remove(id);
        Ok(())
    }

    async fn list(&self) -> Result<Vec<SessionSummary>, StoreError> {
        let mut values = self
            .records
            .read()
            .map_err(lock_error)?
            .values()
            .map(SessionSummary::from)
            .collect::<Vec<_>>();
        values.sort_by_key(|record| (std::cmp::Reverse(record.updated_at), record.id));
        Ok(values)
    }
}

#[derive(Clone, Default)]
pub struct InMemoryProviderStateStore {
    records: Arc<RwLock<HashMap<SessionId, HashMap<ProviderId, ProviderStateRecord>>>>,
}

#[async_trait::async_trait]
impl ProviderStateStore for InMemoryProviderStateStore {
    async fn load(
        &self,
        session_id: &SessionId,
        provider_id: &ProviderId,
    ) -> Result<Option<ProviderStateRecord>, StoreError> {
        Ok(self
            .records
            .read()
            .map_err(lock_error)?
            .get(session_id)
            .and_then(|providers| providers.get(provider_id))
            .cloned())
    }

    async fn save(&self, record: ProviderStateRecord) -> Result<(), StoreError> {
        self.records
            .write()
            .map_err(lock_error)?
            .entry(record.session_id)
            .or_default()
            .insert(record.provider_id.clone(), record);
        Ok(())
    }

    async fn delete(
        &self,
        session_id: &SessionId,
        provider_id: &ProviderId,
    ) -> Result<(), StoreError> {
        let mut records = self.records.write().map_err(lock_error)?;
        if let Some(providers) = records.get_mut(session_id) {
            providers.remove(provider_id);
            if providers.is_empty() {
                records.remove(session_id);
            }
        }
        Ok(())
    }
}

const DEFAULT_CHECKPOINT_CAPACITY: usize = 512;

struct CheckpointStoreInner {
    records: HashMap<RunId, RunCheckpoint>,
    order: VecDeque<RunId>,
    capacity: usize,
}

#[derive(Clone)]
pub struct InMemoryRunCheckpointStore {
    inner: Arc<RwLock<CheckpointStoreInner>>,
}

impl Default for InMemoryRunCheckpointStore {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_CHECKPOINT_CAPACITY)
    }
}

impl InMemoryRunCheckpointStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Arc::new(RwLock::new(CheckpointStoreInner {
                records: HashMap::new(),
                order: VecDeque::new(),
                capacity,
            })),
        }
    }
}

#[async_trait::async_trait]
impl RunCheckpointStore for InMemoryRunCheckpointStore {
    async fn load(&self, run_id: &RunId) -> Result<Option<RunCheckpoint>, StoreError> {
        Ok(self
            .inner
            .read()
            .map_err(lock_error)?
            .records
            .get(run_id)
            .cloned())
    }

    async fn save(&self, checkpoint: RunCheckpoint) -> Result<(), StoreError> {
        let mut inner = self.inner.write().map_err(lock_error)?;
        if inner.capacity == 0 {
            return Ok(());
        }
        let run_id = checkpoint.run_id;
        if let Some(existing) = inner.records.get_mut(&run_id) {
            *existing = checkpoint;
            return Ok(());
        }
        while inner.records.len() >= inner.capacity {
            let Some(oldest) = inner.order.pop_front() else {
                break;
            };
            inner.records.remove(&oldest);
        }
        inner.records.insert(run_id, checkpoint);
        inner.order.push_back(run_id);
        Ok(())
    }

    async fn delete(&self, run_id: &RunId) -> Result<(), StoreError> {
        let mut inner = self.inner.write().map_err(lock_error)?;
        inner.records.remove(run_id);
        if inner.records.is_empty() {
            inner.order.clear();
        }
        Ok(())
    }
}

fn lock_error<T>(_error: std::sync::PoisonError<T>) -> StoreError {
    StoreError::Unavailable("state lock was poisoned".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn in_memory_session_store_enforces_revision_cas() {
        let store = InMemorySessionStore::default();
        let original = SessionRecord::new(SessionId::new());
        let saved = store.save(original.clone()).await.unwrap();
        assert_eq!(saved.revision, 1);
        assert_eq!(
            store.save(original).await.unwrap_err(),
            StoreError::Conflict
        );
        assert_eq!(store.load(&saved.id).await.unwrap().unwrap(), saved);
    }

    #[tokio::test]
    async fn provider_state_is_opaque_and_isolated_by_session_and_provider() {
        let store = InMemoryProviderStateStore::default();
        let session = SessionId::new();
        let other = SessionId::new();
        let provider = ProviderId::new("private-web");
        store
            .save(ProviderStateRecord {
                session_id: session,
                provider_id: provider.clone(),
                state: serde_json::json!({"conversation_id":"opaque"}),
            })
            .await
            .unwrap();
        assert!(store.load(&session, &provider).await.unwrap().is_some());
        assert!(store.load(&other, &provider).await.unwrap().is_none());
        assert!(store
            .load(&session, &ProviderId::new("other"))
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn in_memory_checkpoint_store_bounds_retention_fifo() {
        let store = InMemoryRunCheckpointStore::with_capacity(2);
        let first = RunId::new();
        let second = RunId::new();
        let third = RunId::new();
        for run_id in [first, second, third] {
            store
                .save(RunCheckpoint {
                    run_id,
                    session_id: None,
                    state: RunState::Completed,
                    messages: Vec::new(),
                    provider_state: None,
                    updated_at: now_millis(),
                })
                .await
                .unwrap();
        }
        assert!(store.load(&first).await.unwrap().is_none());
        assert!(store.load(&second).await.unwrap().is_some());
        assert!(store.load(&third).await.unwrap().is_some());
    }
}
