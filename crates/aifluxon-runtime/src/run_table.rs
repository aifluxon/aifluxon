use crate::{
    AgentBudgetExceeded, AgentLoopBudget, InMemoryOperationStore, OperationError, ToolLedger,
};
use aifluxon_core::{
    Message, OperationSnapshot, RunContext, RunEvent, RunEventEnvelope, RunId, RunLimits, RunState,
    SessionId, ToolInvocationId,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
use tokio::sync::Notify;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RunTableError {
    IdentifierCollision,
    UnknownRun,
    RunTerminal,
    InvalidTransition { from: RunState, to: RunState },
    PendingOperations,
    StoreUnavailable,
    Operation(OperationError),
}

impl RunTableError {
    pub fn message(&self) -> String {
        match self {
            Self::IdentifierCollision => "Run identifier collision.".to_string(),
            Self::UnknownRun => "Run was not found.".to_string(),
            Self::RunTerminal => "Run is already terminal.".to_string(),
            Self::InvalidTransition { from, to } => {
                format!("Invalid run state transition from {from:?} to {to:?}.")
            }
            Self::PendingOperations => {
                "Run cannot finish while operations are still pending.".to_string()
            }
            Self::StoreUnavailable => "Run table is unavailable.".to_string(),
            Self::Operation(error) => error.message(),
        }
    }
}

impl From<OperationError> for RunTableError {
    fn from(value: OperationError) -> Self {
        Self::Operation(value)
    }
}

#[derive(Clone, Default)]
pub struct RunCancellationToken {
    cancelled: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl RunCancellationToken {
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&self) {
        loop {
            let notified = self.notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }

    fn cancel(&self) -> bool {
        if self.cancelled.swap(true, Ordering::SeqCst) {
            return false;
        }
        self.notify.notify_waiters();
        true
    }
}

pub trait RunCancellationHook: Send + Sync {
    fn on_run_cancelled(&self, run_id: &RunId) -> Result<(), String>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalRunSnapshot {
    pub context: RunContext,
    pub state: RunState,
    pub last_event_sequence: u64,
    pub pending_operations: Vec<OperationSnapshot>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CancellationReport {
    pub snapshot: CanonicalRunSnapshot,
    pub hook_errors: Vec<String>,
}

struct RunRecordState {
    state: RunState,
    ledger: Arc<ToolLedger>,
    hooks: Vec<Arc<dyn RunCancellationHook>>,
    events: Vec<RunEventEnvelope>,
    listeners: usize,
    released: bool,
    remove_requested: bool,
    last_event_sequence: u64,
}

struct RunEntry {
    context: RunContext,
    limits: RunLimits,
    cancellation: RunCancellationToken,
    budget: Arc<Mutex<AgentLoopBudget>>,
    event_notify: Arc<Notify>,
    mutable: Mutex<RunRecordState>,
}

impl RunEntry {
    fn lock_state(&self) -> Result<MutexGuard<'_, RunRecordState>, RunTableError> {
        self.mutable
            .lock()
            .map_err(|_| RunTableError::StoreUnavailable)
    }
}

#[derive(Default)]
struct RunTableInner {
    runs: HashMap<RunId, Arc<RunEntry>>,
    children: HashMap<RunId, Vec<RunId>>,
    terminal_runs: VecDeque<RunId>,
}

#[derive(Clone)]
pub struct RunTable {
    inner: Arc<RwLock<RunTableInner>>,
    operations: InMemoryOperationStore,
    terminal_capacity: usize,
}

impl Default for RunTable {
    fn default() -> Self {
        Self::with_terminal_capacity(128)
    }
}

/// Keeps a run and its terminal events alive until the event consumer finishes.
pub struct RunEventListener {
    table: RunTable,
    entry: Arc<RunEntry>,
}

impl RunEventListener {
    pub fn notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.entry.event_notify.notified()
    }
}

impl Drop for RunEventListener {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.table.write_lock() {
            let needs_prune = if let Ok(mut state) = self.entry.lock_state() {
                state.listeners = state.listeners.saturating_sub(1);
                is_terminal(state.state) && state.listeners == 0
            } else {
                false
            };
            if needs_prune {
                let _ = self.table.prune_locked(&mut inner);
            }
        }
    }
}

impl RunTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Retains the newest terminal runs. Active event consumers temporarily pin records.
    pub fn with_terminal_capacity(terminal_capacity: usize) -> Self {
        Self {
            inner: Default::default(),
            operations: InMemoryOperationStore::new(),
            terminal_capacity,
        }
    }

    fn read_lock(&self) -> Result<RwLockReadGuard<'_, RunTableInner>, RunTableError> {
        self.inner
            .read()
            .map_err(|_| RunTableError::StoreUnavailable)
    }

    fn write_lock(&self) -> Result<RwLockWriteGuard<'_, RunTableInner>, RunTableError> {
        self.inner
            .write()
            .map_err(|_| RunTableError::StoreUnavailable)
    }

    fn entry(&self, run_id: &RunId) -> Result<Arc<RunEntry>, RunTableError> {
        self.read_lock()?
            .runs
            .get(run_id)
            .cloned()
            .ok_or(RunTableError::UnknownRun)
    }

    pub fn state(&self, run_id: &RunId) -> Result<RunState, RunTableError> {
        let inner = self.read_lock()?;
        let entry = inner.runs.get(run_id).ok_or(RunTableError::UnknownRun)?;
        let state = entry.lock_state()?.state;
        Ok(state)
    }

    pub fn start(
        &self,
        session_id: Option<SessionId>,
        parent_run_id: Option<RunId>,
        limits: RunLimits,
    ) -> Result<RunContext, RunTableError> {
        self.register(
            RunContext {
                run_id: RunId::new(),
                session_id,
                parent_run_id,
            },
            limits,
        )
    }

    pub fn register(
        &self,
        context: RunContext,
        limits: RunLimits,
    ) -> Result<RunContext, RunTableError> {
        let started = RunEventEnvelope {
            sequence: 1,
            run_id: context.run_id,
            event: RunEvent::RunStarted { context },
        };
        let entry = Arc::new(RunEntry {
            context,
            limits,
            cancellation: RunCancellationToken::default(),
            budget: Arc::new(Mutex::new(AgentLoopBudget::from_run_limits(limits))),
            event_notify: Arc::new(Notify::new()),
            mutable: Mutex::new(RunRecordState {
                state: RunState::Running,
                ledger: Arc::new(ToolLedger::new()),
                hooks: Vec::new(),
                events: vec![started],
                listeners: 0,
                released: false,
                remove_requested: false,
                last_event_sequence: 1,
            }),
        });
        {
            let mut inner = self.write_lock()?;
            if inner.runs.contains_key(&context.run_id) {
                return Err(RunTableError::IdentifierCollision);
            }
            inner.runs.insert(context.run_id, Arc::clone(&entry));
            if let Some(parent_id) = context.parent_run_id {
                inner
                    .children
                    .entry(parent_id)
                    .or_default()
                    .push(context.run_id);
            }
        }
        entry.event_notify.notify_waiters();
        Ok(context)
    }

    pub fn event_listener(&self, run_id: &RunId) -> Result<RunEventListener, RunTableError> {
        let entry = self.entry(run_id)?;
        entry.lock_state()?.listeners += 1;
        Ok(RunEventListener {
            table: self.clone(),
            entry,
        })
    }

    /// Reclaims event/tool history once consumers drain, retaining a lightweight snapshot
    /// until bounded terminal retention evicts it.
    pub fn release_run(&self, run_id: &RunId) -> Result<(), RunTableError> {
        let mut inner = self.write_lock()?;
        let entry = inner
            .runs
            .get(run_id)
            .cloned()
            .ok_or(RunTableError::UnknownRun)?;
        let should_prune = {
            let mut state = entry.lock_state()?;
            state.released = true;
            is_terminal(state.state) && state.listeners == 0
        };
        if should_prune {
            self.prune_locked(&mut inner)?;
        }
        Ok(())
    }

    /// Removes a terminal run, or defers removal until its event consumers finish.
    pub fn remove_terminal_run(&self, run_id: &RunId) -> Result<bool, RunTableError> {
        let mut inner = self.write_lock()?;
        let entry = inner
            .runs
            .get(run_id)
            .cloned()
            .ok_or(RunTableError::UnknownRun)?;
        {
            let mut state = entry.lock_state()?;
            if !is_terminal(state.state) {
                return Ok(false);
            }
            state.remove_requested = true;
        }
        self.prune_locked(&mut inner)?;
        Ok(!inner.runs.contains_key(run_id))
    }

    pub fn prune_terminal_runs(&self) -> Result<usize, RunTableError> {
        let mut inner = self.write_lock()?;
        self.prune_locked(&mut inner)
    }

    fn prune_locked(&self, inner: &mut RunTableInner) -> Result<usize, RunTableError> {
        let mut removed = 0;
        let mut retained = VecDeque::with_capacity(inner.terminal_runs.len());
        let mut unpinned = inner
            .terminal_runs
            .iter()
            .filter(|id| {
                inner
                    .runs
                    .get(id)
                    .is_some_and(|entry| entry.lock_state().is_ok_and(|state| state.listeners == 0))
            })
            .count();
        while let Some(run_id) = inner.terminal_runs.pop_front() {
            let Some(entry) = inner.runs.get(&run_id).cloned() else {
                continue;
            };
            let over_capacity = unpinned > self.terminal_capacity;
            let (listeners, released, remove_requested) = {
                let state = entry.lock_state()?;
                (state.listeners, state.released, state.remove_requested)
            };
            if listeners == 0
                && (remove_requested || over_capacity)
                && self.operations.remove_terminal_run(&run_id)?
            {
                inner.runs.remove(&run_id);
                inner.children.remove(&run_id);
                if let Some(parent_id) = entry.context.parent_run_id {
                    if let Some(siblings) = inner.children.get_mut(&parent_id) {
                        siblings.retain(|child| child != &run_id);
                        if siblings.is_empty() {
                            inner.children.remove(&parent_id);
                        }
                    }
                }
                unpinned = unpinned.saturating_sub(1);
                removed += 1;
            } else {
                if listeners == 0 && released {
                    self.operations.clear_terminal_run_records(&run_id)?;
                    let mut state = entry.lock_state()?;
                    if !state.events.is_empty() {
                        state.events = Vec::new();
                        state.ledger = Arc::new(ToolLedger::new());
                    }
                }
                retained.push_back(run_id);
            }
        }
        inner.terminal_runs = retained;
        Ok(removed)
    }

    pub fn contains(&self, run_id: &RunId) -> Result<bool, RunTableError> {
        Ok(self.read_lock()?.runs.contains_key(run_id))
    }

    pub fn context(&self, run_id: &RunId) -> Result<RunContext, RunTableError> {
        Ok(self.entry(run_id)?.context)
    }

    pub fn cancellation_token(
        &self,
        run_id: &RunId,
    ) -> Result<RunCancellationToken, RunTableError> {
        Ok(self.entry(run_id)?.cancellation.clone())
    }

    pub fn limits(&self, run_id: &RunId) -> Result<RunLimits, RunTableError> {
        Ok(self.entry(run_id)?.limits)
    }

    pub fn register_cancellation_hook(
        &self,
        run_id: &RunId,
        hook: Arc<dyn RunCancellationHook>,
    ) -> Result<(), RunTableError> {
        let entry = self.entry(run_id)?;
        let mut state = entry.lock_state()?;
        if is_terminal(state.state) {
            return Err(RunTableError::RunTerminal);
        }
        state.hooks.push(hook);
        Ok(())
    }

    pub fn operations(&self) -> &InMemoryOperationStore {
        &self.operations
    }

    pub fn set_state(&self, run_id: &RunId, state: RunState) -> Result<u64, RunTableError> {
        if is_terminal(state) {
            return Err(RunTableError::InvalidTransition {
                from: self.state(run_id)?,
                to: state,
            });
        }
        let inner = self.read_lock()?;
        let entry = inner.runs.get(run_id).ok_or(RunTableError::UnknownRun)?;
        let sequence = {
            let mut record = entry.lock_state()?;
            if is_terminal(record.state) {
                return Err(RunTableError::RunTerminal);
            }
            if !matches!(
                (record.state, state),
                (RunState::Running, RunState::Running)
                    | (RunState::Running, RunState::AwaitingOperation)
                    | (RunState::AwaitingOperation, RunState::AwaitingOperation)
                    | (RunState::AwaitingOperation, RunState::Running)
            ) {
                return Err(RunTableError::InvalidTransition {
                    from: record.state,
                    to: state,
                });
            }
            record.state = state;
            append_event(
                &mut record,
                entry.context.run_id,
                RunEvent::StateChanged { state },
            )?
        };
        entry.event_notify.notify_waiters();
        Ok(sequence)
    }

    pub fn emit(&self, run_id: &RunId, event: RunEvent) -> Result<u64, RunTableError> {
        if event.terminal_state().is_some() || matches!(event, RunEvent::RunStarted { .. }) {
            return Err(RunTableError::InvalidTransition {
                from: self.state(run_id)?,
                to: event.terminal_state().unwrap_or(RunState::Running),
            });
        }
        let inner = self.read_lock()?;
        let entry = inner.runs.get(run_id).ok_or(RunTableError::UnknownRun)?;
        let sequence = {
            let mut record = entry.lock_state()?;
            if is_terminal(record.state) {
                return Err(RunTableError::RunTerminal);
            }
            append_event(&mut record, entry.context.run_id, event)?
        };
        entry.event_notify.notify_waiters();
        Ok(sequence)
    }

    pub fn finish_completed(
        &self,
        run_id: &RunId,
        output: Vec<Message>,
    ) -> Result<u64, RunTableError> {
        self.finish(run_id, RunEvent::Completed { output })
    }

    pub fn finish_failed(
        &self,
        run_id: &RunId,
        message: impl Into<String>,
    ) -> Result<u64, RunTableError> {
        self.finish(
            run_id,
            RunEvent::Failed {
                message: message.into(),
                error: None,
            },
        )
    }

    pub fn finish_provider_error(
        &self,
        run_id: &RunId,
        error: aifluxon_core::ProviderError,
    ) -> Result<u64, RunTableError> {
        self.finish(
            run_id,
            RunEvent::Failed {
                message: error.message.clone(),
                error: Some(error),
            },
        )
    }

    fn finish(&self, run_id: &RunId, event: RunEvent) -> Result<u64, RunTableError> {
        let state = event
            .terminal_state()
            .expect("finish accepts only terminal events");
        let (entry, sequence) = {
            let mut inner = self.write_lock()?;
            let entry = inner
                .runs
                .get(run_id)
                .cloned()
                .ok_or(RunTableError::UnknownRun)?;
            let sequence = {
                let mut record = entry.lock_state()?;
                if is_terminal(record.state) {
                    return Err(RunTableError::RunTerminal);
                }
                if !self.operations.try_mark_run_terminal_if_idle(run_id)? {
                    return Err(RunTableError::PendingOperations);
                }
                record.state = state;
                record.hooks.clear();
                append_event(&mut record, entry.context.run_id, event)?
            };
            inner.terminal_runs.push_back(*run_id);
            self.prune_locked(&mut inner)?;
            (entry, sequence)
        };
        entry.event_notify.notify_waiters();
        Ok(sequence)
    }

    pub fn cancel(&self, run_id: &RunId) -> Result<CancellationReport, RunTableError> {
        let (entry, hooks, last_event_sequence) = {
            let mut inner = self.write_lock()?;
            let entry = inner
                .runs
                .get(run_id)
                .cloned()
                .ok_or(RunTableError::UnknownRun)?;
            let (hooks, last_event_sequence) = {
                let mut record = entry.lock_state()?;
                if is_terminal(record.state) {
                    return Err(RunTableError::RunTerminal);
                }
                record.state = RunState::Cancelled;
                entry.cancellation.cancel();
                let seq = append_event(&mut record, entry.context.run_id, RunEvent::Cancelled)?;
                (std::mem::take(&mut record.hooks), seq)
            };
            inner.terminal_runs.push_back(*run_id);
            (entry, hooks, last_event_sequence)
        };
        entry.event_notify.notify_waiters();
        self.operations.cancel_run(run_id)?;
        let mut hook_errors = Vec::new();
        for hook in hooks {
            if let Err(error) = hook.on_run_cancelled(run_id) {
                hook_errors.push(error);
            }
        }
        let report = CancellationReport {
            snapshot: CanonicalRunSnapshot {
                context: entry.context,
                state: RunState::Cancelled,
                last_event_sequence,
                pending_operations: self.operations.snapshot(run_id)?,
            },
            hook_errors,
        };
        self.prune_terminal_runs()?;
        Ok(report)
    }

    pub fn cancel_tree(
        &self,
        root_run_id: &RunId,
    ) -> Result<Vec<CancellationReport>, RunTableError> {
        let targets = {
            let inner = self.read_lock()?;
            if !inner.runs.contains_key(root_run_id) {
                return Err(RunTableError::UnknownRun);
            }
            let mut pending = vec![*root_run_id];
            let mut visited = HashSet::new();
            let mut targets = Vec::new();
            while let Some(parent) = pending.pop() {
                if !visited.insert(parent) {
                    continue;
                }
                targets.push(parent);
                if let Some(children) = inner.children.get(&parent) {
                    pending.extend(children.iter().copied());
                }
            }
            targets
        };
        let mut reports = Vec::new();
        for target in targets {
            match self.cancel(&target) {
                Ok(report) => reports.push(report),
                Err(RunTableError::RunTerminal | RunTableError::UnknownRun) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(reports)
    }

    pub fn consume_model_round(&self, run_id: &RunId) -> Result<(), AgentBudgetExceeded> {
        let budget = self.budget(run_id).map_err(|_| AgentBudgetExceeded {
            kind: crate::AgentBudgetKind::ModelRounds,
        })?;
        let result = budget
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .consume_model_round();
        result
    }

    pub fn consume_tool_invocation(&self, run_id: &RunId) -> Result<(), AgentBudgetExceeded> {
        let budget = self.budget(run_id).map_err(|_| AgentBudgetExceeded {
            kind: crate::AgentBudgetKind::ToolInvocations,
        })?;
        let result = budget
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .consume_tool_invocation();
        result
    }

    fn budget(&self, run_id: &RunId) -> Result<Arc<Mutex<AgentLoopBudget>>, RunTableError> {
        Ok(Arc::clone(&self.entry(run_id)?.budget))
    }

    pub fn execute_tool_once(
        &self,
        run_id: &RunId,
        invocation_id: ToolInvocationId,
        execute: impl FnOnce() -> Value,
    ) -> Result<Value, RunTableError> {
        let ledger = self.tool_ledger(run_id)?;
        ledger
            .execute_once(invocation_id, || {
                Ok(crate::ToolResult::from_value(execute()))
            })
            .map(|result| result.value)
            .map_err(|_| RunTableError::StoreUnavailable)
    }

    pub fn cached_tool_result(
        &self,
        run_id: &RunId,
        invocation_id: &ToolInvocationId,
    ) -> Result<Option<Value>, RunTableError> {
        let entry = self.entry(run_id)?;
        let ledger = Arc::clone(&entry.lock_state()?.ledger);
        Ok(ledger.get(invocation_id).map(|result| result.value))
    }

    pub(crate) fn tool_ledger(&self, run_id: &RunId) -> Result<Arc<ToolLedger>, RunTableError> {
        let entry = self.entry(run_id)?;
        let record = entry.lock_state()?;
        if is_terminal(record.state) {
            return Err(RunTableError::RunTerminal);
        }
        Ok(Arc::clone(&record.ledger))
    }

    pub fn record_tool_result(
        &self,
        run_id: &RunId,
        invocation_id: ToolInvocationId,
        value: Value,
    ) -> Result<(), RunTableError> {
        let ledger = self.tool_ledger(run_id)?;
        ledger.record(invocation_id, crate::ToolResult::from_value(value));
        Ok(())
    }

    pub fn tool_execution_count(&self, run_id: &RunId) -> Result<usize, RunTableError> {
        let entry = self.entry(run_id)?;
        let ledger = Arc::clone(&entry.lock_state()?.ledger);
        Ok(ledger.execution_count())
    }

    pub fn model_rounds(&self, run_id: &RunId) -> Result<u32, RunTableError> {
        let budget = self.budget(run_id)?;
        let rounds = budget
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .model_rounds();
        Ok(rounds)
    }

    pub fn snapshot(&self, run_id: &RunId) -> Result<CanonicalRunSnapshot, RunTableError> {
        let entry = self.entry(run_id)?;
        let (state, last_event_sequence) = {
            let record = entry.lock_state()?;
            (record.state, record.last_event_sequence)
        };
        Ok(CanonicalRunSnapshot {
            context: entry.context,
            state,
            last_event_sequence,
            pending_operations: self.operations.snapshot(run_id)?,
        })
    }

    pub fn events_since(
        &self,
        run_id: &RunId,
        sequence: u64,
    ) -> Result<Vec<RunEventEnvelope>, RunTableError> {
        let mut out = Vec::new();
        self.events_since_into(run_id, sequence, &mut out)?;
        Ok(out)
    }

    pub fn events_since_into(
        &self,
        run_id: &RunId,
        sequence: u64,
        out: &mut Vec<RunEventEnvelope>,
    ) -> Result<(), RunTableError> {
        out.clear();
        let inner = self.read_lock()?;
        let entry = inner.runs.get(run_id).ok_or(RunTableError::UnknownRun)?;
        let record = entry.lock_state()?;
        let events = &record.events;
        let Some(last) = events.last() else {
            return Ok(());
        };
        if sequence >= last.sequence {
            return Ok(());
        }
        let first_seq = events[0].sequence;
        let start = if sequence < first_seq {
            0
        } else {
            let direct = (sequence - first_seq + 1) as usize;
            if direct > 0 && direct <= events.len() && events[direct - 1].sequence == sequence {
                direct
            } else {
                events.partition_point(|event| event.sequence <= sequence)
            }
        };
        out.extend_from_slice(&events[start..]);
        Ok(())
    }
}

fn append_event(
    record: &mut RunRecordState,
    run_id: RunId,
    event: RunEvent,
) -> Result<u64, RunTableError> {
    if record
        .events
        .last()
        .is_some_and(|last| last.event.terminal_state().is_some())
    {
        return Err(RunTableError::RunTerminal);
    }
    let sequence = record.last_event_sequence.saturating_add(1);
    record.last_event_sequence = sequence;
    record.events.push(RunEventEnvelope {
        sequence,
        run_id,
        event,
    });
    Ok(sequence)
}

fn is_terminal(state: RunState) -> bool {
    matches!(
        state,
        RunState::Completed | RunState::Failed | RunState::Cancelled
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use aifluxon_core::{OperationId, OperationMode, PendingOperationDraft, ToolEffect};
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[test]
    fn terminal_retention_bounds_history_and_preserves_active_and_recent_runs() {
        let table = RunTable::with_terminal_capacity(2);
        let active = table.start(None, None, limits()).unwrap().run_id;
        let mut finished = Vec::new();
        for n in 0..8 {
            let id = table.start(None, None, limits()).unwrap().run_id;
            table
                .emit(
                    &id,
                    RunEvent::ModelDelta {
                        delta: "large history".repeat(100),
                    },
                )
                .unwrap();
            table
                .record_tool_result(
                    &id,
                    ToolInvocationId::new(),
                    Value::String("large result".repeat(100)),
                )
                .unwrap();
            if n % 3 == 0 {
                table.cancel(&id).unwrap();
            } else if n % 3 == 1 {
                table.finish_failed(&id, "failed").unwrap();
            } else {
                table.finish_completed(&id, vec![]).unwrap();
            }
            finished.push(id);
        }
        assert!(table.contains(&active).unwrap());
        assert_eq!(table.read_lock().unwrap().runs.len(), 3);
        for id in &finished[..6] {
            assert_eq!(table.snapshot(id), Err(RunTableError::UnknownRun));
        }
        for id in &finished[6..] {
            assert!(table.snapshot(id).is_ok());
        }
        assert!(!table.remove_terminal_run(&active).unwrap());
    }

    #[tokio::test]
    async fn event_notifications_are_per_run_and_do_not_lose_pre_poll_wakes() {
        let table = RunTable::new();
        let first = table.start(None, None, limits()).unwrap().run_id;
        let second = table.start(None, None, limits()).unwrap().run_id;
        let a = table.event_listener(&first).unwrap();
        let b = table.event_listener(&second).unwrap();
        let wake_a = a.notified();
        let wake_b = b.notified();
        table
            .emit(&first, RunEvent::ModelDelta { delta: "x".into() })
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), wake_a)
            .await
            .unwrap();
        assert!(tokio::time::timeout(Duration::from_millis(10), wake_b)
            .await
            .is_err());
        let wake_a = a.notified();
        table.finish_completed(&first, vec![]).unwrap();
        tokio::time::timeout(Duration::from_secs(1), wake_a)
            .await
            .unwrap();
    }

    #[test]
    fn release_compacts_history_after_listener_drains_and_preserves_snapshot() {
        let table = RunTable::new();
        let id = table.start(None, None, limits()).unwrap().run_id;
        let listener = table.event_listener(&id).unwrap();
        table
            .record_tool_result(&id, ToolInvocationId::new(), Value::Null)
            .unwrap();
        table.finish_completed(&id, vec![]).unwrap();
        let snapshot = table.snapshot(&id).unwrap();
        table.release_run(&id).unwrap();
        assert!(!table.events_since(&id, 0).unwrap().is_empty());
        drop(listener);
        assert_eq!(table.snapshot(&id).unwrap(), snapshot);
        assert!(table.events_since(&id, 0).unwrap().is_empty());
        assert_eq!(table.tool_execution_count(&id).unwrap(), 0);
        assert_eq!(
            table.execute_tool_once(&id, ToolInvocationId::new(), || panic!(
                "terminal execution"
            )),
            Err(RunTableError::RunTerminal)
        );
        assert!(table.remove_terminal_run(&id).unwrap());
        assert!(!table.contains(&id).unwrap());
    }

    #[test]
    fn pinned_terminal_run_survives_capacity_and_explicit_removal_until_drain() {
        let table = RunTable::with_terminal_capacity(1);
        let id = table.start(None, None, limits()).unwrap().run_id;
        let listener = table.event_listener(&id).unwrap();
        table.release_run(&id).unwrap();
        table.cancel(&id).unwrap();
        assert!(!table.remove_terminal_run(&id).unwrap());
        for _ in 0..3 {
            let recent = table.start(None, None, limits()).unwrap().run_id;
            table.finish_completed(&recent, vec![]).unwrap();
            assert!(table.snapshot(&recent).is_ok());
        }
        assert!(matches!(
            table.events_since(&id, 0).unwrap().last().unwrap().event,
            RunEvent::Cancelled
        ));
        drop(listener);
        assert!(!table.contains(&id).unwrap());
    }

    fn limits() -> RunLimits {
        RunLimits {
            max_model_rounds: 2,
            max_tool_invocations: 2,
        }
    }

    #[test]
    fn session_and_run_identity_are_distinct_and_session_is_stable_across_runs() {
        let table = RunTable::new();
        let session = SessionId::new();
        let first = table.start(Some(session), None, limits()).unwrap();
        let second = table.start(Some(session), None, limits()).unwrap();
        let temporary = table.start(None, None, limits()).unwrap();

        assert_ne!(first.run_id, second.run_id);
        assert_eq!(first.session_id, second.session_id);
        assert_eq!(temporary.session_id, None);
    }

    #[test]
    fn exact_lookup_does_not_accept_prefixes() {
        let table = RunTable::new();
        let context = table.start(None, None, limits()).unwrap();
        assert!(table.context(&context.run_id).is_ok());
        assert_eq!(table.context(&RunId::new()), Err(RunTableError::UnknownRun));
    }

    #[test]
    fn run_owned_budget_and_typed_ledger_are_monotonic_and_at_most_once() {
        let table = RunTable::new();
        let context = table.start(None, None, limits()).unwrap();
        table.consume_model_round(&context.run_id).unwrap();
        table.consume_model_round(&context.run_id).unwrap();
        assert!(table.consume_model_round(&context.run_id).is_err());

        let calls = AtomicUsize::new(0);
        let invocation = ToolInvocationId::from_stable_key("provider-call-1");
        let first = table
            .execute_tool_once(&context.run_id, invocation, || {
                calls.fetch_add(1, Ordering::SeqCst);
                serde_json::json!({ "ok": true })
            })
            .unwrap();
        let replay = table
            .execute_tool_once(&context.run_id, invocation, || {
                calls.fetch_add(1, Ordering::SeqCst);
                serde_json::json!({ "ok": false })
            })
            .unwrap();
        assert_eq!(first, replay);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    struct CountingHook {
        calls: Arc<AtomicUsize>,
        fail: bool,
    }

    impl RunCancellationHook for CountingHook {
        fn on_run_cancelled(&self, _run_id: &RunId) -> Result<(), String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                Err("cleanup failed".to_string())
            } else {
                Ok(())
            }
        }
    }

    #[tokio::test]
    async fn cancel_wakes_provider_and_operation_waiters_and_calls_hook_once() {
        let table = RunTable::new();
        let context = table.start(None, None, limits()).unwrap();
        let token = table.cancellation_token(&context.run_id).unwrap();
        let operation = PendingOperationDraft {
            invocation_id: None,
            effect: ToolEffect::ExternalSideEffect,
            mode: OperationMode::BlockingApproval,
            summary: "confirm".to_string(),
            payload: Value::Null,
            deadline: None,
        }
        .bind(OperationId::new(), context.run_id);
        table.operations().register(operation.clone()).unwrap();
        let operation_wait = {
            let store = table.operations().clone();
            tokio::spawn(async move { store.wait(&operation.run_id, &operation.id).await })
        };
        let provider_wait = tokio::spawn(async move { token.cancelled().await });
        let calls = Arc::new(AtomicUsize::new(0));
        table
            .register_cancellation_hook(
                &context.run_id,
                Arc::new(CountingHook {
                    calls: calls.clone(),
                    fail: true,
                }),
            )
            .unwrap();

        let report = table.cancel(&context.run_id).unwrap();
        tokio::time::timeout(Duration::from_secs(1), provider_wait)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            operation_wait.await.unwrap(),
            Err(OperationError::Cancelled)
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(report.hook_errors, vec!["cleanup failed"]);
        assert_eq!(report.snapshot.state, RunState::Cancelled);
        assert_eq!(
            table.cancel(&context.run_id),
            Err(RunTableError::RunTerminal)
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn child_cancellation_is_generic_and_recursive() {
        let table = RunTable::new();
        let parent = table.start(None, None, limits()).unwrap();
        let child = table.start(None, Some(parent.run_id), limits()).unwrap();
        let grandchild = table.start(None, Some(child.run_id), limits()).unwrap();
        let other = table.start(None, None, limits()).unwrap();

        let reports = table.cancel_tree(&parent.run_id).unwrap();
        assert_eq!(reports.len(), 3);
        assert_eq!(
            table.snapshot(&grandchild.run_id).unwrap().state,
            RunState::Cancelled
        );
        assert_eq!(
            table.snapshot(&other.run_id).unwrap().state,
            RunState::Running
        );
    }

    #[test]
    fn event_sequence_is_monotonic_terminal_is_final_and_pending_blocks_completion() {
        let table = RunTable::new();
        let context = table.start(None, None, limits()).unwrap();
        assert_eq!(
            table
                .emit(
                    &context.run_id,
                    RunEvent::ModelDelta {
                        delta: "a".to_string(),
                    },
                )
                .unwrap(),
            2
        );
        let operation = PendingOperationDraft {
            invocation_id: None,
            effect: ToolEffect::FsWrite,
            mode: OperationMode::DeferredCommit,
            summary: "prepared".to_string(),
            payload: Value::Null,
            deadline: None,
        }
        .bind(OperationId::new(), context.run_id);
        table.operations().register(operation.clone()).unwrap();
        assert_eq!(
            table.finish_completed(&context.run_id, Vec::new()),
            Err(RunTableError::PendingOperations)
        );
        table
            .operations()
            .begin_commit(&context.run_id, &operation.id)
            .unwrap();
        table
            .operations()
            .finish_commit(&context.run_id, &operation.id, Ok(()))
            .unwrap();
        assert_eq!(
            table.finish_completed(&context.run_id, Vec::new()).unwrap(),
            3
        );
        assert_eq!(
            table.emit(
                &context.run_id,
                RunEvent::ModelDelta {
                    delta: "late".to_string(),
                }
            ),
            Err(RunTableError::RunTerminal)
        );
        let events = table.events_since(&context.run_id, 0).unwrap();
        assert_eq!(
            events
                .iter()
                .map(|event| event.sequence)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert!(events.last().unwrap().event.terminal_state().is_some());
        assert_eq!(
            table.snapshot(&context.run_id).unwrap().last_event_sequence,
            3
        );
    }
}
