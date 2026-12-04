pub use aifluxon_core::{RunEvent, RunEventEnvelope};

pub trait RunEventSink: Send + Sync {
    fn emit(&self, event: RunEventEnvelope);

    fn is_noop(&self) -> bool {
        false
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NoopRunEventSink;

impl RunEventSink for NoopRunEventSink {
    fn emit(&self, _event: RunEventEnvelope) {}

    fn is_noop(&self) -> bool {
        true
    }
}

/// Transport-neutral event stream. Channel implementation details remain private.
pub struct RunEventStream {
    receiver: tokio::sync::mpsc::Receiver<RunEventEnvelope>,
}

impl RunEventStream {
    pub(crate) fn from_receiver(receiver: tokio::sync::mpsc::Receiver<RunEventEnvelope>) -> Self {
        Self { receiver }
    }
    pub async fn next(&mut self) -> Option<RunEventEnvelope> {
        self.receiver.recv().await
    }

    /// Awaits at least one event, then drains up to `max` immediately-ready events.
    pub async fn recv_batch(&mut self, out: &mut Vec<RunEventEnvelope>, max: usize) -> usize {
        out.clear();
        if max == 0 {
            return 0;
        }
        let Some(first) = self.receiver.recv().await else {
            return 0;
        };
        out.push(first);
        while out.len() < max {
            match self.receiver.try_recv() {
                Ok(event) => out.push(event),
                Err(_) => break,
            }
        }
        out.len()
    }

    #[cfg(test)]
    pub(crate) fn closed() -> Self {
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        drop(sender);
        Self { receiver }
    }
}

impl std::fmt::Debug for RunEventStream {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RunEventStream")
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn closed_stream_ends_without_exposing_channel_types() {
        let mut stream = RunEventStream::closed();
        assert_eq!(stream.next().await, None);
    }
}
