use aifluxon_core::{ModelEventSink, ModelTurn};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

pub fn is_official_config(provider: &str, base_url: &str, model: &str) -> bool {
    provider.eq_ignore_ascii_case("kimi")
        || (base_url
            .trim()
            .to_ascii_lowercase()
            .contains("api.moonshot")
            && model.trim().to_ascii_lowercase().starts_with("kimi-"))
}

pub fn apply_chat_thinking(body: &mut Value, model: &str) {
    let model = model.trim().to_ascii_lowercase();
    if model.starts_with("kimi-k2.6") {
        body["thinking"] = json!({ "type": "enabled", "keep": "all" });
    } else if model.starts_with("kimi-k2.5") {
        body["thinking"] = json!({ "type": "enabled" });
    }
}

pub fn apply_chat_limits(body: &mut Value, max_completion_tokens: u32) {
    body["max_completion_tokens"] = json!(max_completion_tokens);
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ThinkTagKind {
    Reasoning,
    Visible,
}

struct ThinkTagPart {
    kind: ThinkTagKind,
    text: String,
}

struct ThinkTagFilter {
    reasoning: bool,
    close_tag: &'static str,
    pending: String,
}

fn find_ascii_ignore_case(haystack: &str, needle_lower: &[u8]) -> Option<usize> {
    let h = haystack.as_bytes();
    let n_len = needle_lower.len();
    if n_len == 0 || h.len() < n_len {
        return None;
    }
    let first_lower = needle_lower[0];
    let first_upper = first_lower.to_ascii_uppercase();
    let limit = h.len() - n_len;
    let mut i = 0;
    while i <= limit {
        let b = h[i];
        if (b == first_lower || b == first_upper)
            && h[i..i + n_len].eq_ignore_ascii_case(needle_lower)
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

impl ThinkTagFilter {
    fn push_delta(&mut self, delta: &str) -> Vec<ThinkTagPart> {
        if delta.is_empty() {
            return Vec::new();
        }
        // Fast path: nothing buffered and no tag opener in this chunk.
        if self.pending.is_empty() && !delta.as_bytes().contains(&b'<') {
            return vec![ThinkTagPart {
                kind: if self.reasoning {
                    ThinkTagKind::Reasoning
                } else {
                    ThinkTagKind::Visible
                },
                text: delta.to_string(),
            }];
        }
        self.pending.push_str(delta);
        let mut output = Vec::new();
        loop {
            if self.reasoning {
                if let Some(index) =
                    find_ascii_ignore_case(&self.pending, self.close_tag.as_bytes())
                {
                    take_prefix(
                        &mut self.pending,
                        index,
                        ThinkTagKind::Reasoning,
                        &mut output,
                    );
                    self.pending.drain(..self.close_tag.len());
                    self.reasoning = false;
                    continue;
                }
                let keep = suffix_tag_prefix_len(&self.pending, &[self.close_tag]);
                let emit_len = self.pending.len().saturating_sub(keep);
                take_prefix(
                    &mut self.pending,
                    emit_len,
                    ThinkTagKind::Reasoning,
                    &mut output,
                );
                break;
            }
            let open_tag = ["<think>", "<thinking>"]
                .iter()
                .filter_map(|tag| {
                    find_ascii_ignore_case(&self.pending, tag.as_bytes()).map(|index| (index, *tag))
                })
                .min_by_key(|(index, _)| *index);
            if let Some((index, tag)) = open_tag {
                take_prefix(&mut self.pending, index, ThinkTagKind::Visible, &mut output);
                self.pending.drain(..tag.len());
                self.close_tag = if tag == "<thinking>" {
                    "</thinking>"
                } else {
                    "</think>"
                };
                self.reasoning = true;
                continue;
            }
            let keep = suffix_tag_prefix_len(&self.pending, &["<think>", "<thinking>"]);
            let emit_len = self.pending.len().saturating_sub(keep);
            take_prefix(
                &mut self.pending,
                emit_len,
                ThinkTagKind::Visible,
                &mut output,
            );
            break;
        }
        output
    }

    fn finish(&mut self) -> Vec<ThinkTagPart> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        vec![ThinkTagPart {
            kind: if self.reasoning {
                ThinkTagKind::Reasoning
            } else {
                ThinkTagKind::Visible
            },
            text: std::mem::take(&mut self.pending),
        }]
    }
}

fn take_prefix(
    pending: &mut String,
    end: usize,
    kind: ThinkTagKind,
    output: &mut Vec<ThinkTagPart>,
) {
    if end == 0 {
        return;
    }
    let text = if end == pending.len() {
        std::mem::take(pending)
    } else {
        pending.drain(..end).collect()
    };
    output.push(ThinkTagPart { kind, text });
}

fn suffix_tag_prefix_len(text: &str, tags: &[&str]) -> usize {
    let max_tag = tags.iter().map(|t| t.len()).max().unwrap_or(0);
    if max_tag <= 1 || text.is_empty() {
        return 0;
    }
    let bytes = text.as_bytes();
    let max_check = (max_tag - 1).min(bytes.len());
    for len in (1..=max_check).rev() {
        let suffix = &bytes[bytes.len() - len..];
        if suffix[0] == b'<'
            && tags
                .iter()
                .any(|tag| tag.len() > len && tag.as_bytes()[..len].eq_ignore_ascii_case(suffix))
        {
            return len;
        }
    }
    0
}

pub struct ThinkTagSink {
    inner: Arc<dyn ModelEventSink>,
    filter: Mutex<ThinkTagFilter>,
}

impl ThinkTagSink {
    pub fn new(inner: Arc<dyn ModelEventSink>) -> Self {
        Self {
            inner,
            filter: Mutex::new(ThinkTagFilter {
                reasoning: false,
                close_tag: "</think>",
                pending: String::new(),
            }),
        }
    }

    pub fn flush(&self) {
        let parts = self
            .filter
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .finish();
        emit_parts(self.inner.as_ref(), parts);
    }
}

impl ModelEventSink for ThinkTagSink {
    fn on_text_delta(&self, delta: &str) {
        let parts = self
            .filter
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push_delta(delta);
        emit_parts(self.inner.as_ref(), parts);
    }

    fn on_reasoning_delta(&self, delta: &str) {
        self.inner.on_reasoning_delta(delta);
    }

    fn on_tool_call_delta(&self, delta: aifluxon_core::ToolCallDelta<'_>) {
        self.inner.on_tool_call_delta(delta);
    }

    fn on_boundary(&self, boundary: aifluxon_core::StreamContentBoundary) {
        self.inner.on_boundary(boundary);
    }

    fn on_usage(&self, usage: &Value) {
        self.inner.on_usage(usage);
    }
}

fn emit_parts(sink: &dyn ModelEventSink, parts: Vec<ThinkTagPart>) {
    for part in parts {
        if part.text.is_empty() {
            continue;
        }
        match part.kind {
            ThinkTagKind::Reasoning => sink.on_reasoning_delta(&part.text),
            ThinkTagKind::Visible => sink.on_text_delta(&part.text),
        }
    }
}

pub fn apply_think_tags_to_turn(turn: &mut ModelTurn) {
    if !turn.text.as_bytes().contains(&b'<') {
        return;
    }
    let mut filter = ThinkTagFilter {
        reasoning: false,
        close_tag: "</think>",
        pending: String::new(),
    };
    let mut visible = String::with_capacity(turn.text.len());
    let mut reasoning = std::mem::take(&mut turn.reasoning);
    for part in filter
        .push_delta(&turn.text)
        .into_iter()
        .chain(filter.finish())
    {
        match part.kind {
            ThinkTagKind::Reasoning => reasoning.push_str(&part.text),
            ThinkTagKind::Visible => visible.push_str(&part.text),
        }
    }
    turn.text = visible;
    turn.reasoning = reasoning;
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn moonshot_endpoint_normalizes_to_official_kimi() {
        assert!(is_official_config(
            "custom",
            "https://api.moonshot.cn/v1",
            "kimi-k2.6"
        ));
    }

    #[test]
    fn think_tags_are_split_across_stream_chunks() {
        let mut filter = ThinkTagFilter {
            reasoning: false,
            close_tag: "</think>",
            pending: String::new(),
        };
        let mut reasoning = String::new();
        let mut visible = String::new();
        for delta in ["<thi", "nk>内部", "思考</th", "ink>最终答案"] {
            for part in filter.push_delta(delta) {
                match part.kind {
                    ThinkTagKind::Reasoning => reasoning.push_str(&part.text),
                    ThinkTagKind::Visible => visible.push_str(&part.text),
                }
            }
        }
        for part in filter.finish() {
            match part.kind {
                ThinkTagKind::Reasoning => reasoning.push_str(&part.text),
                ThinkTagKind::Visible => visible.push_str(&part.text),
            }
        }
        assert_eq!(reasoning, "内部思考");
        assert_eq!(visible, "最终答案");
    }
}
