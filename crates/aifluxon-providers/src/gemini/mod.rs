use crate::strategy::{model_is_family, normalize_effort, ModelApiCapabilities};

const LEGACY_PRO: &[&str] = &["low", "high"];
const MINIMAL: &[&str] = &["minimal", "low", "medium", "high"];
const FLASH_25: &[&str] = &["none", "low", "medium", "high"];
const STANDARD: &[&str] = &["low", "medium", "high"];

pub fn capabilities(_model: &str) -> ModelApiCapabilities {
    ModelApiCapabilities::CHAT_ONLY
}

pub fn supported_reasoning_efforts(model: &str) -> &'static [&'static str] {
    let model = model.trim().to_ascii_lowercase();
    if model_is_family(&model, "gemini-3.8")
        || model_is_family(&model, "gemini-3.7")
        || model_is_family(&model, "gemini-4")
    {
        STANDARD
    } else if model_is_family(&model, "gemini-3.5") || model_is_family(&model, "gemini-3.6") {
        MINIMAL
    } else if model_is_family(&model, "gemini-3.1-pro") {
        STANDARD
    } else if model_is_family(&model, "gemini-3-flash")
        || model_is_family(&model, "gemini-3.1-flash-lite")
    {
        MINIMAL
    } else if model_is_family(&model, "gemini-2.5-pro") {
        STANDARD
    } else if model_is_family(&model, "gemini-2.5") {
        FLASH_25
    } else if model_is_family(&model, "gemini-3-pro") {
        LEGACY_PRO
    } else {
        &[]
    }
}

pub fn normalize_reasoning_effort(model: &str, requested: &str) -> String {
    normalize_effort(supported_reasoning_efforts(model), requested)
}

pub fn native_base_url(base_url: &str) -> String {
    base_url
        .trim()
        .trim_end_matches('/')
        .trim_end_matches("/openai")
        .to_string()
}

pub fn generate_content_url(base_url: &str, model: &str) -> String {
    format!(
        "{}/models/{}:generateContent",
        native_base_url(base_url),
        model.trim()
    )
}

pub fn apply_chat_reasoning(body: &mut serde_json::Value, model: &str, requested: Option<&str>) {
    if supported_reasoning_efforts(model).is_empty() {
        return;
    }
    // Use Gemini's explicit controls so minimal is passed as a thinking level,
    // rather than depending on the compatibility endpoint's effort mapping.
    let effort = normalize_reasoning_effort(model, requested.unwrap_or("default").trim());
    let mut thinking = serde_json::json!({ "include_thoughts": true });
    let model = model.trim().to_ascii_lowercase();
    if effort != "default" {
        if model.starts_with("gemini-2.5") {
            let budget = match effort.as_str() {
                "none" => 0,
                "low" | "minimal" => 1024,
                "medium" => 8192,
                _ => 24576,
            };
            thinking["thinking_budget"] = serde_json::json!(budget);
        } else {
            thinking["thinking_level"] = serde_json::json!(effort);
        }
    }
    if let Some(object) = body.as_object_mut() {
        object.remove("reasoning_effort");
    }
    body["extra_body"]["google"]["thinking_config"] = thinking;
}

/// Extension objects are snapshots, including opaque signatures. Never trim,
/// decode, concatenate or attach a signature to a different tool call.
pub(crate) fn merge_extra_content(into: &mut serde_json::Value, from: &serde_json::Value) {
    if let (Some(target), Some(source)) = (into.as_object_mut(), from.as_object()) {
        for (key, value) in source {
            if value.is_object() {
                let entry = target
                    .entry(key.clone())
                    .or_insert_with(|| serde_json::json!({}));
                merge_extra_content(entry, value);
            } else {
                target.insert(key.clone(), value.clone());
            }
        }
    } else {
        *into = from.clone();
    }
}

#[derive(Default)]
pub(crate) struct ThoughtStream {
    pending: String,
    thought: bool,
    pending_marked_thought: bool,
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

fn suffix_tag_prefix_len(text: &str, tag: &[u8]) -> usize {
    let bytes = text.as_bytes();
    let max_check = (tag.len() - 1).min(bytes.len());
    for len in (1..=max_check).rev() {
        let suffix = &bytes[bytes.len() - len..];
        if suffix[0] == b'<' && tag[..len].eq_ignore_ascii_case(suffix) {
            return len;
        }
    }
    0
}

impl ThoughtStream {
    pub(crate) fn push(&mut self, text: &str, marked_thought: Option<bool>) -> (String, String) {
        let mut visible = String::new();
        let mut reasoning = String::new();
        // If we buffered a partial '<' from a marked thought chunk and the next chunk
        // explicitly switches to non-thought without completing a <thought> tag, flush
        // the pending fragment to reasoning instead of bleeding it into visible text.
        if !self.pending.is_empty()
            && !self.thought
            && self.pending_marked_thought
            && marked_thought == Some(false)
        {
            let mut combined = String::with_capacity(self.pending.len() + text.len().min(10));
            combined.push_str(&self.pending);
            let probe_end = text
                .char_indices()
                .map(|(i, _)| i)
                .find(|&i| i >= 10)
                .unwrap_or(text.len());
            combined.push_str(&text[..probe_end]);
            if find_ascii_ignore_case(&combined, b"<thought>").is_none() {
                reasoning.push_str(&std::mem::take(&mut self.pending));
                self.pending_marked_thought = false;
            }
        }
        if self.pending.is_empty() && !text.as_bytes().contains(&b'<') {
            if self.thought || marked_thought == Some(true) {
                reasoning.push_str(text);
            } else {
                visible.push_str(text);
            }
            return (visible, reasoning);
        }
        self.pending.push_str(text);
        let mut marked_thought = marked_thought;
        loop {
            let tag: &[u8] = if self.thought {
                b"</thought>"
            } else {
                b"<thought>"
            };
            if let Some(index) = find_ascii_ignore_case(&self.pending, tag) {
                if index > 0 {
                    let prefix = &self.pending[..index];
                    if self.thought {
                        reasoning.push_str(prefix);
                    } else {
                        visible.push_str(prefix);
                    }
                }
                self.pending.drain(..index + tag.len());
                self.thought = !self.thought;
                self.pending_marked_thought = false;
                marked_thought = None;
                continue;
            }
            // Retain incomplete delimiters across content/SSE chunks, including UTF-8.
            let keep = suffix_tag_prefix_len(&self.pending, tag);
            let end = self.pending.len() - keep;
            if end > 0 {
                if self.thought || marked_thought == Some(true) {
                    reasoning.push_str(&self.pending[..end]);
                } else {
                    visible.push_str(&self.pending[..end]);
                }
                if end == self.pending.len() {
                    self.pending.clear();
                } else {
                    self.pending.drain(..end);
                }
            }
            self.pending_marked_thought = !self.pending.is_empty() && marked_thought == Some(true);
            break;
        }
        (visible, reasoning)
    }

    pub(crate) fn finish(&mut self) -> (String, String) {
        let tail = std::mem::take(&mut self.pending);
        let was_marked = self.pending_marked_thought;
        self.pending_marked_thought = false;
        if self.thought || was_marked {
            (String::new(), tail)
        } else {
            (tail, String::new())
        }
    }
}
