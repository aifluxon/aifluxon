#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeltaMode {
    Incremental,
    CumulativeCompatible,
}

#[derive(Default)]
pub struct TextDeltaReconciler {
    emitted: String,
    cumulative_detected: bool,
}

impl TextDeltaReconciler {
    pub fn push(&mut self, value: &str, mode: DeltaMode) -> Option<String> {
        match mode {
            DeltaMode::Incremental => self.push_compatible(value, false, false),
            DeltaMode::CumulativeCompatible => self.push_compatible(value, false, true),
        }
    }

    pub fn push_compatible(
        &mut self,
        incoming: &str,
        explicit_snapshot: bool,
        allow_cumulative_detection: bool,
    ) -> Option<String> {
        self.push_compatible_slice(incoming, explicit_snapshot, allow_cumulative_detection)
            .map(str::to_string)
    }

    pub fn push_compatible_slice<'a>(
        &mut self,
        incoming: &'a str,
        explicit_snapshot: bool,
        allow_cumulative_detection: bool,
    ) -> Option<&'a str> {
        if incoming.is_empty() {
            return None;
        }

        let looks_cumulative = allow_cumulative_detection
            && !self.emitted.is_empty()
            && incoming.starts_with(&self.emitted);
        if explicit_snapshot || self.cumulative_detected || looks_cumulative {
            self.cumulative_detected = true;
            let suffix = missing_complete_text_suffix_slice(&self.emitted, incoming)?;
            self.emitted.push_str(suffix);
            return Some(suffix);
        }

        self.emitted.push_str(incoming);
        Some(incoming)
    }

    pub fn complete(&mut self, complete: &str) -> Result<Option<String>, String> {
        self.complete_slice(complete)
            .map(|opt| opt.map(str::to_string))
    }

    pub fn complete_slice<'a>(&mut self, complete: &'a str) -> Result<Option<&'a str>, String> {
        let suffix = strict_complete_text_suffix_slice(&self.emitted, complete)?;
        if let Some(suffix) = suffix {
            self.emitted.push_str(suffix);
            self.cumulative_detected = true;
        }
        Ok(suffix)
    }

    pub fn emitted(&self) -> &str {
        &self.emitted
    }

    pub fn cumulative_detected(&self) -> bool {
        self.cumulative_detected
    }
}

pub fn missing_complete_text_suffix(current: &str, complete: &str) -> Option<String> {
    missing_complete_text_suffix_slice(current, complete).map(str::to_string)
}

pub fn missing_complete_text_suffix_slice<'a>(current: &str, complete: &'a str) -> Option<&'a str> {
    if complete.is_empty() || current == complete || current.ends_with(complete) {
        return None;
    }
    if let Some(suffix) = complete.strip_prefix(current) {
        return (!suffix.is_empty()).then_some(suffix);
    }

    let overlap = longest_suffix_prefix_overlap(current, complete);
    let suffix = &complete[overlap..];
    (!suffix.is_empty()).then_some(suffix)
}

/// Finds the longest valid UTF-8 byte overlap where a suffix of `current` equals
/// a prefix of `complete`. Uses a zero-allocation reverse anchor scan for normal text
/// and switches to O(min(|current|, |complete|)) KMP on repetitive inputs.
fn longest_suffix_prefix_overlap(current: &str, complete: &str) -> usize {
    let max_len = current.len().min(complete.len());
    if max_len <= 1 {
        return 0;
    }
    let pat = &complete.as_bytes()[..max_len];
    let tail = &current.as_bytes()[current.len() - max_len..];
    let last_byte = tail[max_len - 1];
    let first_pat_byte = pat[0];

    let mut comparisons = 0usize;
    let mut search_end = max_len - 1;
    while let Some(pos) = pat[..search_end].iter().rposition(|&b| b == last_byte) {
        let len = pos + 1;
        if tail[max_len - len] == first_pat_byte
            && current.is_char_boundary(current.len() - len)
            && complete.is_char_boundary(len)
        {
            comparisons += 1;
            if comparisons > 64 {
                return longest_suffix_prefix_overlap_kmp(current, complete, pat, tail);
            }
            if tail[max_len - len..] == pat[..len] {
                return len;
            }
        }
        search_end = pos;
    }
    0
}

fn longest_suffix_prefix_overlap_kmp(
    current: &str,
    complete: &str,
    pat: &[u8],
    tail: &[u8],
) -> usize {
    let max_len = pat.len();
    let mut pi = vec![0u32; max_len];
    let mut k = 0usize;
    for i in 1..max_len {
        while k > 0 && pat[k] != pat[i] {
            k = pi[k - 1] as usize;
        }
        if pat[k] == pat[i] {
            k += 1;
            pi[i] = k as u32;
        }
    }

    let mut matched = 0usize;
    for &byte in tail {
        while matched > 0 && pat[matched] != byte {
            matched = pi[matched - 1] as usize;
        }
        if pat[matched] == byte {
            matched += 1;
            if matched == max_len {
                // `current.ends_with(complete)` and `complete.strip_prefix(current)` already returned above.
                matched = pi[matched - 1] as usize;
            }
        }
    }

    while matched > 0
        && (!current.is_char_boundary(current.len() - matched)
            || !complete.is_char_boundary(matched))
    {
        matched = pi[matched - 1] as usize;
    }
    matched
}

pub fn strict_complete_text_suffix(
    current: &str,
    complete: &str,
) -> Result<Option<String>, String> {
    strict_complete_text_suffix_slice(current, complete).map(|opt| opt.map(str::to_string))
}

pub fn strict_complete_text_suffix_slice<'a>(
    current: &str,
    complete: &'a str,
) -> Result<Option<&'a str>, String> {
    if complete.is_empty() || current == complete {
        return Ok(None);
    }
    if let Some(suffix) = complete.strip_prefix(current) {
        return Ok((!suffix.is_empty()).then_some(suffix));
    }
    Err("Responses stream text diverged from its completed snapshot.".to_string())
}

pub fn reconcile_terminal_text(
    current: &str,
    complete: &str,
    saw_output_done: bool,
) -> Result<Option<String>, String> {
    if saw_output_done && current != complete {
        return Err(
            "Responses done output diverged from its completed terminal snapshot.".to_string(),
        );
    }
    strict_complete_text_suffix(current, complete)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cumulative_snapshots_emit_only_missing_suffix_and_duplicates_emit_nothing() {
        let mut state = TextDeltaReconciler::default();
        assert_eq!(
            state.push("hello", DeltaMode::CumulativeCompatible),
            Some("hello".to_string())
        );
        assert_eq!(state.push("hello", DeltaMode::CumulativeCompatible), None);
        assert_eq!(
            state.push("hello world", DeltaMode::CumulativeCompatible),
            Some(" world".to_string())
        );
        assert_eq!(state.emitted(), "hello world");
    }

    #[test]
    fn incremental_repeated_text_remains_incremental() {
        let mut state = TextDeltaReconciler::default();
        assert_eq!(
            state.push("ha", DeltaMode::Incremental),
            Some("ha".to_string())
        );
        assert_eq!(
            state.push("ha", DeltaMode::Incremental),
            Some("ha".to_string())
        );
        assert_eq!(state.emitted(), "haha");
        assert!(!state.cumulative_detected());
    }

    #[test]
    fn custom_provider_cumulative_deltas_only_append_the_missing_suffix() {
        let mut state = TextDeltaReconciler::default();
        for incoming in ["模型", "模型正在", "模型正在输出"] {
            state.push(incoming, DeltaMode::CumulativeCompatible);
        }
        assert_eq!(state.emitted(), "模型正在输出");
        assert!(state.cumulative_detected());
    }

    #[test]
    fn overlapping_complete_suffix_is_appended_once() {
        assert_eq!(
            missing_complete_text_suffix("你好，", "你好，世界"),
            Some("世界".to_string())
        );
        assert_eq!(
            missing_complete_text_suffix("partial text", "text and more"),
            Some(" and more".to_string())
        );
        assert_eq!(missing_complete_text_suffix("完整回答", "完整回答"), None);
        let repeated = "a".repeat(4_096);
        let current = format!("prefix-{repeated}");
        let complete = format!("{repeated}-tail");
        assert_eq!(
            missing_complete_text_suffix(&current, &complete),
            Some("-tail".to_string())
        );
        // Trigger the >64 comparison KMP fallback with adversarial repeated bytes.
        let adv_current = format!("x{}", "a".repeat(512));
        let adv_complete = format!("{}y{}z", "a".repeat(256), "a".repeat(256));
        assert_eq!(
            missing_complete_text_suffix(&adv_current, &adv_complete),
            Some(format!("y{}z", "a".repeat(256)))
        );
    }

    #[test]
    fn strict_done_snapshots_reject_divergence() {
        let mut part = TextDeltaReconciler::default();
        assert_eq!(
            part.push_compatible("先分析", false, false),
            Some("先分析".to_string())
        );
        assert_eq!(
            part.complete("先分析，再验证").unwrap(),
            Some("，再验证".to_string())
        );
        assert_eq!(part.emitted(), "先分析，再验证");
        assert_eq!(part.complete("先分析，再验证").unwrap(), None);
        assert!(part.complete("另一份思考").is_err());
        assert!(reconcile_terminal_text("F", "Fextra", true).is_err());
        assert_eq!(
            reconcile_terminal_text("F", "Fextra", false).unwrap(),
            Some("extra".to_string())
        );
    }
}
