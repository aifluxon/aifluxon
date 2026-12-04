use super::Utf8ChunkDecoder;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
    pub id: Option<String>,
    pub retry: Option<String>,
}

impl SseEvent {
    pub fn is_done(&self) -> bool {
        self.data.trim() == "[DONE]"
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SseEventRef<'a> {
    pub event: Option<&'a str>,
    pub data: &'a str,
}

impl<'a> SseEventRef<'a> {
    pub fn is_done(&self) -> bool {
        self.data.trim() == "[DONE]"
    }
}

#[derive(Default)]
pub struct IncrementalSseParser {
    utf8: Utf8ChunkDecoder,
    buffer: String,
    data_scratch: String,
    scanned: usize,
    bom_checked: bool,
}

impl IncrementalSseParser {
    pub fn push(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        let mut events = Vec::new();
        self.push_into(chunk, &mut events);
        events
    }

    pub fn push_into(&mut self, chunk: &[u8], events: &mut Vec<SseEvent>) {
        self.utf8.push_into(chunk, &mut self.buffer);
        self.strip_initial_bom();
        self.drain_complete_events(events);
    }

    pub fn push_with<E>(
        &mut self,
        chunk: &[u8],
        mut on_event: impl FnMut(SseEventRef<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        self.utf8.push_into(chunk, &mut self.buffer);
        self.strip_initial_bom();
        let mut consumed = 0;
        let mut search = self.scanned;
        let mut result = Ok(());
        while let Some(boundary) = next_event_boundary(&self.buffer[search..]) {
            let end = search + boundary;
            if let Some(event) =
                parse_event_block_ref(&self.buffer[consumed..end], &mut self.data_scratch)
            {
                if let Err(err) = on_event(event) {
                    consumed = end;
                    result = Err(err);
                    break;
                }
            }
            consumed = end;
            search = end;
        }
        self.compact_buffer(consumed);
        result
    }

    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut events = Vec::new();
        self.finish_into(&mut events);
        events
    }

    pub fn finish_into(&mut self, events: &mut Vec<SseEvent>) {
        self.utf8.finish_into(&mut self.buffer);
        self.strip_initial_bom();
        self.drain_complete_events(events);
        if !self.buffer.is_empty() {
            if let Some(event) = parse_event_block(&self.buffer) {
                events.push(event);
            }
            self.buffer.clear();
        }
        self.scanned = 0;
    }

    fn strip_initial_bom(&mut self) {
        if self.bom_checked || self.buffer.is_empty() {
            return;
        }
        self.bom_checked = true;
        if self.buffer.starts_with('\u{feff}') {
            self.buffer.drain(..'\u{feff}'.len_utf8());
        }
    }

    fn drain_complete_events(&mut self, events: &mut Vec<SseEvent>) {
        let mut consumed = 0;
        let mut search = self.scanned;
        while let Some(boundary) = next_event_boundary(&self.buffer[search..]) {
            let end = search + boundary;
            if let Some(event) = parse_event_block(&self.buffer[consumed..end]) {
                events.push(event);
            }
            consumed = end;
            search = end;
        }
        self.compact_buffer(consumed);
    }

    fn compact_buffer(&mut self, consumed: usize) {
        if consumed == self.buffer.len() {
            self.buffer.clear();
            self.scanned = 0;
            return;
        }
        if consumed > 0 {
            // Scan only the new suffix; drain once instead of copying the tail per event.
            self.buffer.drain(..consumed);
        }
        self.scanned = self.buffer.len().saturating_sub(3);
        while !self.buffer.is_char_boundary(self.scanned) {
            self.scanned -= 1;
        }
    }
}

fn next_event_boundary(buffer: &str) -> Option<usize> {
    let bytes = buffer.as_bytes();
    let len = bytes.len();
    let mut index = 0;
    while let Some(rel) = bytes[index..]
        .iter()
        .position(|&byte| byte == b'\n' || byte == b'\r')
    {
        index += rel;
        if bytes[index] == b'\n' {
            if index + 1 < len {
                if bytes[index + 1] == b'\n' {
                    return Some(index + 2);
                }
                if bytes[index + 1] == b'\r' && index + 2 < len && bytes[index + 2] == b'\n' {
                    return Some(index + 3);
                }
            }
        } else if index + 1 < len {
            if bytes[index + 1] == b'\r' {
                return Some(index + 2);
            }
            if bytes[index + 1] == b'\n' && index + 2 < len {
                if bytes[index + 2] == b'\n' {
                    return Some(index + 3);
                }
                if bytes[index + 2] == b'\r' && index + 3 < len && bytes[index + 3] == b'\n' {
                    return Some(index + 4);
                }
            }
        }
        index += 1;
    }
    None
}

fn parse_event_block_ref<'a>(
    block: &'a str,
    data_scratch: &'a mut String,
) -> Option<SseEventRef<'a>> {
    let mut event_name: Option<&'a str> = None;
    let mut first_data: Option<&'a str> = None;
    let mut multi_data = false;
    let mut saw_field = false;
    let bytes = block.as_bytes();
    let len = bytes.len();
    let mut start = 0;
    while start < len {
        let end = match bytes[start..]
            .iter()
            .position(|&byte| byte == b'\n' || byte == b'\r')
        {
            Some(rel) => start + rel,
            None => len,
        };
        let line = &block[start..end];
        if end < len {
            if bytes[end] == b'\r' && end + 1 < len && bytes[end + 1] == b'\n' {
                start = end + 2;
            } else {
                start = end + 1;
            }
        } else {
            start = len;
        }
        if line.is_empty() || line.as_bytes()[0] == b':' {
            continue;
        }
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line, ""),
        };
        saw_field = true;
        match field {
            "data" => {
                if multi_data {
                    data_scratch.push('\n');
                    data_scratch.push_str(value);
                } else if let Some(first) = first_data {
                    data_scratch.clear();
                    data_scratch.reserve(first.len() + 1 + value.len());
                    data_scratch.push_str(first);
                    data_scratch.push('\n');
                    data_scratch.push_str(value);
                    multi_data = true;
                } else {
                    first_data = Some(value);
                }
            }
            "event" => event_name = Some(value),
            _ => {}
        }
    }
    if !saw_field {
        return None;
    }
    let data = if multi_data {
        data_scratch.as_str()
    } else {
        first_data.unwrap_or("")
    };
    Some(SseEventRef {
        event: event_name,
        data,
    })
}

fn parse_event_block(block: &str) -> Option<SseEvent> {
    let mut event = SseEvent::default();
    let mut saw_field = false;
    let mut has_data = false;
    let bytes = block.as_bytes();
    let len = bytes.len();
    let mut start = 0;
    while start < len {
        let end = match bytes[start..]
            .iter()
            .position(|&byte| byte == b'\n' || byte == b'\r')
        {
            Some(rel) => start + rel,
            None => len,
        };
        let line = &block[start..end];
        if end < len {
            if bytes[end] == b'\r' && end + 1 < len && bytes[end + 1] == b'\n' {
                start = end + 2;
            } else {
                start = end + 1;
            }
        } else {
            start = len;
        }
        if line.is_empty() || line.as_bytes()[0] == b':' {
            continue;
        }
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line, ""),
        };
        saw_field = true;
        match field {
            "data" => {
                if has_data {
                    event.data.push('\n');
                }
                has_data = true;
                event.data.push_str(value);
            }
            "event" => event.event = Some(value.to_string()),
            "id" => event.id = Some(value.to_string()),
            "retry" => event.retry = Some(value.to_string()),
            _ => {}
        }
    }
    saw_field.then_some(event)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_all_splits(source: &str) -> Vec<Vec<SseEvent>> {
        (0..=source.len())
            .map(|split| {
                let mut parser = IncrementalSseParser::default();
                let mut events = parser.push(&source.as_bytes()[..split]);
                events.extend(parser.push(&source.as_bytes()[split..]));
                events.extend(parser.finish());
                events
            })
            .collect()
    }

    #[test]
    fn split_crlf_multiline_and_eof_fixtures_are_stable() {
        let source = "event: delta\r\nid: 7\r\ndata: 模型\r\ndata: output\r\n\r\n";
        let expected = vec![SseEvent {
            event: Some("delta".to_string()),
            data: "模型\noutput".to_string(),
            id: Some("7".to_string()),
            retry: None,
        }];
        for events in parse_all_splits(source) {
            assert_eq!(events, expected);
        }

        let mut eof = IncrementalSseParser::default();
        assert!(eof.push(b"data: trailing").is_empty());
        assert_eq!(eof.finish()[0].data, "trailing");
    }

    #[test]
    fn empty_first_data_line_and_mixed_crlf_delimiters_preserve_newlines() {
        let mut parser = IncrementalSseParser::default();
        let events = parser.push(b"\xef\xbb\xbfdata:\ndata: second\r\n\ndata: cr\r\r");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].data, "\nsecond");
        assert_eq!(events[1].data, "cr");
    }
}
