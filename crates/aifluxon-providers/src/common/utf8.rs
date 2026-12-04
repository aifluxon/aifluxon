#[derive(Default)]
pub struct Utf8ChunkDecoder {
    pending: Vec<u8>,
}

impl Utf8ChunkDecoder {
    pub fn push(&mut self, chunk: &[u8]) -> String {
        let mut decoded = String::with_capacity(chunk.len() + self.pending.len());
        self.push_into(chunk, &mut decoded);
        decoded
    }

    pub fn push_into(&mut self, chunk: &[u8], out: &mut String) {
        if self.pending.is_empty() {
            if chunk.is_empty() {
                return;
            }
            match std::str::from_utf8(chunk) {
                Ok(valid) => {
                    out.push_str(valid);
                    return;
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(
                            std::str::from_utf8(&chunk[..valid_up_to])
                                .expect("validated UTF-8 prefix"),
                        );
                    }
                    if let Some(error_len) = error.error_len() {
                        out.push('\u{fffd}');
                        self.pending
                            .extend_from_slice(&chunk[valid_up_to + error_len..]);
                    } else {
                        self.pending.extend_from_slice(&chunk[valid_up_to..]);
                        return;
                    }
                }
            }
        } else {
            self.pending.extend_from_slice(chunk);
        }

        let mut offset = 0;
        while offset < self.pending.len() {
            let slice = &self.pending[offset..];
            match std::str::from_utf8(slice) {
                Ok(valid) => {
                    out.push_str(valid);
                    offset = self.pending.len();
                    break;
                }
                Err(error) => {
                    let valid_up_to = error.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(
                            std::str::from_utf8(&slice[..valid_up_to])
                                .expect("validated UTF-8 prefix"),
                        );
                        offset += valid_up_to;
                    }
                    let Some(error_len) = error.error_len() else {
                        break;
                    };
                    out.push('\u{fffd}');
                    offset += error_len;
                }
            }
        }
        if offset >= self.pending.len() {
            self.pending.clear();
        } else if offset > 0 {
            self.pending.drain(..offset);
        }
    }

    pub fn finish(&mut self) -> String {
        let mut decoded = String::new();
        self.finish_into(&mut decoded);
        decoded
    }

    pub fn finish_into(&mut self, out: &mut String) {
        self.push_into(&[], out);
        if !self.pending.is_empty() {
            out.push_str(&String::from_utf8_lossy(&self.pending));
            self.pending.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_utf8_chunk_split_round_trips() {
        let source = "模型🙂stream";
        for split in 0..=source.len() {
            if split > source.len() {
                continue;
            }
            let mut decoder = Utf8ChunkDecoder::default();
            let mut output = decoder.push(&source.as_bytes()[..split]);
            output.push_str(&decoder.push(&source.as_bytes()[split..]));
            output.push_str(&decoder.finish());
            assert_eq!(output, source);
            assert!(!output.contains('\u{fffd}'));
        }
    }
}
