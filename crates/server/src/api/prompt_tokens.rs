use std::collections::HashMap;
use std::mem::size_of_val;
use std::sync::Mutex;
use tokenizer::{TokenType, Tokenizer};

const MARKER: &str = "<|im_start|>";
const MIN_BYTES: usize = 4096;
const MAX_BYTES: usize = 4 << 20;
const MAX_SPANS: usize = 4096;

type Spans = HashMap<Box<str>, Box<[u32]>>;

/// Reuse token IDs for exact rendered spans from the last eligible request.
pub(super) struct PromptTokens {
    marker_id: u32,
    previous: Mutex<Option<Spans>>,
}

impl PromptTokens {
    pub(super) fn new(tok: &Tokenizer) -> Option<Self> {
        let marker_id = tok.token_id(MARKER)?;
        let marker = MARKER.as_bytes();
        let is_special = |ty| {
            matches!(
                ty,
                TokenType::Control | TokenType::UserDefined | TokenType::Unknown
            )
        };
        if !is_special(tok.types[marker_id as usize]) {
            return None;
        }
        // Splitting here is exact if the tokenizer always recognizes this marker.
        // Another special token could overlap it, including across either boundary.
        for (index, token) in tok.tokens.iter().enumerate() {
            if !is_special(tok.types[index]) {
                continue;
            }
            let other = token.as_bytes();
            if other.is_empty() {
                return None;
            }
            for shift in 1 - other.len() as isize..marker.len() as isize {
                if shift == 0 && index == marker_id as usize {
                    continue;
                }
                let start = shift.max(0) as usize;
                let skip = (-shift).max(0) as usize;
                let len = (marker.len() - start).min(other.len() - skip);
                if marker[start..start + len] == other[skip..skip + len] {
                    return None;
                }
            }
        }
        Some(Self {
            marker_id,
            previous: Mutex::new(Some(Spans::new())),
        })
    }

    pub(super) fn encode(&self, tok: &Tokenizer, prompt: &str) -> Vec<u32> {
        if !(MIN_BYTES..=MAX_BYTES).contains(&prompt.len()) {
            return tok.encode(prompt, true);
        }
        // Leave concurrent callers free to tokenize independently while this one
        // owns the cached spans. Hold the lock only while transferring ownership.
        let previous = self.previous.lock().unwrap().take();
        let Some(mut previous) = previous else {
            return tok.encode(prompt, true);
        };
        let mut next = Spans::new();
        let mut remaining = MAX_BYTES;
        let mut ids = Vec::new();
        for (index, span) in prompt.split(MARKER).enumerate() {
            if index != 0 {
                ids.push(self.marker_id);
            }
            if span.is_empty() {
                continue;
            }
            if let Some(hit) = next.get(span) {
                ids.extend_from_slice(hit);
                continue;
            }
            let (stored_text, tokens) = match previous.remove_entry(span) {
                Some((text, tokens)) => (Some(text), tokens),
                None => (None, tok.encode(span, true).into_boxed_slice()),
            };
            ids.extend_from_slice(&tokens);
            let bytes = span.len() + size_of_val(tokens.as_ref());
            if next.len() < MAX_SPANS && bytes <= remaining {
                remaining -= bytes;
                next.insert(stored_text.unwrap_or_else(|| span.into()), tokens);
            }
        }
        *self.previous.lock().unwrap() = Some(next);
        ids
    }
}
