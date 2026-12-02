//! Strict JSON array of integer-word arrays, with explicit allocation bounds.
use std::{fs::File, io::Read, path::Path};

pub const MAX_SEED_BYTES: u64 = 8 * 1024 * 1024;

pub fn read(path: &Path, max_words: usize, max_word: usize) -> Result<Vec<Vec<usize>>, String> {
    let file = File::open(path).map_err(|e| format!("seed file: {e}"))?;
    let mut bytes = Vec::new();
    file.take(MAX_SEED_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("seed file: {e}"))?;
    if bytes.len() as u64 > MAX_SEED_BYTES {
        return Err("seed file exceeds 8 MiB".into());
    }
    parse(&bytes, max_words, max_word)
}

pub fn parse(bytes: &[u8], max_words: usize, max_word: usize) -> Result<Vec<Vec<usize>>, String> {
    struct Parser<'a> {
        b: &'a [u8],
        i: usize,
    }
    impl Parser<'_> {
        fn whitespace(&mut self) {
            while self
                .b
                .get(self.i)
                .is_some_and(|c| matches!(c, b' ' | b'\n' | b'\r' | b'\t'))
            {
                self.i += 1;
            }
        }
        fn take(&mut self, expected: u8) -> bool {
            self.whitespace();
            if self.b.get(self.i) == Some(&expected) {
                self.i += 1;
                true
            } else {
                false
            }
        }
        fn number(&mut self) -> Result<usize, String> {
            self.whitespace();
            let begin = self.i;
            let mut value = 0usize;
            while let Some(c @ b'0'..=b'9') = self.b.get(self.i) {
                value = value
                    .checked_mul(10)
                    .and_then(|v| v.checked_add((c - b'0') as usize))
                    .ok_or("seed symbol overflow")?;
                self.i += 1;
            }
            if self.i == begin || (self.i > begin + 1 && self.b[begin] == b'0') {
                return Err("expected unsigned JSON integer".into());
            }
            Ok(value)
        }
    }
    let mut p = Parser { b: bytes, i: 0 };
    let mut words = Vec::new();
    if !p.take(b'[') {
        return Err("expected outer JSON array".into());
    }
    if !p.take(b']') {
        loop {
            if words.len() >= max_words {
                return Err("too many seed words".into());
            }
            if !p.take(b'[') {
                return Err("expected seed word array".into());
            }
            let mut word = Vec::new();
            if !p.take(b']') {
                loop {
                    if word.len() >= max_word {
                        return Err("seed word too long".into());
                    }
                    word.push(p.number()?);
                    if p.take(b']') {
                        break;
                    }
                    if !p.take(b',') {
                        return Err("expected comma in seed word".into());
                    }
                }
            }
            words.push(word);
            if p.take(b']') {
                break;
            }
            if !p.take(b',') {
                return Err("expected comma between seed words".into());
            }
        }
    }
    p.whitespace();
    if p.i != bytes.len() {
        return Err("trailing seed file content".into());
    }
    Ok(words)
}
