use crate::{Error, Result};

/// An ordered finite alphabet. Symbols may be characters, strings or enums.
///
/// Entry order determines compact indices. Words may be shared only between
/// alphabets with the same symbols in the same order. No tokenizer is implied.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Alphabet<S> {
    symbols: Vec<S>,
}

impl<S: Eq> Alphabet<S> {
    /// Preserve the given order and reject duplicate symbols.
    pub fn new(symbols: impl IntoIterator<Item = S>) -> Result<Self> {
        let symbols: Vec<_> = symbols.into_iter().collect();

        for (second, symbol) in symbols.iter().enumerate() {
            if let Some(first) = symbols[..second].iter().position(|s| s == symbol) {
                return Err(Error::DuplicateSymbol { first, second });
            }
        }

        Ok(Self { symbols })
    }

    /// Encode symbols into checked compact indices.
    pub fn encode(&self, symbols: &[S]) -> Result<Word> {
        let indices = symbols
            .iter()
            .enumerate()
            .map(|(position, symbol)| {
                self.symbols
                    .iter()
                    .position(|s| s == symbol)
                    .ok_or(Error::UnknownSymbol { position })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Word {
            alphabet_size: self.len(),
            indices,
        })
    }
}

impl<S> Alphabet<S> {
    /// Number of symbols.
    pub fn len(&self) -> usize {
        self.symbols.len()
    }

    /// Whether the alphabet is empty (its only word is epsilon).
    pub fn is_empty(&self) -> bool {
        self.symbols.is_empty()
    }

    /// Symbols in encoding order.
    pub fn symbols(&self) -> &[S] {
        &self.symbols
    }

    /// Validate indices supplied by an external adapter.
    pub fn word(&self, indices: impl IntoIterator<Item = usize>) -> Result<Word> {
        let indices: Vec<_> = indices.into_iter().collect();

        if let Some(position) = indices.iter().position(|&i| i >= self.len()) {
            return Err(Error::UnknownSymbol { position });
        }

        Ok(Word {
            alphabet_size: self.len(),
            indices,
        })
    }

    /// Decode using this alphabet's ordering.
    pub fn decode<'a>(&'a self, word: &Word) -> Result<Vec<&'a S>> {
        word.check_alphabet(self.len())?;
        Ok(word.indices.iter().map(|&i| &self.symbols[i]).collect())
    }
}

/// A validated sequence of compact indices in an ordered alphabet.
///
/// The size is retained to catch incompatible consumers. The caller must also
/// preserve the alphabet's ordering; equal sizes do not establish equal symbols.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Word {
    alphabet_size: usize,
    indices: Vec<usize>,
}

impl Word {
    /// Compact indices in the alphabet's original order.
    pub fn as_indices(&self) -> &[usize] {
        &self.indices
    }

    /// Alphabet size used when encoding.
    pub fn alphabet_size(&self) -> usize {
        self.alphabet_size
    }

    /// Word length in atomic symbols.
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    /// Whether this is epsilon.
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Check compatibility with a consumer that uses the same symbol ordering.
    pub fn check_alphabet(&self, expected: usize) -> Result<()> {
        if expected != self.alphabet_size {
            return Err(Error::AlphabetMismatch {
                expected,
                actual: self.alphabet_size,
            });
        }

        Ok(())
    }
}
