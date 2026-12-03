//! Pattern retention and simultaneous maps of at most two observed symbol types.
//! Proposals have no labels; only the caller's served membership receipt advances them.

use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
/// Opaque receipt identifying the currently pending proposal.
pub struct ProposalId(u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
/// Invalid acquisition input or proposal lifecycle.
pub enum Error {
    /// A proposal counter or candidate size overflowed.
    #[error("acquisition arithmetic overflow")]
    Arithmetic,
    /// An uncommitted proposal prevents importing more evidence.
    #[error("acquisition has a pending proposal")]
    Busy,
    /// A positive word contains an index outside the configured alphabet.
    #[error("acquisition symbol outside alphabet")]
    Symbol,
    /// The receipt does not identify the pending proposal.
    #[error("acquisition proposal token mismatch")]
    Token,
    /// Positive observations were supplied out of query order.
    #[error("acquisition positives are not chronological")]
    Input,
    /// Internal cursor or bank state is inconsistent.
    #[error("acquisition invariant violated")]
    Invariant,
}

const BANK_LIMIT: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
struct Replacement {
    source: usize,
    // Ordinal in the alphabet with the original symbol omitted.
    alternative: usize,
}

impl Replacement {
    fn first(source: usize) -> Self {
        Self {
            source,
            alternative: 0,
        }
    }

    fn advance(&mut self, alternatives: usize) -> Result<bool, Error> {
        if self.alternative >= alternatives {
            return Err(Error::Invariant);
        }

        self.alternative += 1;

        if self.alternative < alternatives {
            return Ok(true);
        }

        self.alternative = 0;
        Ok(false)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
enum MapCursor {
    #[default]
    Original,
    Single(Replacement),
    Pair {
        first: Replacement,
        second: Replacement,
    },
    Done,
}

impl MapCursor {
    fn advance(self, sources: usize, alphabet: usize) -> Result<Self, Error> {
        let alternatives = alphabet.saturating_sub(1);

        Ok(match self {
            Self::Original if sources == 0 || alternatives == 0 => Self::Done,
            Self::Original => Self::Single(Replacement::first(0)),
            Self::Single(mut replacement) => {
                if replacement.advance(alternatives)? {
                    Self::Single(replacement)
                } else if replacement.source + 1 < sources {
                    Self::Single(Replacement::first(replacement.source + 1))
                } else if sources >= 2 {
                    Self::Pair {
                        first: Replacement::first(0),
                        second: Replacement::first(1),
                    }
                } else {
                    Self::Done
                }
            }
            Self::Pair {
                mut first,
                mut second,
            } => {
                // The second replacement is the inner loop; exhausted digits reset.
                if second.advance(alternatives)? || first.advance(alternatives)? {
                    Self::Pair { first, second }
                } else {
                    if second.source + 1 < sources {
                        second.source += 1;
                    } else {
                        first.source += 1;
                        second.source = first.source + 1;
                    }

                    if second.source < sources {
                        Self::Pair { first, second }
                    } else {
                        Self::Done
                    }
                }
            }
            Self::Done => return Err(Error::Invariant),
        })
    }

    fn replacement(self, source: usize) -> Result<Option<Replacement>, Error> {
        Ok(match self {
            Self::Single(replacement) if replacement.source == source => Some(replacement),
            Self::Pair { first, .. } if first.source == source => Some(first),
            Self::Pair { second, .. } if second.source == source => Some(second),
            Self::Done => return Err(Error::Invariant),
            _ => None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// How a supplied paid positive affected the retained template bank.
pub enum Disposition {
    /// A template was retained in the bank.
    Admitted,
    /// The canonical equality pattern was already retained.
    Duplicate,
    /// The bounded bank retained its existing templates.
    Rejected,
    /// The word exceeds the configured template length limit.
    LengthTruncated,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
/// Acquisition work counters, independent of physical membership accounting.
pub struct Stats {
    /// Paid positives considered for retention.
    pub ingested: usize,
    /// Templates admitted into the bank.
    pub admitted: usize,
    /// Positives with an already retained equality pattern.
    pub duplicates: usize,
    /// Positives discarded by retention policy.
    pub rejected: usize,
    /// Existing templates replaced by preferred candidates.
    pub replacements: usize,
    /// Distinct cursor positions offered as proposals.
    pub generated: usize,
    /// Served proposal receipts committed by the caller.
    pub committed: usize,
}

struct Anchor {
    word: Vec<usize>,
    types: Vec<usize>,
    pattern: Vec<usize>,
    mq: usize,
    cursor: MapCursor,
}

struct Pending {
    id: ProposalId,
    anchor: usize,
    word: Vec<usize>,
}

/// Retain paid positive templates and enumerate bounded symbol substitutions.
pub struct Acquisition {
    alphabet: usize,
    word_limit: usize,
    anchors: Vec<Anchor>,
    last_mq: Option<usize>,
    after: usize,
    serial: u64,
    pending: Option<Pending>,
    stats: Stats,
}

impl Acquisition {
    /// Start an empty bank for the known alphabet and query-word limit.
    pub fn new(alphabet: usize, word_limit: usize) -> Self {
        Self {
            alphabet,
            word_limit,
            anchors: Vec::new(),
            last_mq: None,
            after: 0,
            serial: 0,
            pending: None,
            stats: Stats::default(),
        }
    }

    /// Return work performed by template retention and proposal enumeration.
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Ingest only a verified positive, in chronological physical-MQ order.
    /// A pending proposal freezes its source until its served receipt is committed.
    /// Import a positive already verified by the caller, in physical query order.
    ///
    /// # Errors
    /// Returns an error for a pending proposal, invalid symbol or nonchronological input.
    pub fn ingest(&mut self, word: &[usize], mq: usize) -> Result<Disposition, Error> {
        if self.pending.is_some() {
            return Err(Error::Busy);
        }
        if self.last_mq.is_some_and(|last| mq <= last) {
            return Err(Error::Input);
        }
        if word.iter().any(|&symbol| symbol >= self.alphabet) {
            return Err(Error::Symbol);
        }

        self.last_mq = Some(mq);
        self.stats.ingested += 1;

        if word.len() > self.word_limit {
            return Ok(Disposition::LengthTruncated);
        }

        let mut type_ids = BTreeMap::new();
        let mut types = Vec::new();
        let pattern = word
            .iter()
            .map(|&symbol| {
                *type_ids.entry(symbol).or_insert_with(|| {
                    let id = types.len();
                    types.push(symbol);
                    id
                })
            })
            .collect::<Vec<_>>();

        if self.anchors.iter().any(|anchor| anchor.pattern == pattern) {
            self.stats.duplicates += 1;
            return Ok(Disposition::Duplicate);
        }

        let incoming = Anchor {
            word: word.to_vec(),
            types,
            pattern,
            mq,
            cursor: MapCursor::Original,
        };

        if self.anchors.len() < BANK_LIMIT {
            self.anchors.push(incoming);
        } else {
            let mut worst = 0;

            for id in 1..self.anchors.len() {
                let rank = |id: usize| (self.anchors[id].word.len(), self.anchors[id].mq);

                if rank(id) > rank(worst) {
                    worst = id;
                }
            }

            if (incoming.word.len(), incoming.mq)
                >= (self.anchors[worst].word.len(), self.anchors[worst].mq)
            {
                self.stats.rejected += 1;
                return Ok(Disposition::Rejected);
            }

            self.anchors[worst] = incoming;
            self.stats.replacements += 1;
        }

        self.stats.admitted += 1;
        Ok(Disposition::Admitted)
    }

    /// Return the same pending word until its actual query receipt is committed.
    /// Borrow the next word and receipt, replaying it until committed.
    /// This operation never obtains or assumes a membership label.
    ///
    /// # Errors
    /// Returns an error if cursor arithmetic or bank invariants fail.
    pub fn propose(&mut self) -> Result<Option<(ProposalId, &[usize])>, Error> {
        if self.pending.is_none() {
            let count = self.anchors.len();
            let selected = (0..count)
                .map(|offset| (self.after + offset) % count)
                .find(|&id| self.anchors[id].cursor != MapCursor::Done);
            let Some(id) = selected else {
                return Ok(None);
            };
            let anchor = &self.anchors[id];
            let word = anchor
                .pattern
                .iter()
                .map(|&source| {
                    let original = anchor.types[source];

                    match anchor.cursor.replacement(source)? {
                        Some(replacement) => {
                            image(replacement.alternative, original, self.alphabet)
                        }
                        None => Ok(original),
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;

            self.serial = self.serial.checked_add(1).ok_or(Error::Arithmetic)?;
            self.pending = Some(Pending {
                id: ProposalId(self.serial),
                anchor: id,
                word,
            });
            self.after = (id + 1) % count;
            self.stats.generated += 1;
        }

        Ok(self
            .pending
            .as_ref()
            .map(|pending| (pending.id, pending.word.as_slice())))
    }

    /// Advance the pending cursor after the caller has served the proposal.
    ///
    /// # Errors
    /// Returns an error if the receipt is stale or no proposal is pending.
    pub fn commit(&mut self, id: ProposalId) -> Result<(), Error> {
        let pending = self.pending.as_ref().ok_or(Error::Token)?;

        if pending.id != id {
            return Err(Error::Token);
        }

        let anchor = &mut self.anchors[pending.anchor];
        let next = anchor.cursor.advance(anchor.types.len(), self.alphabet)?;

        anchor.cursor = next;
        self.pending = None;
        self.stats.committed += 1;
        Ok(())
    }

    /// Borrow an outstanding proposal without advancing or querying it.
    pub fn pending_word(&self) -> Option<&[usize]> {
        self.pending.as_ref().map(|pending| pending.word.as_slice())
    }
}

fn image(ordinal: usize, original: usize, alphabet: usize) -> Result<usize, Error> {
    if alphabet < 2 || original >= alphabet || ordinal >= alphabet - 1 {
        return Err(Error::Invariant);
    }
    if ordinal >= original {
        ordinal.checked_add(1).ok_or(Error::Arithmetic)
    } else {
        Ok(ordinal)
    }
}

#[cfg(test)]
#[path = "acq_test.rs"]
mod tests;
