//! Locally bounded membership observations shared by proposal fitters.

use crate::run_error::RunError;
use std::collections::{BTreeMap, btree_map::Entry};

type Word = Vec<usize>;

pub(crate) struct MembershipCache<F> {
    probe: F,
    labels: BTreeMap<Word, bool>,
    evidence: Vec<(Word, bool)>,
    queries: usize,
    word_limit: usize,
    query_limit: usize,
}

impl<F: FnMut(&[usize]) -> Result<bool, RunError>> MembershipCache<F> {
    pub(crate) fn new(probe: F, word_limit: usize, query_limit: usize) -> Self {
        Self {
            probe,
            labels: BTreeMap::new(),
            evidence: vec![],
            queries: 0,
            word_limit,
            query_limit,
        }
    }

    /// Import already-paid evidence without charging or invoking the callback.
    /// A conflict leaves the existing label and its journal entry unchanged.
    pub(crate) fn seed(&mut self, word: &[usize], label: bool) -> Result<(), ()> {
        match self.labels.entry(word.to_vec()) {
            Entry::Occupied(entry) if *entry.get() != label => Err(()),
            Entry::Occupied(_) => Ok(()),
            Entry::Vacant(entry) => {
                entry.insert(label);
                self.evidence.push((word.to_vec(), label));
                Ok(())
            }
        }
    }

    /// Cached labels remain available at the query cap, but oversized words
    /// are rejected before cache lookup, matching both fitters' policies.
    /// A failed callback consumes its attempt and never fabricates a label.
    pub(crate) fn ask(&mut self, word: Word) -> Result<Option<bool>, RunError> {
        if word.len() > self.word_limit {
            return Ok(None);
        }

        if let Some(label) = self.cached(&word) {
            return Ok(Some(label));
        }

        if self.queries >= self.query_limit {
            return Ok(None);
        }

        self.queries += 1;

        let label = (self.probe)(&word)?;

        self.labels.insert(word.clone(), label);
        self.evidence.push((word, label));
        Ok(Some(label))
    }

    pub(crate) fn cached(&self, word: &[usize]) -> Option<bool> {
        self.labels.get(word).copied()
    }

    pub(crate) fn queries(&self) -> usize {
        self.queries
    }

    pub(crate) fn evidence(&self) -> &[(Word, bool)] {
        &self.evidence
    }

    pub(crate) fn take_evidence(&mut self) -> Vec<(Word, bool)> {
        std::mem::take(&mut self.evidence)
    }
}

#[cfg(test)]
#[path = "membership_test.rs"]
mod tests;
