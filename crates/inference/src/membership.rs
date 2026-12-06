//! Locally bounded membership observations shared by proposal fitters.

use crate::error::Error;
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

impl<F: FnMut(&[usize]) -> Result<bool, Error>> MembershipCache<F> {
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
    pub(crate) fn ask(&mut self, word: Word) -> Result<Option<bool>, Error> {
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

    pub(crate) fn positives(&self) -> Vec<Word> {
        self.evidence
            .iter()
            .filter(|(_, label)| *label)
            .map(|(word, _)| word.clone())
            .collect()
    }

    /// Checkpoint for incremental admission; seeded and fresh labels share one journal.
    pub(crate) fn checkpoint(&self) -> usize {
        self.evidence.len()
    }

    pub(crate) fn agrees_since(
        &self,
        checkpoint: usize,
        mut predict: impl FnMut(&[usize]) -> bool,
    ) -> bool {
        self.evidence[checkpoint..]
            .iter()
            .all(|(word, label)| predict(word) == *label)
    }

    /// Select a shortest disagreement; equal lengths preserve observation order.
    pub(crate) fn shortest_discrepancy(
        &self,
        mut predict: impl FnMut(&[usize]) -> bool,
    ) -> Option<(Word, bool)> {
        let mut order = (0..self.evidence.len()).collect::<Vec<_>>();

        order.sort_by_key(|&index| self.evidence[index].0.len());
        order.into_iter().find_map(|index| {
            let (word, label) = &self.evidence[index];

            (predict(word) != *label).then(|| (word.clone(), *label))
        })
    }
}

#[cfg(test)]
#[path = "membership_test.rs"]
mod tests;
