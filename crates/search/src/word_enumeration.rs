//! Default cold word search; independent of learner state and membership execution.

use crate::{
    Error, ExplorationCorpus, ExplorationEvent, ExplorationSession, ExplorationStart, Explorer,
    ProbeKind, Proposal, SearchStep,
};
use kernel::Kernel;

/// Enumerate words by increasing length, then alphabet order.
#[derive(Default)]
pub struct EnumeratingExplorer;

impl<'k, K: Kernel + 'k> Explorer<'k, K> for EnumeratingExplorer {
    fn start(
        &mut self,
        input: &ExplorationStart<'_>,
    ) -> Result<Box<dyn ExplorationSession<'k, K> + 'k>, Error> {
        Ok(Box::new(Enumeration {
            alphabet: input.alphabet_size,
            limit: input.word_limit,
            next: Some(vec![]),
        }))
    }

    fn name(&self) -> &'static str {
        "enumeration"
    }
}

struct Enumeration {
    alphabet: usize,
    limit: usize,
    next: Option<Vec<usize>>,
}

/// Advance a valid word in shortlex order within the given alphabet and length cap.
/// Returns false after the last word; the buffer is then unspecified.
pub fn advance_word(word: &mut Vec<usize>, alphabet: usize, limit: usize) -> bool {
    if alphabet == 0 || word.len() > limit || word.iter().any(|&symbol| symbol >= alphabet) {
        return false;
    }

    for symbol in word.iter_mut().rev() {
        *symbol += 1;
        if *symbol < alphabet {
            return true;
        }
        *symbol = 0;
    }

    if word.len() >= limit {
        return false;
    }

    word.push(0);
    true
}

impl<'k, K: Kernel> ExplorationSession<'k, K> for Enumeration {
    fn step(
        &mut self,
        _: &dyn ExplorationCorpus<'k, K>,
        _: &mut dyn FnMut(ExplorationEvent<'_>),
    ) -> Result<SearchStep, Error> {
        let Some(word) = self.next.take() else {
            return Ok(SearchStep::Exhausted);
        };

        let mut next = word.clone();

        self.next = advance_word(&mut next, self.alphabet, self.limit).then_some(next);
        Ok(SearchStep::Propose(Proposal {
            word,
            kind: ProbeKind::Short,
        }))
    }
}

#[cfg(test)]
#[path = "word_enumeration_test.rs"]
mod tests;
