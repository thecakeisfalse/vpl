//! Replaceable run-level word exploration, independent of any search algorithm.

use crate::{Error, Publication, SearchStep};
use model::{TreeAutomaton, VpaHypothesis};
use std::{collections::BTreeMap, rc::Rc, time::Duration};

/// An immutable, audited model publication.
pub struct ModelSnapshot<A: TreeAutomaton> {
    /// Identity of the retained revision.
    pub publication: Publication,
    /// The checked model; replacing a live publication does not change it.
    pub model: Rc<VpaHypothesis<A>>,
}

/// Paid evidence and current model publications, with no membership callable.
pub trait ExplorationCorpus<A: TreeAutomaton> {
    /// All actual labels, including negatives and other proposal sources.
    fn labels(&self) -> &BTreeMap<Vec<usize>, bool>;
    /// Chronological actual positives, paired with their global query count.
    fn positive(&self, index: usize) -> Option<(usize, &[usize])>;
    /// Number of model slots; unpublished or disabled slots may return None.
    fn slot_count(&self) -> usize;
    /// Capture one current audited publication.
    fn publication(&self, slot: usize) -> Option<ModelSnapshot<A>>;
}

/// Resource context for cold bootstrap or exploration after a verified positive word.
pub struct ExplorationStart<'a> {
    /// Known alphabet size; words use compact symbol indices.
    pub alphabet_size: usize,
    /// Maximum proposed word length.
    pub word_limit: usize,
    /// Cooperative allowance for retained model snapshots.
    pub model_limit: usize,
    /// None during cold bootstrap; Some contains an already verified positive.
    pub initial_positive: Option<&'a [usize]>,
}

/// Optional diagnostic output; these predictions never become membership labels.
pub enum ExplorationEvent<'a> {
    /// One policy prediction, useful for tracing and planning-cost diagnostics.
    Score {
        /// Audited revision used for this prediction.
        publication: Publication,
        /// Proposed word; this event never labels it.
        word: &'a [usize],
        /// Policy prediction, not a membership answer.
        predicted: bool,
    },
    /// Import of an already paid positive word.
    Positive {
        /// Query count attached to the imported paid word.
        mq: usize,
        /// Policy-local positive-word identifier.
        id: usize,
        /// Already paid positive word.
        word: &'a [usize],
    },
}

/// Authoritative feedback after learner dispatch, followed by poll accounting.
pub enum ExplorationFeedback<'a> {
    /// A label was served; this precedes propagation of any late stop.
    Observed {
        /// Validated word actually served by learner.
        word: &'a [usize],
        /// Actual membership answer or its paid cached value.
        label: bool,
        /// Whether one fresh physical MQ was charged.
        fresh: bool,
        /// Number of publications withdrawn by this observation.
        withdrawals: usize,
    },
    /// The query did not obtain a label; no cost or label should be fabricated.
    Rejected {
        /// The preceding proposal, rejected without a served label.
        word: &'a [usize],
    },
    /// Elapsed work at this notification point, including dispatch and failed polls.
    /// Session-owned total timing also includes subsequent diagnostics.
    PollFinished {
        /// Measured elapsed duration at notification.
        elapsed: Duration,
    },
}

/// One independent exploration run. Every method must return after bounded work.
pub trait ExplorationSession<'k, A: TreeAutomaton> {
    /// Propose a word or yield; exhaustion never establishes equivalence.
    fn step(
        &mut self,
        corpus: &dyn ExplorationCorpus<A>,
        emit: &mut dyn FnMut(ExplorationEvent<'_>),
    ) -> Result<SearchStep, Error>;

    /// Observed facts for the preceding proposal, never a policy-supplied label.
    fn feedback(&mut self, _: ExplorationFeedback<'_>) -> Result<(), Error> {
        Ok(())
    }

    /// Policy-specific diagnostics; never used to authorize MQ or validate a model.
    fn diagnostics(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
}

/// Factory for word exploration, used for bootstrap or optional ongoing search.
/// Unlike CounterexampleSearch, a session survives individual model revisions.
pub trait Explorer<'k, A: TreeAutomaton> {
    /// Create independent state. Borrowed start data must not be retained.
    fn start(
        &mut self,
        input: &ExplorationStart<'_>,
    ) -> Result<Box<dyn ExplorationSession<'k, A> + 'k>, Error>;

    /// Diagnostic name of the selected implementation.
    fn name(&self) -> &'static str {
        "custom"
    }
}

/// Session-owned accounting, independent of the selected policy's diagnostics.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct ExplorationStats {
    /// None means no exploratory policy was installed.
    pub policy: Option<&'static str>,
    /// Cooperative polls, including a failed final poll.
    pub steps: usize,
    /// Proposed words passed to dispatch.
    pub proposals: usize,
    /// Declared prediction events; not a membership metric.
    pub scores: usize,
    /// Actual fresh MQ charged by the shared runtime.
    pub mq: usize,
    /// Actual fresh positive labels.
    pub positives: usize,
    /// Publications withdrawn by this policy's observations.
    pub withdrawals: usize,
    /// Full elapsed poll time, including query and diagnostic work.
    pub total_us: u128,
    /// True only when this proposal source declared exhaustion.
    pub exhausted: bool,
    /// Optional-policy failure; ordinary learning may continue.
    pub error: Option<Error>,
    /// Data supplied by the policy, for reporting only.
    pub details: serde_json::Value,
}
