//! Replaceable, proposal-only conformance search. The learner owns every MQ.

use crate::Error;

/// Stable identity of an audited publication during one learning run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Publication {
    /// Stable worker slot that owns this publication.
    pub slot: usize,
    /// Publication revision within the slot.
    pub revision: usize,
}

/// Read-only access to the selected prediction and actually paid labels.
pub struct SearchView<'a> {
    /// Evaluation through the mathematical implementation retained by the model.
    /// Arguments must contain only indices below `SearchStart::alphabet_size`.
    pub predict: &'a dyn Fn(&[usize]) -> bool,
    /// Only actual recorded membership labels; no query is performed.
    pub cached: &'a dyn Fn(&[usize]) -> Option<bool>,
}

/// Bounded planning input. None of its callbacks invokes membership.
pub struct SearchStart<'a> {
    /// Audited publication for this search session.
    pub publication: Publication,
    /// Number of valid opaque symbol indices.
    pub alphabet_size: usize,
    /// Maximum proposal length accepted by the learner.
    pub word_limit: usize,
    /// Verified positive words associated with the selected model.
    pub seeds: &'a [Vec<usize>],
    /// Additional previously paid positive observations.
    pub positives: &'a [Vec<usize>],
    /// Read-only prediction and membership-cache access.
    pub view: SearchView<'a>,
}

/// Proposal provenance, used only for diagnostics.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub enum ProbeKind {
    /// Bounded short-word enumeration.
    Short,
    /// Proposals formed by recursive compositions.
    Recursive,
    /// A category supplied by a caller-defined search policy.
    Custom,
}

/// A word to test, never a membership label or a verified counterexample.
#[derive(Clone, Debug)]
pub struct Proposal {
    /// Opaque symbol indices proposed for membership testing.
    pub word: Vec<usize>,
    /// Search category used for accounting.
    pub kind: ProbeKind,
}

/// One cooperative planning transition; exhaustion never means equivalence.
#[derive(Debug)]
pub enum SearchStep {
    /// A candidate word for the learner to validate and query.
    Propose(Proposal),
    /// The session has more work but yields without a proposal.
    Pending,
    /// The bounded session has no more candidates; equivalence is unknown.
    Exhausted,
}

/// Revision-scoped candidate generation. Calls must perform bounded work and return.
pub trait SearchSession {
    /// Advance bounded planning without performing a membership query.
    fn step(&mut self, view: &SearchView<'_>) -> Result<SearchStep, Error>;
}

/// Construct independent search state for a selected audited publication.
///
/// The learner chooses when/which model receives planning time, validates each
/// proposal, obtains its paid label and checks actual disagreement itself.
/// Implementations must not block or retain borrowed views. Search errors disable
/// this optional adapter; they do not erase observations or stop ordinary learning.
pub trait CounterexampleSearch {
    /// Create proposal state for one audited publication revision.
    fn start(&mut self, input: &SearchStart<'_>) -> Result<Box<dyn SearchSession>, Error>;

    /// Identify this policy in diagnostics.
    fn name(&self) -> &'static str {
        "custom"
    }
}
