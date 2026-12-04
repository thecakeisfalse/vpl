//! Replaceable fixed-role tree learning over paid observations.

use crate::tree::{Arena, TermId};
use crate::{Basis, RankCertificate, Result};
use kernel::Kernel;
use model::TreeAutomaton;
use std::future::Future;

/// Mathematical limits consulted by fitting and counterexample refinement.
#[derive(Clone, Copy, Debug)]
pub struct FitLimits {
    /// Maximum total basis dimension, additionally bounded by the kernel codec.
    pub rank: usize,
    /// Maximum decoded word length used to replay a native counterexample.
    pub word: usize,
}

/// Origin of a verified counterexample used to enlarge a basis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RefinementKind {
    /// A disagreement on a decoded native word.
    Native,
    /// A disagreement on a typed structural term.
    Structural,
}

/// Mathematical progress reported after the corresponding operation completes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FitEvent {
    /// Coefficients were fitted; checked model construction follows this event.
    FitAttempt,
    /// The enlarged observation matrices were verified to be invertible.
    Refined(RefinementKind),
}

/// Paid observations and cooperative execution supplied to inference.
///
/// Query and checkpoint calls preserve their order and propagate the caller's
/// failures. Arena access, cached labels and events must not perform queries or
/// add checkpoints. Arena handles must refer to this one retained arena.
/// Futures may be local: inference does not require threads or shared ownership.
/// The backend lifetime is independent of each method borrow, allowing a fitted
/// model to outlive this observation source while retaining its caller's kernel.
pub trait Observations<'k, K: Kernel + 'k> {
    /// Return the one borrowed mathematical backend.
    fn kernel(&self) -> &'k K;

    /// Temporarily access the arena; its borrow cannot cross a query or checkpoint.
    fn with_arena<T>(&self, action: impl FnOnce(&mut Arena) -> T) -> T;

    /// Return mathematical limits without charging work.
    fn limits(&self) -> FitLimits;

    /// Read an already paid native label, without evaluating membership.
    fn paid(&self, word: &[usize]) -> Option<bool>;

    /// Request a term observation, including the caller's query checkpoint.
    fn query(&self, term: TermId) -> impl Future<Output = Result<bool>>;

    /// Yield to the caller's scheduler and check its execution limits.
    fn checkpoint(&self) -> impl Future<Output = Result<()>>;

    /// Record mathematical progress without querying or yielding.
    fn event(&self, event: FitEvent);
}

/// One bounded constructor-enumeration step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EnumerationStep {
    /// No more terms at this level.
    Exhausted,
    /// Administrative work completed without emitting a term.
    Pending,
    /// A term was interned in the supplied arena.
    Term(TermId),
}

/// Lazy term construction owned by a learning implementation.
pub trait TermEnumeration {
    /// Advance one bounded step in the same arena used by the learner.
    fn step(&mut self, arena: &mut Arena) -> Result<EnumerationStep>;
}

/// Fitting and refinement paired with their concrete tree representation.
/// Implementations own their observation state and all representation-specific mathematics.
/// Async operations cooperate through source checkpoints; synchronous methods return promptly.
pub trait TreeLearner<'k, K: Kernel + 'k> {
    /// Tree representation constructed by this implementation.
    type Automaton: TreeAutomaton + 'k;

    /// Retained progress; restoring it must not reuse stale prepared data.
    type Snapshot;

    /// Backend-specific evidence when its size allowance is exceeded.
    type Certificate;

    /// Enumeration policy appropriate to the retained observation state.
    type Enumeration: TermEnumeration;

    /// Capture retained progress without fitted temporary matrices.
    fn snapshot(&self) -> Self::Snapshot;

    /// Current representation-size requirement, in this implementation's units.
    fn size(&self) -> usize;

    /// Obtain and validate the observations needed for fitting.
    fn prepare(&mut self, source: &impl Observations<'k, K>) -> impl Future<Output = Result<()>>;

    /// Build a candidate after successful preparation.
    fn fit(
        &mut self,
        source: &impl Observations<'k, K>,
    ) -> impl Future<Output = Result<Self::Automaton>>;

    /// Check the candidate against prepared observations.
    fn grid_counterexample(
        &self,
        source: &impl Observations<'k, K>,
        automaton: &Self::Automaton,
    ) -> impl Future<Output = Result<Option<TermId>>>;

    /// Check a generated term through the implementation's distinguishing contexts.
    fn term_counterexample(
        &self,
        source: &impl Observations<'k, K>,
        automaton: &Self::Automaton,
        term: TermId,
    ) -> impl Future<Output = Result<Option<TermId>>>;

    /// Incorporate a verified disagreement and invalidate previous preparation.
    fn refine(
        &mut self,
        source: &impl Observations<'k, K>,
        automaton: &Self::Automaton,
        term: TermId,
    ) -> impl Future<Output = Result<()>>;

    /// Explain an exceeded implementation-specific size allowance.
    fn certificate(&self, source: &impl Observations<'k, K>) -> Result<Self::Certificate>;

    /// Open the next bounded constructor level.
    fn enumerate(&self, level: usize) -> Result<Self::Enumeration>;
}

/// Restore a learner paired with the automaton representation it constructs.
pub trait TreeLearnerFactory<'k, K: Kernel + 'k> {
    /// Produced representation; it may have any associated state type.
    type Automaton: TreeAutomaton + 'k;

    /// Retained state accepted by this factory.
    type Snapshot;

    /// Size-limit evidence produced by this learning family.
    type Certificate;

    /// Concrete fitting and refinement implementation.
    type Learner: TreeLearner<
            'k,
            K,
            Automaton = Self::Automaton,
            Snapshot = Self::Snapshot,
            Certificate = Self::Certificate,
        >;

    /// Restore one independent learner without querying membership or performing fitting.
    fn restore(&self, snapshot: Self::Snapshot) -> Self::Learner;
}

/// Optional conversion from the standard recovery model to a selected representation.
pub type RecoveryAdapter<'k, K, A> =
    fn(crate::hypothesis::Hyp<'k, K>) -> crate::hypothesis::TreeHypothesis<A>;

/// Tree learning compatible with the coordinator's observation checkpoints and rank evidence.
pub trait VpaTreeLearning<'k, K: Kernel + 'k>:
    TreeLearnerFactory<'k, K, Snapshot = Basis, Certificate = RankCertificate>
{
    /// Construct a constant language using the all-internal visibility map.
    fn constant(
        &self,
        kernel: &'k K,
        alphabet_size: usize,
        accepted: bool,
    ) -> Result<Self::Automaton>;

    /// Enable the optional linear recovery path through an explicit representation adapter.
    fn recovery_adapter(&self) -> Option<RecoveryAdapter<'k, K, Self::Automaton>> {
        None
    }
}

/// One fitting attempt; a candidate is finite evidence, never an equivalence claim.
#[derive(Debug)]
pub enum TreeProposal<A, C> {
    /// The retained state exceeded the supplied size allowance.
    SizeLimit(C),
    /// Fitted transitions and any disagreement on prepared observations.
    Candidate {
        /// The concrete selected tree representation.
        automaton: A,
        /// A verified discrepancy requiring refinement before publication.
        counterexample: Option<TermId>,
    },
}

/// Prepare and fit through the chosen learning implementation.
/// The callback retains progress and returns the current size allowance.
///
/// # Errors
/// Preserves observation, preparation, fitting and certificate failures.
pub async fn propose<'k, K: Kernel + 'k, L: TreeLearner<'k, K>>(
    learner: &mut L,
    source: &impl Observations<'k, K>,
    prepared: impl FnOnce(L::Snapshot) -> usize,
) -> Result<TreeProposal<L::Automaton, L::Certificate>> {
    learner.prepare(source).await?;

    let ceiling = prepared(learner.snapshot());

    if learner.size() > ceiling {
        return learner.certificate(source).map(TreeProposal::SizeLimit);
    }

    let automaton = learner.fit(source).await?;
    let counterexample = learner.grid_counterexample(source, &automaton).await?;

    Ok(TreeProposal::Candidate {
        automaton,
        counterexample,
    })
}
