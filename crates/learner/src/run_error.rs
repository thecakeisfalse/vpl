//! Typed run failures and normal termination signals, independent of their text.

use std::sync::Arc;

/// A run operation preserving global stop and failure classification.
pub(crate) type Result<T> = std::result::Result<T, RunError>;

/// A cloneable cause that dereferences to the original concrete error.
/// It deliberately leaves the Error implementation to that original error.
#[derive(Debug)]
pub struct SharedError<E: ?Sized>(Arc<E>);

impl<E: ?Sized> Clone for SharedError<E> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<E> From<E> for SharedError<E> {
    fn from(error: E) -> Self {
        Self(Arc::new(error))
    }
}

impl<E: ?Sized> From<Arc<E>> for SharedError<E> {
    fn from(error: Arc<E>) -> Self {
        Self(error)
    }
}

impl<E: ?Sized> std::ops::Deref for SharedError<E> {
    type Target = E;

    fn deref(&self) -> &E {
        &self.0
    }
}

impl<E: ?Sized> AsRef<E> for SharedError<E> {
    fn as_ref(&self) -> &E {
        &self.0
    }
}

impl<E: std::fmt::Display + ?Sized> std::fmt::Display for SharedError<E> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}

/// A normal bounded stop or a completed learning phase.
#[derive(Clone, Debug, thiserror::Error)]
pub enum StopReason {
    /// Cold proposal source exhausted its bounded search without a positive.
    #[error("bootstrap_exhausted")]
    BootstrapExhausted,
    /// Arena limit.
    #[error("arena_limit")]
    ArenaLimit,
    /// Branches stopped.
    #[error("branches_stopped")]
    BranchesStopped,
    /// Ceiling limit.
    #[error("ceiling_limit")]
    CeilingLimit,
    /// Conditional ineligible.
    #[error("conditional_ineligible")]
    ConditionalIneligible,
    /// Coverage slice.
    #[error("coverage_slice")]
    CoverageSlice,
    /// Deadline.
    #[error("deadline")]
    Deadline,
    /// Finite empty alphabet.
    #[error("finite_empty_alphabet")]
    FiniteEmptyAlphabet,
    /// Height limit.
    #[error("height_limit")]
    HeightLimit,
    /// Kernel unavailable.
    #[error("kernel_unavailable")]
    KernelUnavailable,
    /// Local hyp tensor cell cap.
    #[error("local Hyp tensor cell cap")]
    LocalHypTensorCellCap,
    /// Local reachability work cap.
    #[error("local reachability work cap")]
    LocalReachabilityWorkCap,
    /// Mq limit.
    #[error("mq_limit")]
    MqLimit,
    /// No positive within budget.
    #[error("no_positive_within_budget")]
    NoPositiveWithinBudget,
    /// Poll limit.
    #[error("poll_limit")]
    PollLimit,
    /// Rank clause.
    #[error("rank_clause")]
    RankClause,
    /// Rank limit.
    #[error("rank_limit")]
    RankLimit,
    /// Recovery audited.
    #[error("recovery_audited")]
    RecoveryAudited,
    /// Seed word limit.
    #[error("seed_word_limit")]
    SeedWordLimit,
    /// Slp level limit.
    #[error("slp_level_limit")]
    SlpLevelLimit,
    /// Slp size overflow.
    #[error("slp_size_overflow")]
    SlpSizeOverflow,
    /// Structural slice.
    #[error("structural_slice")]
    StructuralSlice,
    /// Symbol limit.
    #[error("symbol_limit")]
    SymbolLimit,
    /// Table access limit.
    #[error("table_access_limit")]
    TableAccessLimit,
    /// Table context limit.
    #[error("table_context_limit")]
    TableContextLimit,
    /// Table no paid positive.
    #[error("table_no_paid_positive")]
    TableNoPaidPositive,
    /// Table query limit.
    #[error("table_query_limit")]
    TableQueryLimit,
    /// Table rank limit.
    #[error("table_rank_limit")]
    TableRankLimit,
    /// Table roles refuted by positive.
    #[error("table_roles_refuted_by_positive")]
    TableRolesRefutedByPositive,
    /// Table round limit.
    #[error("table_round_limit")]
    TableRoundLimit,
    /// Table tensor limit.
    #[error("table_tensor_limit")]
    TableTensorLimit,
    /// Table word limit.
    #[error("table_word_limit")]
    TableWordLimit,
    /// Table work limit.
    #[error("table_work_limit")]
    TableWorkLimit,
    /// Word limit.
    #[error("word_limit")]
    WordLimit,
    /// Worker resources.
    #[error("worker_resources")]
    WorkerResources,
    /// Exact mathematical resource exhaustion, preserving its original cause.
    #[error("{source}")]
    KernelLimit {
        /// The original failure.
        #[source]
        source: kernel::Error,
    },
}

/// An internal failure or a typed stop propagated through a fallible operation.
#[derive(Clone, Debug, thiserror::Error)]
pub enum RunError {
    /// The selected cold-search policy failed; paid observations are preserved.
    #[error("bootstrap search failed: {source}")]
    Bootstrap {
        /// The original failure reported by the selected search policy.
        #[source]
        source: Arc<dyn std::error::Error + Send + Sync>,
    },
    /// A bounded operation stopped normally.
    #[error("{0}")]
    Stopped(#[from] StopReason),
    /// An implementation invariant was violated.
    #[error("invariant violated: {operation}")]
    Invariant {
        /// The operation whose invariant was violated.
        operation: &'static str,
    },
    /// An invariant failed because a lower-level operation failed.
    #[error("invariant violated in {operation}: {source}")]
    InvariantContext {
        /// The operation whose invariant was violated.
        operation: &'static str,
        /// The original failure.
        #[source]
        source: SharedError<RunError>,
    },
    /// A mathematical implementation failed.
    #[error("{0}")]
    Kernel(#[from] kernel::Error),
    /// A candidate violated the mathematical model contract.
    #[error("{0}")]
    Model(#[from] model::Error),
    /// Mathematical inference failed independently of run scheduling.
    #[error("{0}")]
    Inference(#[source] inference::Error),
    /// A word proposal or callback-based discovery failed.
    #[error("{0}")]
    Search(#[source] search::Error),
    /// The role-solver adapter failed.
    #[error("{0}")]
    Solver(#[from] crate::SolverError),
    /// The acquisition proposal state failed.
    #[error("{0}")]
    Acquisition(#[source] SharedError<dyn std::error::Error + Send + Sync>),
    /// A report could not be serialized.
    #[error("report serialization failed: {0}")]
    Serialization(#[source] SharedError<serde_json::Error>),
    /// A membership callback failed while filling an observation table.
    #[error("membership callback failed: {source}")]
    Oracle {
        /// The original failure.
        #[source]
        source: SharedError<RunError>,
    },
    /// Monotonic and civil clocks diverged beyond the allowed tolerance.
    #[error("clock drift: monotonic={monotonic:?}, civil={civil:?}")]
    ClockDrift {
        /// Elapsed monotonic time.
        monotonic: std::time::Duration,
        /// Elapsed civil-clock time.
        civil: std::time::Duration,
    },
    /// Reading the civil clock failed.
    #[error("clock guard failed")]
    ClockGuard {
        /// The original failure.
        #[source]
        source: SharedError<std::time::SystemTimeError>,
    },
    /// A proposed local representation exceeds the fixed dimension cap.
    #[error("local total dimension {actual} exceeds codec cap 63")]
    LocalDimensionLimit {
        /// Required dimension.
        actual: usize,
    },
    /// A proposal exceeds the local alphabet cap.
    #[error("local alphabet size exceeds {maximum}")]
    LocalAlphabetLimit {
        /// Supported alphabet size.
        maximum: usize,
    },
    /// Arity.
    #[error("arity")]
    Arity,
    /// Context table conflicting paid labels.
    #[error("context_table conflicting paid labels")]
    ContextTableConflictingPaidLabels,
    /// Context table evidence alphabet.
    #[error("context_table evidence alphabet")]
    ContextTableEvidenceAlphabet,
    /// Context table invalid role/alphabet proposal.
    #[error("context_table invalid role/alphabet proposal")]
    ContextTableInvalidRoleAlphabetProposal,
    /// Local model conflicting supplied membership labels.
    #[error("local_model conflicting supplied membership labels")]
    LocalModelConflictingSuppliedMembershipLabels,
    /// Local model evidence symbol outside alphabet.
    #[error("local_model evidence symbol outside alphabet")]
    LocalModelEvidenceSymbolOutsideAlphabet,
    /// Multiple holes.
    #[error("multiple_holes")]
    MultipleHoles,
    /// Not context.
    #[error("not_context")]
    NotContext,
    /// Positive has bottom return for proposed roles.
    #[error("positive has bottom return for proposed roles")]
    PositiveHasBottomReturnForProposedRoles,
    /// Positive has pending call for proposed roles.
    #[error("positive has pending call for proposed roles")]
    PositiveHasPendingCallForProposedRoles,
    /// Query has hole.
    #[error("query_has_hole")]
    QueryHasHole,
    /// Seed rejected.
    #[error("seed_rejected")]
    SeedRejected,
    /// Seed symbol out of alphabet.
    #[error("seed_symbol_out_of_alphabet")]
    SeedSymbolOutOfAlphabet,
    /// Solver invalid candidate.
    #[error("solver_invalid_candidate")]
    SolverInvalidCandidate,
    /// Table ce context not new.
    #[error("table_CE_context_not_new")]
    TableCeContextNotNew,
    /// Table ce invalid split witness.
    #[error("table_CE_invalid_split_witness")]
    TableCeInvalidSplitWitness,
    /// Table ce invalid zero witness.
    #[error("table_CE_invalid_zero_witness")]
    TableCeInvalidZeroWitness,
    /// Table ce telescope no witness.
    #[error("table_CE_telescope_no_witness")]
    TableCeTelescopeNoWitness,
    /// Table bad representative.
    #[error("table_bad_representative")]
    TableBadRepresentative,
    /// Table internal malformed false positive.
    #[error("table_internal_malformed_false_positive")]
    TableInternalMalformedFalsePositive,
    /// Table missing ce hole.
    #[error("table_missing_CE_hole")]
    TableMissingCeHole,
    /// Table non deterministic export.
    #[error("table_non_deterministic_export")]
    TableNonDeterministicExport,
    /// Unexpected hole in canonical signature.
    #[error("unexpected Hole in canonical signature")]
    UnexpectedHoleInCanonicalSignature,
    /// Unknown symbol or role.
    #[error("unknown_symbol_or_role")]
    UnknownSymbolOrRole,
}

impl From<inference::Limit> for StopReason {
    fn from(reason: inference::Limit) -> Self {
        match reason {
            inference::Limit::ArenaLimit => Self::ArenaLimit,
            inference::Limit::ConditionalIneligible => Self::ConditionalIneligible,
            inference::Limit::HeightLimit => Self::HeightLimit,
            inference::Limit::KernelLimit { source } => Self::KernelLimit { source },
            inference::Limit::LocalHypTensorCellCap => Self::LocalHypTensorCellCap,
            inference::Limit::LocalReachabilityWorkCap => Self::LocalReachabilityWorkCap,
            inference::Limit::RankLimit => Self::RankLimit,
            inference::Limit::SlpLevelLimit => Self::SlpLevelLimit,
            inference::Limit::SlpSizeOverflow => Self::SlpSizeOverflow,
            inference::Limit::TableAccessLimit => Self::TableAccessLimit,
            inference::Limit::TableContextLimit => Self::TableContextLimit,
            inference::Limit::TableNoPaidPositive => Self::TableNoPaidPositive,
            inference::Limit::TableQueryLimit => Self::TableQueryLimit,
            inference::Limit::TableRankLimit => Self::TableRankLimit,
            inference::Limit::TableRolesRefutedByPositive => Self::TableRolesRefutedByPositive,
            inference::Limit::TableRoundLimit => Self::TableRoundLimit,
            inference::Limit::TableTensorLimit => Self::TableTensorLimit,
            inference::Limit::TableWordLimit => Self::TableWordLimit,
            inference::Limit::TableWorkLimit => Self::TableWorkLimit,
            inference::Limit::WordLimit => Self::WordLimit,
        }
    }
}

impl From<inference::Error> for RunError {
    fn from(error: inference::Error) -> Self {
        use std::error::Error as _;

        if let Some(source) = error.source() {
            if let Some(original) = source.downcast_ref::<Self>() {
                return original.clone();
            }
            if let Some(original) = source.downcast_ref::<model::Error>() {
                return Self::Model(original.clone());
            }
            if let Some(original) = source.downcast_ref::<kernel::Error>() {
                return Self::Kernel(original.clone());
            }
        }
        if let Some(reason) = error.limit() {
            return Self::Stopped(reason.clone().into());
        }

        Self::Inference(error)
    }
}

impl From<RunError> for inference::Error {
    fn from(error: RunError) -> Self {
        Self::callback(error)
    }
}

impl From<search::Error> for RunError {
    fn from(error: search::Error) -> Self {
        use std::error::Error as _;

        if let Some(source) = error.source() {
            if let Some(original) = source.downcast_ref::<Self>() {
                return original.clone();
            }
            if let Some(original) = source.downcast_ref::<model::Error>() {
                return Self::Model(original.clone());
            }
        }

        Self::Search(error)
    }
}

impl From<RunError> for search::Error {
    fn from(error: RunError) -> Self {
        Self::callback(error)
    }
}

impl From<serde_json::Error> for RunError {
    fn from(error: serde_json::Error) -> Self {
        Self::Serialization(error.into())
    }
}

impl From<std::time::SystemTimeError> for RunError {
    fn from(error: std::time::SystemTimeError) -> Self {
        Self::ClockGuard {
            source: error.into(),
        }
    }
}

impl RunError {
    pub(crate) fn is_clock_failure(&self) -> bool {
        matches!(self, Self::ClockGuard { .. } | Self::ClockDrift { .. })
    }

    pub(crate) fn is_global_stop(&self) -> bool {
        matches!(
            self,
            Self::Stopped(
                StopReason::MqLimit
                    | StopReason::SymbolLimit
                    | StopReason::PollLimit
                    | StopReason::Deadline
                    | StopReason::ArenaLimit
            )
        )
    }

    pub(crate) fn is_worker_stop(&self) -> bool {
        matches!(
            self,
            Self::Stopped(
                StopReason::WordLimit
                    | StopReason::HeightLimit
                    | StopReason::RankLimit
                    | StopReason::SlpLevelLimit
                    | StopReason::SlpSizeOverflow
                    | StopReason::ConditionalIneligible
                    | StopReason::KernelLimit {
                        source: kernel::Error::DimensionLimit { .. }
                    }
            )
        )
    }

    pub(crate) fn is_invariant(&self) -> bool {
        match self {
            Self::Model(_)
            | Self::Invariant { .. }
            | Self::InvariantContext { .. }
            | Self::Acquisition(_)
            | Self::Serialization(_) => true,
            Self::Kernel(source) => !matches!(source, kernel::Error::SingularMatrix),
            Self::Inference(source) => source.is_invariant(),
            _ => false,
        }
    }
}

/// The observed outcome of a run: normal stop versus failure.
#[derive(Clone, Debug, thiserror::Error)]
pub enum Termination {
    /// Work ended normally, possibly because a budget was exhausted.
    #[error("{0}")]
    Stopped(#[source] StopReason),
    /// Work ended because an operation failed.
    #[error("{0}")]
    Failed(#[source] RunError),
}

impl From<inference::Error> for Termination {
    fn from(error: inference::Error) -> Self {
        Self::from(RunError::from(error))
    }
}

impl From<RunError> for Termination {
    fn from(error: RunError) -> Self {
        match error {
            RunError::Stopped(reason) => Self::Stopped(reason),
            failure => Self::Failed(failure),
        }
    }
}

impl From<StopReason> for Termination {
    fn from(reason: StopReason) -> Self {
        Self::Stopped(reason)
    }
}

// Text conversion happens only when exporting diagnostics.
impl serde::Serialize for RunError {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl serde::Serialize for Termination {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

#[cfg(test)]
#[path = "run_error_test.rs"]
mod tests;
