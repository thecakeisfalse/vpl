//! Typed run failures and normal termination signals, independent of their text.

use std::sync::Arc;

/// A cloneable cause that dereferences to the original concrete error.
/// It deliberately leaves the Error implementation to that original error.
#[derive(Debug)]
pub struct SharedError<E>(Arc<E>);

impl<E> Clone for SharedError<E> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<E> From<E> for SharedError<E> {
    fn from(error: E) -> Self {
        Self(Arc::new(error))
    }
}

impl<E> std::ops::Deref for SharedError<E> {
    type Target = E;

    fn deref(&self) -> &E {
        &self.0
    }
}

impl<E> AsRef<E> for SharedError<E> {
    fn as_ref(&self) -> &E {
        &self.0
    }
}

impl<E: std::fmt::Display> std::fmt::Display for SharedError<E> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}

/// A normal bounded stop or a completed learning phase.
#[derive(Clone, Debug, thiserror::Error)]
pub enum StopReason {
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
    /// The role-solver adapter failed.
    #[error("{0}")]
    Solver(#[from] crate::SolverError),
    /// The acquisition protocol or its resource ledger failed.
    #[error("{0}")]
    Acquisition(#[from] crate::acq_protocol::Error),
    /// A report could not be serialized.
    #[error("report serialization failed: {0}")]
    Serialization(#[source] SharedError<serde_json::Error>),
    /// Serialized bytes were not valid UTF-8.
    #[error("report encoding failed: {0}")]
    Encoding(#[source] SharedError<std::string::FromUtf8Error>),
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
    /// Caller report overflow.
    #[error("caller_report_overflow")]
    CallerReportOverflow,
    /// Context table conflicting paid labels.
    #[error("context_table conflicting paid labels")]
    ContextTableConflictingPaidLabels,
    /// Context table evidence alphabet.
    #[error("context_table evidence alphabet")]
    ContextTableEvidenceAlphabet,
    /// Context table invalid role/alphabet proposal.
    #[error("context_table invalid role/alphabet proposal")]
    ContextTableInvalidRoleAlphabetProposal,
    /// Coverage seed shape.
    #[error("coverage_seed_shape")]
    CoverageSeedShape,
    /// Directed planner alphabet exceeds 128.
    #[error("directed planner alphabet exceeds 128")]
    DirectedPlannerAlphabetExceeds128,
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
    /// Substitution grammar alphabet/word/role limits.
    #[error("substitution grammar alphabet/word/role limits")]
    SubstitutionGrammarAlphabetWordRoleLimits,
    /// Substitution grammar context basis alphabet changed.
    #[error("substitution grammar context basis alphabet changed")]
    SubstitutionGrammarContextBasisAlphabetChanged,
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

impl From<serde_json::Error> for RunError {
    fn from(error: serde_json::Error) -> Self {
        Self::Serialization(error.into())
    }
}

impl From<std::string::FromUtf8Error> for RunError {
    fn from(error: std::string::FromUtf8Error) -> Self {
        Self::Encoding(error.into())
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
            Self::Invariant { .. }
            | Self::InvariantContext { .. }
            | Self::Acquisition(_)
            | Self::Serialization(_)
            | Self::Encoding(_) => true,
            Self::Kernel(source) => !matches!(source, kernel::Error::SingularMatrix),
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
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl serde::Serialize for Termination {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

#[cfg(test)]
#[path = "run_error_test.rs"]
mod tests;
