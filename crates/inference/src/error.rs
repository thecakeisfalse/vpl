use std::{error, fmt, sync::Arc};

/// A mathematical input, resource, invariant or original observation failure.
pub type Result<T> = std::result::Result<T, Error>;

/// A bounded mathematical operation stopped before producing a complete result.
#[derive(Clone, Debug, thiserror::Error)]
pub enum Limit {
    /// Arena limit.
    #[error("arena_limit")]
    ArenaLimit,
    /// Conditional ineligible.
    #[error("conditional_ineligible")]
    ConditionalIneligible,
    /// Height limit.
    #[error("height_limit")]
    HeightLimit,
    /// Exact mathematical resource exhaustion, preserving its original cause.
    #[error("{source}")]
    KernelLimit {
        /// The original failure.
        #[source]
        source: kernel::Error,
    },
    /// Local hyp tensor cell cap.
    #[error("local Hyp tensor cell cap")]
    LocalHypTensorCellCap,
    /// Local reachability work cap.
    #[error("local reachability work cap")]
    LocalReachabilityWorkCap,
    /// Rank limit.
    #[error("rank_limit")]
    RankLimit,
    /// Slp level limit.
    #[error("slp_level_limit")]
    SlpLevelLimit,
    /// Slp size overflow.
    #[error("slp_size_overflow")]
    SlpSizeOverflow,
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
}

/// A mathematical input, resource, invariant or original callback failure.
#[derive(Clone, Debug)]
pub struct Error {
    kind: Failure,
}

#[derive(Clone, Debug, thiserror::Error)]
pub(crate) enum Failure {
    #[error("{0}")]
    Model(model::Error),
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
        source: Arc<Error>,
    },
    /// A mathematical implementation failed.
    #[error("{0}")]
    Kernel(#[from] kernel::Error),
    /// A proposal exceeds the local alphabet cap.
    #[error("local alphabet size exceeds {maximum}")]
    LocalAlphabetLimit {
        /// Supported alphabet size.
        maximum: usize,
    },
    /// A proposed local representation exceeds the fixed dimension cap.
    #[error("local total dimension {actual} exceeds codec cap 63")]
    LocalDimensionLimit {
        /// Required dimension.
        actual: usize,
    },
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
    /// A membership callback failed while filling an observation table.
    #[error("membership callback failed: {source}")]
    Oracle {
        /// The original failure.
        #[source]
        source: Arc<Error>,
    },
    /// Positive has bottom return for proposed roles.
    #[error("positive has bottom return for proposed roles")]
    PositiveHasBottomReturnForProposedRoles,
    /// Positive has pending call for proposed roles.
    #[error("positive has pending call for proposed roles")]
    PositiveHasPendingCallForProposedRoles,
    /// Query has hole.
    #[error("query_has_hole")]
    QueryHasHole,
    /// A bounded operation stopped normally.
    #[error("{0}")]
    Stopped(#[from] Limit),
    /// Table bad representative.
    #[error("table_bad_representative")]
    TableBadRepresentative,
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
    #[error("{0}")]
    Callback(Arc<dyn error::Error + Send + Sync>),
}

impl Error {
    pub(crate) fn from_inversion(source: kernel::Error) -> Self {
        match source {
            kernel::Error::DimensionLimit { .. } => {
                Failure::Stopped(Limit::KernelLimit { source }).into()
            }
            other => Failure::Kernel(other).into(),
        }
    }

    /// Preserve a caller failure without interpreting its stop policy.
    pub fn callback(source: impl error::Error + Send + Sync + 'static) -> Self {
        Self {
            kind: Failure::Callback(Arc::new(source)),
        }
    }

    /// Mathematical bound responsible for this failure, if any.
    pub fn limit(&self) -> Option<&Limit> {
        match &self.kind {
            Failure::Stopped(reason) => Some(reason),
            _ => None,
        }
    }

    /// Whether this failure invalidates an implementation or model invariant.
    pub fn is_invariant(&self) -> bool {
        match &self.kind {
            Failure::Invariant { .. } | Failure::InvariantContext { .. } | Failure::Model(_) => {
                true
            }
            Failure::Kernel(source) => !matches!(source, kernel::Error::SingularMatrix),
            _ => false,
        }
    }

    pub(crate) fn into_kind(self) -> Failure {
        self.kind
    }
}

impl From<Failure> for Error {
    fn from(kind: Failure) -> Self {
        Self { kind }
    }
}

impl From<kernel::Error> for Error {
    fn from(source: kernel::Error) -> Self {
        Failure::Kernel(source).into()
    }
}

impl From<model::Error> for Error {
    fn from(source: model::Error) -> Self {
        Failure::Model(source).into()
    }
}

impl From<Limit> for Error {
    fn from(reason: Limit) -> Self {
        Failure::Stopped(reason).into()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.kind, formatter)
    }
}

impl error::Error for Error {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match &self.kind {
            Failure::Callback(source) => Some(source.as_ref()),
            Failure::Oracle { source } | Failure::InvariantContext { source, .. } => {
                Some(source.as_ref())
            }
            Failure::Kernel(source) => Some(source),
            Failure::Model(source) => Some(source),
            Failure::Stopped(reason) => Some(reason),
            _ => None,
        }
    }
}
