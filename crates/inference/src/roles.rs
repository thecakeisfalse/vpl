//! Solver-independent visibility-role constraints and solving contract.

use kernel::Role;
use std::cmp::Ordering;

#[derive(Clone, Debug, Eq, PartialEq)]
enum RowTerms {
    Narrow(Box<[(usize, i64)]>),
    Wide(Box<[(usize, i128)]>),
}

/// A linear constraint over role deltas, storing only nonzero coefficients.
/// Ordering compares the dense coefficient sequence, including zero columns.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoleRow {
    width: usize,
    terms: RowTerms,
}

impl RoleRow {
    /// Consume dense coefficients while retaining their original alphabet width.
    pub fn new(coefficients: Vec<i128>) -> Self {
        let width = coefficients.len();
        let narrow = coefficients
            .iter()
            .try_fold(0u128, |total, coefficient| {
                total.checked_add(coefficient.unsigned_abs())
            })
            .is_some_and(|total| total <= i64::MAX as u128);
        let entries = coefficients
            .into_iter()
            .enumerate()
            .filter(|&(_, coefficient)| coefficient != 0);

        let terms = if narrow {
            RowTerms::Narrow(
                entries
                    .map(|(symbol, coefficient)| (symbol, coefficient as i64))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        } else {
            RowTerms::Wide(entries.collect::<Vec<_>>().into_boxed_slice())
        };

        Self { width, terms }
    }

    /// Return the original number of alphabet columns, including zero coefficients.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Iterate nonzero symbol/coefficient pairs in ascending symbol order.
    pub fn terms(&self) -> impl Iterator<Item = (usize, i128)> + '_ {
        let (narrow, wide) = match &self.terms {
            RowTerms::Narrow(terms) => (terms.as_ref(), &[][..]),
            RowTerms::Wide(terms) => (&[][..], terms.as_ref()),
        };

        narrow
            .iter()
            .map(|&(symbol, coefficient)| (symbol, i128::from(coefficient)))
            .chain(wide.iter().copied())
    }

    fn holds(&self, roles: &[Role]) -> bool {
        match &self.terms {
            RowTerms::Narrow(terms) => {
                terms
                    .iter()
                    .map(|&(symbol, coefficient)| coefficient * (roles[symbol].delta() as i64))
                    .sum::<i64>()
                    <= 0
            }
            RowTerms::Wide(terms) => {
                terms
                    .iter()
                    .map(|&(symbol, coefficient)| coefficient * roles[symbol].delta())
                    .sum::<i128>()
                    <= 0
            }
        }
    }

    pub(crate) fn payload_bytes(&self) -> usize {
        match &self.terms {
            RowTerms::Narrow(terms) => std::mem::size_of_val(terms.as_ref()),
            RowTerms::Wide(terms) => std::mem::size_of_val(terms.as_ref()),
        }
    }

    fn coefficients(&self) -> impl Iterator<Item = i128> + '_ {
        let mut terms = self.terms().peekable();

        (0..self.width).map(move |symbol| {
            terms
                .next_if(|&(column, _)| column == symbol)
                .map_or(0, |(_, coefficient)| coefficient)
        })
    }
}

impl Ord for RoleRow {
    fn cmp(&self, other: &Self) -> Ordering {
        self.coefficients().cmp(other.coefficients())
    }
}

impl PartialOrd for RoleRow {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// A conditional dimension bound applies when its visibility guard holds.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct RoleGuard {
    /// If present, this symbol must be a call for the guard to hold.
    pub call: Option<usize>,
    /// Each row requires `sum(row[i] * delta(role[i])) <= 0`.
    /// Delta is 0 for internal, +1 for call, and -1 for return.
    pub rows: Vec<RoleRow>,
    /// A disabled guard is always false.
    pub disabled: bool,
}

impl RoleGuard {
    pub(crate) fn holds(&self, roles: &[Role]) -> bool {
        !self.disabled
            && self.call.is_none_or(|c| roles[c] == Role::Call)
            && self.rows.iter().all(|row| row.holds(roles))
    }
}

/// A guarded lower bound for one algebra sort, independent of solver encoding.
#[derive(Clone, Debug)]
pub struct RoleBound {
    /// Sort index in the fixed B_s/F_s layout, from 0 to 2*(alphabet_size+1)-1.
    pub sort: usize,
    /// Minimum dimension required when the guard holds.
    pub minimum: usize,
    /// Visibility condition for this bound.
    pub guard: RoleGuard,
}

pub(crate) fn within_rank(dimensions: impl IntoIterator<Item = usize>, rank: usize) -> bool {
    dimensions
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .is_some_and(|total| total <= rank)
}

/// Find roles whose required dimensions sum to at most the rank limit.
///
/// Multiple applicable bounds on one sort combine by maximum. Bounds on
/// distinct sorts add. Excluded role vectors must never be returned.
/// No SMT syntax, target oracle, or mutable learning state crosses this interface.
pub struct RoleProblem<'a> {
    /// Number of symbols in the ordered raw alphabet.
    pub alphabet_size: usize,
    /// Inclusive limit on the sum of required dimensions.
    pub rank_limit: usize,
    /// Previously explored visibility-role assignments.
    pub excluded: &'a [Vec<Role>],
    /// Independently checked, guarded dimension lower bounds.
    pub bounds: &'a [RoleBound],
}

impl RoleProblem<'_> {
    /// Check shapes and bound coefficient magnitudes before any solver operation.
    pub fn validate(&self) -> Result<(), SolverError> {
        let sorts =
            model::sort_count(self.alphabet_size).ok_or(SolverError::SortCountOverflow {
                alphabet_size: self.alphabet_size,
            })?;

        for (exclusion, roles) in self.excluded.iter().enumerate() {
            if roles.len() != self.alphabet_size {
                return Err(SolverError::ExclusionLength {
                    exclusion,
                    expected: self.alphabet_size,
                    actual: roles.len(),
                });
            }
        }

        for (bound_index, bound) in self.bounds.iter().enumerate() {
            if bound.sort >= sorts {
                return Err(SolverError::BoundSort {
                    bound: bound_index,
                    sort: bound.sort,
                    sort_count: sorts,
                });
            }

            if let Some(symbol) = bound.guard.call
                && symbol >= self.alphabet_size
            {
                return Err(SolverError::GuardCall {
                    bound: bound_index,
                    symbol,
                    alphabet_size: self.alphabet_size,
                });
            }

            for (row_index, row) in bound.guard.rows.iter().enumerate() {
                if row.width() != self.alphabet_size {
                    return Err(SolverError::RowLength {
                        bound: bound_index,
                        row: row_index,
                        expected: self.alphabet_size,
                        actual: row.width(),
                    });
                }

                let magnitude = row.terms().try_fold(0u128, |n, (_, coefficient)| {
                    n.checked_add(coefficient.unsigned_abs())
                });

                if magnitude.is_none_or(|n| n > i128::MAX as u128) {
                    return Err(SolverError::CoefficientMagnitude {
                        bound: bound_index,
                        row: row_index,
                    });
                }
            }
        }

        Ok(())
    }

    /// Independently check a SAT proposal using the mathematical constraints.
    pub fn allows(&self, roles: &[Role]) -> bool {
        if self.validate().is_err()
            || roles.len() != self.alphabet_size
            || self.excluded.iter().any(|t| t == roles)
        {
            return false;
        }

        let sorts = model::sort_count(self.alphabet_size)
            .expect("a validated role problem has a representable sort layout");
        let mut dimensions = vec![0; sorts];

        for bound in self.bounds {
            if dimensions[bound.sort] < bound.minimum && bound.guard.holds(roles) {
                dimensions[bound.sort] = bound.minimum;
            }
        }

        within_rank(dimensions, self.rank_limit)
    }
}

/// A conclusion only about the supplied finite role-constraint problem.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SolveOutcome {
    /// A satisfying role assignment; The learner independently checks it.
    Sat(Vec<Role>),
    /// All assignments are excluded by this problem, never a language EQ claim.
    Unsat,
    /// No conclusion, for example because the solver's time budget expired.
    Unknown(String),
}

/// Adapter or input failure, distinct from UNSAT and incomplete search.
#[derive(Debug, thiserror::Error)]
pub enum SolverError {
    /// The alphabet cannot be represented by the signature sort layout.
    #[error("sort count overflows for alphabet size {alphabet_size}")]
    SortCountOverflow {
        /// Requested alphabet size.
        alphabet_size: usize,
    },
    /// An excluded assignment has a different alphabet length.
    #[error("excluded assignment {exclusion} has length {actual}, expected {expected}")]
    ExclusionLength {
        /// Position of the excluded assignment.
        exclusion: usize,
        /// Required alphabet length.
        expected: usize,
        /// Supplied assignment length.
        actual: usize,
    },
    /// A dimension bound names an absent signature sort.
    #[error("bound {bound} names sort {sort}, but only {sort_count} sorts exist")]
    BoundSort {
        /// Position of the dimension bound.
        bound: usize,
        /// Supplied sort index.
        sort: usize,
        /// Number of available sorts.
        sort_count: usize,
    },
    /// A guard names an absent call symbol.
    #[error("bound {bound} names call {symbol} outside alphabet size {alphabet_size}")]
    GuardCall {
        /// Position of the dimension bound.
        bound: usize,
        /// Supplied symbol index.
        symbol: usize,
        /// Number of available symbols.
        alphabet_size: usize,
    },
    /// A guard row has a different alphabet length.
    #[error("guard row {row} of bound {bound} has length {actual}, expected {expected}")]
    RowLength {
        /// Position of the dimension bound.
        bound: usize,
        /// Position of the guard row.
        row: usize,
        /// Required alphabet length.
        expected: usize,
        /// Supplied row length.
        actual: usize,
    },
    /// A guard row cannot be evaluated within checked i128 arithmetic.
    #[error("guard row {row} of bound {bound} exceeds the coefficient magnitude limit")]
    CoefficientMagnitude {
        /// Position of the dimension bound.
        bound: usize,
        /// Position of the guard row.
        row: usize,
    },
    /// The backend does not support the requested logic.
    #[error("unsupported solver logic {logic}")]
    UnsupportedLogic {
        /// Requested SMT logic.
        logic: &'static str,
    },
    /// The backend rejected an integer constant.
    #[error("solver rejected integer coefficient {value}")]
    InvalidCoefficient {
        /// Original integer value, retained even if the backend returns no cause.
        value: i128,
    },
    /// SAT was reported without a corresponding model.
    #[error("solver returned SAT without a model")]
    MissingModel,
    /// A model omitted a role or assigned an invalid value.
    #[error("solver returned an invalid assignment for symbol {symbol}")]
    InvalidAssignment {
        /// Position of the invalid role.
        symbol: usize,
    },
    /// An implementation failed, preserving its original concrete cause.
    #[error("{source}")]
    Backend {
        /// Original backend failure.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

/// Replaceable solver over visibility constraints, with no membership access.
///
/// Implementations must be sound about UNSAT and return within their own
/// computation budget. Incomplete computation returns Unknown, never Unsat.
/// The learner owns timing/call telemetry and verifies every SAT assignment.
pub trait RoleSolver {
    /// Solve this snapshot of guarded dimension bounds and exclusions.
    fn solve(&mut self, problem: &RoleProblem<'_>) -> Result<SolveOutcome, SolverError>;
}

#[cfg(test)]
#[path = "roles_test.rs"]
mod tests;
