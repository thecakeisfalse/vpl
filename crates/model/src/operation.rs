//! Canonical word-to-tree constructors and their typed operand layouts.

use kernel::Role;
use std::collections::BTreeSet;

/// Constructors of the canonical tree representation of a word.
/// Module zero is the root; the body of call symbol `c` uses module `c + 1`.
/// Flat sorts are prefix `B_s = 2s` and output `F_s = 2s + 1`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, serde::Serialize)]
pub enum Op {
    /// Start an empty prefix.
    Empty {
        /// Prefix module; zero denotes the root.
        module: usize,
    },
    /// Append an internal symbol to a prefix.
    Internal {
        /// Module containing the prefix.
        module: usize,
        /// Input symbol classified as internal.
        symbol: usize,
    },
    /// Append a return read at the root stack bottom.
    BottomReturn {
        /// Input return symbol.
        symbol: usize,
    },
    /// Fold a matched call/body/return into its caller prefix.
    MatchedCall {
        /// Caller module; zero denotes the root.
        module: usize,
        /// Input call symbol opening the body.
        call: usize,
        /// Input return symbol closing the body.
        return_symbol: usize,
    },
    /// Compose a caller prefix with the output of an unfinished call.
    PendingCall {
        /// Caller module; zero denotes the root.
        module: usize,
        /// Input call symbol whose body remains open.
        call: usize,
    },
    /// Convert a module prefix into its output value.
    Finish {
        /// Module whose prefix is converted.
        module: usize,
    },
    /// Context hole; excluded from a complete model signature.
    Hole,
}

impl Op {
    /// Output sort; absent for a hole or an unrepresentable module index.
    pub fn output_sort(self) -> Option<usize> {
        match self {
            Self::Empty { module }
            | Self::Internal { module, .. }
            | Self::MatchedCall { module, .. } => module.checked_mul(2),
            Self::PendingCall { module, .. } | Self::Finish { module } => {
                module.checked_mul(2)?.checked_add(1)
            }
            Self::BottomReturn { .. } => Some(0),
            Self::Hole => None,
        }
    }

    /// Input sorts in coefficient-table row order.
    ///
    /// # Panics
    /// Module indices must fit the B_s/F_s layout in `usize`, as every operation
    /// returned by [`signature`] does. Use [`Self::table_rows`] for fallible sizing.
    pub fn input_sorts(self) -> Vec<usize> {
        self.checked_input_sorts()
            .expect("canonical operation module indices fit the sort layout")
    }

    fn checked_input_sorts(self) -> Option<Vec<usize>> {
        Some(match self {
            Self::Empty { .. } | Self::Hole => vec![],
            Self::Internal { module, .. } | Self::Finish { module } => {
                vec![module.checked_mul(2)?]
            }
            Self::BottomReturn { .. } => vec![0],
            Self::MatchedCall { module, call, .. } => {
                vec![module.checked_mul(2)?, call.checked_add(1)?.checked_mul(2)?]
            }
            Self::PendingCall { module, call } => vec![
                module.checked_mul(2)?,
                call.checked_add(1)?.checked_mul(2)?.checked_add(1)?,
            ],
        })
    }

    /// Number of packed output rows required by the operand dimensions.
    /// A constant has one row; a zero-dimensional operand produces no rows.
    /// Returns `None` for a hole, a missing operand sort, or sort/size overflow.
    pub fn table_rows(self, dimensions: &[usize]) -> Option<usize> {
        if self == Self::Hole {
            return None;
        }

        self.checked_input_sorts()?
            .into_iter()
            .try_fold(1usize, |size, sort| {
                size.checked_mul(*dimensions.get(sort)?)
            })
    }

    /// Number of child trees, independent of the constructor's named parameters.
    pub fn arity(self) -> usize {
        match self {
            Self::Empty { .. } | Self::Hole => 0,
            Self::MatchedCall { .. } | Self::PendingCall { .. } => 2,
            _ => 1,
        }
    }

    /// Visibility roles required by this constructor and its module.
    pub fn requirements(self) -> Vec<(usize, Role)> {
        let mut required = BTreeSet::new();

        let module = match self {
            Self::Empty { module }
            | Self::Internal { module, .. }
            | Self::MatchedCall { module, .. }
            | Self::PendingCall { module, .. }
            | Self::Finish { module } => module,
            _ => 0,
        };

        if module > 0 {
            required.insert((module - 1, Role::Call));
        }

        match self {
            Self::Internal { symbol, .. } => {
                required.insert((symbol, Role::Internal));
            }
            Self::BottomReturn { symbol } => {
                required.insert((symbol, Role::Return));
            }
            Self::MatchedCall {
                call,
                return_symbol,
                ..
            } => {
                required.insert((call, Role::Call));
                required.insert((return_symbol, Role::Return));
            }
            Self::PendingCall { call, .. } => {
                required.insert((call, Role::Call));
            }
            _ => (),
        }

        required.into_iter().collect()
    }
}

/// Number of B_s/F_s sorts, including the root module.
/// Returns `None` when the layout cannot be indexed by `usize`.
pub fn sort_count(alphabet_size: usize) -> Option<usize> {
    alphabet_size.checked_add(1)?.checked_mul(2)
}

/// Complete constructor set for the given visibility partition.
pub fn signature(roles: &[Role]) -> Vec<Op> {
    let modules = std::iter::once(0)
        .chain(
            roles
                .iter()
                .enumerate()
                .filter(|(_, role)| **role == Role::Call)
                .map(|(call, _)| call + 1),
        )
        .collect::<Vec<_>>();

    let mut operations = vec![];

    for module in modules {
        operations.push(Op::Empty { module });
        operations.push(Op::Finish { module });

        for (symbol, &role) in roles.iter().enumerate() {
            if role == Role::Internal {
                operations.push(Op::Internal { module, symbol });
            }
        }

        for (call, &call_role) in roles.iter().enumerate() {
            if call_role != Role::Call {
                continue;
            }

            for (return_symbol, &return_role) in roles.iter().enumerate() {
                if return_role != Role::Return {
                    continue;
                }

                operations.push(Op::MatchedCall {
                    module,
                    call,
                    return_symbol,
                });
            }

            operations.push(Op::PendingCall { module, call });
        }
    }

    for (symbol, &role) in roles.iter().enumerate() {
        if role == Role::Return {
            operations.push(Op::BottomReturn { symbol });
        }
    }

    operations
}

#[cfg(test)]
#[path = "operation_test.rs"]
mod tests;
