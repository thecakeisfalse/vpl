//! Canonical operations and sorts of the linear VPA representation.

use kernel::Role;
use std::collections::BTreeSet;

/// Canonical linear operations. Root=0, Body(c)=c+1;
/// flat sorts are B_s=2s and F_s=2s+1.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, serde::Serialize)]
pub enum Op {
    /// Empty prefix in a module.
    E(usize),
    /// Internal-symbol step in a module.
    I(usize, usize),
    /// Return-symbol step at the root stack bottom.
    D(usize),
    /// Fold a matched call/body/return into its caller prefix.
    P(usize, usize, usize),
    /// Compose a caller prefix with an unfinished call output.
    K(usize, usize),
    /// Convert a module prefix into its output vector.
    U(usize),
    /// Context hole; excluded from a complete model signature.
    Hole,
}

impl Op {
    /// Output sort, absent for a context hole.
    pub fn output_sort(self) -> Option<usize> {
        match self {
            Self::E(s) | Self::I(s, _) | Self::P(s, _, _) => Some(2 * s),
            Self::K(s, _) | Self::U(s) => Some(2 * s + 1),
            Self::D(_) => Some(0),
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
            Self::E(_) | Self::Hole => vec![],
            Self::I(s, _) | Self::U(s) => vec![s.checked_mul(2)?],
            Self::D(_) => vec![0],
            Self::P(s, c, _) => vec![s.checked_mul(2)?, c.checked_add(1)?.checked_mul(2)?],
            Self::K(s, c) => vec![
                s.checked_mul(2)?,
                c.checked_add(1)?.checked_mul(2)?.checked_add(1)?,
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

    /// Number of operands.
    pub fn arity(self) -> usize {
        match self {
            Self::E(_) | Self::Hole => 0,
            Self::P(..) | Self::K(..) => 2,
            _ => 1,
        }
    }

    /// Canonical integer tuple identifying this operation.
    pub fn code(self) -> (u8, usize, usize, usize) {
        match self {
            Self::E(s) => (0, s, 0, 0),
            Self::I(s, a) => (1, s, a, 0),
            Self::D(r) => (2, 0, r, 0),
            Self::P(s, c, r) => (3, s, c, r),
            Self::K(s, c) => (4, s, c, 0),
            Self::U(s) => (5, s, 0, 0),
            Self::Hole => (6, 0, 0, 0),
        }
    }

    /// Visibility roles required by this operation.
    pub fn requirements(self) -> Vec<(usize, Role)> {
        let mut req = BTreeSet::new();

        let parent = match self {
            Self::E(s) | Self::I(s, _) | Self::P(s, _, _) | Self::K(s, _) | Self::U(s) => s,
            _ => 0,
        };

        if parent > 0 {
            req.insert((parent - 1, Role::Call));
        }

        match self {
            Self::I(_, a) => {
                req.insert((a, Role::Internal));
            }
            Self::D(r) => {
                req.insert((r, Role::Return));
            }
            Self::P(_, c, r) => {
                req.insert((c, Role::Call));
                req.insert((r, Role::Return));
            }
            Self::K(_, c) => {
                req.insert((c, Role::Call));
            }
            _ => (),
        }

        req.into_iter().collect()
    }
}

/// Number of B_s/F_s sorts, including the root module.
/// Returns `None` when the layout cannot be indexed by `usize`.
pub fn sort_count(alphabet_size: usize) -> Option<usize> {
    alphabet_size.checked_add(1)?.checked_mul(2)
}

/// Complete operation set for the given visibility partition.
pub fn signature(roles: &[Role]) -> Vec<Op> {
    let sorts = std::iter::once(0)
        .chain(
            roles
                .iter()
                .enumerate()
                .filter(|(_, r)| **r == Role::Call)
                .map(|(c, _)| c + 1),
        )
        .collect::<Vec<_>>();

    let mut ops = vec![];

    for s in sorts {
        ops.push(Op::E(s));
        ops.push(Op::U(s));

        for (a, &r) in roles.iter().enumerate() {
            if r == Role::Internal {
                ops.push(Op::I(s, a));
            }
        }

        for (c, &rc) in roles.iter().enumerate() {
            if rc == Role::Call {
                for (r, &rr) in roles.iter().enumerate() {
                    if rr == Role::Return {
                        ops.push(Op::P(s, c, r));
                    }
                }

                ops.push(Op::K(s, c));
            }
        }
    }

    for (r, &rr) in roles.iter().enumerate() {
        if rr == Role::Return {
            ops.push(Op::D(r));
        }
    }

    ops
}

#[cfg(test)]
#[path = "operation_test.rs"]
mod tests;
