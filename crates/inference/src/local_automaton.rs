//! Construction and VPA export of a minimized token-bigram automaton.

use crate::error::{Error, Failure, Limit};
use crate::hypothesis::Hyp;
use crate::tree::{Op, signature};
use kernel::{Kernel, MAX_DIMENSION, Role};
use std::collections::{BTreeMap, BTreeSet};

const MAX_TENSOR_CELLS: usize = 2_000_000;

/// Minimized token-bigram graph fitted to positive observations.
pub(crate) struct LocalAutomaton {
    alphabet: usize,
    separator: Option<usize>,
    delta: Vec<Vec<Option<usize>>>,
    ends: Vec<bool>,
    class: Vec<usize>,
    representatives: Vec<usize>,
    entries: Vec<Option<usize>>,
}

impl LocalAutomaton {
    pub(crate) fn separator(&self) -> Option<usize> {
        self.separator
    }

    pub(crate) fn successors(&self, state: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.delta
            .get(state)
            .into_iter()
            .flatten()
            .enumerate()
            .filter_map(|(symbol, target)| target.map(|target| (symbol, target)))
    }

    pub(crate) fn is_accepting(&self, state: usize) -> bool {
        self.ends.get(state).copied().unwrap_or(false)
    }

    pub(crate) fn from_positives(
        alphabet: usize,
        positives: &[Vec<usize>],
        separator: Option<usize>,
    ) -> Self {
        let mut edges = vec![vec![false; alphabet]; alphabet + 1];
        let mut raw_ends = vec![false; alphabet + 1];
        let mut projected = vec![vec![false; alphabet]; alphabet + 1];
        let mut projected_ends = vec![false; alphabet + 1];

        for word in positives {
            let mut last = 0;
            let mut informative = 0;

            for &a in word {
                edges[last][a] = true;
                last = a + 1;

                if Some(a) != separator {
                    projected[informative][a] = true;
                    informative = a + 1;
                }
            }

            raw_ends[last] = true;
            projected_ends[informative] = true;
        }

        let mut states = vec![(0, 0)];
        let mut index = BTreeMap::new();

        index.insert((0, 0), 0);

        let mut delta = Vec::new();
        let mut ends = Vec::new();
        let mut cursor = 0;

        while cursor < states.len() {
            let (informative, actual) = states[cursor];

            ends.push(raw_ends[actual] && projected_ends[informative]);

            let mut row = vec![None; alphabet];

            for a in 0..alphabet {
                if !edges[actual][a] {
                    continue;
                }

                let next = if Some(a) == separator {
                    (informative, a + 1)
                } else {
                    if !projected[informative][a] {
                        continue;
                    }

                    (a + 1, a + 1)
                };

                let id = if let Some(&id) = index.get(&next) {
                    id
                } else {
                    let id = states.len();
                    states.push(next);
                    index.insert(next, id);
                    id
                };

                row[a] = Some(id);
            }

            delta.push(row);
            cursor += 1;
        }

        let mut class: Vec<usize> = ends.iter().map(|&end| usize::from(end)).collect();

        loop {
            let mut classes = BTreeMap::new();
            let mut next = Vec::new();

            for state in 0..states.len() {
                let key = (
                    ends[state],
                    delta[state]
                        .iter()
                        .map(|t| t.map(|id| class[id]))
                        .collect::<Vec<_>>(),
                );

                let fresh = classes.len();
                let id = *classes.entry(key).or_insert(fresh);

                next.push(id);
            }

            if next == class {
                break;
            }

            class = next;
        }

        let rank = class.iter().copied().max().unwrap_or(0) + 1;
        let mut representatives = vec![0; rank];

        for state in (0..states.len()).rev() {
            representatives[class[state]] = state;
        }

        let entries = (0..alphabet)
            .map(|a| index.get(&(a + 1, a + 1)).copied())
            .collect();

        Self {
            alphabet,
            separator,
            delta,
            ends,
            class,
            representatives,
            entries,
        }
    }

    pub(crate) fn export<'k, K: Kernel>(
        &self,
        roles: Vec<Role>,
        positives: &[Vec<usize>],
        kernel: &'k K,
    ) -> Result<Hyp<'k, K>, Error> {
        let mut pairs = BTreeSet::new();

        for word in positives {
            let mut stack = Vec::new();

            for &a in word {
                match roles[a] {
                    Role::Call => stack.push(a),
                    Role::Return => {
                        let c = stack
                            .pop()
                            .ok_or(Failure::PositiveHasBottomReturnForProposedRoles)?;
                        pairs.insert((c, a));
                    }
                    _ => {}
                }
            }

            if !stack.is_empty() {
                return Err(Failure::PositiveHasPendingCallForProposedRoles.into());
            }
        }

        let modules: Vec<_> = std::iter::once(0)
            .chain(
                roles
                    .iter()
                    .enumerate()
                    .filter(|(_, role)| **role == Role::Call)
                    .map(|(c, _)| c + 1),
            )
            .collect();

        let mut reachable = vec![BTreeSet::new(); self.alphabet + 1];

        reachable[0].insert(self.class[0]);

        for &s in modules.iter().skip(1) {
            if let Some(entry) = self.entries[s - 1] {
                reachable[s].insert(self.class[entry]);
            }
        }

        let mut work = 0usize;

        loop {
            let before: usize = reachable.iter().map(|set| set.len()).sum();

            for &s in &modules {
                let parents: Vec<_> = reachable[s].iter().copied().collect();

                for parent in parents {
                    let state = self.representatives[parent];

                    for (a, &role) in roles.iter().enumerate() {
                        work += 1;

                        if work > MAX_TENSOR_CELLS {
                            return Err(Failure::Stopped(Limit::LocalReachabilityWorkCap).into());
                        }

                        if role == Role::Internal
                            && let Some(next) = self.delta[state][a]
                        {
                            reachable[s].insert(self.class[next]);
                        }
                    }

                    for &(c, r) in &pairs {
                        if self.delta[state][c].is_none() {
                            continue;
                        }

                        let children: Vec<_> = reachable[c + 1].iter().copied().collect();

                        for child in children {
                            work += 1;

                            if work > MAX_TENSOR_CELLS {
                                return Err(
                                    Failure::Stopped(Limit::LocalReachabilityWorkCap).into()
                                );
                            }

                            if let Some(next) = self.delta[self.representatives[child]][r] {
                                reachable[s].insert(self.class[next]);
                            }
                        }
                    }
                }
            }

            if reachable.iter().map(|set| set.len()).sum::<usize>() == before {
                break;
            }
        }

        let basis: Vec<Vec<usize>> = reachable
            .iter()
            .map(|set| {
                set.iter()
                    .map(|&class| self.representatives[class])
                    .collect()
            })
            .collect();

        let coordinates: Vec<BTreeMap<usize, usize>> = reachable
            .iter()
            .map(|set| {
                set.iter()
                    .enumerate()
                    .map(|(local, &global)| (global, local))
                    .collect()
            })
            .collect();

        let mut dims = vec![0; 2 * (self.alphabet + 1)];

        for &s in &modules {
            dims[2 * s] = basis[s].len();
        }

        dims[1] = 1;

        let total_dimension: usize = dims.iter().sum();

        if total_dimension > MAX_DIMENSION {
            return Err(Failure::LocalDimensionLimit {
                actual: total_dimension,
            }
            .into());
        }

        let vector = |s: usize, state: usize| {
            coordinates[s]
                .get(&self.class[state])
                .map(|&coordinate| 1u64 << coordinate)
                .unwrap_or(0)
        };

        let ops = signature(&roles);
        let mut cells = 0usize;

        for &op in &ops {
            let size = op
                .table_rows(&dims)
                .ok_or(Failure::Stopped(Limit::LocalHypTensorCellCap))?;

            cells = cells.saturating_add(size);

            if cells > MAX_TENSOR_CELLS {
                return Err(Failure::Stopped(Limit::LocalHypTensorCellCap).into());
            }
        }

        let mut rows = BTreeMap::new();

        for op in ops {
            let row = match op {
                Op::Empty { module: s } => vec![if s == 0 {
                    vector(0, 0)
                } else {
                    self.entries[s - 1]
                        .map(|state| vector(s, state))
                        .unwrap_or(0)
                }],
                Op::Internal {
                    module: s,
                    symbol: a,
                } => basis[s]
                    .iter()
                    .map(|&last| {
                        self.delta[last][a]
                            .map(|state| vector(s, state))
                            .unwrap_or(0)
                    })
                    .collect(),
                Op::MatchedCall {
                    module: s,
                    call: c,
                    return_symbol: r,
                } => {
                    let mut row = Vec::with_capacity(basis[s].len() * basis[c + 1].len());

                    for &parent in &basis[s] {
                        for &child in &basis[c + 1] {
                            row.push(
                                if pairs.contains(&(c, r)) && self.delta[parent][c].is_some() {
                                    self.delta[child][r]
                                        .map(|state| vector(s, state))
                                        .unwrap_or(0)
                                } else {
                                    0
                                },
                            );
                        }
                    }

                    row
                }
                Op::BottomReturn { .. } => vec![0; basis[0].len()],
                Op::Finish { module: 0 } => basis[0]
                    .iter()
                    .map(|&state| u64::from(self.ends[state]))
                    .collect(),
                Op::Finish { module: s } => vec![0; basis[s].len()],
                Op::PendingCall { .. } => Vec::new(),
                Op::Hole => return Err(Failure::UnexpectedHoleInCanonicalSignature.into()),
            };

            rows.insert(op, row);
        }

        Hyp::new(
            kernel,
            model::ModelData {
                roles,
                dimensions: dims,
                tables: rows,
                final_vector: 1,
            },
        )
    }
}

#[cfg(test)]
#[path = "local_automaton_test.rs"]
mod tests;
