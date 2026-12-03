//! Solver admission with a bounded fallback over the same visibility guards.

use crate::run_error::Result;
use crate::run_error::RunError;
use crate::solver::{Metrics, RoleProblem, RoleSolver, SolveOutcome};
use inference::TermDomain;
use inference::rank_certificates::Database;
use kernel::{Kernel, Role};
use std::{collections::BTreeSet, time::Instant};

// Concrete role assignments examined by one fallback step after solver Unknown.
const FALLBACK_QUANTUM: usize = 32;

/// Alternative to a resource-limited SAT call. One quantum tries 32 concrete
/// maps against exactly the same checked guards. Only a full pass is exhaustion.
#[derive(Default)]
pub(crate) struct Admission {
    key: Option<(usize, bool)>,
    cursor: Option<Vec<Role>>,
    switches: usize,
    examined: usize,
    last_unknown: Option<String>,
}

pub(crate) enum Step {
    Found(Vec<Role>),
    Pending,
    Exhausted,
}

impl Admission {
    pub(crate) fn step<'k, K: Kernel>(
        &mut self,
        a: usize,
        bank: &Database<'k, K>,
        ceiling: usize,
        excluded: Option<&BTreeSet<Vec<Role>>>,
        solver: &mut dyn RoleSolver,
        metrics: &mut Metrics,
    ) -> Result<Step> {
        let with_visits = excluded.is_some();
        let key = (ceiling, with_visits);

        if self.key != Some(key) {
            let visits = excluded.into_iter().flatten().cloned().collect::<Vec<_>>();
            let bounds = bank.role_bounds();

            let problem = RoleProblem {
                alphabet_size: a,
                rank_limit: ceiling,
                excluded: &visits,
                bounds,
            };

            problem.validate().map_err(RunError::Solver)?;

            let start = Instant::now();

            metrics.calls += 1;

            let answer = solver.solve(&problem);

            metrics.micros += start.elapsed().as_micros();

            match answer {
                Ok(SolveOutcome::Sat(t)) => {
                    if !problem.allows(&t) {
                        return Err(RunError::SolverInvalidCandidate);
                    }

                    return Ok(Step::Found(t));
                }
                Ok(SolveOutcome::Unsat) => return Ok(Step::Exhausted),
                Ok(SolveOutcome::Unknown(reason)) => {
                    self.last_unknown = Some(reason);
                    self.key = Some(key);
                    self.cursor = Some(vec![Role::Internal; a]);
                    self.switches += 1;
                }
                Err(e) => return Err(RunError::Solver(e)),
            }
        }

        for _ in 0..FALLBACK_QUANTUM {
            let Some(t) = self.cursor.as_mut() else {
                return Ok(Step::Exhausted);
            };

            self.examined += 1;

            let accepted = !excluded.is_some_and(|visited| visited.contains(t))
                && !bank.excludes(t, ceiling, TermDomain::General);
            let result = accepted.then(|| t.clone());

            if !kernel::count_constraints::advance_roles(t) {
                self.cursor = None;
            }

            if let Some(t) = result {
                return Ok(Step::Found(t));
            }
        }

        Ok(Step::Pending)
    }

    pub(crate) fn diagnostics(&self) -> serde_json::Value {
        serde_json::json!({"fallbacks": self.switches, "examined": self.examined, "last_unknown": self.last_unknown})
    }
}

#[cfg(test)]
#[path = "admission_test.rs"]
mod tests;
