//! Native Z3 adapter. All Z3-specific types and parameters stay in this module.

use ::z3::{
    Params, SatResult, Solver,
    ast::{Bool, Int},
};
use inference::{RoleProblem, RoleSolver, SolveOutcome, SolverError};
use kernel::Role;
use std::{str::FromStr, time::Duration};

/// Native prove-rs/z3.rs implementation of the role-constraint interface.
///
/// The timeout is Z3's cooperative solver timeout, not a hard process watchdog.
/// Each call creates an independent solver and reads a model only after SAT.
pub struct Z3Solver {
    timeout: Duration,
}

impl Default for Z3Solver {
    fn default() -> Self {
        Self::new(Duration::from_secs(1))
    }
}

impl Z3Solver {
    /// Set a per-call native timeout. Zero requests the smallest nonzero timeout.
    /// Values above u32::MAX milliseconds are clamped to that limit.
    pub fn new(timeout: Duration) -> Self {
        Self { timeout }
    }
}

impl RoleSolver for Z3Solver {
    fn solve(&mut self, problem: &RoleProblem<'_>) -> Result<SolveOutcome, SolverError> {
        problem.validate()?;

        let solver = Solver::new_for_logic("QF_LIA")
            .ok_or_else(|| SolverError::UnsupportedLogic { logic: "QF_LIA" })?;
        let mut params = Params::new();

        params.set_u32(
            "timeout",
            self.timeout.as_millis().clamp(1, u32::MAX as u128) as u32,
        );
        params.set_u32("random_seed", 0);
        solver.set_params(&params);

        let roles: Vec<_> = (0..problem.alphabet_size)
            .map(|i| Int::new_const(format!("r{i}")))
            .collect();

        for role in &roles {
            solver.assert(role.ge(u64::from(Role::Internal.code())));
            solver.assert(role.le(u64::from(Role::Return.code())));
        }

        let deltas: Vec<_> = roles
            .iter()
            .map(|role| {
                role.eq(u64::from(Role::Call.code())).ite(
                    &Int::from_i64(1),
                    &role
                        .eq(u64::from(Role::Return.code()))
                        .ite(&Int::from_i64(-1), &Int::from_i64(0)),
                )
            })
            .collect();

        let sorts = model::sort_count(problem.alphabet_size)
            .expect("a validated role problem has a representable sort layout");
        let dimensions: Vec<_> = (0..sorts)
            .map(|i| Int::new_const(format!("ell{i}")))
            .collect();

        for dimension in &dimensions {
            solver.assert(dimension.ge(0));
        }

        for bound in problem.bounds {
            let mut conditions = Vec::new();

            if bound.guard.disabled {
                conditions.push(Bool::from_bool(false));
            }

            if let Some(call) = bound.guard.call {
                conditions.push(roles[call].eq(u64::from(Role::Call.code())));
            }

            for row in &bound.guard.rows {
                let terms = row
                    .iter()
                    .zip(&deltas)
                    .filter(|(c, _)| **c != 0)
                    .map(|(coefficient, delta)| {
                        let coefficient =
                            Int::from_str(&coefficient.to_string()).map_err(|()| {
                                SolverError::InvalidCoefficient {
                                    value: *coefficient,
                                }
                            })?;
                        Ok(coefficient * delta)
                    })
                    .collect::<Result<Vec<_>, SolverError>>()?;

                conditions.push(Int::add(&terms).le(0));
            }

            solver.assert(
                Bool::and(&conditions)
                    .implies(dimensions[bound.sort].ge(Int::from_u64(bound.minimum as u64))),
            );
        }

        solver.assert(Int::add(&dimensions).le(Int::from_u64(problem.rank_limit as u64)));

        for excluded in problem.excluded {
            let mismatch: Vec<_> = roles
                .iter()
                .zip(excluded)
                .map(|(role, &value)| role.eq(u64::from(value.code())).not())
                .collect();
            solver.assert(Bool::or(&mismatch));
        }

        match solver.check() {
            SatResult::Unsat => Ok(SolveOutcome::Unsat),
            SatResult::Unknown => Ok(SolveOutcome::Unknown(
                solver
                    .get_reason_unknown()
                    .unwrap_or_else(|| "z3_unknown".into()),
            )),
            SatResult::Sat => {
                let model = solver
                    .get_model()
                    .ok_or_else(|| SolverError::MissingModel)?;
                let assignment = roles
                    .iter()
                    .enumerate()
                    .map(|(symbol, role)| {
                        model
                            .eval(role, true)
                            .and_then(|value| value.as_u64())
                            .and_then(Role::from_code)
                            .ok_or_else(|| SolverError::InvalidAssignment { symbol })
                    })
                    .collect::<Result<Vec<_>, _>>()?;

                Ok(SolveOutcome::Sat(assignment))
            }
        }
    }
}

#[cfg(test)]
#[path = "z3_test.rs"]
mod tests;
