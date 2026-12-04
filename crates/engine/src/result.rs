//! Validated learning outcome, paid evidence and optional acquisition diagnostics.

use crate::run_error::RunError;
use crate::{Error, LearningStats, RankCertificate, SeedReport, SolverMetrics, session::run};
use inference::tree::TermId;
use kernel::Role;
use model::{ModelOperation, TreeAutomaton, VpaHypothesis};
use std::result::Result;
use std::{collections::BTreeMap, rc::Rc, time::Instant};

/// A practical bounded outcome, with complete work telemetry.
///
/// The paid transcript is the actual raw membership cache, including epsilon,
/// seed labels, and labels obtained just before a late deadline. It is not a
/// held-out evaluation corpus. Budget stops and models never mean Equivalent.
/// A model validation error yields no model and preserves the learning outcome;
/// this is a NoModel result, never an equivalence conclusion.
#[must_use = "inspect the stop reason, model validation error, transcript"]
pub struct LearningResult<A: TreeAutomaton> {
    model: Option<Rc<VpaHypothesis<A>>>,
    model_validation_error: Option<Error>,
    validation_us: u128,
    outcome: run::Outcome<A>,
    seeds: SeedReport,
}

impl<A: TreeAutomaton> LearningResult<A> {
    pub(crate) fn from_run(alphabet_size: usize, mut seeded: run::SeededOutcome<A>) -> Self {
        let validation_started = Instant::now();

        let validated = (|| {
            let model = seeded
                .outcome
                .hyp
                .take()
                .map(|hyp| {
                    if hyp.model().alphabet_size() != alphabet_size {
                        return Err(Error::InvalidModel {
                            reason: "model alphabet differs from learner alphabet",
                        });
                    }

                    Ok(hyp.into_model())
                })
                .transpose()?;

            if let Some(model) = &model {
                for (word, &label) in &seeded.outcome.raw {
                    if model.accepts_indices(word).map_err(Error::Model)? != label {
                        return Err(Error::InvalidModel {
                            reason: "model disagrees with paid transcript",
                        });
                    }
                }
            }

            Ok(model)
        })();

        let validation_us = validation_started.elapsed().as_micros();

        let (model, model_validation_error) = match validated {
            Ok(model) => (model, None),
            Err(error) => (None, Some(error)),
        };

        Self {
            model,
            model_validation_error,
            validation_us,
            outcome: seeded.outcome,
            seeds: seeded.seeds,
        }
    }

    /// A model checked against every paid transcript entry, if one survived.
    pub fn model(&self) -> Option<&VpaHypothesis<A>> {
        self.model.as_deref()
    }

    /// Why an internal model was withheld, preserving diagnostics and transcript.
    /// An error means NoModel; it does not mean Equivalent or reject the language.
    pub fn model_validation_error(&self) -> Option<&Error> {
        self.model_validation_error.as_ref()
    }

    /// Original stop code, including budget, solver and bootstrap failures.
    pub fn stop_reason(&self) -> &crate::Termination {
        &self.outcome.stop
    }

    /// Complete work counters.
    pub fn stats(&self) -> &LearningStats {
        &self.outcome.stats
    }

    /// Adapter call count and total time measured by the learner.
    pub fn solver_metrics(&self) -> &SolverMetrics {
        &self.outcome.solver
    }

    /// Optional-seed report, including empty-list fallback.
    pub fn seed_report(&self) -> &SeedReport {
        &self.seeds
    }

    /// JSON for the seed, recovery and context diagnostics.
    pub fn seed_report_json(&self) -> String {
        self.seeds.json()
    }

    /// Actual paid labels, ordered lexicographically by compact word indices.
    pub fn transcript(&self) -> &BTreeMap<Vec<usize>, bool> {
        &self.outcome.raw
    }

    /// Positive observations in physical MQ order, paired with the MQ number.
    pub fn positive_observations(&self) -> &[(usize, Vec<usize>)] {
        &self.outcome.positives
    }

    /// Learning elapsed microseconds before model-publication validation.
    pub fn elapsed_micros(&self) -> u128 {
        self.outcome.elapsed_us
    }

    /// Additional public validation time in microseconds, including model shape
    /// checks and replay of the full paid transcript. This performs no new MQ
    /// and is separate from `elapsed_micros`.
    pub fn validation_micros(&self) -> u128 {
        self.validation_us
    }

    /// Number of retained arena nodes at stop.
    pub fn nodes(&self) -> usize {
        self.outcome.nodes
    }

    /// Completed search level; not an equivalence certificate.
    pub fn level(&self) -> usize {
        self.outcome.level
    }

    /// Retained rank clauses and certificates.
    pub fn rank_certificates(&self) -> &[RankCertificate] {
        &self.outcome.clauses
    }

    /// Original certificate arena node identifiers, operations and children.
    pub fn certificate_nodes(&self) -> &[(TermId, ModelOperation, Vec<TermId>)] {
        &self.outcome.certificate_nodes
    }

    /// Each worker's visibility roles, rank and optional stop reason.
    pub fn slot_summary(&self) -> &[(Vec<Role>, usize, Option<crate::Termination>)] {
        &self.outcome.slot_summary
    }

    /// Each worker's component dimensions, in slot order.
    pub fn slot_dimensions(&self) -> &[Vec<usize>] {
        &self.outcome.slot_dimensions
    }

    /// Each worker's branch identifier, in slot order.
    pub fn slot_branches(&self) -> &[usize] {
        &self.outcome.slot_branches
    }

    /// Each worker's conditional well-matched mode, in slot order.
    pub fn slot_well_matched(&self) -> &[bool] {
        &self.outcome.slot_wm
    }

    /// Each branch's current rank ceiling (`Branch.d`) and optional stop reason.
    pub fn branch_summary(&self) -> &[(usize, Option<crate::Termination>)] {
        &self.outcome.branch_summary
    }

    /// Original well-matched certificate flags, in retained certificate order.
    pub fn well_matched_certificates(&self) -> &[bool] {
        &self.outcome.wm_certificates
    }

    /// Optional acquisition diagnostics, with ordinary automatic memory ownership.
    pub fn acquisition_report(&self) -> Result<Option<String>, RunError> {
        self.outcome
            .acq
            .as_ref()
            .map(|source| source.json())
            .transpose()
    }
}

#[cfg(test)]
#[path = "result_test.rs"]
mod tests;
