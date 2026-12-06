//! Validated learning outcome, paid evidence and optional acquisition diagnostics.

use crate::{
    Error, LearningStats, RankCertificate, SeedReport, SlotSummary, SolverMetrics, session::run,
};
use inference::tree::TermId;
use model::{ModelOperation, TreeAutomaton, VpaHypothesis};
use std::{collections::BTreeMap, rc::Rc, time::Instant};

enum ModelState<A: TreeAutomaton> {
    Available(Rc<VpaHypothesis<A>>),
    Absent,
    Invalid(Error),
}

/// A practical bounded outcome, with complete work telemetry.
///
/// The paid transcript is the actual raw membership cache, including epsilon,
/// seed labels, and labels obtained just before a late deadline. It is not a
/// held-out evaluation corpus. Budget stops and models never mean Equivalent.
/// A model validation error yields no model and preserves the learning outcome;
/// this is a NoModel result, never an equivalence conclusion.
#[must_use = "inspect the stop reason, model validation error, transcript"]
pub struct LearningResult<A: TreeAutomaton> {
    model: ModelState<A>,
    validation_us: u128,
    report: run::RunReport,
}

impl<A: TreeAutomaton> LearningResult<A> {
    pub(crate) fn from_run(alphabet_size: usize, outcome: run::Outcome<A>) -> Self {
        let run::Outcome { hyp, report } = outcome;
        let validation_started = Instant::now();

        let validated = (|| {
            let model = hyp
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
                for (word, &label) in &report.raw {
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

        let model = match validated {
            Ok(Some(model)) => ModelState::Available(model),
            Ok(None) => ModelState::Absent,
            Err(error) => ModelState::Invalid(error),
        };

        Self {
            model,
            validation_us,
            report,
        }
    }

    /// A model checked against every paid transcript entry, if one survived.
    pub fn model(&self) -> Option<&VpaHypothesis<A>> {
        match &self.model {
            ModelState::Available(model) => Some(model.as_ref()),
            ModelState::Absent | ModelState::Invalid(_) => None,
        }
    }

    /// Why an internal model was withheld, preserving diagnostics and transcript.
    /// An error means NoModel; it does not mean Equivalent or reject the language.
    pub fn model_validation_error(&self) -> Option<&Error> {
        match &self.model {
            ModelState::Invalid(error) => Some(error),
            ModelState::Available(_) | ModelState::Absent => None,
        }
    }

    /// Original stop code, including budget, solver and bootstrap failures.
    pub fn stop_reason(&self) -> &crate::Termination {
        &self.report.stop
    }

    /// Complete work counters.
    pub fn stats(&self) -> &LearningStats {
        &self.report.stats
    }

    /// Adapter call count and total time measured by the learner.
    pub fn solver_metrics(&self) -> &SolverMetrics {
        &self.report.solver
    }

    /// Optional-seed report, including empty-list fallback.
    pub fn seed_report(&self) -> &SeedReport {
        &self.report.seeds
    }

    /// Actual paid labels, ordered lexicographically by compact word indices.
    pub fn transcript(&self) -> &BTreeMap<Vec<usize>, bool> {
        &self.report.raw
    }

    /// Positive observations in physical MQ order, paired with the MQ number.
    pub fn positive_observations(&self) -> &[(usize, Vec<usize>)] {
        &self.report.positives
    }

    /// Learning elapsed microseconds before model-publication validation.
    pub fn elapsed_micros(&self) -> u128 {
        self.report.elapsed_us
    }

    /// Additional public validation time in microseconds, including model shape
    /// checks and replay of the full paid transcript. This performs no new MQ
    /// and is separate from `elapsed_micros`.
    pub fn validation_micros(&self) -> u128 {
        self.validation_us
    }

    /// Number of retained arena nodes at stop.
    pub fn nodes(&self) -> usize {
        self.report.nodes
    }

    /// Completed search level; not an equivalence certificate.
    pub fn level(&self) -> usize {
        self.report.level
    }

    /// Retained rank clauses and certificates.
    pub fn rank_certificates(&self) -> &[RankCertificate] {
        &self.report.clauses
    }

    /// Original certificate arena node identifiers, operations and children.
    pub fn certificate_nodes(&self) -> &[(TermId, ModelOperation, Vec<TermId>)] {
        &self.report.certificate_nodes
    }

    /// Final state of each worker slot, in stable slot order.
    pub fn slots(&self) -> &[SlotSummary] {
        &self.report.slots
    }

    /// Each branch's current rank ceiling (`Branch.d`) and optional stop reason.
    pub fn branch_summary(&self) -> &[(usize, Option<crate::Termination>)] {
        &self.report.branch_summary
    }

    /// Original well-matched certificate flags, in retained certificate order.
    pub fn well_matched_certificates(&self) -> &[bool] {
        &self.report.wm_certificates
    }

    /// Optional acquisition diagnostics, with ordinary automatic memory ownership.
    pub fn acquisition_report(&self) -> Option<String> {
        self.report.acq.as_ref().map(|report| report.json())
    }
}

#[cfg(test)]
#[path = "result_test.rs"]
mod tests;
