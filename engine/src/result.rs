//! Validated learning outcome, paid evidence and explicit acquisition cleanup.

use crate::run_error::RunError;
use crate::{
    Error, LearningStats, Model, ModelOperation, RankCertificate, SeedReport, SolverMetrics,
    learner,
};
use kernel::Role;
use std::{collections::BTreeMap, time::Instant};

/// A practical bounded outcome, with complete work telemetry.
///
/// The paid transcript is the actual raw membership cache, including epsilon,
/// seed labels, and labels obtained just before a late deadline. It is not a
/// held-out evaluation corpus. Budget stops and models never mean Equivalent.
/// A model validation error yields no model and preserves the learning outcome;
/// this is a NoModel result, never an equivalence conclusion.
#[must_use = "inspect the stop reason, model validation error, transcript and optional acquisition cleanup debt"]
pub struct LearningResult {
    model: Option<Model>,
    model_validation_error: Option<Error>,
    validation_us: u128,
    outcome: learner::Outcome,
    seeds: SeedReport,
    acq_debt: bool,
    acq_caller_lease: usize,
}

impl LearningResult {
    pub(crate) fn from_engine(alphabet_size: usize, mut seeded: learner::SeededOutcome) -> Self {
        let validation_started = Instant::now();

        let validated = (|| {
            let model = seeded
                .outcome
                .hyp
                .take()
                .map(|hyp| Model::checked(hyp, alphabet_size))
                .transpose()?;

            if let Some(model) = &model {
                for (word, &label) in &seeded.outcome.raw {
                    if model.accepts_indices(word)? != label {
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

        let acq_debt = seeded.outcome.acq.is_some();

        Self {
            model,
            model_validation_error,
            validation_us,
            outcome: seeded.outcome,
            seeds: seeded.seeds,
            acq_debt,
            acq_caller_lease: 0,
        }
    }

    /// A model checked against every paid transcript entry, if one survived.
    pub fn model(&self) -> Option<&Model> {
        self.model.as_ref()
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

    /// Adapter call count and total time measured by Engine.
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
    pub fn certificate_nodes(&self) -> &[(usize, ModelOperation, Vec<usize>)] {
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

    /// Whether the explicitly enabled experimental acquisition arm still has
    /// cleanup/report debt. Always false under the default recovery policy.
    /// No implicit cleanup runs in `Drop`; call `finish_acq` explicitly.
    pub fn acq_cleanup_pending(&self) -> bool {
        self.acq_debt
    }

    /// Perform bounded optional-arm cleanup and preserve before/after reports.
    ///
    /// Uses only already-paid positives, never another oracle call. One call
    /// offers `cleanup_work` cleanup units plus at most four report-retirement
    /// units and one caller-lease-release unit. Check `cleanup_pending` on the
    /// returned report; a partial result may require another explicit call.
    /// Returned JSON strings become caller-owned and are outside private
    /// memory envelope. Errors remain diagnostics and do not erase the source.
    pub fn finish_acq(&mut self, cleanup_work: u64) -> Option<AcquisitionReport> {
        use crate::acq_protocol::Fuel;

        let source = self.outcome.acq.as_mut()?;

        let mut report = AcquisitionReport {
            cleanup_granted: cleanup_work,
            cleanup_used: 0,
            report_retirement_granted: 0,
            report_retirement_used: 0,
            before_retirement_json: None,
            after_retirement_json: None,
            errors: Vec::new(),
            cleanup_pending: true,
        };

        // A failed previous release keeps its actual lease, never a fresh one.
        if self.acq_caller_lease != 0 {
            let mut fuel = Fuel::new(1);

            match source.release_caller(self.acq_caller_lease, &mut fuel) {
                Ok(true) => self.acq_caller_lease = 0,
                Ok(false) => report.errors.push(RunError::Invariant {
                    operation: "caller release incomplete",
                }),
                Err(error) => report.errors.push(error),
            }

            if self.acq_caller_lease != 0 {
                return Some(report);
            }
        }

        let mut fuel = Fuel::new(cleanup_work);

        if let Err(error) = source.continue_cleanup(&self.outcome.positives, &mut fuel) {
            report.errors.push(error);
        }

        report.cleanup_used = fuel.used();

        let reservation = source
            .json_bound()
            .and_then(|bound| {
                bound
                    .checked_mul(6)
                    .and_then(|bytes| bytes.checked_add(8192))
                    .ok_or_else(|| RunError::CallerReportOverflow)
            })
            .and_then(|bytes| source.reserve_caller(bytes).map(|_| bytes));

        let bytes = match reservation {
            Ok(bytes) => bytes,
            Err(error) => {
                report.errors.push(error);
                return Some(report);
            }
        };

        self.acq_caller_lease = bytes;

        match source.json() {
            Ok(json) => report.before_retirement_json = Some(json),
            Err(error) => report.errors.push(error),
        }

        // Preserve unresolved evidence if its paid report could not be obtained.
        if report.before_retirement_json.is_some() {
            for _ in 0..4 {
                let mut one = Fuel::new(1);

                report.report_retirement_granted += 1;

                let result = source.retire_report(&mut one);

                report.report_retirement_used += one.used();

                match result {
                    Ok(true) => break,
                    Ok(false) if one.used() != 0 => (),
                    Ok(false) => break,
                    Err(error) => {
                        report.errors.push(error);
                        break;
                    }
                }
            }
        }

        match source.json() {
            Ok(json) => report.after_retirement_json = Some(json),
            Err(error) => report.errors.push(error),
        }

        // The serialized reports transfer to the public caller at this boundary.
        match source.release_caller(bytes, &mut Fuel::new(1)) {
            Ok(true) => self.acq_caller_lease = 0,
            Ok(false) => report.errors.push(RunError::Invariant {
                operation: "caller release incomplete",
            }),
            Err(error) => report.errors.push(error),
        }

        match source.snapshot() {
            Ok(snapshot) => self.acq_debt = snapshot.cleanup_debt,
            Err(error) => {
                self.acq_debt = true;
                report.errors.push(error);
            }
        }

        self.acq_debt |= self.acq_caller_lease != 0;
        report.cleanup_pending = self.acq_debt;
        Some(report)
    }
}

/// Explicit optional acquisition cleanup result. JSON includes the
/// full snapshot, unresolved evidence, memory ledger and transaction fields.
#[derive(Clone, Debug)]
#[must_use = "check cleanup_pending; incomplete cleanup requires an explicit further call"]
pub struct AcquisitionReport {
    /// Semantic cleanup units offered in this call.
    pub cleanup_granted: u64,
    /// Semantic cleanup units actually consumed.
    pub cleanup_used: u64,
    /// Individual report-retirement units offered (at most four).
    pub report_retirement_granted: u64,
    /// Individual report-retirement units consumed.
    pub report_retirement_used: u64,
    /// Snapshot and unresolved evidence before releasing report storage.
    pub before_retirement_json: Option<String>,
    /// Snapshot after the report-retirement attempt.
    pub after_retirement_json: Option<String>,
    /// Original cleanup/serialization/ledger error codes, without hiding partial data.
    pub errors: Vec<RunError>,
    /// Whether source or caller-lease cleanup debt remains after this call.
    pub cleanup_pending: bool,
}

#[cfg(test)]
#[path = "result_test.rs"]
mod tests;
