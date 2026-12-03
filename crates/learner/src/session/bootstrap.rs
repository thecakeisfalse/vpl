//! Validate optional seed proposals and journal their actual membership labels.

use crate::run_error::Result;
use crate::run_error::{RunError, StopReason};
use crate::session::{Shared, charge};
use kernel::Kernel;

// Charge/check between bounded slices of externally supplied seed data.
const SEED_VALIDATION_CHUNK: usize = 256;

/// Initial words are proposals, never trusted labels or a visibility partition.
#[derive(Debug, Default, serde::Serialize)]
pub struct SeedReport {
    /// Number of seed proposals supplied by the caller.
    pub supplied_words: usize,
    pub(crate) context_search: Option<serde_json::Value>,
    /// Seeds checked against alphabet and length restrictions.
    pub shape_checked_words: usize,
    /// Seeds whose actual membership label has been obtained.
    pub label_checked_words: usize,
    /// Seed proposals verified as positive.
    pub positive_seed_words: usize,
    /// Fresh physical membership calls used to verify seeds.
    pub fresh_seed_mq: usize,
    /// Seed labels reused from the paid journal.
    pub cached_seed_labels: usize,
    /// Fresh membership calls used to obtain the initial positive word.
    pub bootstrap_mq: usize,
    /// Accounting for the selected cold-search policy.
    pub search: Option<crate::ExplorationStats>,
    /// Elapsed bootstrap time, in microseconds.
    pub bootstrap_us: u128,
    /// Position of a failing seed proposal, when applicable.
    pub failure_index: Option<usize>,
    /// Cause of seed validation or cold-search failure.
    pub failure: Option<RunError>,
    /// Whether no seed proposals were supplied and cold search was used.
    pub empty_list_fallback: bool,
}

impl SeedReport {
    /// Serialize verified-seed and bootstrap diagnostics.
    pub fn json(&self) -> String {
        // Only integers, strings, options and valid JSON Values are serialized
        // into a String, so there is no unsupported value or external writer.
        serde_json::to_string(self).expect("seed report fields are serializable")
    }
}

pub(crate) fn seed_bootstrap<'k, K: Kernel>(
    rt: &Shared<'_, 'k, K>,
    alphabet: usize,
    seeds: &[Vec<usize>],
    report: &mut SeedReport,
) -> Result<Vec<usize>> {
    let result: Result<Vec<usize>> = (|| {
        // Validate shape before any oracle call, with bounded chunks and paid polls.
        for (index, word) in seeds.iter().enumerate() {
            report.failure_index = Some(index);
            charge(rt)?;

            if word.len() > rt.borrow().limits.word {
                return Err(RunError::Stopped(StopReason::SeedWordLimit));
            }

            for chunk in word.chunks(SEED_VALIDATION_CHUNK) {
                charge(rt)?;

                if chunk.iter().any(|&symbol| symbol >= alphabet) {
                    return Err(RunError::SeedSymbolOutOfAlphabet);
                }
            }

            report.shape_checked_words += 1;
        }

        report.failure_index = None;

        // Query epsilon before the seeds. Its label
        // need not be True and this physical MQ is part of the same global budget.
        charge(rt)?;
        rt.borrow_mut().observe(&[])?.finish()?;

        for (index, word) in seeds.iter().enumerate() {
            report.failure_index = Some(index);
            charge(rt)?;

            let observation = rt.borrow_mut().observe(word)?;

            report.fresh_seed_mq += usize::from(observation.fresh);
            report.cached_seed_labels += usize::from(!observation.fresh);
            report.label_checked_words += 1;
            report.positive_seed_words += usize::from(observation.label);

            match observation.finish() {
                Ok(true) => (),
                Ok(false) => return Err(RunError::SeedRejected),
                Err(error) => return Err(error),
            }
        }

        report.failure_index = None;
        Ok(seeds[0].clone())
    })();

    {
        let r = rt.borrow();
        report.bootstrap_mq = r.stats.mq;
        report.bootstrap_us = r.start.elapsed().as_micros();
    }

    if let Err(ref error) = result {
        report.failure = Some(error.clone());
    }

    result
}

/// Run an injected cold-search policy until an actual positive or a typed stop.
pub(crate) fn search_bootstrap<'k, K: Kernel>(
    rt: &Shared<'_, 'k, K>,
    alphabet: usize,
    provider: Box<dyn crate::Explorer<'k, K> + 'k>,
    report: &mut SeedReport,
) -> Result<Vec<usize>> {
    let mut controller =
        crate::session::search_control::ExplorationController::new(provider, alphabet, None, rt);
    let result: Result<Vec<usize>> = (|| {
        loop {
            let active = controller
                .availability()
                .map_err(|error| RunError::Bootstrap {
                    source: std::sync::Arc::new(error),
                })?;

            if !active {
                return Err(if alphabet == 0 {
                    StopReason::FiniteEmptyAlphabet
                } else {
                    StopReason::BootstrapExhausted
                }
                .into());
            }

            charge(rt)?;
            controller.poll(rt)?;

            if let Some((_, word)) = rt.borrow().positives.first() {
                return Ok(word.clone());
            }
        }
    })();
    let runtime = rt.borrow();

    report.search = Some(controller.report());
    report.bootstrap_mq = runtime.stats.mq;
    report.bootstrap_us = runtime.start.elapsed().as_micros();

    if let Err(error) = &result {
        report.failure = Some(error.clone());
    }

    result
}
