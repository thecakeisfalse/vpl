//! Validate optional seed proposals and journal their actual membership labels.

use super::{Shared, charge};
use crate::run_error::{RunError, StopReason};
use crate::tree::Result;

/// Initial words are proposals, never trusted labels or a visibility partition.
#[derive(Debug, Default, serde::Serialize)]
pub struct SeedReport {
    pub supplied_words: usize,
    pub(super) context_search: Option<serde_json::Value>,
    pub shape_checked_words: usize,
    pub label_checked_words: usize,
    pub positive_seed_words: usize,
    pub fresh_seed_mq: usize,
    pub cached_seed_labels: usize,
    pub bootstrap_mq: usize,
    pub bootstrap_us: u128,
    pub failure_index: Option<usize>,
    pub failure: Option<RunError>,
    pub empty_list_fallback: bool,
}

impl SeedReport {
    pub fn json(&self) -> String {
        // Only integers, strings, options and valid JSON Values are serialized
        // into a String, so there is no unsupported value or external writer.
        serde_json::to_string(self).expect("seed report fields are serializable")
    }
}

pub(super) fn seed_bootstrap(
    rt: &Shared<'_>,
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

            for chunk in word.chunks(256) {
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
        rt.borrow_mut().raw(&[])?;

        for (index, word) in seeds.iter().enumerate() {
            report.failure_index = Some(index);
            charge(rt)?;

            let (before_mq, before_hits) = {
                let r = rt.borrow();
                (r.stats.mq, r.stats.hits)
            };

            let answer = rt.borrow_mut().raw(word);

            {
                let r = rt.borrow();

                report.fresh_seed_mq += r.stats.mq - before_mq;
                report.cached_seed_labels += r.stats.hits - before_hits;

                // A late deadline may occur after a paid label was cached.
                if let Some(&actual) = r.raw.get(word) {
                    report.label_checked_words += 1;
                    report.positive_seed_words += usize::from(actual);
                }
            }

            match answer {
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
