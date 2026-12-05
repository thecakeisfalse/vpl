//! Acquisition adapter over the shared paid journal. All storage uses ordinary Vec.

use crate::run_error::{RunError, RunResult};
use crate::session::Shared;
use kernel::Kernel;
use model::TreeAutomaton;
use search::acq::Acquisition;
use std::{sync::Arc, time::Instant};

const QUANTUM: usize = 128;
const MQ_ALLOWANCE_DIVISOR: usize = 8;

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
struct SourceStats {
    rounds: usize,
    steps: usize,
    raw_calls: usize,
    cache_successes: usize,
    fresh_mq: usize,
    fresh_true: usize,
    withdrawals: usize,
    raw_us: u128,
    total_us: u128,
}

pub(crate) struct AdaptiveSource {
    actor: Acquisition,
    observed: usize,
    allowance: usize,
    stopped: Option<&'static str>,
    stats: SourceStats,
}

#[derive(serde::Serialize)]
pub(crate) struct AcquisitionReport {
    method: &'static str,
    stats: SourceStats,
    generator: search::acq::Stats,
    processed_positives: usize,
    allowance: usize,
    stopped: &'static str,
    pending_word: Option<Vec<usize>>,
}

impl AcquisitionReport {
    pub(crate) fn json(&self) -> String {
        serde_json::to_string(self)
            .expect("acquisition report contains only serializable scalar and sequence data")
    }
}

fn acquisition_error(error: search::acq::Error) -> RunError {
    let source: Arc<dyn std::error::Error + Send + Sync> = Arc::new(error);

    RunError::Acquisition(source.into())
}

impl AdaptiveSource {
    pub(crate) fn new<K: Kernel, A: TreeAutomaton>(
        alphabet: usize,
        rt: &Shared<'_, '_, K, A>,
    ) -> Self {
        let runtime = rt.borrow();

        Self {
            actor: Acquisition::new(alphabet, runtime.limits.word),
            observed: 0,
            allowance: runtime.limits.mq / MQ_ALLOWANCE_DIVISOR,
            stopped: None,
            stats: SourceStats::default(),
        }
    }

    pub(crate) fn round<K: Kernel, A: TreeAutomaton>(
        &mut self,
        rt: &Shared<'_, '_, K, A>,
    ) -> RunResult<()> {
        let begin = Instant::now();

        self.stats.rounds += 1;

        let result = (|| {
            for _ in 0..QUANTUM {
                if self.stopped.is_some() {
                    break;
                }

                rt.borrow().check()?;
                self.stats.steps += 1;

                {
                    let runtime = rt.borrow();

                    if let Some((mq, word)) = runtime.positives.get(self.observed) {
                        self.actor.ingest(word, *mq).map_err(acquisition_error)?;
                        self.observed += 1;
                        continue;
                    }
                }

                let Some((id, word)) = self.actor.propose().map_err(acquisition_error)? else {
                    break;
                };
                let mut runtime = rt.borrow_mut();
                let cached = runtime.raw.contains_key(word);

                if runtime.active_branch.is_some() {
                    return Err(RunError::Invariant {
                        operation: "adaptive query during core worker poll",
                    });
                }

                if !cached && self.stats.fresh_mq >= self.allowance {
                    self.stopped = Some("source_fresh_allowance");
                    break;
                }

                let before = runtime.stats.mq;
                let started = Instant::now();
                let observation = runtime.observe(word);

                self.stats.raw_calls += 1;
                self.stats.raw_us += started.elapsed().as_micros();

                tracing::trace!(event = "acq_raw", ?id, ?word, cached,
                    mq_before = before, mq_after = runtime.stats.mq,
                    actual = ?observation.as_ref().ok().map(|receipt| receipt.label),
                    "Acquisition proposal dispatched");

                let receipt = observation?;
                let fresh = receipt.fresh;

                self.stats.cache_successes += usize::from(!fresh);
                self.stats.fresh_mq += usize::from(fresh);
                self.stats.fresh_true += usize::from(receipt.label && fresh);
                self.stats.withdrawals += receipt.withdrawals;

                self.actor.commit(id).map_err(acquisition_error)?;
                receipt.finish()?;

                if fresh {
                    break;
                }
            }

            Ok(())
        })();

        self.stats.total_us += begin.elapsed().as_micros();

        if result.is_err() {
            self.stopped = Some("query_stopped");
        }

        result
    }

    pub(crate) fn into_report(self) -> AcquisitionReport {
        AcquisitionReport {
            method: "adaptive",
            stats: self.stats,
            generator: self.actor.stats(),
            processed_positives: self.observed,
            allowance: self.allowance,
            stopped: self.stopped.unwrap_or("trajectory_stopped"),
            pending_word: self.actor.pending_word().map(<[usize]>::to_vec),
        }
    }
}

#[cfg(test)]
#[path = "acquisition_test.rs"]
mod tests;
