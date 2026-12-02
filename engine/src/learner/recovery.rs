//! Alternate structural learning and anchor discovery under the shared budgets.

use super::{Admission, SearchController, Shared, charge, coverage, structural, total};
use crate::run_error::{RunError, StopReason};
use crate::{algebra::Hyp, tree::Result};

#[derive(Default)]
pub(super) struct Recovery {
    anchors: Vec<Vec<usize>>,
    coverage_mq: usize,
    tried: bool,
    recovery_mq: usize,
    trigger_mq: Option<usize>,
    reason: String,
}

impl Recovery {
    pub(super) fn discover(
        &mut self,
        rt: &Shared<'_>,
        alphabet: usize,
        first: &[usize],
    ) -> Result<()> {
        let r = rt.borrow();
        let start = r.stats.mq;
        let allowance = (r.limits.mq.saturating_sub(start) / 6).min(150_000);
        let end = r.start.elapsed() + (r.limits.wall.saturating_sub(r.start.elapsed())) / 8;
        let word_limit = r.limits.word;

        drop(r);

        let result = coverage::acquire(alphabet, first, allowance, word_limit, |w| {
            if rt.borrow().start.elapsed() >= end {
                return Err(RunError::Stopped(StopReason::CoverageSlice));
            }

            charge(rt)?;
            rt.borrow_mut().raw(w)
        });

        self.coverage_mq = rt.borrow().stats.mq - start;

        if let Ok(evidence) = &result {
            self.anchors = evidence.anchors.clone();
        }

        if self.anchors.is_empty() {
            self.anchors.push(first.to_vec());
        }

        result.map(|_| ())
    }

    pub(super) fn needs_alternate(&self, rt: &Shared<'_>) -> bool {
        if self.tried {
            return false;
        }

        let r = rt.borrow();

        // 32 is the last full doubling band before the u64 basis cap of 63.
        // A genuine refutation here puts an entire near-cap refit at risk.
        r.slots.iter().any(|s| {
            s.revision > 0
                && s.published.is_none()
                && s.stop.is_none()
                && !s.disabled
                && total(&s.xs).next_power_of_two() >= 32
        }) && r.slots.iter().all(|s| s.published.is_none())
    }

    pub(super) fn try_alternate(
        &mut self,
        rt: &Shared<'_>,
        alphabet: usize,
        seeds: &[Vec<usize>],
    ) -> Result<Option<Hyp>> {
        self.tried = true;

        let start = rt.borrow().stats.mq;

        self.trigger_mq = Some(start);

        let anchors = if seeds.is_empty() {
            &self.anchors[..]
        } else {
            seeds
        };

        let result = structural::recover(rt, alphabet, anchors);

        self.recovery_mq = rt.borrow().stats.mq - start;

        match result {
            Ok((h, reason)) => {
                self.reason = reason;

                if let Some(h) = &h {
                    let r = rt.borrow();

                    if r.limits.hybrid_trace {
                        eprintln!(
                            "RECOVERY\t{}",
                            serde_json::json!({
                                "event": "global_publication",
                                "rank": h.n,
                                "work": r.trace_work(),
                            })
                        );
                    }
                }

                Ok(h)
            }
            Err(e)
                if matches!(
                    e,
                    RunError::Stopped(StopReason::StructuralSlice)
                        | RunError::Stopped(StopReason::WordLimit)
                        | RunError::Stopped(StopReason::HeightLimit)
                        | RunError::Stopped(StopReason::RankLimit)
                ) =>
            {
                self.reason = e.to_string();
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    pub(super) fn json(
        &self,
        directed: &SearchController,
        admission: &Admission,
    ) -> serde_json::Value {
        serde_json::json!({
            "generator": "recovery-dsc-v1",
            "coverage_mq": self.coverage_mq,
            "coverage_anchors": self.anchors.len(),
            "structural_attempt": self.tried,
            "trigger_mq": self.trigger_mq,
            "structural_mq": self.recovery_mq,
            "structural_stop": self.reason,
            "admission": admission.diagnostics(),
            "search": directed.json(),
        })
    }

    pub(super) fn anchors(&self) -> &[Vec<usize>] {
        &self.anchors
    }

    pub(super) fn tried(&self) -> bool {
        self.tried
    }
}
