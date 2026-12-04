//! Alternate structural learning and anchor discovery under the shared budgets.

use crate::{
    session::admission::Admission,
    session::search_control::SearchController,
    session::{Shared, charge},
};
use inference::Limit as InferenceLimit;
use kernel::Kernel;

use crate::run_error::{RunError, RunResult, StopReason};
use crate::session::structural;
use inference::RecoveryAdapter;
use inference::hypothesis::TreeHypothesis;
use model::TreeAutomaton;
use search::anchor_search;

const COVERAGE_MQ_DIVISOR: usize = 6;
const COVERAGE_MQ_CAP: usize = 150_000;
const COVERAGE_TIME_DIVISOR: u32 = 8;

const REFIT_TRIGGER_RANK: usize = 32;

pub(super) struct Recovery<'k, K: Kernel, A: TreeAutomaton> {
    adapter: Option<RecoveryAdapter<'k, K, A>>,
    local_search: Box<dyn crate::LocalSearchPolicy + 'k>,
    anchors: Vec<Vec<usize>>,
    coverage_mq: usize,
    tried: bool,
    recovery_mq: usize,
    trigger_mq: Option<usize>,
    reason: String,
}

impl<'k, K: Kernel, A: TreeAutomaton + 'k> Recovery<'k, K, A> {
    pub(super) fn new(
        adapter: Option<RecoveryAdapter<'k, K, A>>,
        local_search: Box<dyn crate::LocalSearchPolicy + 'k>,
    ) -> Self {
        Self {
            adapter,
            local_search,
            anchors: Vec::new(),
            coverage_mq: 0,
            tried: false,
            recovery_mq: 0,
            trigger_mq: None,
            reason: String::new(),
        }
    }

    pub(super) fn discover(
        &mut self,
        rt: &Shared<'_, 'k, K, A>,
        alphabet: usize,
        first: &[usize],
    ) -> RunResult<()> {
        let r = rt.borrow();
        let start = r.stats.mq;
        let allowance =
            (r.limits.mq.saturating_sub(start) / COVERAGE_MQ_DIVISOR).min(COVERAGE_MQ_CAP);
        let end = r.start.elapsed()
            + (r.limits.wall.saturating_sub(r.start.elapsed())) / COVERAGE_TIME_DIVISOR;
        let word_limit = r.limits.word;

        drop(r);

        let result = anchor_search::acquire(alphabet, first, allowance, word_limit, |w| {
            if rt.borrow().start.elapsed() >= end {
                return Err(RunError::Stopped(StopReason::CoverageSlice).into());
            }

            charge(rt)?;
            rt.borrow_mut()
                .observe(w)
                .and_then(|observation| observation.finish())
                .map_err(search::Error::from)
        });

        self.coverage_mq = rt.borrow().stats.mq - start;

        if let Ok(evidence) = &result {
            self.anchors = evidence.anchors.clone();
        }

        if self.anchors.is_empty() {
            self.anchors.push(first.to_vec());
        }

        result.map(|_| ()).map_err(RunError::from)
    }

    pub(super) fn needs_alternate(&self, rt: &Shared<'_, 'k, K, A>) -> bool {
        if self.tried || self.adapter.is_none() {
            return false;
        }

        let r = rt.borrow();

        r.slots.iter().any(|s| {
            s.revision > 0
                && s.published.is_none()
                && s.stop.is_none()
                && !s.disabled
                && s.basis.rank().next_power_of_two() >= REFIT_TRIGGER_RANK
        }) && r.slots.iter().all(|s| s.published.is_none())
    }

    pub(super) fn try_alternate(
        &mut self,
        rt: &Shared<'_, 'k, K, A>,
        alphabet: usize,
        seeds: &[Vec<usize>],
    ) -> RunResult<Option<TreeHypothesis<A>>> {
        let Some(adapter) = self.adapter else {
            return Ok(None);
        };

        self.tried = true;

        let start = rt.borrow().stats.mq;

        self.trigger_mq = Some(start);

        let anchors = if seeds.is_empty() {
            &self.anchors[..]
        } else {
            seeds
        };

        let result = structural::recover(rt, alphabet, anchors, self.local_search.as_mut());

        self.recovery_mq = rt.borrow().stats.mq - start;

        match result {
            Ok((h, reason)) => {
                self.reason = reason;

                if let Some(h) = &h {
                    let r = rt.borrow();

                    tracing::debug!(
                        event = "global_publication",
                        rank = h.rank(),
                        mq = r.stats.mq,
                        elapsed_us = r.start.elapsed().as_micros(),
                        "Recovery model published"
                    );
                }

                Ok(h.map(adapter))
            }
            Err(e)
                if matches!(
                    e,
                    RunError::Stopped(
                        StopReason::StructuralSlice
                            | StopReason::Inference(
                                InferenceLimit::WordLimit
                                    | InferenceLimit::HeightLimit
                                    | InferenceLimit::RankLimit
                            )
                    )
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
        directed: &SearchController<A>,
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
