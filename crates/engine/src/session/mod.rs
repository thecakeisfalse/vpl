//! Paid observations, budgets and atomic publication invalidation for one run.

use inference::Limit as InferenceLimit;
pub(crate) mod acquisition;
pub(crate) mod admission;
pub(crate) mod bootstrap;
pub(crate) mod population;
pub(crate) mod recovery;
pub(crate) mod run;
pub(crate) mod scheduling;
pub(crate) mod search_control;
pub(crate) mod structural;
pub(crate) mod worker;

use crate::ExplorationStats;
use crate::config::Limits;
use crate::run_error::{RunError, RunResult, StopReason};
use crate::session::population::Portfolio;
use inference::hypothesis::TreeHypothesis;
use inference::tree::{Arena, TermId};
use kernel::{Kernel, Role};
use model::TreeAutomaton;
use std::{
    cell::RefCell,
    collections::BTreeMap,
    future::Future,
    pin::Pin,
    rc::Rc,
    task::{Context, Poll},
    time::{Duration, Instant, SystemTime},
};

const MAX_CLOCK_DRIFT: Duration = Duration::from_secs(1);

pub(super) const GENERAL_BRANCH: usize = 0;
pub(super) const CONDITIONAL_BRANCH: usize = 1;

/// Accounting for paid queries, model refinement and cooperative scheduling.
#[derive(Default, Debug)]
pub struct Stats {
    /// Failure of an optional search adapter; ordinary learning may continue.
    pub search_error: Option<crate::SearchError>,
    /// Failure while creating the optional count-constraint space.
    pub kernel_error: Option<kernel::Error>,
    /// Fresh physical membership calls served during the run.
    pub mq: usize,
    /// Total symbols in fresh membership calls.
    pub symbols: usize,
    /// Charged cooperative controller and worker polls.
    pub polls: usize,
    /// Observation-table cells queried by workers.
    pub observations: usize,
    /// Structural term evaluations requested by workers.
    pub structural: usize,
    /// Membership answers reused from the paid journal.
    pub hits: usize,
    /// Terms emitted by constructor enumeration.
    pub generator: usize,
    /// Candidate model fitting attempts.
    pub fits: usize,
    /// Counterexample-driven changes to worker bases.
    pub refinements: usize,
    /// Published-model comparisons against paid observations.
    pub audits: usize,
    /// Publications withdrawn after an observed disagreement.
    pub withdrawals: usize,
    /// Learning phases entered by the coordinator.
    pub phases: usize,
    /// Largest number of concurrently retained worker tasks.
    pub peak_running: usize,
    /// Role-solver calls made during admission.
    pub admission_solver_calls: usize,
    /// Role assignments admitted from a SAT answer.
    pub solver_admissions: usize,
    /// Workers started from transferred observation bases.
    pub warm_resumes: usize,
    /// Role assignments examined by the count-constraint scans.
    pub kernel_examined: usize,
    /// Positive count rows supplied to the mathematical kernel.
    pub kernel_rows: usize,
    /// Workers disabled by incompatible positive evidence.
    pub conditional_disables: usize,
    /// Fresh membership calls charged to each learning branch.
    pub branch_mq: [usize; 2],
    /// Cooperative polls charged to each learning branch.
    pub branch_polls: [usize; 2],
    /// Observation-table cells charged to each learning branch.
    pub branch_observations: [usize; 2],
    /// Count-space updates as membership-count and rank pairs.
    pub kernel_events: Vec<(usize, usize)>,
    /// Phase ceiling changes as membership-count, branch and ceiling triples.
    pub ceiling_events: Vec<(usize, usize, usize)>,
    /// Worker reservations as membership-count and branch-capacity triples.
    pub reserve_events: Vec<(usize, usize, usize)>,
    /// Rejected worker initialization attempts with their roles and cause.
    pub admission_failures: Vec<(usize, Vec<Role>, RunError)>,
    /// Refinements driven by raw-word disagreements.
    pub native_refinements: usize,
    /// Refinements driven by term disagreements.
    pub structural_refinements: usize,
    /// Terms rejected because their sorts do not fit the active signature.
    pub ill_sorted_terms: usize,
    /// Retained labelled certificate blocks.
    pub guard_blocks: usize,
    /// Linear visibility rows retained in certificate guards.
    pub guard_rows: usize,
    /// Role-bound lookups in the certificate database.
    pub guard_checks: usize,
    /// Role-bound lookups served from the database cache.
    pub guard_cache_hits: usize,
    /// Logical size of retained certificate data for diagnostics.
    pub guard_payload_bytes: usize,
    /// Time spent preparing labelled certificate blocks, in microseconds.
    pub guard_preparation_us: u128,
    /// Time spent reconstructing transferred bases, in microseconds.
    pub transfer_us: u128,
    /// Workers initialized from retained certificate blocks.
    pub transferred_workers: usize,
    /// Observation rows reconstructed during warm initialization.
    pub transferred_rows: usize,
    /// Sum of basis dimensions at worker initialization.
    pub initial_rank_sum: usize,
    /// Checked rank certificates constructed from supplied seeds.
    pub seed_certificates: usize,
    /// Seed certificates unavailable because of a local height limit.
    pub seed_height_failures: usize,
    /// Accounting and diagnostics for the optional run-level explorer.
    pub exploration: ExplorationStats,
}

type MembershipOracle<'a> = dyn FnMut(&[usize]) -> bool + 'a;

pub(super) struct Runtime<'o, 'k, K: Kernel, A: TreeAutomaton + 'k> {
    pub(super) kernel: &'k K,
    pub(super) arena: Arena,
    pub(super) raw: BTreeMap<Vec<usize>, bool>,
    pub(super) oracle: Box<MembershipOracle<'o>>,
    pub(super) limits: Limits,
    pub(super) stats: Stats,
    pub(super) start: Instant,
    pub(super) civil: SystemTime,
    pub(super) slots: Portfolio<A>,
    pub(super) zero: bool,
    pub(super) positives: Vec<(usize, Vec<usize>)>,
    pub(super) active_branch: Option<usize>,
}

pub(super) type Shared<'o, 'k, K, A> = Rc<RefCell<Runtime<'o, 'k, K, A>>>;

/// A label that was served, even if a stop was detected after committing it.
/// No receipt is produced for a query rejected before serving its label.
#[must_use = "inspect the committed observation before propagating a late stop"]
pub(super) struct Observation {
    pub(super) label: bool,
    pub(super) fresh: bool,
    pub(super) withdrawals: usize,
    completion: RunResult<()>,
}

impl Observation {
    /// Propagate a late stop after the caller has recorded the observation.
    pub(super) fn finish(self) -> RunResult<bool> {
        self.completion.map(|()| self.label)
    }
}

impl<'o, 'k, K: Kernel, A: TreeAutomaton + 'k> Runtime<'o, 'k, K, A> {
    pub(super) fn check(&self) -> RunResult<()> {
        let elapsed = self.start.elapsed();
        let civil = self.civil.elapsed()?;

        if civil.abs_diff(elapsed) > MAX_CLOCK_DRIFT {
            return Err(RunError::ClockDrift {
                monotonic: elapsed,
                civil,
            });
        }

        if elapsed >= self.limits.wall {
            Err(RunError::Stopped(StopReason::Deadline))
        } else {
            Ok(())
        }
    }

    pub(super) fn observe(&mut self, w: &[usize]) -> RunResult<Observation> {
        self.check()?;

        if let Some(&v) = self.raw.get(w) {
            self.stats.hits += 1;
            return Ok(Observation {
                label: v,
                fresh: false,
                withdrawals: 0,
                completion: Ok(()),
            });
        }

        if w.len() > self.limits.word {
            return Err(InferenceLimit::WordLimit.into());
        }

        if self.stats.mq >= self.limits.mq {
            return Err(RunError::Stopped(StopReason::MqLimit));
        }

        if w.len() > self.limits.symbols.saturating_sub(self.stats.symbols) {
            return Err(RunError::Stopped(StopReason::SymbolLimit));
        }

        let withdrawals_before = self.stats.withdrawals;
        let v = (self.oracle)(w);

        self.stats.mq += 1;
        self.stats.symbols += w.len();
        self.raw.insert(w.to_vec(), v);

        if let Some(b) = self.active_branch {
            self.stats.branch_mq[b] += 1;
        }

        if v {
            self.zero = false;
            self.positives.push((self.stats.mq, w.to_vec()));
        }

        if v {
            tracing::trace!(
                event = "positive_observed", word = ?w,
                mq = self.stats.mq, symbols = self.stats.symbols,
                polls = self.stats.polls, elapsed_us = self.start.elapsed().as_micros(),
                "Positive membership answer"
            );
        }

        let effects = self.slots.observe(w, v, self.kernel, |event| {
            tracing::trace!(
                event = event.kind, slot = event.slot, revision = event.revision,
                predicted = event.predicted, actual = v, word = ?w,
                mq = self.stats.mq, elapsed_us = self.start.elapsed().as_micros(),
                "Publication withdrawn"
            );
        });

        self.stats.audits += effects.audits;
        self.stats.withdrawals += effects.withdrawals;
        self.stats.conditional_disables += effects.disabled;

        Ok(Observation {
            label: v,
            fresh: true,
            withdrawals: self.stats.withdrawals - withdrawals_before,
            completion: self.check(),
        })
    }

    pub(super) fn publication_audit<B: TreeAutomaton>(
        &mut self,
        h: &TreeHypothesis<B>,
    ) -> RunResult<Option<TermId>> {
        self.check()?;

        let mut ce = None;

        for (w, &label) in &self.raw {
            self.check()?;
            self.stats.audits += 1;

            if h.accepts(w) != label {
                ce = Some(w.clone());
                break;
            }
        }

        self.check()?;

        if let Some(w) = ce {
            self.arena
                .encode(&w, h.model().roles())
                .map(Some)
                .map_err(RunError::from)
        } else {
            Ok(None)
        }
    }

    pub(super) fn withdraw(&mut self, id: usize) {
        if self.slots.withdraw(id) {
            self.stats.withdrawals += 1;
        }
    }
}

struct Yield(bool);

impl Future for Yield {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            Poll::Ready(())
        } else {
            self.0 = true;
            Poll::Pending
        }
    }
}

pub(super) async fn tick<'k, K: Kernel, A: TreeAutomaton + 'k>(
    rt: &Shared<'_, 'k, K, A>,
) -> RunResult<()> {
    Yield(false).await;
    rt.borrow().check()
}

pub(super) async fn mq<'k, K: Kernel, A: TreeAutomaton + 'k>(
    rt: &Shared<'_, 'k, K, A>,
    t: TermId,
) -> RunResult<bool> {
    tick(rt).await?;

    let mut r = rt.borrow_mut();

    r.stats.observations += 1;

    if let Some(b) = r.active_branch {
        r.stats.branch_observations[b] += 1;
    }

    let w = r.arena.query_word(t, r.limits.word)?;

    r.observe(&w)?.finish()
}

pub(super) fn charge<'k, K: Kernel, A: TreeAutomaton + 'k>(
    rt: &Shared<'_, 'k, K, A>,
) -> RunResult<()> {
    let mut r = rt.borrow_mut();

    r.check()?;

    if r.stats.polls >= r.limits.polls {
        return Err(RunError::Stopped(StopReason::PollLimit));
    }

    r.stats.polls += 1;
    Ok(())
}

#[cfg(test)]
#[path = "session_test.rs"]
mod tests;
