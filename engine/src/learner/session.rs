//! Paid observations, budgets and atomic publication invalidation for one run.

use super::{HybridStats, Limits};
use crate::run_error::{RunError, StopReason, Termination};
use crate::{
    algebra::Hyp,
    tree::{Arena, Id, Op, Result},
};
use kernel::Role;
use kernel::SharedKernel;
use std::{
    cell::RefCell,
    collections::BTreeMap,
    future::Future,
    pin::Pin,
    rc::Rc,
    task::{Context, Poll},
    time::{Duration, Instant, SystemTime},
};

#[derive(Default, Debug)]
pub struct Stats {
    /// Failure of an optional search adapter; ordinary learning may continue.
    pub search_error: Option<crate::SearchError>,
    /// Failure while creating the optional count-constraint space.
    pub kernel_error: Option<kernel::Error>,
    pub mq: usize,
    pub symbols: usize,
    pub polls: usize,
    pub observations: usize,
    pub structural: usize,
    pub hits: usize,
    pub generator: usize,
    pub fits: usize,
    pub refinements: usize,
    pub audits: usize,
    pub withdrawals: usize,
    pub phases: usize,
    pub peak_running: usize,
    pub admission_solver_calls: usize,
    pub solver_admissions: usize,
    pub warm_resumes: usize,
    pub kernel_examined: usize,
    pub kernel_rows: usize,
    pub conditional_disables: usize,
    pub branch_mq: [usize; 2],
    pub branch_polls: [usize; 2],
    pub branch_observations: [usize; 2],
    pub kernel_events: Vec<(usize, usize)>,
    pub ceiling_events: Vec<(usize, usize, usize)>,
    pub reserve_events: Vec<(usize, usize, usize)>,
    pub admission_failures: Vec<(usize, Vec<Role>, RunError)>,
    pub native_refinements: usize,
    pub structural_refinements: usize,
    pub ill_sorted_terms: usize,
    pub guard_blocks: usize,
    pub guard_rows: usize,
    pub guard_checks: usize,
    pub guard_cache_hits: usize,
    pub guard_payload_bytes: usize,
    pub guard_preparation_us: u128,
    pub transfer_us: u128,
    pub transferred_workers: usize,
    pub transferred_rows: usize,
    pub initial_rank_sum: usize,
    pub seed_certificates: usize,
    pub seed_height_failures: usize,
    pub hybrid: HybridStats,
    pub adaptive_init_error: Option<RunError>,
    pub adaptive_cleanup_error: Option<RunError>,
}

#[derive(Clone)]
pub(super) struct Published {
    pub(super) hyp: Rc<Hyp>,
    pub(super) revision: usize,
    pub(super) level: usize,
}

pub(super) struct Slot {
    pub(super) branch: usize,
    pub(super) wm: bool,
    pub(super) disabled: bool,
    pub(super) theta: Vec<Role>,
    pub(super) xs: Vec<Vec<Id>>,
    pub(super) es: Vec<Vec<Id>>,
    pub(super) published: Option<Published>,
    pub(super) mail: Option<(usize, Vec<usize>)>,
    pub(super) revision: usize,
    pub(super) stop: Option<Termination>,
}

pub(super) struct Runtime<'a> {
    pub(super) kernel: SharedKernel,
    pub(super) arena: Arena,
    pub(super) raw: BTreeMap<Vec<usize>, bool>,
    pub(super) oracle: Box<dyn FnMut(&[usize]) -> bool + 'a>,
    pub(super) limits: Limits,
    pub(super) stats: Stats,
    pub(super) start: Instant,
    pub(super) civil: SystemTime,
    pub(super) slots: Vec<Slot>,
    pub(super) zero: bool,
    pub(super) positives: Vec<(usize, Vec<usize>)>,
    pub(super) active_branch: Option<usize>,
}

pub(super) type Shared<'a> = Rc<RefCell<Runtime<'a>>>;

impl Runtime<'_> {
    pub(super) fn trace_work(&self) -> serde_json::Value {
        serde_json::json!({
            "mq": self.stats.mq,
            "symbols": self.stats.symbols,
            "polls": self.stats.polls,
            "elapsed_us": self.start.elapsed().as_micros(),
            "fits": self.stats.fits,
            "refinements": self.stats.refinements,
            "audits": self.stats.audits,
            "generator": self.stats.generator,
            "search_steps": self.stats.hybrid.steps,
            "score_calls": self.stats.hybrid.scores,
            "cpu_us": null,
            "solver_us": null,
        })
    }

    pub(super) fn check(&self) -> Result<()> {
        let elapsed = self.start.elapsed();
        let civil = self.civil.elapsed()?;

        if civil.abs_diff(elapsed) > Duration::from_secs(1) {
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

    pub(super) fn raw(&mut self, w: &[usize]) -> Result<bool> {
        self.check()?;

        if let Some(&v) = self.raw.get(w) {
            self.stats.hits += 1;
            return Ok(v);
        }

        if w.len() > self.limits.word {
            return Err(RunError::Stopped(StopReason::WordLimit));
        }

        if self.stats.mq >= self.limits.mq {
            return Err(RunError::Stopped(StopReason::MqLimit));
        }

        if w.len() > self.limits.symbols.saturating_sub(self.stats.symbols) {
            return Err(RunError::Stopped(StopReason::SymbolLimit));
        }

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

        let work = if self.limits.hybrid_trace {
            self.trace_work()
        } else {
            serde_json::Value::Null
        };

        if v && self.limits.hybrid_trace {
            eprintln!(
                "E\t{}",
                serde_json::json!({
                    "event": "positive_observed",
                    "word": w,
                    "work": work,
                })
            );
        }

        for (id, s) in self.slots.iter_mut().enumerate() {
            if v && s.branch == 1 && !s.disabled && !self.kernel.balanced(w, &s.theta) {
                s.disabled = true;
                s.stop = Some(StopReason::ConditionalIneligible.into());
                s.mail = None;
                self.stats.conditional_disables += 1;

                if let Some(p) = s.published.take() {
                    self.stats.withdrawals += 1;

                    if self.limits.hybrid_trace {
                        self.stats.audits += 1;

                        let predicted = p.hyp.accepts(w);
                        let event = if predicted != v {
                            "refutation"
                        } else {
                            "conditional_withdrawal"
                        };

                        eprintln!(
                            "E\t{}",
                            serde_json::json!({
                                "event": event,
                                "mq": self.stats.mq,
                                "slot": id,
                                "revision": p.revision,
                                "predicted": predicted,
                                "actual": v,
                                "word": w,
                                "work": work,
                            })
                        );
                    }
                }
            }
        }

        // Atomic with respect to budget stops and output selection, even late.
        for (id, s) in self.slots.iter_mut().enumerate() {
            if let Some(p) = &s.published {
                self.stats.audits += 1;

                if p.hyp.accepts(w) != v {
                    let rev = p.revision;

                    if self.limits.hybrid_trace {
                        eprintln!(
                            "E\t{}",
                            serde_json::json!({
                                "event": "refutation",
                                "mq": self.stats.mq,
                                "slot": id,
                                "revision": rev,
                                "predicted": !v,
                                "actual": v,
                                "word": w,
                                "work": work,
                            })
                        );
                    }

                    s.published = None;
                    s.mail = Some((rev, w.to_vec()));
                    self.stats.withdrawals += 1;
                }
            }
        }

        self.check()?;
        Ok(v)
    }

    pub(super) fn publication_audit(&mut self, h: &Hyp) -> Result<Option<Id>> {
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
            self.arena.encode(&w, &h.roles).map(Some)
        } else {
            Ok(None)
        }
    }

    pub(super) fn withdraw(&mut self, id: usize) {
        if self.slots[id].published.take().is_some() {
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

pub(super) async fn tick(rt: &Shared<'_>) -> Result<()> {
    Yield(false).await;
    rt.borrow().check()
}

pub(super) async fn mq(rt: &Shared<'_>, t: Id) -> Result<bool> {
    tick(rt).await?;

    let mut r = rt.borrow_mut();

    r.stats.observations += 1;

    if let Some(b) = r.active_branch {
        r.stats.branch_observations[b] += 1;
    }

    if r.arena.nodes[t].holes != 0 {
        return Err(RunError::Invariant {
            operation: "query hole",
        });
    }

    if r.arena.nodes[t].mask & 4 == 0 {
        return Err(RunError::Invariant {
            operation: "non output observation",
        });
    }

    let w = r.arena.decode(t, r.limits.word)?;

    r.raw(&w)
}

pub(super) fn add(rt: &Shared<'_>, op: Op, kids: &[Id]) -> Result<Id> {
    rt.borrow_mut().arena.add(op, kids)
}

pub(super) fn plug(rt: &Shared<'_>, c: Id, t: Id) -> Result<Id> {
    rt.borrow_mut().arena.plug(c, t)
}

pub(super) fn charge(rt: &Shared<'_>) -> Result<()> {
    let mut r = rt.borrow_mut();

    r.check()?;

    if r.stats.polls >= r.limits.polls {
        return Err(RunError::Stopped(StopReason::PollLimit));
    }

    r.stats.polls += 1;
    Ok(())
}
