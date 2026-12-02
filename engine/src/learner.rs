//! Orchestrate role branches, worker lifetimes and shared learning budgets.

use crate::ConditionalPolicy;
use crate::run_error::{RunError, StopReason, Termination};
use kernel::Role;
mod adapter;
mod admission;
mod bootstrap;
mod coverage;
mod hybrid;
mod hybrid_control;
mod recovery;
mod scheduling;
mod search_control;
mod session;
mod structural;
mod worker;

pub(crate) use crate::config::Limits;

pub use adapter::AdaptiveSource;
pub use bootstrap::SeedReport;
pub use hybrid_control::HybridStats;
pub use session::Stats;

use admission::{Admission, Step};
use bootstrap::seed_bootstrap;
use hybrid_control::HybridSearch;
use recovery::Recovery;
use scheduling::{RefitScheduler, conditional_reserve, next_ceiling, recovery_slot_ceiling};
use search_control::SearchController;
use session::{Published, Runtime, Shared, Slot, charge};
use worker::recovery_worker;

use crate::{
    algebra::{Hyp, inv},
    guards::Clause,
    solver::{Metrics, RoleSolver},
    tree::{Arena, Id, Op, Result, signature},
};
use ::kernel::{CountSpace, RoleScan, RoleStep, SharedKernel};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    future::Future,
    pin::Pin,
    rc::Rc,
    task::{Context, Poll, Waker},
    time::{Instant, SystemTime},
};

fn count_error(error: ::kernel::Error) -> RunError {
    match error {
        ::kernel::Error::AlphabetLimit { .. } | ::kernel::Error::ArithmeticLimit => {
            RunError::Stopped(StopReason::KernelLimit { source: error })
        }
        other => RunError::Kernel(other),
    }
}

fn total(xs: &[Vec<Id>]) -> usize {
    xs.iter().map(Vec::len).sum()
}

fn initial(alphabet: usize, t: Id) -> Vec<Vec<Id>> {
    let mut v = vec![vec![]; 2 * (alphabet + 1)];
    v[1].push(t);
    v
}

pub struct Outcome {
    pub acq: Option<AdaptiveSource>,
    pub hyp: Option<Hyp>,
    pub level: usize,
    pub stop: Termination,
    pub stats: Stats,
    pub solver: Metrics,
    pub raw: BTreeMap<Vec<usize>, bool>,
    pub positives: Vec<(usize, Vec<usize>)>,
    pub elapsed_us: u128,
    pub nodes: usize,
    pub clauses: Vec<Clause>,
    pub certificate_nodes: Vec<(Id, Op, Vec<Id>)>,
    pub slot_summary: Vec<(Vec<Role>, usize, Option<Termination>)>,
    pub slot_dimensions: Vec<Vec<usize>>,
    pub slot_branches: Vec<usize>,
    pub slot_wm: Vec<bool>,
    pub branch_summary: Vec<(usize, Option<Termination>)>,
    pub wm_certificates: Vec<bool>,
}

fn advance_word(w: &mut Vec<usize>, a: usize) -> bool {
    if a == 0 {
        return false;
    }

    for x in w.iter_mut().rev() {
        *x += 1;

        if *x < a {
            return true;
        }

        *x = 0;
    }

    w.insert(0, 0);
    true
}

fn core_signature(theta: &[Role], wm: bool) -> Vec<Op> {
    signature(theta)
        .into_iter()
        .filter(|op| !wm || crate::tree::wm_op(*op))
        .collect()
}

fn wm_certificate(arena: &Arena, c: &Clause) -> bool {
    c.roots.iter().all(|&t| {
        arena
            .subtrees(t)
            .iter()
            .all(|&i| crate::tree::wm_op(arena.nodes[i].op))
    })
}

struct Branch {
    d: usize,
    cap: usize,
    live: usize,
    visited: BTreeSet<Vec<Role>>,
    exhausted: bool,
    admission: Option<Box<dyn RoleScan>>,
    full: Option<Box<dyn RoleScan>>,
    stopped: Option<Termination>,
}

impl Branch {
    fn new(cap: usize, live: usize, k: Option<&dyn CountSpace>) -> Self {
        Self {
            d: 1,
            cap,
            live,
            visited: BTreeSet::new(),
            exhausted: false,
            admission: k.map(CountSpace::scan),
            full: None,
            stopped: None,
        }
    }

    fn reset_scans(&mut self, k: Option<&dyn CountSpace>) {
        self.admission = k.map(CountSpace::scan);
        self.full = None;
        self.exhausted = false;
    }
}

fn allowed(rt: &Runtime<'_>, theta: &[Role], branch: usize) -> bool {
    branch == 0
        || rt
            .positives
            .iter()
            .all(|(_, w)| rt.kernel.balanced(w, theta))
}

fn retained_slot(
    rt: &Runtime<'_>,
    branch: usize,
    b: &Branch,
    bank: &crate::guards::Database,
) -> Option<usize> {
    rt.slots
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.branch == branch
                && !s.disabled
                && !b.visited.contains(&s.theta)
                && allowed(rt, &s.theta, branch)
                && !bank.excludes(
                    &s.theta,
                    b.d,
                    branch == 1
                        && rt.limits.conditional == ConditionalPolicy::WellMatchedHypotheses,
                )
        })
        .min_by_key(|(id, s)| (std::cmp::Reverse(total(&s.xs)), *id))
        .map(|(id, _)| id)
}

pub struct SeededOutcome {
    pub outcome: Outcome,
    pub seeds: SeedReport,
}

// Included inside the private learner namespace of the recovery profile only.
// A previously audited publication is evidence for spending bounded extra work,
// never a claim that its role assignment or language is correct.

impl Branch {
    fn advance_recovery(&mut self, cap: usize, kernel: Option<&dyn CountSpace>) -> bool {
        let Some(next) = next_ceiling(self.d, cap) else {
            self.stopped = Some(StopReason::CeilingLimit.into());
            return false;
        };

        self.d = next;
        self.visited.clear();
        self.reset_scans(kernel);
        true
    }
}

// Withdrawing a branch must cancel both its publications and its pending work.
fn disable_branch<T>(rt: &Shared<'_>, tasks: &mut [Option<T>], branch: usize, reason: &RunError) {
    let mut r = rt.borrow_mut();

    for (id, task) in tasks.iter_mut().enumerate() {
        if r.slots[id].branch == branch {
            r.withdraw(id);
            r.slots[id].disabled = true;
            r.slots[id].stop = Some(reason.clone().into());
            *task = None;
        }
    }
}

fn run_recovery<'a>(
    alphabet: usize,
    oracle: impl FnMut(&[usize]) -> bool + 'a,
    limits: Limits,
    role_solver: &mut dyn RoleSolver,
    sequential: bool,
    seeds: &[Vec<usize>],
    report: &mut SeedReport,
    backend: SharedKernel,
    strategy: Box<dyn crate::CounterexampleSearch>,
) -> Outcome {
    assert!(
        limits.nodes >= 2
            && limits.height > 0
            && limits.rank > 0
            && limits.rank <= 63
            && limits.live_workers > 0
    );
    assert!(
        !limits.adaptive_acq || !limits.hybrid,
        "A-only arm excludes old hybrid"
    );

    let mode = limits.conditional;
    let dual = mode != ConditionalPolicy::Disabled
        && limits.workers >= 2
        && limits.live_workers >= 2
        && !sequential;

    let rt = Rc::new(RefCell::new(Runtime {
        kernel: backend.clone(),
        arena: Arena::new(limits.nodes, limits.height),
        raw: BTreeMap::new(),
        oracle: Box::new(oracle),
        limits,
        stats: Stats::default(),
        start: Instant::now(),
        civil: SystemTime::now(),
        slots: vec![],
        zero: true,
        positives: vec![],
        active_branch: None,
    }));

    let mut solver = Metrics::default();
    let mut clauses = vec![];
    let mut wm_certificates = vec![];
    let mut bank = crate::guards::Database::new(alphabet, backend.clone());
    let mut stop = None;
    let mut positive = None;
    let mut w = vec![];
    let mut fatal = false;
    let mut recovery = Recovery::default();
    let mut directed = SearchController::new(strategy);
    let mut admission = Admission::default();
    let mut repaired = None;

    if seeds.is_empty() {
        loop {
            if let Err(e) = charge(&rt) {
                fatal = e.is_clock_failure();
                stop = Some(e.into());
                break;
            }

            match rt.borrow_mut().raw(&w) {
                Ok(true) => {
                    positive = Some(w.clone());
                    break;
                }
                Ok(false) => (),
                Err(e) => {
                    fatal = e.is_clock_failure();
                    stop = Some(e.into());
                    break;
                }
            }

            if !advance_word(&mut w, alphabet) {
                stop = Some(StopReason::FiniteEmptyAlphabet.into());
                break;
            }
        }
    } else {
        match seed_bootstrap(&rt, alphabet, seeds, report) {
            Ok(word) => positive = Some(word),
            Err(e) => {
                fatal = true;
                stop = Some(e.into());
            }
        }
    }

    if let Some(first) = positive.as_deref()
        && seeds.is_empty()
        && let Err(e) = recovery.discover(&rt, alphabet, first)
        && !matches!(e, RunError::Stopped(StopReason::CoverageSlice))
    {
        fatal = e.is_clock_failure() || e.is_invariant();
        stop = Some(e.into());
        positive = None;
    }

    // No state/cache import: A sees only this cold Runtime actual-positive prefix.
    let mut acq = if rt.borrow().limits.adaptive_acq {
        match AdaptiveSource::new(alphabet, &rt) {
            Ok(s) => Some(s),
            Err(e) => {
                rt.borrow_mut().stats.adaptive_init_error = Some(e);
                None
            }
        }
    } else {
        None
    };

    let mut branches = vec![];

    if alphabet == 0 && positive.is_some() {
        if rt.borrow().limits.rank < 2 {
            stop = Some(StopReason::RankLimit.into());
        } else {
            let h = Hyp {
                kernel: rt.borrow().kernel.clone(),
                n: 2,
                roles: vec![],
                dims: vec![1, 1],
                rows: [(Op::E(0), vec![1]), (Op::U(0), vec![1])]
                    .into_iter()
                    .collect(),
                final_: 1,
            };

            let x = rt.borrow_mut().arena.encode(&[], &[]);

            match x {
                Ok(x) => {
                    let context = rt.borrow_mut().arena.add(Op::U(0), &[1]);

                    match context {
                        Ok(e) => rt.borrow_mut().slots.push(Slot {
                            branch: 0,
                            wm: false,
                            disabled: false,
                            theta: vec![],
                            xs: vec![vec![0], vec![x]],
                            es: vec![vec![e], vec![1]],
                            published: Some(Published {
                                hyp: Rc::new(h),
                                revision: 1,
                                level: 0,
                            }),
                            mail: None,
                            revision: 1,
                            stop: None,
                        }),
                        Err(e) => stop = Some(e.into()),
                    }
                }
                Err(e) => stop = Some(e.into()),
            }

            if stop.is_none() {
                stop = Some(StopReason::FiniteEmptyAlphabet.into());
            }
        }

        positive = None;
    }

    if let Some(seed) = positive.as_ref() {
        let created = {
            let mut r = rt.borrow_mut();
            crate::guards::seed_clause(&mut r.arena, alphabet, seed)
        };

        let created = created.and_then(|c| {
            let r = rt.borrow();
            bank.add(&r.arena, &c, &r.raw, r.limits.word)?;
            Ok(c)
        });

        match created {
            Ok(c) => {
                bank.seed_certificates = 1;
                wm_certificates.push(true);
                clauses.push(c);
            }
            // This particular all-Inner source encoding may exceed a local
            // height cap even when a different role encoding fits. Record the
            // unavailable optimization and let ordinary admission continue;
            // no seed bound is asserted without its checked certificate.
            Err(e) if matches!(e, RunError::Stopped(StopReason::HeightLimit)) => {
                rt.borrow_mut().stats.seed_height_failures += 1
            }
            Err(e) => {
                fatal = e.is_invariant();
                stop = Some(e.into());
                positive = None;
            }
        }
    }

    if let Some(seed) = positive {
        type Task<'b> = Pin<Box<dyn Future<Output = Result<Clause>> + 'b>>;

        let mut tasks: Vec<Option<Task<'a>>> = vec![];

        let mut kernel = if dual {
            match backend.counts(alphabet) {
                Ok(space) => Some(space),
                Err(error) => {
                    rt.borrow_mut().stats.kernel_error = Some(error);
                    None
                }
            }
        } else {
            None
        };

        {
            let r = rt.borrow();
            let l = &r.limits;

            if dual {
                branches.push(Branch::new(l.workers / 2, l.live_workers / 2, None));
                branches.push(Branch::new(
                    l.workers - l.workers / 2,
                    l.live_workers - l.live_workers / 2,
                    kernel.as_deref(),
                ));

                if kernel.is_none() {
                    branches[1].stopped = Some(StopReason::KernelUnavailable.into());
                }
            } else {
                branches.push(Branch::new(
                    l.workers,
                    if sequential { 1 } else { l.live_workers },
                    None,
                ));
            }
        }

        {
            let mut r = rt.borrow_mut();
            r.stats.phases = branches.len();
            for b in 0..branches.len() {
                let q = r.stats.mq;
                r.stats.ceiling_events.push((q, b, 1));
            }
        }

        let mut search = if rt.borrow().limits.hybrid {
            Some(HybridSearch::new(alphabet, &seed, &rt))
        } else {
            None
        };

        let mut processed = 0usize;
        let mut refit_scheduler = RefitScheduler::default();
        let wake = Waker::noop();
        let mut cx = Context::from_waker(wake);

        'run: loop {
            macro_rules! paid {
                () => {
                    if let Err(e) = charge(&rt) {
                        fatal = e.is_clock_failure();
                        stop = Some(e.into());
                        break 'run;
                    }
                };
            }

            if let Err(e) = rt.borrow().check() {
                fatal = e.is_clock_failure();
                stop = Some(e.into());
                break;
            }

            let anchors = if seeds.is_empty() {
                recovery.anchors()
            } else {
                seeds
            };

            if let Err(e) = directed.round(&rt, alphabet, anchors) {
                fatal = e.is_clock_failure() || e.is_invariant();
                stop = Some(e.into());
                break 'run;
            }

            if recovery.needs_alternate(&rt) {
                match recovery.try_alternate(&rt, alphabet, seeds) {
                    Ok(Some(h)) => {
                        repaired = Some(h);
                        stop = Some(StopReason::RecoveryAudited.into());
                        break 'run;
                    }
                    Ok(None) => (),
                    Err(e) => {
                        fatal = e.is_clock_failure() || e.is_invariant();
                        stop = Some(e.into());
                        break 'run;
                    }
                }
            }

            if let Some(source) = &mut acq {
                paid!();

                if let Err(e) = source.round(&rt) {
                    fatal = e.is_clock_failure() || e.is_invariant();
                    stop = Some(e.into());
                    break 'run;
                }
            }

            if let Some(search) = &mut search {
                paid!();

                if let Err(e) = search.poll(&rt) {
                    fatal = e.is_clock_failure() || e.is_invariant();
                    stop = Some(e.into());
                    break 'run;
                }
            }

            // No branch can turn a new positive into a global role exclusion.
            if dual && branches[1].stopped.is_none() {
                while processed < rt.borrow().positives.len() {
                    paid!();

                    let (q, w) = rt.borrow().positives[processed].clone();

                    processed += 1;

                    let Some(space) = kernel.as_mut() else {
                        fatal = true;
                        stop = Some(
                            RunError::Invariant {
                                operation: "missing count space",
                            }
                            .into(),
                        );
                        break 'run;
                    };

                    match space.add(&w).map_err(count_error) {
                        Ok(changed) => {
                            let mut r = rt.borrow_mut();
                            r.stats.kernel_rows += 1;
                            r.stats.kernel_events.push((q, space.rank()));
                            if changed {
                                branches[1].reset_scans(kernel.as_deref());
                            }
                        }
                        Err(e) => {
                            if !matches!(
                                e,
                                RunError::Stopped(StopReason::KernelLimit {
                                    source: ::kernel::Error::ArithmeticLimit
                                })
                            ) {
                                fatal = true;
                                stop = Some(e.into());
                                break 'run;
                            }

                            branches[1].stopped = Some(e.clone().into());
                            kernel = None;
                            disable_branch(&rt, &mut tasks, 1, &e);
                            break;
                        }
                    }
                }
            }

            for id in 0..tasks.len() {
                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                }
            }

            if dual {
                let no_future = !tasks
                    .iter()
                    .enumerate()
                    .any(|(id, t)| t.is_some() && rt.borrow().slots[id].branch == 1);

                let all = rt.borrow().limits.live_workers;

                let b = if branches[1].stopped.is_some() && no_future {
                    0
                } else {
                    let nu = alphabet - kernel.as_deref().map(CountSpace::rank).unwrap_or(0);
                    conditional_reserve(nu, all)
                };

                if branches[1].live != b {
                    let mut r = rt.borrow_mut();
                    let q = r.stats.mq;
                    r.stats.reserve_events.push((q, all - b, b));
                }

                branches[1].live = b;
                branches[0].live = all - b;
            }

            // One admission step per branch, followed by a fair poll of each live task.
            for branch in 0..branches.len() {
                if branches[branch].stopped.is_some() {
                    continue;
                }

                let live = tasks
                    .iter()
                    .enumerate()
                    .filter(|(i, t)| t.is_some() && rt.borrow().slots[*i].branch == branch)
                    .count();

                if live >= branches[branch].live || branches[branch].exhausted {
                    continue;
                }

                let count = rt
                    .borrow()
                    .slots
                    .iter()
                    .filter(|s| s.branch == branch)
                    .count();

                let capacity = count < branches[branch].cap;
                let retained = retained_slot(&rt.borrow(), branch, &branches[branch], &bank);

                if retained.is_none() && !capacity {
                    branches[branch].exhausted = true;
                    continue;
                }

                paid!();

                let theta = if let Some(id) = retained {
                    Some(rt.borrow().slots[id].theta.clone())
                } else if branch == 0 {
                    rt.borrow_mut().stats.admission_solver_calls += 1;

                    match admission.step(
                        alphabet,
                        &bank,
                        branches[branch].d,
                        Some(&branches[branch].visited),
                        role_solver,
                        &mut solver,
                    ) {
                        Ok(Step::Found(t)) => Some(t),
                        Ok(Step::Exhausted) => {
                            branches[branch].exhausted = true;
                            None
                        }
                        Ok(Step::Pending) => continue,
                        Err(e) => {
                            fatal = true;
                            stop = Some(e.into());
                            break 'run;
                        }
                    }
                } else {
                    rt.borrow_mut().stats.kernel_examined += 1;

                    let Some(scan) = branches[branch].admission.as_mut() else {
                        fatal = true;
                        stop = Some(
                            RunError::Invariant {
                                operation: "missing admission scan",
                            }
                            .into(),
                        );
                        break 'run;
                    };

                    match scan.step().map_err(count_error) {
                        Ok(RoleStep::Exhausted) => {
                            branches[branch].exhausted = true;
                            None
                        }
                        Ok(RoleStep::Candidate(t)) => Some(t),
                        Ok(RoleStep::Pending) => None,
                        Err(e) => {
                            if !matches!(
                                e,
                                RunError::Stopped(StopReason::KernelLimit {
                                    source: ::kernel::Error::ArithmeticLimit
                                })
                            ) {
                                fatal = true;
                                stop = Some(e.into());
                                break 'run;
                            }

                            branches[branch].stopped = Some(e.clone().into());
                            kernel = None;
                            disable_branch(&rt, &mut tasks, 1, &e);
                            continue;
                        }
                    }
                };

                if let Some(theta) = theta {
                    if branches[branch].visited.contains(&theta)
                        || !allowed(&rt.borrow(), &theta, branch)
                        || bank.excludes(
                            &theta,
                            branches[branch].d,
                            branch == 1 && mode == ConditionalPolicy::WellMatchedHypotheses,
                        )
                    {
                        if branch == 0 {
                            fatal = true;
                            stop = Some(
                                RunError::Invariant {
                                    operation: "solver model validation",
                                }
                                .into(),
                            );
                            break 'run;
                        }

                        continue;
                    }

                    let existing = rt
                        .borrow()
                        .slots
                        .iter()
                        .position(|s| s.branch == branch && s.theta == theta);

                    let id = if let Some(id) = existing {
                        id
                    } else {
                        if !capacity {
                            fatal = true;
                            stop = Some(
                                RunError::Invariant {
                                    operation: "admission capacity",
                                }
                                .into(),
                            );
                            break 'run;
                        }

                        let encoded = rt.borrow_mut().arena.encode(&seed, &theta);

                        let x = match encoded {
                            Ok(x) => x,
                            Err(e) => {
                                if matches!(
                                    e,
                                    RunError::Stopped(StopReason::HeightLimit)
                                        | RunError::Stopped(StopReason::WordLimit)
                                ) {
                                    branches[branch].visited.insert(theta.clone());
                                    rt.borrow_mut()
                                        .stats
                                        .admission_failures
                                        .push((branch, theta, e));
                                    continue;
                                }

                                fatal = e.is_invariant();
                                stop = Some(e.into());
                                break 'run;
                            }
                        };

                        let bases = {
                            let mut r = rt.borrow_mut();
                            let begin = Instant::now();

                            let answer = if r.limits.transplant {
                                let Runtime {
                                    arena, raw, limits, ..
                                } = &mut *r;

                                bank.initialize(
                                    arena,
                                    &theta,
                                    branch == 1 && mode == ConditionalPolicy::WellMatchedHypotheses,
                                    &seed,
                                    branches[branch].d,
                                    limits.word,
                                    raw,
                                )
                            } else {
                                Ok((initial(alphabet, x), initial(alphabet, 1), 0))
                            };

                            r.stats.transfer_us += begin.elapsed().as_micros();
                            answer
                        };

                        let (xs, es, reused) = match bases {
                            Ok(v) => v,
                            Err(e) => {
                                if matches!(
                                    e,
                                    RunError::Stopped(StopReason::HeightLimit)
                                        | RunError::Stopped(StopReason::WordLimit)
                                ) {
                                    branches[branch].visited.insert(theta.clone());
                                    rt.borrow_mut()
                                        .stats
                                        .admission_failures
                                        .push((branch, theta, e));
                                    continue;
                                }

                                fatal = e.is_invariant();
                                stop = Some(e.into());
                                break 'run;
                            }
                        };

                        let mut r = rt.borrow_mut();

                        if let Err(e) = r.check() {
                            fatal = e.is_clock_failure();
                            stop = Some(e.into());
                            break 'run;
                        }

                        r.stats.initial_rank_sum += total(&xs);

                        if reused > 0 {
                            r.stats.transferred_workers += 1;
                            r.stats.transferred_rows += reused;
                        }

                        let id = r.slots.len();

                        r.slots.push(Slot {
                            branch,
                            wm: branch == 1 && mode == ConditionalPolicy::WellMatchedHypotheses,
                            disabled: false,
                            theta: theta.clone(),
                            xs,
                            es,
                            published: None,
                            mail: None,
                            revision: 0,
                            stop: None,
                        });
                        tasks.push(None);
                        id
                    };

                    branches[branch].visited.insert(theta);
                    rt.borrow_mut().slots[id].stop = None;
                    tasks[id] = Some(Box::pin(recovery_worker(
                        rt.clone(),
                        id,
                        branches[branch].d,
                    )));

                    let live = tasks.iter().filter(|t| t.is_some()).count();
                    let mut r = rt.borrow_mut();

                    r.stats.peak_running = r.stats.peak_running.max(live);

                    if retained.is_some() {
                        r.stats.warm_resumes += 1;
                    } else if branch == 0 {
                        r.stats.solver_admissions += 1;
                    }
                }
            }

            // Ordinary fairness is unchanged: every live task gets its normal
            // poll before at most 64 total round-robin refit polls. These do
            // not admit new tasks, resurrect completed tasks or query targets
            // outside the same paid Runtime and deadline.
            let eligible = {
                let r = rt.borrow();

                tasks
                    .iter()
                    .enumerate()
                    .filter(|(id, t)| {
                        t.is_some()
                            && !r.slots[*id].disabled
                            && r.slots[*id].revision > 0
                            && r.slots[*id].published.is_none()
                    })
                    .map(|(id, _)| id)
                    .collect()
            };

            let bonus = refit_scheduler.extra_polls(eligible, 64);
            let order = (0..tasks.len())
                .map(|id| (id, false))
                .chain(bonus.into_iter().map(|id| (id, true)));

            for (id, extra) in order {
                if extra && rt.borrow().slots[id].published.is_some() {
                    continue;
                }

                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                }

                let Some(task) = tasks[id].as_mut() else {
                    continue;
                };

                paid!();

                let branch = rt.borrow().slots[id].branch;

                {
                    let mut r = rt.borrow_mut();
                    r.active_branch = Some(branch);
                    r.stats.branch_polls[branch] += 1;
                }

                let result = task.as_mut().poll(&mut cx);

                rt.borrow_mut().active_branch = None;

                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                    continue;
                }

                if let Poll::Ready(result) = result {
                    tasks[id] = None;

                    match result {
                        Ok(c) => {
                            if inv(rt.borrow().kernel.as_ref(), &c.basis).is_err() {
                                fatal = true;
                                stop = Some(
                                    RunError::Invariant {
                                        operation: "invalid rank certificate",
                                    }
                                    .into(),
                                );
                                break 'run;
                            }

                            let wm = wm_certificate(&rt.borrow().arena, &c);

                            let added = {
                                let r = rt.borrow();
                                bank.add(&r.arena, &c, &r.raw, r.limits.word)
                            };

                            if let Err(e) = added {
                                fatal = e.is_invariant();
                                stop = Some(e.into());
                                break 'run;
                            }

                            wm_certificates.push(wm);
                            clauses.push(c);

                            let mut r = rt.borrow_mut();

                            for j in 0..r.slots.len() {
                                if r.slots[j].disabled {
                                    continue;
                                }

                                let b = r.slots[j].branch;

                                if bank.excludes(
                                    &r.slots[j].theta,
                                    recovery_slot_ceiling(
                                        r.slots[j].revision,
                                        branches[b].d,
                                        r.limits.rank,
                                    ),
                                    b == 1 && mode == ConditionalPolicy::WellMatchedHypotheses,
                                ) {
                                    r.withdraw(j);
                                    r.slots[j].stop = Some(StopReason::RankClause.into());
                                    tasks[j] = None;
                                }
                            }
                        }
                        Err(e) => {
                            let global = e.is_global_stop();
                            let local = e.is_worker_stop();

                            rt.borrow_mut().slots[id].stop = Some(e.clone().into());

                            if global || !local {
                                fatal = !global;
                                stop = Some(e.into());
                                break 'run;
                            }
                        }
                    }
                }
            }

            for branch in 0..branches.len() {
                if branches[branch].stopped.is_some() {
                    continue;
                }

                if tasks
                    .iter()
                    .enumerate()
                    .any(|(id, t)| t.is_some() && rt.borrow().slots[id].branch == branch)
                {
                    continue;
                }

                // Do not confuse a slow one-vector admission cursor with exhaustion.
                if !branches[branch].exhausted {
                    continue;
                }

                paid!();

                let feasible = if branch == 0 {
                    match admission.step(
                        alphabet,
                        &bank,
                        branches[branch].d,
                        None,
                        role_solver,
                        &mut solver,
                    ) {
                        Ok(Step::Found(_)) => Some(true),
                        Ok(Step::Exhausted) => Some(false),
                        Ok(Step::Pending) => None,
                        Err(e) => {
                            fatal = true;
                            stop = Some(e.into());
                            break 'run;
                        }
                    }
                } else {
                    let Some(space) = kernel.as_deref() else {
                        fatal = true;
                        stop = Some(
                            RunError::Invariant {
                                operation: "missing count space",
                            }
                            .into(),
                        );
                        break 'run;
                    };
                    let scan = branches[branch].full.get_or_insert_with(|| space.scan());

                    rt.borrow_mut().stats.kernel_examined += 1;

                    match scan.step().map_err(count_error) {
                        Ok(RoleStep::Exhausted) => Some(false),
                        Ok(RoleStep::Candidate(t)) => {
                            if allowed(&rt.borrow(), &t, 1)
                                && !bank.excludes(
                                    &t,
                                    branches[branch].d,
                                    branch == 1 && mode == ConditionalPolicy::WellMatchedHypotheses,
                                )
                            {
                                Some(true)
                            } else {
                                None
                            }
                        }
                        Ok(RoleStep::Pending) => None,
                        Err(e) => {
                            if !matches!(
                                e,
                                RunError::Stopped(StopReason::KernelLimit {
                                    source: ::kernel::Error::ArithmeticLimit
                                })
                            ) {
                                fatal = true;
                                stop = Some(e.into());
                                break 'run;
                            }

                            branches[branch].stopped = Some(e.clone().into());
                            kernel = None;
                            disable_branch(&rt, &mut tasks, 1, &e);
                            continue;
                        }
                    }
                };

                match feasible {
                    None => (),
                    Some(true) => {
                        branches[branch].stopped = Some(StopReason::WorkerResources.into())
                    }
                    Some(false) => {
                        if !branches[branch].advance_recovery(
                            rt.borrow().limits.rank,
                            if branch == 1 { kernel.as_deref() } else { None },
                        ) {
                            continue;
                        }

                        let mut r = rt.borrow_mut();

                        r.stats.phases += 1;

                        let q = r.stats.mq;

                        r.stats.ceiling_events.push((q, branch, branches[branch].d));
                    }
                }
            }

            if branches.iter().all(|b| b.stopped.is_some()) {
                stop = Some(match branches.as_slice() {
                    [
                        Branch {
                            stopped: Some(reason),
                            ..
                        },
                    ] => reason.clone(),
                    _ => StopReason::BranchesStopped.into(),
                });
                break;
            }
        }

        drop(tasks);
    }

    // One bounded terminal quantum; remaining export/cleanup debt stays owned
    // and visible in Outcome, never represented as completed retirement.
    if let Some(source) = &mut acq
        && let Err(e) = source
            .request_stop("trajectory_stopped")
            .and_then(|_| source.cleanup_quantum(&rt.borrow().positives))
    {
        rt.borrow_mut().stats.adaptive_cleanup_error = Some(e);
    }

    if repaired.is_none()
        && !fatal
        && !recovery.tried()
        && !rt.borrow().zero
        && matches!(
            stop.as_ref(),
            Some(Termination::Stopped(
                StopReason::BranchesStopped
                    | StopReason::WorkerResources
                    | StopReason::CeilingLimit
            ))
        )
        && rt.borrow().slots.iter().all(|s| s.published.is_none())
    {
        match recovery.try_alternate(&rt, alphabet, seeds) {
            Ok(Some(h)) => {
                repaired = Some(h);
                stop = Some(StopReason::RecoveryAudited.into());
            }
            Ok(None) => (),
            Err(e) => {
                fatal = e.is_clock_failure() || e.is_invariant();
                stop = Some(e.into());
            }
        }
    }

    report.context_search = Some(recovery.json(&directed, &admission));

    let mut r = rt.borrow_mut();

    r.stats.guard_blocks = bank.block_count();
    r.stats.guard_rows = bank.guard_rows();
    r.stats.guard_checks = bank.checks.get();
    r.stats.guard_cache_hits = bank.cache_hits.get();
    r.stats.guard_payload_bytes = bank.payload_bytes();
    r.stats.guard_preparation_us = bank.preparation_us;
    r.stats.seed_certificates = bank.seed_certificates;

    let selected = r
        .slots
        .iter()
        .filter(|s| !s.disabled)
        .filter_map(|s| s.published.as_ref().map(|p| (p, s.branch)))
        .min_by_key(|(p, b)| (p.hyp.n, p.hyp.roles.clone(), *b));

    let (hyp, level) = if fatal {
        (None, 0)
    } else if let Some(h) = repaired {
        (Some(h), 0)
    } else if let Some((p, _)) = selected {
        (Some(p.hyp.as_ref().clone()), p.level)
    } else if r.zero {
        (Some(Hyp::zero_with_kernel(alphabet, r.kernel.clone())), 0)
    } else {
        (None, 0)
    };

    let stop = stop.unwrap_or_else(|| {
        RunError::Invariant {
            operation: "missing stop",
        }
        .into()
    });

    let ids = clauses
        .iter()
        .flat_map(|c| c.roots.iter().flat_map(|&t| r.arena.subtrees(t)))
        .collect::<BTreeSet<_>>();

    let certificate_nodes = ids
        .into_iter()
        .map(|i| (i, r.arena.nodes[i].op, r.arena.nodes[i].kids.clone()))
        .collect();

    Outcome {
        acq,
        hyp,
        level,
        stop,
        stats: std::mem::take(&mut r.stats),
        solver,
        raw: std::mem::take(&mut r.raw),
        positives: std::mem::take(&mut r.positives),
        elapsed_us: r.start.elapsed().as_micros(),
        nodes: r.arena.nodes.len(),
        clauses,
        certificate_nodes,
        slot_branches: r.slots.iter().map(|s| s.branch).collect(),
        slot_wm: r.slots.iter().map(|s| s.wm).collect(),
        branch_summary: branches.into_iter().map(|b| (b.d, b.stopped)).collect(),
        wm_certificates,
        slot_dimensions: r
            .slots
            .iter()
            .map(|s| s.xs.iter().map(Vec::len).collect())
            .collect(),
        slot_summary: std::mem::take(&mut r.slots)
            .into_iter()
            .map(|s| {
                let rank = total(&s.xs);
                (s.theta, rank, s.stop)
            })
            .collect(),
    }
}

pub fn learn_recovery_with<'a>(
    alphabet: usize,
    oracle: impl FnMut(&[usize]) -> bool + 'a,
    limits: Limits,
    role_solver: &mut dyn RoleSolver,
    sequential: bool,
    seeds: &[Vec<usize>],
    backend: SharedKernel,
    strategy: Box<dyn crate::CounterexampleSearch>,
) -> SeededOutcome {
    let mut report = SeedReport {
        supplied_words: seeds.len(),
        empty_list_fallback: seeds.is_empty(),
        ..Default::default()
    };

    let outcome = run_recovery(
        alphabet,
        oracle,
        limits,
        role_solver,
        sequential,
        seeds,
        &mut report,
        backend,
        strategy,
    );

    SeededOutcome {
        outcome,
        seeds: report,
    }
}

#[cfg(test)]
#[path = "learner_test.rs"]
mod tests;
