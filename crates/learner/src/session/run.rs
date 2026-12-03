//! Orchestrate role branches, worker lifetimes and shared learning budgets.

use crate::ConditionalPolicy;
use crate::run_error::{RunError, StopReason, Termination};
use kernel::{Kernel, MAX_DIMENSION, Role};

use crate::config::Limits;

use crate::session::Stats;
use crate::session::acquisition::AdaptiveSource;
use crate::session::bootstrap::SeedReport;

use crate::session::admission::{Admission, Step};
use crate::session::bootstrap::{search_bootstrap, seed_bootstrap};
use crate::session::population::{Published, Slot, Workers};
use crate::session::recovery::Recovery;
use crate::session::scheduling::{
    RefitScheduler, conditional_reserve, next_ceiling, recovery_slot_ceiling,
};
use crate::session::search_control::{ExplorationController, SearchController};
use crate::session::worker::recovery_worker;
use crate::session::{Runtime, charge};

use crate::solver::{Metrics, RoleSolver};
use ::kernel::{CountSpace, RoleScan, RoleStep};
use inference::hypothesis::{Hyp, inv};
use inference::tree::{Arena, Id, Op};
use inference::{Basis, RankCertificate, TermDomain};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
    task::{Context, Poll, Waker},
    time::{Instant, SystemTime},
};

// Fair bonus polls for previously published hypotheses that need refitting.
const REFIT_QUANTUM: usize = 64;

fn count_error(error: ::kernel::Error) -> RunError {
    match error {
        ::kernel::Error::AlphabetLimit { .. } | ::kernel::Error::ArithmeticLimit => {
            RunError::Stopped(StopReason::KernelLimit { source: error })
        }
        other => RunError::Kernel(other),
    }
}

pub struct Outcome<'k, K: Kernel> {
    pub acq: Option<AdaptiveSource>,
    pub hyp: Option<Hyp<'k, K>>,
    pub level: usize,
    pub stop: Termination,
    pub stats: Stats,
    pub solver: Metrics,
    pub raw: BTreeMap<Vec<usize>, bool>,
    pub positives: Vec<(usize, Vec<usize>)>,
    pub elapsed_us: u128,
    pub nodes: usize,
    pub clauses: Vec<RankCertificate>,
    pub certificate_nodes: Vec<(Id, Op, Vec<Id>)>,
    pub slot_summary: Vec<(Vec<Role>, usize, Option<Termination>)>,
    pub slot_dimensions: Vec<Vec<usize>>,
    pub slot_branches: Vec<usize>,
    pub slot_wm: Vec<bool>,
    pub branch_summary: Vec<(usize, Option<Termination>)>,
    pub wm_certificates: Vec<bool>,
}

fn wm_certificate(arena: &Arena, c: &RankCertificate) -> bool {
    c.roots.iter().all(|&root| arena.is_well_matched(root))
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

fn allowed<'k, K: Kernel>(rt: &Runtime<'_, 'k, K>, theta: &[Role], branch: usize) -> bool {
    branch == 0
        || rt
            .positives
            .iter()
            .all(|(_, w)| rt.kernel.balanced(w, theta))
}

fn retained_slot<'k, K: Kernel>(
    rt: &Runtime<'_, 'k, K>,
    branch: usize,
    b: &Branch,
    bank: &inference::rank_certificates::Database<'k, K>,
) -> Option<usize> {
    rt.slots
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.branch == branch
                && !s.disabled
                && !b.visited.contains(s.basis.roles())
                && allowed(rt, s.basis.roles(), branch)
                && !bank.excludes(
                    s.basis.roles(),
                    b.d,
                    branch == 1
                        && rt.limits.conditional == ConditionalPolicy::WellMatchedHypotheses,
                )
        })
        .min_by_key(|(id, s)| (std::cmp::Reverse(s.basis.rank()), *id))
        .map(|(id, _)| id)
}

pub struct SeededOutcome<'k, K: Kernel> {
    pub outcome: Outcome<'k, K>,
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

pub(crate) struct RunInput<'a> {
    pub alphabet: usize,
    pub limits: Limits,
    pub sequential: bool,
    pub seeds: &'a [Vec<usize>],
}

pub(crate) struct RunPorts<'s, 'k, K: Kernel> {
    pub kernel: &'k K,
    pub role_solver: &'s mut dyn RoleSolver,
    pub strategy: Box<dyn crate::CounterexampleSearch>,
    pub explorer: Option<Box<dyn crate::Explorer<'k, K> + 'k>>,
    pub bootstrap: Box<dyn crate::Explorer<'k, K> + 'k>,
}

fn run_recovery<'o, 'k: 'o, K: Kernel>(
    input: RunInput<'_>,
    oracle: impl FnMut(&[usize]) -> bool + 'o,
    report: &mut SeedReport,
    ports: RunPorts<'_, 'k, K>,
) -> Outcome<'k, K> {
    let RunInput {
        alphabet,
        limits,
        sequential,
        seeds,
    } = input;
    let RunPorts {
        kernel: backend,
        role_solver,
        strategy,
        explorer,
        bootstrap,
    } = ports;

    assert!(
        limits.nodes >= 2
            && limits.height > 0
            && limits.rank > 0
            && limits.rank <= MAX_DIMENSION
            && limits.live_workers > 0,
        "validated limits required: nodes={}, height={}, rank={}, live_workers={}",
        limits.nodes,
        limits.height,
        limits.rank,
        limits.live_workers,
    );

    let mode = limits.conditional;
    let dual = mode != ConditionalPolicy::Disabled
        && limits.workers >= 2
        && limits.live_workers >= 2
        && !sequential;

    let rt = Rc::new(RefCell::new(Runtime {
        kernel: backend,
        arena: Arena::new(limits.nodes, limits.height),
        raw: BTreeMap::new(),
        oracle: Box::new(oracle),
        limits,
        stats: Stats::default(),
        start: Instant::now(),
        civil: SystemTime::now(),
        slots: Default::default(),
        zero: true,
        positives: vec![],
        active_branch: None,
    }));

    let mut solver = Metrics::default();
    let mut clauses = vec![];
    let mut wm_certificates = vec![];
    let mut bank = inference::rank_certificates::Database::new(alphabet, backend);
    let mut stop = None;
    let mut positive = None;
    let mut fatal = false;
    let mut recovery = Recovery::default();
    let mut directed = SearchController::new(strategy);
    let mut admission = Admission::default();
    let mut repaired = None;

    let bootstrapped = if seeds.is_empty() {
        search_bootstrap(&rt, alphabet, bootstrap, report)
    } else {
        seed_bootstrap(&rt, alphabet, seeds, report)
    };

    match bootstrapped {
        Ok(word) => positive = Some(word),
        Err(error) => {
            fatal = !seeds.is_empty() || error.is_clock_failure() || error.is_invariant();
            stop = Some(error.into());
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
    let mut acq = rt
        .borrow()
        .limits
        .adaptive_acq
        .then(|| AdaptiveSource::new(alphabet, &rt));

    let mut branches = vec![];

    if alphabet == 0 && positive.is_some() {
        if rt.borrow().limits.rank < 2 {
            stop = Some(StopReason::RankLimit.into());
        } else {
            let h = Hyp::new(
                rt.borrow().kernel,
                model::ModelData {
                    roles: vec![],
                    dimensions: vec![1, 1],
                    tables: [(Op::E(0), vec![1]), (Op::U(0), vec![1])]
                        .into_iter()
                        .collect(),
                    final_vector: 1,
                },
            )
            .expect("the fixed empty-alphabet representation is valid");

            let x = rt.borrow_mut().arena.encode(&[], &[]);

            match x {
                Ok(x) => {
                    let context = rt.borrow_mut().arena.add(Op::U(0), &[1]);

                    match context {
                        Ok(e) => {
                            rt.borrow_mut().slots.push(Slot {
                                branch: 0,
                                basis: Basis::from_components(
                                    vec![],
                                    TermDomain::General,
                                    vec![vec![0], vec![x]],
                                    vec![vec![e], vec![1]],
                                ),
                                disabled: false,
                                published: Some(Published {
                                    hyp: Rc::new(h),
                                    revision: 1,
                                    level: 0,
                                }),
                                mail: None,
                                revision: 1,
                                stop: None,
                            });
                        }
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
            let mut runtime = rt.borrow_mut();
            let max = runtime.limits.word;
            let Runtime { arena, raw, .. } = &mut *runtime;

            bank.add_seed(arena, seed, raw, max)
        };

        match created.map_err(RunError::from) {
            Ok(c) => {
                wm_certificates.push(true);
                clauses.push(c);
            }
            // This particular all-Inner source encoding may exceed a local
            // height cap even when a different role encoding fits. Record the
            // unavailable optimization and let ordinary admission continue;
            // no seed bound is asserted without its checked certificate.
            Err(RunError::Stopped(StopReason::HeightLimit)) => {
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
        let mut tasks = Workers::default();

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

        let mut search = explorer
            .map(|provider| ExplorationController::new(provider, alphabet, Some(&seed), &rt));

        if let Some(search) = &search {
            rt.borrow_mut().stats.exploration = search.report();
        }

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

            if let Some(search) = &mut search
                && search.is_active()
            {
                paid!();

                let result = search.poll(&rt);

                rt.borrow_mut().stats.exploration = search.report();

                if let Err(e) = result {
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
                            {
                                let mut r = rt.borrow_mut();
                                r.stats.withdrawals += tasks.disable_branch(&mut r.slots, 1, &e);
                            }
                            break;
                        }
                    }
                }
            }

            tasks.cancel_disabled(&rt.borrow().slots);

            if dual {
                let no_future = tasks.live_in(&rt.borrow().slots, 1) == 0;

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
            for (branch, state) in branches.iter_mut().enumerate() {
                if state.stopped.is_some() {
                    continue;
                }

                let live = tasks.live_in(&rt.borrow().slots, branch);

                if live >= state.live || state.exhausted {
                    continue;
                }

                let count = rt
                    .borrow()
                    .slots
                    .iter()
                    .filter(|s| s.branch == branch)
                    .count();

                let capacity = count < state.cap;
                let retained = retained_slot(&rt.borrow(), branch, state, &bank);

                if retained.is_none() && !capacity {
                    state.exhausted = true;
                    continue;
                }

                paid!();

                let theta = if let Some(id) = retained {
                    Some(rt.borrow().slots[id].basis.roles().to_vec())
                } else if branch == 0 {
                    rt.borrow_mut().stats.admission_solver_calls += 1;

                    match admission.step(
                        alphabet,
                        &bank,
                        state.d,
                        Some(&state.visited),
                        role_solver,
                        &mut solver,
                    ) {
                        Ok(Step::Found(t)) => Some(t),
                        Ok(Step::Exhausted) => {
                            state.exhausted = true;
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

                    let Some(scan) = state.admission.as_mut() else {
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
                            state.exhausted = true;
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

                            state.stopped = Some(e.clone().into());
                            kernel = None;
                            {
                                let mut r = rt.borrow_mut();
                                r.stats.withdrawals += tasks.disable_branch(&mut r.slots, 1, &e);
                            }
                            continue;
                        }
                    }
                };

                if let Some(theta) = theta {
                    if state.visited.contains(&theta)
                        || !allowed(&rt.borrow(), &theta, branch)
                        || bank.excludes(
                            &theta,
                            state.d,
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
                        .position(|s| s.branch == branch && s.basis.roles() == theta);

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

                        let encoded = rt
                            .borrow_mut()
                            .arena
                            .encode(&seed, &theta)
                            .map_err(RunError::from);

                        let x = match encoded {
                            Ok(x) => x,
                            Err(e) => {
                                if matches!(
                                    e,
                                    RunError::Stopped(StopReason::HeightLimit)
                                        | RunError::Stopped(StopReason::WordLimit)
                                ) {
                                    state.visited.insert(theta.clone());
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

                        let domain =
                            if branch == 1 && mode == ConditionalPolicy::WellMatchedHypotheses {
                                TermDomain::WellMatched
                            } else {
                                TermDomain::General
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
                                    inference::rank_certificates::Transfer {
                                        roles: &theta,
                                        domain,
                                        seed: &seed,
                                        dimension_limit: state.d,
                                        word_limit: limits.word,
                                        paid: raw,
                                    },
                                )
                            } else {
                                Ok(inference::rank_certificates::TransferredBasis {
                                    basis: Basis::seed(theta.clone(), domain, x),
                                    rows: 0,
                                })
                            };

                            r.stats.transfer_us += begin.elapsed().as_micros();
                            answer.map_err(RunError::from)
                        };

                        let inference::rank_certificates::TransferredBasis {
                            basis,
                            rows: reused,
                        } = match bases {
                            Ok(v) => v,
                            Err(e) => {
                                if matches!(
                                    e,
                                    RunError::Stopped(StopReason::HeightLimit)
                                        | RunError::Stopped(StopReason::WordLimit)
                                ) {
                                    state.visited.insert(theta.clone());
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

                        r.stats.initial_rank_sum += basis.rank();

                        if reused > 0 {
                            r.stats.transferred_workers += 1;
                            r.stats.transferred_rows += reused;
                        }

                        r.slots.push(Slot {
                            branch,
                            basis,
                            disabled: false,
                            published: None,
                            mail: None,
                            revision: 0,
                            stop: None,
                        })
                    };

                    state.visited.insert(theta);
                    let started = tasks.start(
                        &mut rt.borrow_mut().slots,
                        id,
                        Box::pin(recovery_worker(rt.clone(), id, state.d)),
                    );

                    if let Err(error) = started {
                        fatal = true;
                        stop = Some(error.into());
                        break 'run;
                    }

                    let live = tasks.running();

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
            let eligible = tasks.refitting(&rt.borrow().slots);

            let bonus = refit_scheduler.extra_polls(eligible, REFIT_QUANTUM);
            let order = tasks
                .ids()
                .into_iter()
                .map(|id| (id, false))
                .chain(bonus.into_iter().map(|id| (id, true)));

            for (id, extra) in order {
                if extra && rt.borrow().slots[id].published.is_some() {
                    continue;
                }

                tasks.cancel_disabled(&rt.borrow().slots);

                if !tasks.is_running(id) {
                    continue;
                }

                paid!();

                let branch = rt.borrow().slots[id].branch;

                {
                    let mut r = rt.borrow_mut();
                    r.active_branch = Some(branch);
                    r.stats.branch_polls[branch] += 1;
                }

                let result = tasks.poll(id, &mut cx);

                rt.borrow_mut().active_branch = None;

                if rt.borrow().slots[id].disabled {
                    tasks.cancel_disabled(&rt.borrow().slots);
                    continue;
                }

                if let Some(Poll::Ready(result)) = result {
                    match result {
                        Ok(c) => {
                            if inv(rt.borrow().kernel, &c.basis).is_err() {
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
                                    r.slots[j].basis.roles(),
                                    recovery_slot_ceiling(
                                        r.slots[j].revision,
                                        branches[b].d,
                                        r.limits.rank,
                                    ),
                                    b == 1 && mode == ConditionalPolicy::WellMatchedHypotheses,
                                ) {
                                    r.stats.withdrawals +=
                                        usize::from(tasks.exclude(&mut r.slots, j));
                                }
                            }
                        }
                        Err(e) => {
                            let global = e.is_global_stop();
                            let local = e.is_worker_stop();

                            tasks.stop(&mut rt.borrow_mut().slots, id, e.clone().into());

                            if global || !local {
                                fatal = !global;
                                stop = Some(e.into());
                                break 'run;
                            }
                        }
                    }
                }
            }

            for (branch, state) in branches.iter_mut().enumerate() {
                if state.stopped.is_some() {
                    continue;
                }

                if tasks.live_in(&rt.borrow().slots, branch) > 0 {
                    continue;
                }

                // Do not confuse a slow one-vector admission cursor with exhaustion.
                if !state.exhausted {
                    continue;
                }

                paid!();

                let feasible = if branch == 0 {
                    match admission.step(alphabet, &bank, state.d, None, role_solver, &mut solver) {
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
                    let scan = state.full.get_or_insert_with(|| space.scan());

                    rt.borrow_mut().stats.kernel_examined += 1;

                    match scan.step().map_err(count_error) {
                        Ok(RoleStep::Exhausted) => Some(false),
                        Ok(RoleStep::Candidate(t)) => {
                            if allowed(&rt.borrow(), &t, 1)
                                && !bank.excludes(
                                    &t,
                                    state.d,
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

                            state.stopped = Some(e.clone().into());
                            kernel = None;
                            {
                                let mut r = rt.borrow_mut();
                                r.stats.withdrawals += tasks.disable_branch(&mut r.slots, 1, &e);
                            }
                            continue;
                        }
                    }
                };

                match feasible {
                    None => (),
                    Some(true) => state.stopped = Some(StopReason::WorkerResources.into()),
                    Some(false) => {
                        if !state.advance_recovery(
                            rt.borrow().limits.rank,
                            if branch == 1 { kernel.as_deref() } else { None },
                        ) {
                            continue;
                        }

                        let mut r = rt.borrow_mut();

                        r.stats.phases += 1;

                        let q = r.stats.mq;

                        r.stats.ceiling_events.push((q, branch, state.d));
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

    if let Some(source) = &mut acq {
        source.stop();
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
    r.stats.seed_certificates = bank.seed_certificates();

    let selected = r
        .slots
        .iter()
        .filter(|s| !s.disabled)
        .filter_map(|s| s.published.as_ref().map(|p| (p, s.branch)))
        .min_by_key(|(p, b)| (p.hyp.model.rank(), p.hyp.model.roles().to_vec(), *b));

    let (hyp, level) = if fatal {
        (None, 0)
    } else if let Some(h) = repaired {
        (Some(h), 0)
    } else if let Some((p, _)) = selected {
        (Some(p.hyp.as_ref().clone()), p.level)
    } else if r.zero {
        (Some(Hyp::zero_with_kernel(alphabet, r.kernel)), 0)
    } else {
        (None, 0)
    };

    let stop = stop.unwrap_or_else(|| {
        RunError::Invariant {
            operation: "missing stop",
        }
        .into()
    });

    let certificate_nodes = r
        .arena
        .certificate_nodes(clauses.iter().flat_map(|c| c.roots.iter().copied()));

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
        nodes: r.arena.len(),
        clauses,
        certificate_nodes,
        slot_branches: r.slots.iter().map(|s| s.branch).collect(),
        slot_wm: r
            .slots
            .iter()
            .map(|s| s.basis.domain() == TermDomain::WellMatched)
            .collect(),
        branch_summary: branches.into_iter().map(|b| (b.d, b.stopped)).collect(),
        wm_certificates,
        slot_dimensions: r
            .slots
            .iter()
            .map(|s| s.basis.dimensions().collect())
            .collect(),
        slot_summary: std::mem::take(&mut r.slots)
            .into_iter()
            .map(|s| {
                let rank = s.basis.rank();
                (s.basis.roles().to_vec(), rank, s.stop)
            })
            .collect(),
    }
}

pub(crate) fn learn_recovery_with<'o, 'k: 'o, K: Kernel>(
    input: RunInput<'_>,
    oracle: impl FnMut(&[usize]) -> bool + 'o,
    ports: RunPorts<'_, 'k, K>,
) -> SeededOutcome<'k, K> {
    let mut report = SeedReport {
        supplied_words: input.seeds.len(),
        empty_list_fallback: input.seeds.is_empty(),
        ..Default::default()
    };
    let outcome = run_recovery(input, oracle, &mut report, ports);

    SeededOutcome {
        outcome,
        seeds: report,
    }
}

#[cfg(test)]
#[path = "run_test.rs"]
mod tests;
