//! Orchestrate role branches, worker lifetimes and shared learning budgets.

use crate::ConditionalPolicy;
use crate::run_error::{RunError, StopReason, Termination};
use inference::Limit as InferenceLimit;
use kernel::{Kernel, MAX_DIMENSION, Role, RoleConstraints, RoleStep};

use crate::config::Limits;

use crate::session::Stats;
use crate::session::acquisition::{AcquisitionReport, AdaptiveSource};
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
use crate::session::{CONDITIONAL_BRANCH, GENERAL_BRANCH, Runtime, Shared, charge};

use crate::solver::Metrics;
use inference::RoleSolver;
use inference::hypothesis::TreeHypothesis;
use inference::rank_certificates::{Database, Transfer, TransferredBasis};
use inference::tree::{Arena, Op, TermId};
use inference::{Basis, RankCertificate, TermDomain, VpaTreeLearning};
use model::TreeAutomaton;
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
    task::{Context, Poll, Waker},
    time::{Instant, SystemTime},
};

const REFIT_QUANTUM: usize = 64;

fn count_error(error: ::kernel::Error) -> RunError {
    match error {
        ::kernel::Error::ArithmeticLimit => InferenceLimit::KernelLimit { source: error }.into(),
        other => RunError::Kernel(other),
    }
}

/// Final state of one learning slot, independent of other slots' vector lengths.
#[derive(Debug)]
pub struct SlotSummary {
    /// Visibility assignment used by this slot.
    pub roles: Vec<Role>,
    /// Total dimension of its retained observation basis.
    pub rank: usize,
    /// Per-sort dimensions in signature order.
    pub dimensions: Vec<usize>,
    /// Constructor language admitted by the slot's basis.
    pub domain: TermDomain,
    /// Coordinator branch that owns the slot.
    pub branch: usize,
    /// Optional worker stop; a stopped worker may retain a valid publication.
    pub stop: Option<crate::Termination>,
}

pub(crate) struct Outcome<A: TreeAutomaton> {
    pub hyp: Option<TreeHypothesis<A>>,
    pub report: RunReport,
}

pub(crate) struct RunReport {
    pub seeds: SeedReport,
    pub acq: Option<AcquisitionReport>,
    pub level: usize,
    pub stop: Termination,
    pub stats: Stats,
    pub solver: Metrics,
    pub raw: BTreeMap<Vec<usize>, bool>,
    pub positives: Vec<(usize, Vec<usize>)>,
    pub elapsed_us: u128,
    pub nodes: usize,
    pub clauses: Vec<RankCertificate>,
    pub certificate_nodes: Vec<(TermId, Op, Vec<TermId>)>,
    pub slots: Vec<SlotSummary>,
    pub branch_summary: Vec<(usize, Option<Termination>)>,
    pub wm_certificates: Vec<bool>,
}

fn wm_certificate(arena: &Arena, c: &RankCertificate) -> bool {
    c.roots.iter().all(|&root| arena.is_well_matched(root))
}

struct Branch<C: RoleConstraints> {
    d: usize,
    cap: usize,
    live: usize,
    visited: BTreeSet<Vec<Role>>,
    exhausted: bool,
    admission: Option<C::Scan>,
    full: Option<C::Scan>,
    stopped: Option<Termination>,
}

impl<C: RoleConstraints> Branch<C> {
    fn new(cap: usize, live: usize, space: Option<&C>) -> Self {
        Self {
            d: 1,
            cap,
            live,
            visited: BTreeSet::new(),
            exhausted: false,
            admission: space.map(RoleConstraints::scan),
            full: None,
            stopped: None,
        }
    }

    fn reset_scans(&mut self, space: Option<&C>) {
        self.admission = space.map(RoleConstraints::scan);
        self.full = None;
        self.exhausted = false;
    }
}

fn branch_domain(branch: usize, policy: ConditionalPolicy) -> TermDomain {
    if branch == CONDITIONAL_BRANCH && policy == ConditionalPolicy::WellMatchedHypotheses {
        TermDomain::WellMatched
    } else {
        TermDomain::General
    }
}

fn eligible_roles<'k, K: Kernel, A: TreeAutomaton + 'k>(
    rt: &Runtime<'_, 'k, K, A>,
    bank: &mut inference::rank_certificates::Database<'k, K>,
    roles: &[Role],
    branch: usize,
    ceiling: usize,
) -> bool {
    let positives_allow = branch == GENERAL_BRANCH
        || rt
            .positives
            .iter()
            .all(|(_, word)| rt.kernel.balanced(word, roles));

    positives_allow && !bank.excludes(roles, ceiling, branch_domain(branch, rt.limits.conditional))
}

fn initialize_basis<'k, K: Kernel, A: TreeAutomaton + 'k>(
    runtime: &mut Runtime<'_, 'k, K, A>,
    bank: &mut Database<'k, K>,
    roles: &[Role],
    domain: TermDomain,
    seed: &[usize],
    dimension_limit: usize,
) -> Result<TransferredBasis, RunError> {
    let encoded = runtime.arena.encode(seed, roles)?;
    let begin = Instant::now();

    let answer = if runtime.limits.transplant {
        bank.initialize(
            &mut runtime.arena,
            Transfer {
                roles,
                domain,
                seed,
                dimension_limit,
                word_limit: runtime.limits.word,
                paid: &runtime.raw,
            },
        )
    } else {
        Ok(TransferredBasis {
            basis: Basis::seed(roles.to_vec(), domain, encoded),
            rows: 0,
        })
    };

    runtime.stats.transfer_us += begin.elapsed().as_micros();
    answer.map_err(RunError::from)
}

fn retained_slot<'k, K: Kernel, A: TreeAutomaton + 'k>(
    rt: &Runtime<'_, 'k, K, A>,
    branch: usize,
    b: &Branch<K::Constraints>,
    bank: &mut inference::rank_certificates::Database<'k, K>,
) -> Option<usize> {
    rt.slots
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.branch == branch
                && !s.disabled
                && !b.visited.contains(s.basis.roles())
                && eligible_roles(rt, bank, s.basis.roles(), branch, b.d)
        })
        .min_by_key(|(id, s)| (std::cmp::Reverse(s.basis.rank()), *id))
        .map(|(id, _)| id)
}

impl<C: RoleConstraints> Branch<C> {
    fn stop_counts<'k, K: Kernel, A: TreeAutomaton + 'k>(
        &mut self,
        rt: &Shared<'_, 'k, K, A>,
        workers: &mut Workers<'_>,
        space: &mut Option<C>,
        failure: RunError,
    ) -> Result<(), RunError> {
        if !matches!(
            failure,
            RunError::Stopped(StopReason::Inference(InferenceLimit::KernelLimit {
                source: ::kernel::Error::ArithmeticLimit,
            }))
        ) {
            return Err(failure);
        }

        self.stopped = Some(failure.clone().into());
        *space = None;

        let mut runtime = rt.borrow_mut();

        runtime.stats.withdrawals +=
            workers.disable_branch(&mut runtime.slots, CONDITIONAL_BRANCH, &failure);
        Ok(())
    }

    fn advance_recovery(&mut self, cap: usize, space: Option<&C>) -> bool {
        let Some(next) = next_ceiling(self.d, cap) else {
            self.stopped = Some(StopReason::CeilingLimit.into());
            return false;
        };

        self.d = next;
        self.visited.clear();
        self.reset_scans(space);
        true
    }
}

pub(crate) struct RunInput<'a> {
    pub alphabet: usize,
    pub limits: Limits,
    pub sequential: bool,
    pub seeds: &'a [Vec<usize>],
}

pub(crate) struct RunPorts<
    's,
    'k,
    K: Kernel,
    A: TreeAutomaton + 'k,
    F: VpaTreeLearning<'k, K, Automaton = A>,
> {
    pub kernel: &'k K,
    pub tree_learning: &'s F,
    pub role_solver: &'s mut dyn RoleSolver,
    pub strategy: Box<dyn crate::CounterexampleSearch>,
    pub local_search: Box<dyn crate::LocalSearchPolicy + 'k>,
    pub explorer: Option<Box<dyn crate::Explorer<'k, F::Automaton> + 'k>>,
    pub bootstrap: Box<dyn crate::Explorer<'k, F::Automaton> + 'k>,
}

pub(crate) fn learn_recovery_with<
    'o,
    'k: 'o,
    K: Kernel,
    A: TreeAutomaton + 'k,
    F: VpaTreeLearning<'k, K, Automaton = A>,
>(
    input: RunInput<'_>,
    oracle: impl FnMut(&[usize]) -> bool + 'o,
    ports: RunPorts<'_, 'k, K, A, F>,
) -> Outcome<A> {
    let mut seed_report = SeedReport {
        supplied_words: input.seeds.len(),
        empty_list_fallback: input.seeds.is_empty(),
        ..Default::default()
    };
    let RunInput {
        alphabet,
        limits,
        sequential,
        seeds,
    } = input;
    let RunPorts {
        kernel: backend,
        tree_learning,
        role_solver,
        strategy,
        local_search,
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
    let mut recovery = Recovery::new(tree_learning.recovery_adapter(), local_search);
    let mut directed = SearchController::new(strategy);
    let mut admission = Admission::default();
    let mut repaired = None;

    let bootstrapped = if seeds.is_empty() {
        search_bootstrap(&rt, alphabet, bootstrap, &mut seed_report)
    } else {
        seed_bootstrap(&rt, alphabet, seeds, &mut seed_report)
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

    let mut acq = rt
        .borrow()
        .limits
        .adaptive_acq
        .then(|| AdaptiveSource::new(alphabet, &rt));

    let mut branches: Vec<Branch<K::Constraints>> = vec![];

    if alphabet == 0 && positive.is_some() {
        if rt.borrow().limits.rank < 2 {
            stop = Some(InferenceLimit::RankLimit.into());
        } else {
            let candidate = tree_learning
                .constant(rt.borrow().kernel, 0, true)
                .and_then(|automaton| TreeHypothesis::from_automaton(Vec::new(), automaton, 2));

            match candidate {
                Ok(h) => {
                    let x = rt.borrow_mut().arena.encode(&[], &[]);

                    match x {
                        Ok(x) => {
                            let context = rt
                                .borrow_mut()
                                .arena
                                .add(Op::Finish { module: 0 }, &[TermId::HOLE]);

                            match context {
                                Ok(e) => {
                                    rt.borrow_mut().slots.push(Slot {
                                        branch: 0,
                                        basis: Basis::from_components(
                                            vec![],
                                            TermDomain::General,
                                            vec![vec![TermId::EMPTY], vec![x]],
                                            vec![vec![e], vec![TermId::HOLE]],
                                        ),
                                        disabled: false,
                                        published: Some(Published {
                                            hyp: Rc::new(h),
                                            revision: 1,
                                            level: 0,
                                        }),
                                        refutation: None,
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
                Err(error) => {
                    fatal = true;
                    stop = Some(RunError::from(error).into());
                }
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
            Err(RunError::Stopped(StopReason::Inference(InferenceLimit::HeightLimit))) => {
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

        let mut constraints = if dual {
            match backend.role_constraints(alphabet) {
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
                    constraints.as_ref(),
                ));

                if constraints.is_none() {
                    branches[CONDITIONAL_BRANCH].stopped =
                        Some(StopReason::KernelUnavailable.into());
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

                if let Err(e) = result {
                    fatal = e.is_clock_failure() || e.is_invariant();
                    stop = Some(e.into());
                    break 'run;
                }
            }

            if dual && branches[CONDITIONAL_BRANCH].stopped.is_none() {
                while processed < rt.borrow().positives.len() {
                    paid!();

                    let (q, w) = rt.borrow().positives[processed].clone();

                    processed += 1;

                    let Some(space) = constraints.as_mut() else {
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
                                branches[CONDITIONAL_BRANCH].reset_scans(constraints.as_ref());
                            }
                        }
                        Err(e) => {
                            if let Err(error) = branches[CONDITIONAL_BRANCH].stop_counts(
                                &rt,
                                &mut tasks,
                                &mut constraints,
                                e,
                            ) {
                                fatal = true;
                                stop = Some(error.into());
                                break 'run;
                            }
                            break;
                        }
                    }
                }
            }

            tasks.cancel_disabled(&rt.borrow().slots);

            if dual {
                let no_future = tasks.live_in(&rt.borrow().slots, CONDITIONAL_BRANCH) == 0;

                let all = rt.borrow().limits.live_workers;

                let b = if branches[CONDITIONAL_BRANCH].stopped.is_some() && no_future {
                    0
                } else {
                    let nu =
                        alphabet - constraints.as_ref().map(RoleConstraints::rank).unwrap_or(0);
                    conditional_reserve(nu, all)
                };

                if branches[CONDITIONAL_BRANCH].live != b {
                    let mut r = rt.borrow_mut();
                    let q = r.stats.mq;
                    r.stats.reserve_events.push((q, all - b, b));
                }

                branches[CONDITIONAL_BRANCH].live = b;
                branches[0].live = all - b;
            }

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
                let retained = retained_slot(&rt.borrow(), branch, state, &mut bank);

                if retained.is_none() && !capacity {
                    state.exhausted = true;
                    continue;
                }

                paid!();

                let theta = if let Some(id) = retained {
                    Some(rt.borrow().slots[id].basis.roles().to_vec())
                } else if branch == GENERAL_BRANCH {
                    rt.borrow_mut().stats.admission_solver_calls += 1;

                    match admission.step(
                        alphabet,
                        &mut bank,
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

                    let Some(space) = constraints.as_ref() else {
                        fatal = true;
                        stop = Some(
                            RunError::Invariant {
                                operation: "missing count space",
                            }
                            .into(),
                        );
                        break 'run;
                    };

                    match space.step(scan).map_err(count_error) {
                        Ok(RoleStep::Exhausted) => {
                            state.exhausted = true;
                            None
                        }
                        Ok(RoleStep::Candidate(t)) => Some(t),
                        Ok(RoleStep::Pending) => None,
                        Err(e) => {
                            if let Err(error) =
                                state.stop_counts(&rt, &mut tasks, &mut constraints, e)
                            {
                                fatal = true;
                                stop = Some(error.into());
                                break 'run;
                            }
                            continue;
                        }
                    }
                };

                if let Some(theta) = theta {
                    if state.visited.contains(&theta)
                        || !eligible_roles(&rt.borrow(), &mut bank, &theta, branch, state.d)
                    {
                        if branch == GENERAL_BRANCH {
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

                        let domain = branch_domain(branch, mode);
                        let bases = initialize_basis(
                            &mut rt.borrow_mut(),
                            &mut bank,
                            &theta,
                            domain,
                            &seed,
                            state.d,
                        );

                        let TransferredBasis {
                            basis,
                            rows: reused,
                        } = match bases {
                            Ok(v) => v,
                            Err(e) => {
                                if matches!(
                                    e,
                                    RunError::Stopped(StopReason::Inference(
                                        InferenceLimit::HeightLimit | InferenceLimit::WordLimit
                                    ))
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
                            refutation: None,
                            revision: 0,
                            stop: None,
                        })
                    };

                    state.visited.insert(theta);
                    let checkpoint = rt.borrow().slots[id].basis.clone();
                    let tree_learner = tree_learning.restore(checkpoint);
                    let started = tasks.start(
                        &mut rt.borrow_mut().slots,
                        id,
                        Box::pin(recovery_worker(rt.clone(), id, state.d, tree_learner)),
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
                    } else if branch == GENERAL_BRANCH {
                        r.stats.solver_admissions += 1;
                    }
                }
            }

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
                                    branch_domain(b, mode),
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

                if !state.exhausted {
                    continue;
                }

                paid!();

                let feasible = if branch == GENERAL_BRANCH {
                    match admission.step(
                        alphabet,
                        &mut bank,
                        state.d,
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
                    let Some(space) = constraints.as_ref() else {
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

                    match space.step(scan).map_err(count_error) {
                        Ok(RoleStep::Exhausted) => Some(false),
                        Ok(RoleStep::Candidate(t)) => {
                            if eligible_roles(&rt.borrow(), &mut bank, &t, branch, state.d) {
                                Some(true)
                            } else {
                                None
                            }
                        }
                        Ok(RoleStep::Pending) => None,
                        Err(e) => {
                            if let Err(error) =
                                state.stop_counts(&rt, &mut tasks, &mut constraints, e)
                            {
                                fatal = true;
                                stop = Some(error.into());
                                break 'run;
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
                            if branch == CONDITIONAL_BRANCH {
                                constraints.as_ref()
                            } else {
                                None
                            },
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

        if let Some(search) = search {
            rt.borrow_mut().stats.exploration = search.into_report();
        }

        drop(tasks);
    }

    let acq = acq.map(AdaptiveSource::into_report);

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

    seed_report.context_search = Some(recovery.json(&directed, &admission));

    let mut r = rt.borrow_mut();

    r.stats.guard_blocks = bank.block_count();
    r.stats.guard_rows = bank.guard_rows();
    r.stats.guard_checks = bank.checks;
    r.stats.guard_cache_hits = bank.cache_hits;
    r.stats.guard_payload_bytes = bank.payload_bytes();
    r.stats.guard_preparation_us = bank.preparation_us;
    r.stats.seed_certificates = bank.seed_certificates();

    let selected = r
        .slots
        .iter()
        .filter(|s| !s.disabled)
        .filter_map(|s| s.published.as_ref().map(|p| (p, s.branch)))
        .min_by_key(|(p, b)| (p.hyp.rank(), p.hyp.model().roles().to_vec(), *b));

    let (hyp, level) = if fatal {
        (None, 0)
    } else if let Some(h) = repaired {
        (Some(h), 0)
    } else if let Some((p, _)) = selected {
        (Some(p.hyp.as_ref().clone()), p.level)
    } else if r.zero {
        let empty = tree_learning
            .constant(r.kernel, alphabet, false)
            .and_then(|automaton| {
                TreeHypothesis::from_automaton(vec![Role::Internal; alphabet], automaton, 0)
            });

        match empty {
            Ok(hypothesis) => (Some(hypothesis), 0),
            Err(error) => {
                stop = Some(RunError::from(error).into());
                (None, 0)
            }
        }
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
        hyp,
        report: RunReport {
            seeds: seed_report,
            acq,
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
            slots: std::mem::take(&mut r.slots)
                .into_iter()
                .map(|slot| SlotSummary {
                    roles: slot.basis.roles().to_vec(),
                    rank: slot.basis.rank(),
                    dimensions: slot.basis.dimensions().collect(),
                    domain: slot.basis.domain(),
                    branch: slot.branch,
                    stop: slot.stop,
                })
                .collect(),
            branch_summary: branches
                .into_iter()
                .map(|branch| (branch.d, branch.stopped))
                .collect(),
            wm_certificates,
        },
    }
}

#[cfg(test)]
#[path = "run_test.rs"]
mod tests;
