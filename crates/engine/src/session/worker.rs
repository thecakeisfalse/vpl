//! Schedule fixed-role inference, publications and counterexample delivery.

use crate::run_error::{RunError, RunResult};
use crate::session::scheduling::recovery_slot_ceiling;
use crate::session::{Shared, mq, tick};
use inference::Limit as InferenceLimit;
use inference::hypothesis::TreeHypothesis;
use inference::tree::{Arena, TermId};
use inference::{
    Basis, EnumerationStep, FitEvent, FitLimits, RankCertificate, RefinementKind,
    Result as InferenceResult, TermEnumeration, TreeLearner, TreeProposal,
};
use kernel::Kernel;
use model::TreeAutomaton;

/// Borrows the existing runtime; inference owns neither its ledger nor its kernel.
struct WorkerObservations<'r, 'o, 'k, K: Kernel, A: TreeAutomaton + 'k>(&'r Shared<'o, 'k, K, A>);

impl<'k, K: Kernel, A: TreeAutomaton + 'k> inference::Observations<'k, K>
    for WorkerObservations<'_, '_, 'k, K, A>
{
    fn kernel(&self) -> &'k K {
        self.0.borrow().kernel
    }

    fn with_arena<T>(&self, action: impl FnOnce(&mut Arena) -> T) -> T {
        action(&mut self.0.borrow_mut().arena)
    }

    fn limits(&self) -> FitLimits {
        let runtime = self.0.borrow();

        FitLimits {
            rank: runtime.limits.rank,
            word: runtime.limits.word,
        }
    }

    fn paid(&self, word: &[usize]) -> Option<bool> {
        self.0.borrow().raw.get(word).copied()
    }

    async fn query(&self, term: TermId) -> InferenceResult<bool> {
        mq(self.0, term).await.map_err(inference::Error::from)
    }

    async fn checkpoint(&self) -> InferenceResult<()> {
        tick(self.0).await.map_err(inference::Error::from)
    }

    fn event(&self, event: FitEvent) {
        let mut runtime = self.0.borrow_mut();

        match event {
            FitEvent::FitAttempt => runtime.stats.fits += 1,
            FitEvent::Refined(kind) => {
                runtime.stats.refinements += 1;

                match kind {
                    RefinementKind::Native => runtime.stats.native_refinements += 1,
                    RefinementKind::Structural => runtime.stats.structural_refinements += 1,
                }
            }
        }
    }
}

fn pending_counterexample<'k, K: Kernel, A: TreeAutomaton + 'k>(
    rt: &Shared<'_, 'k, K, A>,
    id: usize,
    h: &TreeHypothesis<A>,
) -> RunResult<Option<TermId>> {
    let message = rt.borrow_mut().slots.take_refutation(id);

    if let Some(w) = message {
        let mut r = rt.borrow_mut();
        let v = *r.raw.get(&w).ok_or(RunError::Invariant {
            operation: "uncached refutation",
        })?;

        if h.accepts(&w) != v {
            return r
                .arena
                .encode(&w, h.model().roles())
                .map(Some)
                .map_err(RunError::from);
        }
    }

    Ok(None)
}

pub(crate) async fn recovery_worker<'k, K: Kernel, A: TreeAutomaton + 'k, L>(
    rt: Shared<'_, 'k, K, A>,
    id: usize,
    branch_ceiling: usize,
    mut learner: L,
) -> RunResult<RankCertificate>
where
    L: TreeLearner<'k, K, Automaton = A, Snapshot = Basis, Certificate = RankCertificate>,
{
    let source = WorkerObservations(&rt);

    loop {
        if rt.borrow().slots[id].disabled {
            return Err(InferenceLimit::ConditionalIneligible.into());
        }

        let proposal = inference::propose(&mut learner, &source, |basis| {
            let mut r = rt.borrow_mut();
            r.slots.update_basis(id, &basis);
            recovery_slot_ceiling(r.slots[id].revision, branch_ceiling, r.limits.rank)
        })
        .await?;

        let (automaton, mut ce) = match proposal {
            TreeProposal::SizeLimit(certificate) => return Ok(certificate),
            TreeProposal::Candidate {
                automaton,
                counterexample,
            } => (automaton, counterexample),
        };
        let roles = rt.borrow().slots[id].basis.roles().to_vec();
        let rank = rt.borrow().slots[id].basis.rank();
        let h = TreeHypothesis::from_automaton(roles, automaton, rank)?;

        if ce.is_none() {
            ce = rt.borrow_mut().publication_audit(&h)?;
        }

        if rt.borrow().slots[id].disabled {
            return Err(InferenceLimit::ConditionalIneligible.into());
        }

        if ce.is_none() {
            let revision = {
                let mut r = rt.borrow_mut();
                let rev = r.slots.publish(id, h.clone())?;

                tracing::debug!(
                    event = "publication", slot = id, revision = rev,
                    rank = h.rank(), roles = ?h.model().roles(),
                    mq = r.stats.mq, polls = r.stats.polls,
                    elapsed_us = r.start.elapsed().as_micros(),
                    "Model published"
                );

                rev
            };

            let mut level = 1;

            'search: loop {
                let mut cursor = learner.enumerate(level)?;

                loop {
                    tick(&rt).await?;

                    if let Some(z) = pending_counterexample(&rt, id, &h)? {
                        ce = Some(z);
                        break 'search;
                    }

                    let item = {
                        let mut r = rt.borrow_mut();

                        r.stats.generator += 1;
                        cursor.step(&mut r.arena)?
                    };

                    match item {
                        EnumerationStep::Exhausted => break,
                        EnumerationStep::Pending => continue,
                        EnumerationStep::Term(term) => {
                            ce = learner
                                .term_counterexample(&source, h.model().automaton(), term)
                                .await?;

                            if ce.is_some() {
                                break 'search;
                            }
                        }
                    }
                }

                rt.borrow_mut().slots.complete_level(id, revision, level);
                level += 1;
            }
        }

        rt.borrow_mut().withdraw(id);
        learner
            .refine(
                &source,
                h.model().automaton(),
                ce.ok_or(RunError::Invariant {
                    operation: "missing ce",
                })?,
            )
            .await?;
    }
}
