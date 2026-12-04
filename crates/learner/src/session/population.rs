//! Hypothesis publications, refutations and their cooperative worker lifetimes.

use crate::run_error::Result;
use crate::run_error::{RunError, StopReason, Termination};
use crate::session::CONDITIONAL_BRANCH;
use inference::Limit as InferenceLimit;
use inference::hypothesis::TreeHypothesis;
use inference::{Basis, RankCertificate};
use kernel::Kernel;
use model::TreeAutomaton;
use std::{
    collections::BTreeMap,
    future::Future,
    ops::Index,
    pin::Pin,
    rc::Rc,
    task::{Context, Poll},
};

pub(crate) struct Published<A: TreeAutomaton> {
    pub(crate) hyp: Rc<TreeHypothesis<A>>,
    pub(crate) revision: usize,
    pub(crate) level: usize,
}

pub(crate) struct Slot<A: TreeAutomaton> {
    pub(crate) branch: usize,
    pub(crate) basis: Basis,
    pub(crate) disabled: bool,
    pub(crate) published: Option<Published<A>>,
    pub(crate) refutation: Option<Vec<usize>>,
    pub(crate) revision: usize,
    pub(crate) stop: Option<Termination>,
}

/// Read access is immutable; every state transition is owned by this module.
pub(crate) struct Portfolio<A: TreeAutomaton> {
    slots: Vec<Slot<A>>,
}

pub(crate) struct AuditEffects {
    pub(crate) audits: usize,
    pub(crate) withdrawals: usize,
    pub(crate) disabled: usize,
}

pub(crate) struct Refutation {
    pub(crate) kind: &'static str,
    pub(crate) slot: usize,
    pub(crate) revision: usize,
    pub(crate) predicted: bool,
}

impl<A: TreeAutomaton> Default for Portfolio<A> {
    fn default() -> Self {
        Self { slots: Vec::new() }
    }
}

impl<A: TreeAutomaton> Index<usize> for Portfolio<A> {
    type Output = Slot<A>;

    fn index(&self, id: usize) -> &Slot<A> {
        &self.slots[id]
    }
}

impl<A: TreeAutomaton> IntoIterator for Portfolio<A> {
    type Item = Slot<A>;
    type IntoIter = std::vec::IntoIter<Slot<A>>;

    fn into_iter(self) -> Self::IntoIter {
        self.slots.into_iter()
    }
}

impl<A: TreeAutomaton> Portfolio<A> {
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn get(&self, id: usize) -> Option<&Slot<A>> {
        self.slots.get(id)
    }

    pub(crate) fn iter(&self) -> std::slice::Iter<'_, Slot<A>> {
        self.slots.iter()
    }

    pub(crate) fn push(&mut self, slot: Slot<A>) -> usize {
        let id = self.slots.len();

        self.slots.push(slot);
        id
    }

    pub(crate) fn withdraw(&mut self, id: usize) -> bool {
        self.slots[id].published.take().is_some()
    }

    pub(crate) fn update_basis(&mut self, id: usize, basis: &Basis) {
        self.slots[id].basis = basis.snapshot();
    }

    /// Caller has completed the full paid-journal audit without yielding.
    pub(crate) fn publish(&mut self, id: usize, hypothesis: TreeHypothesis<A>) -> Result<usize> {
        let slot = &mut self.slots[id];

        if slot.disabled {
            return Err(InferenceLimit::ConditionalIneligible.into());
        }

        slot.revision += 1;
        slot.refutation = None;
        slot.published = Some(Published {
            hyp: Rc::new(hypothesis),
            revision: slot.revision,
            level: 0,
        });
        Ok(slot.revision)
    }

    pub(crate) fn take_refutation(&mut self, id: usize) -> Option<Vec<usize>> {
        self.slots[id].refutation.take()
    }

    pub(crate) fn complete_level(&mut self, id: usize, revision: usize, level: usize) {
        if let Some(publication) = &mut self.slots[id].published
            && publication.revision == revision
        {
            publication.level = level;
        }
    }

    pub(crate) fn observe(
        &mut self,
        word: &[usize],
        label: bool,
        kernel: &impl Kernel,
        mut emit: impl FnMut(Refutation),
    ) -> AuditEffects {
        let mut effects = AuditEffects {
            audits: 0,
            withdrawals: 0,
            disabled: 0,
        };

        for (id, slot) in self.slots.iter_mut().enumerate() {
            if label
                && slot.branch == CONDITIONAL_BRANCH
                && !slot.disabled
                && !kernel.balanced(word, slot.basis.roles())
            {
                slot.disabled = true;
                slot.stop = Some(InferenceLimit::ConditionalIneligible.into());
                slot.refutation = None;
                effects.disabled += 1;

                if let Some(publication) = slot.published.take() {
                    let predicted = publication.hyp.accepts(word);

                    effects.audits += 1;
                    effects.withdrawals += 1;
                    emit(Refutation {
                        kind: if predicted != label {
                            "refutation"
                        } else {
                            "conditional_withdrawal"
                        },
                        slot: id,
                        revision: publication.revision,
                        predicted,
                    });
                }
            }
        }

        for (id, slot) in self.slots.iter_mut().enumerate() {
            let Some(publication) = &slot.published else {
                continue;
            };

            effects.audits += 1;

            if publication.hyp.accepts(word) == label {
                continue;
            }

            let revision = publication.revision;

            slot.published = None;
            slot.refutation = Some(word.to_vec());
            effects.withdrawals += 1;
            emit(Refutation {
                kind: "refutation",
                slot: id,
                revision,
                predicted: !label,
            });
        }

        effects
    }
}

type Task<'a> = Pin<Box<dyn Future<Output = Result<RankCertificate>> + 'a>>;

/// Tasks are keyed by stable portfolio identity, never aligned parallel vectors.
/// Kept outside Runtime: task futures borrow its shared state, so owning them there
/// would form an Rc cycle. Both halves' transitions are coordinated here.
#[derive(Default)]
pub(crate) struct Workers<'a> {
    tasks: BTreeMap<usize, Task<'a>>,
}

impl<'a> Workers<'a> {
    pub(crate) fn start<A: TreeAutomaton>(
        &mut self,
        portfolio: &mut Portfolio<A>,
        id: usize,
        task: Task<'a>,
    ) -> Result<()> {
        if portfolio[id].disabled || self.tasks.contains_key(&id) {
            return Err(RunError::Invariant {
                operation: "worker already running or disabled",
            });
        }

        portfolio.slots[id].stop = None;
        self.tasks.insert(id, task);
        Ok(())
    }

    pub(crate) fn is_running(&self, id: usize) -> bool {
        self.tasks.contains_key(&id)
    }

    pub(crate) fn running(&self) -> usize {
        self.tasks.len()
    }

    pub(crate) fn live_in<A: TreeAutomaton>(
        &self,
        portfolio: &Portfolio<A>,
        branch: usize,
    ) -> usize {
        self.tasks
            .keys()
            .filter(|&&id| portfolio[id].branch == branch)
            .count()
    }

    pub(crate) fn ids(&self) -> Vec<usize> {
        self.tasks.keys().copied().collect()
    }

    pub(crate) fn refitting<A: TreeAutomaton>(&self, portfolio: &Portfolio<A>) -> Vec<usize> {
        self.tasks
            .keys()
            .copied()
            .filter(|&id| {
                let slot = &portfolio[id];

                !slot.disabled && slot.revision > 0 && slot.published.is_none()
            })
            .collect()
    }

    pub(crate) fn cancel_disabled<A: TreeAutomaton>(&mut self, portfolio: &Portfolio<A>) {
        self.tasks.retain(|&id, _| !portfolio[id].disabled);
    }

    /// Exhaustion removes the task once; retained hypotheses remain independent.
    pub(crate) fn poll(
        &mut self,
        id: usize,
        context: &mut Context<'_>,
    ) -> Option<Poll<Result<RankCertificate>>> {
        let result = self.tasks.get_mut(&id)?.as_mut().poll(context);

        if result.is_ready() {
            self.tasks.remove(&id);
        }

        Some(result)
    }

    /// A local resource stop can preserve a previously audited publication.
    pub(crate) fn stop<A: TreeAutomaton>(
        &mut self,
        portfolio: &mut Portfolio<A>,
        id: usize,
        reason: Termination,
    ) {
        self.tasks.remove(&id);
        portfolio.slots[id].stop = Some(reason);
    }

    pub(crate) fn exclude<A: TreeAutomaton>(
        &mut self,
        portfolio: &mut Portfolio<A>,
        id: usize,
    ) -> bool {
        self.stop(portfolio, id, StopReason::RankClause.into());
        portfolio.withdraw(id)
    }

    pub(crate) fn disable_branch<A: TreeAutomaton>(
        &mut self,
        portfolio: &mut Portfolio<A>,
        branch: usize,
        reason: &RunError,
    ) -> usize {
        let mut withdrawals = 0;

        for id in 0..portfolio.len() {
            if portfolio[id].branch != branch {
                continue;
            }

            self.stop(portfolio, id, reason.clone().into());
            portfolio.slots[id].disabled = true;
            portfolio.slots[id].refutation = None;
            withdrawals += usize::from(portfolio.withdraw(id));
        }

        withdrawals
    }
}

#[cfg(test)]
#[path = "population_test.rs"]
mod tests;
