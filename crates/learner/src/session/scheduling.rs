//! Pure rank-ceiling and fair-poll scheduling policy.

const CONDITIONAL_WORKER_CAP: usize = 5;

pub(crate) fn next_ceiling(current: usize, cap: usize) -> Option<usize> {
    if current == 0 || current >= cap {
        return None;
    }
    Some(current.saturating_mul(2).min(cap))
}

pub(crate) fn recovery_slot_ceiling(revision: usize, branch_ceiling: usize, cap: usize) -> usize {
    // revision is incremented only after a full paid-journal publication audit.
    // The branch ceiling still applies to every never-published exploration.
    if revision > 0 { cap } else { branch_ceiling }
}

#[derive(Default)]
pub(crate) struct RefitScheduler {
    after: Option<usize>,
}

impl RefitScheduler {
    // At most `quantum` bonus polls across all eligible slots in one round.
    // Caller first polls every normal task once, then rechecks liveness and
    // publication before each bonus poll. Cursor survives membership changes.
    pub(crate) fn extra_polls(&mut self, mut eligible: Vec<usize>, quantum: usize) -> Vec<usize> {
        eligible.sort_unstable();
        eligible.dedup();

        if eligible.is_empty() || quantum == 0 {
            return vec![];
        }

        let start = self
            .after
            .map(|last| eligible.partition_point(|&id| id <= last))
            .unwrap_or(0)
            % eligible.len();

        let out: Vec<_> = (0..quantum)
            .map(|offset| eligible[(start + offset) % eligible.len()])
            .collect();

        self.after = out.last().copied();
        out
    }
}

pub(crate) fn conditional_reserve(nullity: usize, live: usize) -> usize {
    (0..nullity)
        .fold(1usize, |n, _| {
            n.saturating_mul(kernel::Role::ALL.len())
                .min(CONDITIONAL_WORKER_CAP)
        })
        .min(CONDITIONAL_WORKER_CAP)
        .min(live.saturating_sub(1))
}

#[cfg(test)]
#[path = "scheduling_test.rs"]
mod tests;
