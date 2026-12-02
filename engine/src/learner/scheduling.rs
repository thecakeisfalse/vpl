//! Pure rank-ceiling and fair-poll scheduling policy.

pub(super) fn next_ceiling(current: usize, cap: usize) -> Option<usize> {
    if current == 0 || current >= cap {
        return None;
    }
    Some(current.saturating_mul(2).min(cap))
}

pub(super) fn recovery_slot_ceiling(revision: usize, branch_ceiling: usize, cap: usize) -> usize {
    // revision is incremented only after a full paid-journal publication audit.
    // The branch ceiling still applies to every never-published exploration.
    if revision > 0 { cap } else { branch_ceiling }
}

#[derive(Default)]
pub(super) struct RefitScheduler {
    after: Option<usize>,
}

impl RefitScheduler {
    // At most `quantum` bonus polls across all eligible slots in one round.
    // Caller first polls every normal task once, then rechecks liveness and
    // publication before each bonus poll. Cursor survives membership changes.
    pub(super) fn extra_polls(&mut self, mut eligible: Vec<usize>, quantum: usize) -> Vec<usize> {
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

pub(super) fn conditional_reserve(nullity: usize, live: usize) -> usize {
    (0..nullity)
        .fold(1usize, |n, _| n.saturating_mul(3).min(5))
        .min(5)
        .min(live.saturating_sub(1))
}

#[cfg(test)]
#[path = "scheduling_test.rs"]
mod tests;
