//! Replaceable proposal policy for the bounded local learning family.

use crate::Error;
use crate::role_candidates::BracketHint;
use kernel::Role;
use std::collections::{BTreeMap, BTreeSet};

/// A proposed nesting experiment anchored in a previously paid positive word.
#[derive(Clone, Debug)]
pub struct BracketAnchor {
    /// Previously observed positive word.
    pub word: Vec<usize>,
    /// Position of the proposed call in the word.
    pub call_position: usize,
    /// Position of the proposed return in the word.
    pub return_position: usize,
}

/// Read-only finite word graph used to generate local validation candidates.
/// State identifiers belong to this graph; no membership queries are performed.
pub trait LocalGraph {
    /// Entry state of the graph.
    fn initial_state(&self) -> usize;
    /// Successor for one symbol, absent when there is no transition.
    fn transition(&self, state: usize, symbol: usize) -> Option<usize>;
    /// Whether a graph state can end a word.
    fn is_accepting(&self, state: usize) -> bool;
}

/// Inputs to one bounded local proposal attempt, without membership access.
pub struct LocalProbe<'a> {
    /// Validation round selected by the coordinator.
    pub round: usize,
    /// Candidate position in the current admitted family.
    pub model_index: usize,
    /// Attempt within the current model and round.
    pub attempt: usize,
    /// Maximum word length accepted by the coordinator.
    pub word_limit: usize,
    /// Previously paid positive words.
    pub positives: &'a [Vec<usize>],
    /// Visibility assignment of the current candidate.
    pub roles: &'a [Role],
    /// Read-only graph underlying the candidate.
    pub graph: &'a dyn LocalGraph,
    /// Prediction through the checked candidate; inputs must use its alphabet.
    pub predict: &'a dyn Fn(&[usize]) -> bool,
}

/// Proposal choices for local fitting, independent of queries and model admission.
/// Methods must return after bounded work. The coordinator validates proposals,
/// obtains actual labels and retains its own query and work limits.
/// Policy failures propagate with their original cause.
pub trait LocalSearchPolicy {
    /// Propose bracket experiments over paid positives.
    fn anchors(
        &mut self,
        positives: &[Vec<usize>],
        word_limit: usize,
    ) -> Result<Vec<BracketAnchor>, Error>;

    /// Propose visibility assignments; the supplied predicate performs no queries.
    fn roles(
        &mut self,
        alphabet_size: usize,
        positives: &[Vec<usize>],
        hints: &[BracketHint],
        balanced: &dyn Fn(&[usize], &[Role]) -> bool,
    ) -> Result<Vec<Vec<Role>>, Error>;

    /// Propose internal separators used to retain local predecessor information.
    fn separators(
        &mut self,
        alphabet_size: usize,
        positives: &[Vec<usize>],
    ) -> Result<Vec<usize>, Error>;

    /// Propose one word for the coordinator to validate and test.
    fn propose(&mut self, input: &LocalProbe<'_>) -> Result<Option<Vec<usize>>, Error>;
}

/// Standard nesting controls, conservative role beam and mutation/graph probes.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultLocalSearch;

impl LocalSearchPolicy for DefaultLocalSearch {
    fn anchors(
        &mut self,
        positives: &[Vec<usize>],
        word_limit: usize,
    ) -> Result<Vec<BracketAnchor>, Error> {
        Ok(pair_anchors(positives, word_limit))
    }

    fn roles(
        &mut self,
        alphabet_size: usize,
        positives: &[Vec<usize>],
        hints: &[BracketHint],
        balanced: &dyn Fn(&[usize], &[Role]) -> bool,
    ) -> Result<Vec<Vec<Role>>, Error> {
        Ok(propose_roles(alphabet_size, hints, positives, balanced))
    }

    fn separators(
        &mut self,
        alphabet_size: usize,
        positives: &[Vec<usize>],
    ) -> Result<Vec<usize>, Error> {
        Ok(separator_candidates(alphabet_size, positives))
    }

    fn propose(&mut self, input: &LocalProbe<'_>) -> Result<Option<Vec<usize>>, Error> {
        let serial = input.round * PROBES_PER_ROUND + input.attempt;

        Ok(if input.attempt < MUTATION_PROBES {
            mutation(
                input.positives,
                serial + input.model_index * MUTATION_SEED_STRIDE,
                input.word_limit,
            )
        } else {
            walk(
                input.graph,
                input.roles,
                input.predict,
                serial + input.model_index * WALK_SEED_STRIDE,
            )
        })
    }
}

pub(crate) const PROBES_PER_ROUND: usize = 8;
const MUTATION_PROBES: usize = 4;
const MUTATION_SEED_STRIDE: usize = 17;
const WALK_SEED_STRIDE: usize = 71;
const WALK_SEED_MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;
const ANCHOR_SOURCE_LIMIT: usize = 128;
const PRIORITY_WORK_FACTOR: usize = 4;
const ANCHOR_COVERAGE_TARGET: usize = 3;
const ROLE_HINT_LIMIT: usize = 32;
const ROLE_BEAM_LIMIT: usize = 32;
const ROLE_PROPOSAL_LIMIT: usize = 12;
const SEPARATOR_FREQUENCY_DIVISOR: usize = 12;
pub(crate) const SEPARATOR_CANDIDATE_LIMIT: usize = 3;
const MIN_WALK_LENGTH: usize = 2;
const WALK_LENGTH_VARIANTS: usize = 46;
const WALK_STEPS: usize = 64;
const WALK_STACK_LIMIT: usize = 8;
const MUTATION_SPAN_LIMIT: usize = 12;

pub(crate) const MAX_PAIR_ANCHORS: usize = 384;
const MAX_ANCHOR_WORK: usize = 120_000;

pub(crate) fn insert_pair(
    word: &[usize],
    lo: usize,
    hi: usize,
    left: usize,
    right: usize,
    word_limit: usize,
) -> Option<Vec<usize>> {
    if word.len() + left + right > word_limit {
        return None;
    }

    let mut result = word[..lo].to_vec();

    result.extend(std::iter::repeat_n(word[lo], left));
    result.extend_from_slice(&word[lo..=hi]);
    result.extend(std::iter::repeat_n(word[hi], right));
    result.extend_from_slice(&word[hi + 1..]);
    Some(result)
}

fn pair_anchors(positives: &[Vec<usize>], word_limit: usize) -> Vec<BracketAnchor> {
    let sources: Vec<_> = positives
        .iter()
        .filter(|w| w.len() <= word_limit)
        .take(ANCHOR_SOURCE_LIMIT)
        .collect();

    let mut anchors = Vec::new();
    let mut types = BTreeMap::<(usize, usize), usize>::new();
    let mut symbols = Vec::new();

    for word in &sources {
        for &a in word.iter() {
            if !symbols.contains(&a) {
                symbols.push(a);
            }
        }
    }

    let mut priority = Vec::new();
    let mut priority_work = 0;

    'pairs: for &call in &symbols {
        for &return_ in &symbols {
            if call == return_ {
                continue;
            }

            let mut valid = true;
            let mut occurrences = 0;
            let mut anchor: Option<(usize, usize, usize)> = None;

            for (source, word) in sources.iter().enumerate() {
                let mut stack = Vec::new();

                for (i, &a) in word.iter().enumerate() {
                    priority_work += 1;

                    if priority_work > MAX_ANCHOR_WORK * PRIORITY_WORK_FACTOR {
                        break 'pairs;
                    }

                    if a == call {
                        stack.push(i);
                        occurrences += 1;
                    }

                    if a == return_ {
                        if let Some(lo) = stack.pop() {
                            if anchor.is_none_or(|(_, old_lo, old_hi)| i - lo < old_hi - old_lo) {
                                anchor = Some((source, lo, i));
                            }
                        } else {
                            valid = false;
                            break;
                        }
                    }
                }

                if !valid || !stack.is_empty() {
                    valid = false;
                    break;
                }
            }

            if valid
                && occurrences != 0
                && let Some(anchor) = anchor
            {
                priority.push((occurrences, anchor));
            }
        }
    }

    priority.sort_by_key(|(count, _)| std::cmp::Reverse(*count));

    for (_, (source, lo, hi)) in priority.into_iter().take(MAX_PAIR_ANCHORS / 2) {
        let word = sources[source];
        types.insert((word[lo], word[hi]), 1);
        anchors.push(BracketAnchor {
            word: word.clone(),
            call_position: lo,
            return_position: hi,
        });
    }

    let mut work = 0;

    for width in 1..word_limit {
        for word in &sources {
            for lo in 0..word.len().saturating_sub(width) {
                work += 1;

                if work > MAX_ANCHOR_WORK || anchors.len() >= MAX_PAIR_ANCHORS {
                    return anchors;
                }

                let hi = lo + width;

                if word[lo] == word[hi] {
                    continue;
                }

                let count = types.entry((word[lo], word[hi])).or_default();

                if *count < ANCHOR_COVERAGE_TARGET {
                    *count += 1;
                    anchors.push(BracketAnchor {
                        word: (*word).clone(),
                        call_position: lo,
                        return_position: hi,
                    });
                }
            }
        }
    }

    anchors
}

fn propose_roles(
    alphabet: usize,
    hints: &[BracketHint],
    positives: &[Vec<usize>],
    balanced: &dyn Fn(&[usize], &[Role]) -> bool,
) -> Vec<Vec<Role>> {
    let mut beam = vec![vec![Role::Internal; alphabet]];

    for hint in hints.iter().take(ROLE_HINT_LIMIT) {
        let mut next = beam.clone();

        for roles in &beam {
            if roles[hint.call] != Role::Return && roles[hint.return_] != Role::Call {
                let mut roles = roles.clone();
                roles[hint.call] = Role::Call;
                roles[hint.return_] = Role::Return;
                if !next.contains(&roles) {
                    next.push(roles);
                }
            }
        }

        next.sort_by_key(|roles| {
            (
                positives
                    .iter()
                    .filter(|word| !balanced(word, roles))
                    .count(),
                std::cmp::Reverse(roles.iter().filter(|&&r| r != Role::Internal).count()),
            )
        });
        next.truncate(ROLE_BEAM_LIMIT);
        beam = next;
    }

    let mut out = vec![vec![Role::Internal; alphabet]];

    for roles in beam {
        if positives.iter().all(|word| balanced(word, &roles)) && !out.contains(&roles) {
            out.push(roles);

            if out.len() >= ROLE_PROPOSAL_LIMIT {
                break;
            }
        }
    }

    out
}

fn separator_candidates(alphabet: usize, positives: &[Vec<usize>]) -> Vec<usize> {
    let mut counts = vec![0usize; alphabet];
    let mut left = vec![BTreeSet::new(); alphabet];
    let mut right = vec![BTreeSet::new(); alphabet];
    let mut total = 0;

    for word in positives {
        total += word.len();

        for (i, &a) in word.iter().enumerate() {
            counts[a] += 1;

            if i > 0 {
                left[a].insert(word[i - 1]);
            }

            if i + 1 < word.len() {
                right[a].insert(word[i + 1]);
            }
        }
    }

    let mut candidates: Vec<_> = (0..alphabet)
        .filter(|&a| {
            counts[a] >= 2
                && counts[a] * SEPARATOR_FREQUENCY_DIVISOR >= total
                && left[a].len() >= 2
                && right[a].len() >= 2
        })
        .collect();

    candidates.sort_by_key(|&a| std::cmp::Reverse(counts[a] * left[a].len() * right[a].len()));
    candidates.truncate(SEPARATOR_CANDIDATE_LIMIT);
    candidates
}

fn walk(
    graph: &dyn LocalGraph,
    roles: &[Role],
    predict: &dyn Fn(&[usize]) -> bool,
    serial: usize,
) -> Option<Vec<usize>> {
    let mut word = Vec::new();
    let mut last = graph.initial_state();
    let mut stack = Vec::new();
    let mut random = (serial as u64)
        .wrapping_add(1)
        .wrapping_mul(WALK_SEED_MULTIPLIER);
    let minimum_length = MIN_WALK_LENGTH + serial % WALK_LENGTH_VARIANTS;

    for step in 0..WALK_STEPS {
        let mut next = Vec::new();

        for (a, &role) in roles.iter().enumerate() {
            let Some(next_state) = graph.transition(last, a) else {
                continue;
            };
            if role == Role::Return && stack.is_empty() {
                continue;
            }

            if role == Role::Call && stack.len() >= WALK_STACK_LIMIT {
                continue;
            }

            next.push((a, next_state));
        }

        if next.is_empty() {
            break;
        }

        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;

        let closing: Vec<_> = next
            .iter()
            .copied()
            .filter(|&(a, _)| roles[a] == Role::Return)
            .collect();

        let choices = if step >= minimum_length && !closing.is_empty() {
            &closing
        } else {
            &next
        };

        let (a, next_state) = choices[random as usize % choices.len()];

        match roles[a] {
            Role::Call => stack.push(a),
            Role::Return => {
                stack.pop();
            }
            _ => {}
        }

        word.push(a);
        last = next_state;

        if step + 1 >= minimum_length
            && stack.is_empty()
            && graph.is_accepting(last)
            && predict(&word)
        {
            return Some(word);
        }
    }

    (graph.is_accepting(last) && predict(&word)).then_some(word)
}

#[derive(Clone, Copy)]
enum Mutation {
    Delete,
    Duplicate,
    AppendPositive,
    SwapAdjacent,
}

fn mutation(positives: &[Vec<usize>], serial: usize, word_limit: usize) -> Option<Vec<usize>> {
    let source = &positives[serial % positives.len()];
    let case = serial / positives.len();

    if source.is_empty() {
        return None;
    }

    let lo = case % source.len();
    let width = 1 + (case / source.len()) % source.len().min(MUTATION_SPAN_LIMIT);
    let hi = (lo + width).min(source.len());
    let mut word = source.clone();

    let mutation = [
        Mutation::Delete,
        Mutation::Duplicate,
        Mutation::AppendPositive,
        Mutation::SwapAdjacent,
    ][(case / (source.len() * MUTATION_SPAN_LIMIT)) % 4];

    match mutation {
        Mutation::Delete => {
            word.drain(lo..hi);
        }
        Mutation::Duplicate => {
            word.splice(lo..lo, source[lo..hi].iter().copied());
        }
        Mutation::AppendPositive => {
            word.extend_from_slice(&positives[(serial + 1) % positives.len()]);
        }
        Mutation::SwapAdjacent => {
            if lo + 1 < word.len() {
                word.swap(lo, lo + 1);
            }
        }
    }

    (word.len() <= word_limit).then_some(word)
}
