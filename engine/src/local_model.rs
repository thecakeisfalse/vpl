//! Independent, bounded strict-local VPA proposal search.
//!
//! The caller supplies already-paid membership evidence. New labels come only
//! from `probe`; all are returned for admission/accounting. Models combine a
//! minimized token-bigram DFA with optional actively tested visible bracket
//! roles. The existing Hyp evaluator is used for every admission comparison.
//! This finite hypothesis family is not complete for VPL and finite admission
//! is not equivalence. In particular, long-range finite-state correlations and
//! balanced syntax not exposed by symbol-pair pumping can escape this family.

use crate::run_error::{RunError, StopReason};
use crate::tree::{Op, signature};
use crate::{algebra::Hyp, membership::MembershipCache};
use kernel::Role;
use kernel::SharedKernel;
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_QUERIES: usize = 8_000;
const MAX_WORD: usize = 512;
const MAX_ALPHABET: usize = 128;
const MAX_PAIR_ANCHORS: usize = 384;
const MAX_ANCHOR_WORK: usize = 120_000;
const MAX_MODELS: usize = 12;
const MAX_TENSOR_CELLS: usize = 2_000_000;
const VALIDATION_ROUNDS: usize = 256;

#[derive(Clone, Debug)]
pub struct BracketHint {
    pub call: usize,
    pub return_: usize,
    /// Two nested duplications passed and both single-sided insertions failed.
    pub confirmed_controls: bool,
}

#[derive(Debug)]
pub struct SearchResult {
    /// Every model agrees with every row of `evidence` under Hyp::accepts.
    pub hypotheses: Vec<Hyp>,
    /// Supplied labels plus all fresh labels, distinct, in admission order.
    pub evidence: Vec<(Vec<usize>, bool)>,
    /// Distinct calls made by this module; supplied evidence costs no new call.
    pub queries: usize,
    pub bracket_hints: Vec<BracketHint>,
    pub rejected_models: usize,
}

/// Infer audited candidate Hyp values from opaque, contiguous symbol IDs.
///
/// The alphabet size is public interface information, not a role assignment.
/// Evidence must be previously paid, pure/stable Boolean membership answers;
/// the caller retains their provenance. Conflicting labels/out-of-alphabet
/// IDs are errors. No target grammar, old model, tokenizer, or corpus is read.
pub fn search_with_kernel(
    alphabet_size: usize,
    evidence: &[(Vec<usize>, bool)],
    probe: impl FnMut(&[usize]) -> Result<bool, RunError>,
    kernel: SharedKernel,
) -> Result<SearchResult, RunError> {
    if alphabet_size > MAX_ALPHABET {
        return Err(RunError::LocalAlphabetLimit {
            maximum: MAX_ALPHABET,
        });
    }

    let mut oracle = MembershipCache::new(probe, MAX_WORD, MAX_QUERIES);

    for (word, label) in evidence {
        if word.iter().any(|&a| a >= alphabet_size) {
            return Err(RunError::LocalModelEvidenceSymbolOutsideAlphabet);
        }

        oracle
            .seed(word, *label)
            .map_err(|_| RunError::LocalModelConflictingSuppliedMembershipLabels)?;
    }

    let positives: Vec<_> = oracle
        .evidence()
        .iter()
        .filter(|(_, b)| *b)
        .map(|(w, _)| w.clone())
        .collect();

    if positives.is_empty() {
        return Ok(SearchResult {
            hypotheses: Vec::new(),
            evidence: oracle.take_evidence(),
            queries: 0,
            bracket_hints: Vec::new(),
            rejected_models: 0,
        });
    }

    let anchors = pair_anchors(&positives);
    let mut hints = Vec::new();

    for (word, lo, hi) in anchors {
        let call = word[lo];
        let return_ = word[hi];

        if hints
            .iter()
            .any(|h: &BracketHint| h.call == call && h.return_ == return_)
        {
            continue;
        }

        // All controls use the same paid seed and same interior fragment.
        let Some(twice) = insert_pair(&word, lo, hi, 1, 1) else {
            continue;
        };

        if oracle.ask(twice)? != Some(true) {
            continue;
        }

        let Some(left_only) = insert_pair(&word, lo, hi, 1, 0) else {
            continue;
        };
        let Some(right_only) = insert_pair(&word, lo, hi, 0, 1) else {
            continue;
        };

        if oracle.ask(left_only)? != Some(false) || oracle.ask(right_only)? != Some(false) {
            continue;
        }

        let Some(thrice) = insert_pair(&word, lo, hi, 2, 2) else {
            continue;
        };

        if oracle.ask(thrice)? == Some(true) {
            hints.push(BracketHint {
                call,
                return_,
                confirmed_controls: true,
            });
        }
    }

    // Include new True controls when fitting local order. Thus an actively
    // discovered true adjacency cannot be silently forgotten by the model.
    let positives: Vec<_> = oracle
        .evidence()
        .iter()
        .filter(|(_, b)| *b)
        .map(|(w, _)| w.clone())
        .collect();

    let separators = separator_candidates(alphabet_size, &positives);
    let mut locals = vec![Local::from_positives(alphabet_size, &positives, None)];

    for &separator in &separators {
        locals.push(Local::from_positives(
            alphabet_size,
            &positives,
            Some(separator),
        ));
    }

    let role_proposals = propose_roles(alphabet_size, &hints, &positives, kernel.as_ref());
    let mut models = Vec::new();
    let mut rejected = 0;

    for roles in role_proposals {
        for (local_id, local) in locals.iter().enumerate() {
            if models.len() >= MAX_MODELS {
                break;
            }

            if local.separator.is_some_and(|a| roles[a] != Role::Internal) {
                continue;
            }

            match local.export(roles.clone(), &positives, kernel.clone()) {
                Ok(model) => {
                    if agrees(&model, oracle.evidence()) {
                        models.push((model, local_id));
                    } else {
                        rejected += 1;
                    }
                }
                Err(reason)
                    if matches!(
                        reason,
                        RunError::PositiveHasBottomReturnForProposedRoles
                            | RunError::PositiveHasPendingCallForProposedRoles
                            | RunError::Stopped(StopReason::LocalReachabilityWorkCap)
                            | RunError::Stopped(StopReason::LocalHypTensorCellCap)
                    ) || matches!(reason, RunError::LocalDimensionLimit { .. }) =>
                {
                    // This candidate is outside the bounded local family.
                    continue;
                }
                Err(reason) => {
                    return Err(RunError::InvariantContext {
                        operation: "local model export",
                        source: reason.into(),
                    });
                }
            }
        }
    }

    // Mutations and graph walks are proposals only. Query each candidate's
    // predicted positives; no model gets to label its own generated examples.
    // Round-robin ordering prevents the first candidate using the whole budget.
    for round in 0..VALIDATION_ROUNDS {
        if models.is_empty() || oracle.queries() >= MAX_QUERIES {
            break;
        }

        let admitted_through = oracle.evidence().len();
        let mut probes = Vec::new();

        for (index, (model, local_id)) in models.iter().enumerate() {
            for attempt in 0..8 {
                let serial = round * 8 + attempt;

                let proposal = if attempt < 4 {
                    mutation(&positives, serial + index * 17)
                } else {
                    locals[*local_id].walk(model, serial + index * 71)
                };

                if let Some(word) = proposal
                    && model.accepts(&word)
                    && oracle.cached(&word).is_none()
                {
                    probes.push(word);
                    break;
                }
            }
        }

        for word in probes {
            oracle.ask(word)?;
        }

        let before = models.len();

        // Earlier evidence was checked at admission/previous rounds. Only
        // new rows need rechecking here; the final audit still checks all rows.
        models.retain(|(model, _)| agrees(model, &oracle.evidence()[admitted_through..]));
        rejected += before - models.len();
    }

    // This final admission deliberately uses the original exported evaluator.
    models.retain(|(model, _)| agrees(model, oracle.evidence()));
    Ok(SearchResult {
        hypotheses: models.into_iter().map(|(h, _)| h).collect(),
        evidence: oracle.take_evidence(),
        queries: oracle.queries(),
        bracket_hints: hints,
        rejected_models: rejected,
    })
}

fn agrees(model: &Hyp, evidence: &[(Vec<usize>, bool)]) -> bool {
    evidence
        .iter()
        .all(|(word, label)| model.accepts(word) == *label)
}

fn insert_pair(
    word: &[usize],
    lo: usize,
    hi: usize,
    left: usize,
    right: usize,
) -> Option<Vec<usize>> {
    if word.len() + left + right > MAX_WORD {
        return None;
    }

    let mut result = word[..lo].to_vec();

    result.extend(std::iter::repeat_n(word[lo], left));
    result.extend_from_slice(&word[lo..=hi]);
    result.extend(std::iter::repeat_n(word[hi], right));
    result.extend_from_slice(&word[hi + 1..]);
    Some(result)
}

fn pair_anchors(positives: &[Vec<usize>]) -> Vec<(Vec<usize>, usize, usize)> {
    let sources: Vec<_> = positives
        .iter()
        .filter(|w| w.len() <= MAX_WORD)
        .take(128)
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

    // A one-pair balanced projection is a useful *priority*, never a role
    // certificate. It reaches distant matching delimiters before short-span
    // enumeration is consumed by many ordinary neighboring token types.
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

                    if priority_work > MAX_ANCHOR_WORK * 4 {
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
        anchors.push((word.clone(), lo, hi));
    }

    let mut work = 0;

    // Interleave span width, source, and position. Several distinct interiors
    // per symbol pair are retained because a failed pump may be context-local.
    for width in 1..MAX_WORD {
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

                if *count < 3 {
                    *count += 1;
                    anchors.push(((*word).clone(), lo, hi));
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
    kernel: &dyn kernel::Kernel,
) -> Vec<Vec<Role>> {
    let mut beam = vec![vec![Role::Internal; alphabet]];

    for hint in hints.iter().take(32) {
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

        // Balanced evidence fit first; among ties retain more tested structure.
        next.sort_by_key(|roles| {
            (
                positives
                    .iter()
                    .filter(|word| !kernel.balanced(word, roles))
                    .count(),
                std::cmp::Reverse(roles.iter().filter(|&&r| r != Role::Internal).count()),
            )
        });
        next.truncate(32);
        beam = next;
    }

    let mut out = vec![vec![Role::Internal; alphabet]];

    for roles in beam {
        if positives.iter().all(|word| kernel.balanced(word, &roles)) && !out.contains(&roles) {
            out.push(roles);

            if out.len() >= MAX_MODELS {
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

    // Frequency and diverse immediate neighbors nominate possible separators;
    // this is a proposal, not a declaration that the token is grammatical
    // whitespace. Competing no-separator models and paid admission remain.
    let mut candidates: Vec<_> = (0..alphabet)
        .filter(|&a| {
            counts[a] >= 2 && counts[a] * 12 >= total && left[a].len() >= 2 && right[a].len() >= 2
        })
        .collect();

    candidates.sort_by_key(|&a| std::cmp::Reverse(counts[a] * left[a].len() * right[a].len()));
    candidates.truncate(3);
    candidates
}

struct Local {
    alphabet: usize,
    separator: Option<usize>,
    delta: Vec<Vec<Option<usize>>>,
    ends: Vec<bool>,
    class: Vec<usize>,
    representatives: Vec<usize>,
    entries: Vec<Option<usize>>,
}

impl Local {
    fn from_positives(alphabet: usize, positives: &[Vec<usize>], separator: Option<usize>) -> Self {
        // Token state a+1; zero is beginning-of-word. Missing transitions have
        // zero vector, a shared rejecting sink outside the explicit basis.
        let mut edges = vec![vec![false; alphabet]; alphabet + 1];
        let mut raw_ends = vec![false; alphabet + 1];
        let mut projected = vec![vec![false; alphabet]; alphabet + 1];
        let mut projected_ends = vec![false; alphabet + 1];

        for word in positives {
            let mut last = 0;
            let mut informative = 0;

            for &a in word {
                edges[last][a] = true;
                last = a + 1;

                if Some(a) != separator {
                    projected[informative][a] = true;
                    informative = a + 1;
                }
            }

            raw_ends[last] = true;
            projected_ends[informative] = true;
        }

        // State=(last informative token, actual last token). Separator steps
        // retain informative memory, but actual adjacency still governs their
        // placement and multiplicity. Reachability bounds this to 2|Σ|+1 for
        // one separator, before genuine DFA quotient minimization.
        let mut states = vec![(0, 0)];
        let mut index = BTreeMap::new();

        index.insert((0, 0), 0);

        let mut delta = Vec::new();
        let mut ends = Vec::new();
        let mut cursor = 0;

        while cursor < states.len() {
            let (informative, actual) = states[cursor];

            ends.push(raw_ends[actual] && projected_ends[informative]);

            let mut row = vec![None; alphabet];

            for a in 0..alphabet {
                if !edges[actual][a] {
                    continue;
                }

                let next = if Some(a) == separator {
                    (informative, a + 1)
                } else {
                    if !projected[informative][a] {
                        continue;
                    }

                    (a + 1, a + 1)
                };

                let id = if let Some(&id) = index.get(&next) {
                    id
                } else {
                    let id = states.len();
                    states.push(next);
                    index.insert(next, id);
                    id
                };

                row[a] = Some(id);
            }

            delta.push(row);
            cursor += 1;
        }

        let mut class: Vec<usize> = ends.iter().map(|&end| usize::from(end)).collect();

        loop {
            let mut classes = BTreeMap::new();
            let mut next = Vec::new();

            for state in 0..states.len() {
                let key = (
                    ends[state],
                    delta[state]
                        .iter()
                        .map(|t| t.map(|id| class[id]))
                        .collect::<Vec<_>>(),
                );

                let fresh = classes.len();
                let id = *classes.entry(key).or_insert(fresh);

                next.push(id);
            }

            if next == class {
                break;
            }

            class = next;
        }

        let rank = class.iter().copied().max().unwrap_or(0) + 1;
        let mut representatives = vec![0; rank];

        for state in (0..states.len()).rev() {
            representatives[class[state]] = state;
        }

        let entries = (0..alphabet)
            .map(|a| index.get(&(a + 1, a + 1)).copied())
            .collect();

        Self {
            alphabet,
            separator,
            delta,
            ends,
            class,
            representatives,
            entries,
        }
    }

    fn export(
        &self,
        roles: Vec<Role>,
        positives: &[Vec<usize>],
        kernel: SharedKernel,
    ) -> Result<Hyp, RunError> {
        let mut pairs = BTreeSet::new();

        for word in positives {
            let mut stack = Vec::new();

            for &a in word {
                match roles[a] {
                    Role::Call => stack.push(a),
                    Role::Return => {
                        let c = stack
                            .pop()
                            .ok_or(RunError::PositiveHasBottomReturnForProposedRoles)?;
                        pairs.insert((c, a));
                    }
                    _ => {}
                }
            }

            if !stack.is_empty() {
                return Err(RunError::PositiveHasPendingCallForProposedRoles);
            }
        }

        // A module only needs DFA quotient states reachable from its own
        // single entry under internal steps and completed child calls. Compute
        // this mutual fixed point before allocating a basis for every module.
        let modules: Vec<_> = std::iter::once(0)
            .chain(
                roles
                    .iter()
                    .enumerate()
                    .filter(|(_, role)| **role == Role::Call)
                    .map(|(c, _)| c + 1),
            )
            .collect();

        let mut reachable = vec![BTreeSet::new(); self.alphabet + 1];

        reachable[0].insert(self.class[0]);

        for &s in modules.iter().skip(1) {
            if let Some(entry) = self.entries[s - 1] {
                reachable[s].insert(self.class[entry]);
            }
        }

        let mut work = 0usize;

        loop {
            let before: usize = reachable.iter().map(|set| set.len()).sum();

            for &s in &modules {
                let parents: Vec<_> = reachable[s].iter().copied().collect();

                for parent in parents {
                    let state = self.representatives[parent];

                    for a in 0..self.alphabet {
                        work += 1;

                        if work > MAX_TENSOR_CELLS {
                            return Err(RunError::Stopped(StopReason::LocalReachabilityWorkCap));
                        }

                        if roles[a] == Role::Internal
                            && let Some(next) = self.delta[state][a]
                        {
                            reachable[s].insert(self.class[next]);
                        }
                    }

                    for &(c, r) in &pairs {
                        if self.delta[state][c].is_none() {
                            continue;
                        }

                        let children: Vec<_> = reachable[c + 1].iter().copied().collect();

                        for child in children {
                            work += 1;

                            if work > MAX_TENSOR_CELLS {
                                return Err(RunError::Stopped(
                                    StopReason::LocalReachabilityWorkCap,
                                ));
                            }

                            if let Some(next) = self.delta[self.representatives[child]][r] {
                                reachable[s].insert(self.class[next]);
                            }
                        }
                    }
                }
            }

            if reachable.iter().map(|set| set.len()).sum::<usize>() == before {
                break;
            }
        }

        let basis: Vec<Vec<usize>> = reachable
            .iter()
            .map(|set| {
                set.iter()
                    .map(|&class| self.representatives[class])
                    .collect()
            })
            .collect();

        let coordinates: Vec<BTreeMap<usize, usize>> = reachable
            .iter()
            .map(|set| {
                set.iter()
                    .enumerate()
                    .map(|(local, &global)| (global, local))
                    .collect()
            })
            .collect();

        let mut dims = vec![0; 2 * (self.alphabet + 1)];

        for &s in &modules {
            dims[2 * s] = basis[s].len();
        }

        dims[1] = 1;

        let total_dimension: usize = dims.iter().sum();

        if total_dimension > 63 {
            return Err(RunError::LocalDimensionLimit {
                actual: total_dimension,
            });
        }

        let vector = |s: usize, state: usize| {
            coordinates[s]
                .get(&self.class[state])
                .map(|&coordinate| 1u64 << coordinate)
                .unwrap_or(0)
        };

        let ops = signature(&roles);
        let mut cells = 0usize;

        for &op in &ops {
            let size = op
                .input_sorts()
                .iter()
                .fold(1usize, |n, &s| n.saturating_mul(dims[s]));

            cells = cells.saturating_add(size);

            if cells > MAX_TENSOR_CELLS {
                return Err(RunError::Stopped(StopReason::LocalHypTensorCellCap));
            }
        }

        let mut rows = BTreeMap::new();

        for op in ops {
            let row = match op {
                Op::E(s) => vec![if s == 0 {
                    vector(0, 0)
                } else {
                    self.entries[s - 1]
                        .map(|state| vector(s, state))
                        .unwrap_or(0)
                }],
                Op::I(s, a) => basis[s]
                    .iter()
                    .map(|&last| {
                        self.delta[last][a]
                            .map(|state| vector(s, state))
                            .unwrap_or(0)
                    })
                    .collect(),
                Op::P(s, c, r) => {
                    let mut row = Vec::with_capacity(basis[s].len() * basis[c + 1].len());

                    for &parent in &basis[s] {
                        for &child in &basis[c + 1] {
                            row.push(
                                if pairs.contains(&(c, r)) && self.delta[parent][c].is_some() {
                                    self.delta[child][r]
                                        .map(|state| vector(s, state))
                                        .unwrap_or(0)
                                } else {
                                    0
                                },
                            );
                        }
                    }

                    row
                }
                Op::D(_) => vec![0; basis[0].len()],
                Op::U(0) => basis[0]
                    .iter()
                    .map(|&state| u64::from(self.ends[state]))
                    .collect(),
                Op::U(s) => vec![0; basis[s].len()],
                // F_body has dimension zero: unfinished calls reject.
                Op::K(_, _) => Vec::new(),
                Op::Hole => return Err(RunError::UnexpectedHoleInCanonicalSignature),
            };

            rows.insert(op, row);
        }

        Ok(Hyp {
            kernel: kernel,
            n: total_dimension,
            roles,
            dims,
            rows,
            final_: 1,
        })
    }

    fn walk(&self, model: &Hyp, serial: usize) -> Option<Vec<usize>> {
        let mut word = Vec::new();
        let mut last = 0;
        let mut stack = Vec::new();
        let mut random = (serial as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e3779b97f4a7c15);
        let target = 2 + serial % 46;

        for step in 0..64 {
            let mut next = Vec::new();

            for a in 0..self.alphabet {
                if self.delta[last][a].is_none() {
                    continue;
                }

                if model.roles[a] == Role::Return && stack.is_empty() {
                    continue;
                }

                if model.roles[a] == Role::Call && stack.len() >= 8 {
                    continue;
                }

                next.push(a);
            }

            if next.is_empty() {
                break;
            }

            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;

            // Once the target length is reached, prefer an observed return;
            // this is a generic stack-completion heuristic, not a grammar.
            let closing: Vec<_> = next
                .iter()
                .copied()
                .filter(|&a| model.roles[a] == Role::Return)
                .collect();

            let choices = if step >= target && !closing.is_empty() {
                &closing
            } else {
                &next
            };

            let a = choices[random as usize % choices.len()];

            match model.roles[a] {
                Role::Call => stack.push(a),
                Role::Return => {
                    stack.pop();
                }
                _ => {}
            }

            word.push(a);
            last = self.delta[last][a]?;

            if step + 1 >= target && stack.is_empty() && self.ends[last] && model.accepts(&word) {
                return Some(word);
            }
        }

        (self.ends[last] && model.accepts(&word)).then_some(word)
    }
}

#[derive(Clone, Copy)]
enum Mutation {
    Delete,
    Duplicate,
    AppendPositive,
    SwapAdjacent,
}

fn mutation(positives: &[Vec<usize>], serial: usize) -> Option<Vec<usize>> {
    let source = &positives[serial % positives.len()];
    let case = serial / positives.len();

    if source.is_empty() {
        return None;
    }

    let lo = case % source.len();
    let width = 1 + (case / source.len()) % source.len().min(12);
    let hi = (lo + width).min(source.len());
    let mut word = source.clone();

    let mutation = [
        Mutation::Delete,
        Mutation::Duplicate,
        Mutation::AppendPositive,
        Mutation::SwapAdjacent,
    ][(case / (source.len() * 12)) % 4];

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

    (word.len() <= MAX_WORD).then_some(word)
}

#[cfg(test)]
#[path = "local_model_test.rs"]
mod tests;
