//! Bounded visibility proposals from positive count/prefix constraints.
//!
//! Membership controls are optional ranking evidence. Their absence/failure
//! never rejects a count-supported role. All output assignments make every
//! supplied positive word well-matched, but that is only a necessary condition
//! for a balanced visibility proposal, not identification of the true roles.
//! No target labels, grammar, corpus, or symbol-specific constants are used.

use crate::engine::local_model::BracketHint;
use std::collections::{BTreeMap, BTreeSet};

const MAX_ACTIVE: usize = 64;
const AGGREGATE_SYMBOLS: usize = 24;
const MAX_RELATIONS: usize = 96;
const MAX_CHEAP_RELATIONS: usize = 8_192;
const ANALYSIS_WORK: usize = 24_000_000;
const BEAM: usize = 24;
const MAX_CANDIDATES: usize = 32;
const INTERVAL_SAMPLES: usize = 32;

#[derive(Clone)]
struct Group {
    symbols: Vec<usize>,
    signature: (u64, u64),
    frequency: usize,
}

struct Relation {
    calls: Vec<usize>,
    returns: Vec<usize>,
    score: i64,
    hinted: bool,
    nested: usize,
    intervals: Vec<(usize, usize, usize)>,
    crossings: usize,
}

#[derive(Clone)]
struct Candidate {
    roles: Vec<u8>,
    selected: Vec<usize>,
    score: i64,
}

/// Return at most 32 distinct balanced assignments (0=internal, 1=call,
/// 2=return), including the all-internal fallback. Cost is polynomial and
/// bounded by fixed relation/beam/work caps; no 3^alphabet enumeration occurs.
///
/// Proposals include one-to-one count relations and small aggregate relations
/// such as c1+c2=r. Conservative and permissive structural beams, individual
/// relations, and drop-one variants preserve alternatives to ambiguous counts.
/// A malformed out-of-alphabet input safely yields only all-internal roles.
pub fn propose(alphabet: usize, positives: &[Vec<usize>], hints: &[BracketHint]) -> Vec<Vec<u8>> {
    let zero = vec![0; alphabet];
    if positives.is_empty() || positives.iter().any(|w| w.iter().any(|&a| a >= alphabet)) {
        return vec![zero];
    }
    let mut frequency = vec![0usize; alphabet];
    let mut signatures = vec![(0u64, 0u64); alphabet];
    let mut symbols = Vec::new();
    for (row, word) in positives.iter().enumerate() {
        let weight = mix((row as u64).wrapping_add(1));
        let weight2 = mix((row as u64).wrapping_add(0x9e3779b97f4a7c15));
        for &a in word {
            if frequency[a] == 0 {
                symbols.push(a);
            }
            frequency[a] += 1;
            signatures[a].0 = signatures[a].0.wrapping_add(weight);
            signatures[a].1 = signatures[a].1.wrapping_add(weight2);
        }
    }
    // Include observed hinted symbols before trimming. All other tie ordering
    // follows first appearance, so numeric token IDs have no semantic role.
    symbols.sort_by_key(|&a| {
        (
            std::cmp::Reverse(hints.iter().any(|h| h.call == a || h.return_ == a)),
            std::cmp::Reverse(frequency[a]),
        )
    });
    symbols.truncate(MAX_ACTIVE);
    let mut groups: Vec<Group> = symbols
        .iter()
        .map(|&a| Group {
            symbols: vec![a],
            signature: signatures[a],
            frequency: frequency[a],
        })
        .collect();
    for i in 0..symbols.len().min(AGGREGATE_SYMBOLS) {
        for j in i + 1..symbols.len().min(AGGREGATE_SYMBOLS) {
            let a = symbols[i];
            let b = symbols[j];
            groups.push(Group {
                symbols: vec![a, b],
                signature: (
                    signatures[a].0.wrapping_add(signatures[b].0),
                    signatures[a].1.wrapping_add(signatures[b].1),
                ),
                frequency: frequency[a] + frequency[b],
            });
        }
    }
    let mut buckets: BTreeMap<(u64, u64), Vec<usize>> = BTreeMap::new();
    for (id, group) in groups.iter().enumerate() {
        buckets.entry(group.signature).or_default().push(id);
    }
    let mut cheap = Vec::new();
    for ids in buckets.values() {
        for &left in ids {
            for &right in ids {
                let c = &groups[left];
                let r = &groups[right];
                if c.symbols.iter().any(|a| r.symbols.contains(a)) {
                    continue;
                }
                // Two-vs-two relations are allowed, but ordinary pairs get
                // priority over aggregate coincidences in a capped search.
                let hint = hints
                    .iter()
                    .filter(|h| {
                        h.confirmed_controls
                            && c.symbols.contains(&h.call)
                            && r.symbols.contains(&h.return_)
                    })
                    .count();
                let priority = (
                    hint,
                    std::cmp::Reverse(c.symbols.len() + r.symbols.len()),
                    c.frequency,
                );
                cheap.push((left, right, priority));
            }
        }
    }
    cheap.sort_by_key(|(_, _, priority)| std::cmp::Reverse(*priority));
    cheap.truncate(MAX_CHEAP_RELATIONS);
    let mut relations = Vec::new();
    let mut remaining_work = ANALYSIS_WORK;
    for (left, right, _) in cheap {
        if relations.len() >= MAX_RELATIONS {
            break;
        }
        if let Some(relation) = analyze(
            alphabet,
            &groups[left],
            &groups[right],
            positives,
            hints,
            &mut remaining_work,
        ) {
            relations.push(relation);
        }
        if remaining_work == 0 {
            break;
        }
    }
    // Crossing independently matched intervals expose many spurious equal-
    // count pairs (e.g. recurring atoms in incomparable syntactic positions).
    // These are a structural penalty/filter, not an impossibility theorem.
    let mut crossing = vec![vec![0usize; relations.len()]; relations.len()];
    for i in 0..relations.len() {
        for j in i + 1..relations.len() {
            if conflicting_relations(&relations[i], &relations[j]) {
                continue;
            }
            let mut count = 0;
            for &(word, a, b) in &relations[i].intervals {
                for &(other_word, c, d) in &relations[j].intervals {
                    if word == other_word
                        && ((a < c && c < b && b < d) || (c < a && a < d && d < b))
                    {
                        count += 1;
                    }
                }
            }
            crossing[i][j] = count;
            crossing[j][i] = count;
            relations[i].crossings += count;
            relations[j].crossings += count;
        }
    }
    let mut order: Vec<_> = (0..relations.len()).collect();
    order.sort_by_key(|&id| {
        std::cmp::Reverse(relations[id].score - relations[id].crossings.min(80) as i64 * 2)
    });
    let mut sample_positions = 0;
    let prefix_sample: Vec<_> = positives
        .iter()
        .filter(|word| {
            if word.len() > 1_024 || sample_positions + word.len() > 4_096 {
                return false;
            }
            sample_positions += word.len();
            true
        })
        .take(32)
        .collect();
    let mut pool = Vec::new();
    for conservative in [true, false] {
        let mut beam = vec![Candidate {
            roles: zero.clone(),
            selected: Vec::new(),
            score: 0,
        }];
        for &id in &order {
            let relation = &relations[id];
            if conservative && !relation.hinted && relation.crossings > 3 * (relation.nested + 1) {
                continue;
            }
            let mut next = beam.clone();
            for candidate in &beam {
                let Some(roles) = extend(&candidate.roles, relation) else {
                    continue;
                };
                if roles == candidate.roles || !signature_balanced(&roles, &signatures) {
                    continue;
                }
                // Disjoint balanced relations compose automatically. Shared
                // symbol relations additionally need this sampled prefix test;
                // every final output receives the full positive audit below.
                if !prefix_sample.iter().all(|word| balanced(&roles, word)) {
                    continue;
                }
                let penalty: usize = candidate
                    .selected
                    .iter()
                    .map(|&old| crossing[id][old])
                    .sum();
                let mut selected = candidate.selected.clone();
                selected.push(id);
                next.push(Candidate {
                    roles,
                    selected,
                    score: candidate.score + relation.score - penalty.min(100) as i64 * 8,
                });
            }
            beam = diverse(next, BEAM);
        }
        pool.extend(beam);
    }
    // Explicit individual alternatives survive even when a high-scoring beam
    // prefers a different, conflicting call/return assignment for that token.
    for &id in &order {
        if let Some(roles) = extend(&zero, &relations[id]) {
            pool.push(Candidate {
                roles,
                selected: vec![id],
                score: relations[id].score,
            });
        }
    }
    let leaders = diverse(pool.clone(), 6);
    for candidate in leaders {
        for drop in 0..candidate.selected.len() {
            let mut roles = zero.clone();
            let mut selected = Vec::new();
            for (position, &id) in candidate.selected.iter().enumerate() {
                if position != drop
                    && let Some(next) = extend(&roles, &relations[id])
                {
                    roles = next;
                    selected.push(id);
                }
            }
            pool.push(Candidate {
                roles,
                selected,
                score: candidate.score - 30,
            });
        }
    }
    // Hashes only accelerate proposal formation. Exact full-word checks make
    // collisions, sampling, and shared-symbol count coincidences harmless.
    pool = diverse(pool, MAX_CANDIDATES * 3);
    pool.retain(|candidate| {
        candidate.roles != zero
            && positives
                .iter()
                .all(|word| balanced(&candidate.roles, word))
    });
    let mut output: Vec<_> = diverse(pool, MAX_CANDIDATES - 1)
        .into_iter()
        .map(|c| c.roles)
        .collect();
    output.push(zero);
    output
}

fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

fn analyze(
    alphabet: usize,
    calls: &Group,
    returns: &Group,
    positives: &[Vec<usize>],
    hints: &[BracketHint],
    work: &mut usize,
) -> Option<Relation> {
    let mut roles = vec![0; alphabet];
    for &a in &calls.symbols {
        roles[a] = 1;
    }
    for &a in &returns.symbols {
        roles[a] = 2;
    }
    let mut intervals = Vec::new();
    let mut nested = 0usize;
    let mut nonempty = 0usize;
    let mut support = 0usize;
    for (row, word) in positives.iter().enumerate() {
        let mut stack = Vec::new();
        let mut observed = false;
        for (i, &a) in word.iter().enumerate() {
            if *work == 0 {
                return None;
            }
            *work -= 1;
            match roles[a] {
                1 => {
                    stack.push(i);
                    observed = true;
                }
                2 => {
                    let lo = stack.pop()?;
                    nested += usize::from(!stack.is_empty());
                    nonempty += usize::from(i > lo + 1);
                    if intervals.len() < INTERVAL_SAMPLES {
                        intervals.push((row, lo, i));
                    }
                }
                _ => {}
            }
        }
        if !stack.is_empty() {
            return None;
        }
        support += usize::from(observed);
    }
    let hinted = hints.iter().any(|h| {
        h.confirmed_controls
            && calls.symbols.contains(&h.call)
            && returns.symbols.contains(&h.return_)
    });
    let complexity = calls.symbols.len() + returns.symbols.len();
    let score = 30
        + support.min(30) as i64 * 2
        + nested.min(30) as i64 * 12
        + nonempty.min(20) as i64 * 2
        + i64::from(hinted) * 150
        - (complexity - 2) as i64 * 8;
    Some(Relation {
        calls: calls.symbols.clone(),
        returns: returns.symbols.clone(),
        score,
        hinted,
        nested,
        intervals,
        crossings: 0,
    })
}

fn conflicting_relations(a: &Relation, b: &Relation) -> bool {
    a.calls.iter().any(|x| b.returns.contains(x)) || a.returns.iter().any(|x| b.calls.contains(x))
}

fn extend(base: &[u8], relation: &Relation) -> Option<Vec<u8>> {
    if relation.calls.iter().any(|&a| base[a] == 2)
        || relation.returns.iter().any(|&a| base[a] == 1)
    {
        return None;
    }
    let mut roles = base.to_vec();
    for &a in &relation.calls {
        roles[a] = 1;
    }
    for &a in &relation.returns {
        roles[a] = 2;
    }
    Some(roles)
}

fn signature_balanced(roles: &[u8], signatures: &[(u64, u64)]) -> bool {
    let mut signature = (0u64, 0u64);
    for (a, &role) in roles.iter().enumerate() {
        match role {
            1 => {
                signature.0 = signature.0.wrapping_add(signatures[a].0);
                signature.1 = signature.1.wrapping_add(signatures[a].1);
            }
            2 => {
                signature.0 = signature.0.wrapping_sub(signatures[a].0);
                signature.1 = signature.1.wrapping_sub(signatures[a].1);
            }
            _ => {}
        }
    }
    signature == (0, 0)
}

fn balanced(roles: &[u8], word: &[usize]) -> bool {
    let mut depth = 0;
    for &a in word {
        match roles[a] {
            1 => depth += 1,
            2 => {
                if depth == 0 {
                    return false;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    depth == 0
}

fn diverse(mut candidates: Vec<Candidate>, limit: usize) -> Vec<Candidate> {
    candidates.sort_by_key(|candidate| std::cmp::Reverse(candidate.score));
    let mut seen = BTreeSet::new();
    candidates.retain(|candidate| seen.insert(candidate.roles.clone()));
    if candidates.len() <= limit {
        return candidates;
    }
    let leading = (limit * 2 / 3).max(1);
    let mut output: Vec<_> = candidates.drain(..leading).collect();
    while output.len() < limit && !candidates.is_empty() {
        let best = candidates
            .iter()
            .enumerate()
            .max_by_key(|(_, candidate)| {
                let distance = output
                    .iter()
                    .map(|old| {
                        old.roles
                            .iter()
                            .zip(&candidate.roles)
                            .filter(|(a, b)| a != b)
                            .count()
                    })
                    .min()
                    .unwrap_or(0);
                (distance, candidate.score)
            })
            .map(|(id, _)| id)
            .unwrap();
        output.push(candidates.remove(best));
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jointly_nested_pairs_and_drop_variants_survive_without_mq_hints() {
        let positives = vec![
            vec![0, 1, 2, 3, 4],
            vec![0, 2, 4],
            vec![1, 2, 3],
            vec![0, 0, 2, 4, 4],
            vec![2],
        ];
        let proposals = propose(5, &positives, &[]);
        assert!(proposals.contains(&vec![1, 1, 0, 2, 2]));
        assert!(proposals.contains(&vec![1, 0, 0, 0, 2]));
        assert!(proposals.contains(&vec![0; 5]));
        assert!(proposals.len() <= MAX_CANDIDATES);
        assert!(
            proposals
                .iter()
                .all(|roles| positives.iter().all(|word| balanced(roles, word)))
        );
    }

    #[test]
    fn aggregate_counts_support_multiple_calls_with_one_return() {
        let positives = vec![vec![0, 2], vec![1, 2], vec![0, 1, 2, 2]];
        let proposals = propose(3, &positives, &[]);
        assert!(proposals.contains(&vec![1, 1, 2]));
    }

    #[test]
    fn equal_counts_keep_conflicting_alternatives() {
        let proposals = propose(3, &[vec![0, 1, 2]], &[]);
        assert!(proposals.contains(&vec![1, 2, 0]));
        assert!(proposals.contains(&vec![0, 1, 2]));
        assert!(proposals.contains(&vec![1, 0, 2]));
    }

    #[test]
    fn failed_or_missing_controls_do_not_disqualify_count_evidence() {
        let positives = vec![vec![0, 2, 1], vec![0, 0, 2, 1, 1]];
        let hints = [BracketHint {
            call: 0,
            return_: 1,
            confirmed_controls: false,
        }];
        assert!(propose(3, &positives, &hints).contains(&vec![1, 2, 0]));
    }

    #[test]
    fn empty_and_malformed_inputs_are_safe() {
        assert_eq!(propose(2, &[], &[]), vec![vec![0, 0]]);
        assert_eq!(propose(2, &[vec![7]], &[]), vec![vec![0, 0]]);
    }
}
