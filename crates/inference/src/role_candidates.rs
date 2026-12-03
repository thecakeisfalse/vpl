//! Bounded visibility proposals from positive count/prefix constraints.
//!
//! Membership controls are optional ranking evidence. Their absence/failure
//! never rejects a count-supported role. All output assignments make every
//! supplied positive word well-matched, but that is only a necessary condition
//! for a balanced visibility proposal, not identification of the true roles.
//! No target labels, grammar, corpus, or symbol-specific constants are used.

use crate::local_model::BracketHint;
use kernel::{Kernel, Role};

use std::collections::{BTreeMap, BTreeSet};

// Sampling policy and role-assignment ranking weights. These are heuristic scores,
// not probabilities or mathematical bounds.
const PREFIX_WORD_LIMIT: usize = 1024;
const PREFIX_SYMBOL_LIMIT: usize = 4096;
const PREFIX_SAMPLE_LIMIT: usize = 32;
const ORDER_CROSSING_CAP: usize = 80;
const ORDER_CROSSING_WEIGHT: i64 = 2;
const CONSERVATIVE_CROSSING_FACTOR: usize = 3;
const CONFLICT_CAP: usize = 100;
const CONFLICT_WEIGHT: i64 = 8;
const LEADER_LIMIT: usize = 6;
const OPTIONAL_PAIR_PENALTY: i64 = 30;
const DIVERSITY_POOL_FACTOR: usize = 3;
const PAIR_BASE_SCORE: i64 = 30;
const SUPPORT_CAP: usize = 30;
const SUPPORT_WEIGHT: i64 = 2;
const NESTED_CAP: usize = 30;
const NESTED_WEIGHT: i64 = 12;
const NONEMPTY_CAP: usize = 20;
const NONEMPTY_WEIGHT: i64 = 2;
const HINT_BONUS: i64 = 150;
const COMPLEXITY_WEIGHT: i64 = 8;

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
    roles: Vec<Role>,
    selected: Vec<usize>,
    score: i64,
}

/// Return at most 32 distinct balanced role assignments, including the
/// all-internal fallback. Cost is polynomial and
/// bounded by fixed relation/beam/work caps; no 3^alphabet enumeration occurs.
///
/// Proposals include one-to-one count relations and small aggregate relations
/// such as c1+c2=r. Conservative and permissive structural beams, individual
/// relations, and drop-one variants preserve alternatives to ambiguous counts.
/// A malformed out-of-alphabet input safely yields only all-internal roles.
pub fn propose_with_kernel(
    alphabet: usize,
    positives: &[Vec<usize>],
    hints: &[BracketHint],
    kernel: &impl Kernel,
) -> Vec<Vec<Role>> {
    let zero = vec![Role::Internal; alphabet];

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
        std::cmp::Reverse(
            relations[id].score
                - relations[id].crossings.min(ORDER_CROSSING_CAP) as i64 * ORDER_CROSSING_WEIGHT,
        )
    });

    let mut sample_positions = 0;

    let prefix_sample: Vec<_> = positives
        .iter()
        .filter(|word| {
            if word.len() > PREFIX_WORD_LIMIT || sample_positions + word.len() > PREFIX_SYMBOL_LIMIT
            {
                return false;
            }

            sample_positions += word.len();
            true
        })
        .take(PREFIX_SAMPLE_LIMIT)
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

            if conservative
                && !relation.hinted
                && relation.crossings > CONSERVATIVE_CROSSING_FACTOR * (relation.nested + 1)
            {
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
                if !prefix_sample
                    .iter()
                    .all(|word| kernel.balanced(word, &roles))
                {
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
                    score: candidate.score + relation.score
                        - penalty.min(CONFLICT_CAP) as i64 * CONFLICT_WEIGHT,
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

    let leaders = diverse(pool.clone(), LEADER_LIMIT);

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
                score: candidate.score - OPTIONAL_PAIR_PENALTY,
            });
        }
    }

    // Hashes only accelerate proposal formation. Exact full-word checks make
    // collisions, sampling, and shared-symbol count coincidences harmless.
    pool = diverse(pool, MAX_CANDIDATES * DIVERSITY_POOL_FACTOR);
    pool.retain(|candidate| {
        candidate.roles != zero
            && positives
                .iter()
                .all(|word| kernel.balanced(word, &candidate.roles))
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
    let mut roles = vec![Role::Internal; alphabet];

    for &a in &calls.symbols {
        roles[a] = Role::Call;
    }

    for &a in &returns.symbols {
        roles[a] = Role::Return;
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
                Role::Call => {
                    stack.push(i);
                    observed = true;
                }
                Role::Return => {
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

    let score = PAIR_BASE_SCORE
        + support.min(SUPPORT_CAP) as i64 * SUPPORT_WEIGHT
        + nested.min(NESTED_CAP) as i64 * NESTED_WEIGHT
        + nonempty.min(NONEMPTY_CAP) as i64 * NONEMPTY_WEIGHT
        + i64::from(hinted) * HINT_BONUS
        - (complexity - 2) as i64 * COMPLEXITY_WEIGHT;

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

fn extend(base: &[Role], relation: &Relation) -> Option<Vec<Role>> {
    if relation.calls.iter().any(|&a| base[a] == Role::Return)
        || relation.returns.iter().any(|&a| base[a] == Role::Call)
    {
        return None;
    }

    let mut roles = base.to_vec();

    for &a in &relation.calls {
        roles[a] = Role::Call;
    }

    for &a in &relation.returns {
        roles[a] = Role::Return;
    }

    Some(roles)
}

fn signature_balanced(roles: &[Role], signatures: &[(u64, u64)]) -> bool {
    let mut signature = (0u64, 0u64);

    for (a, &role) in roles.iter().enumerate() {
        match role {
            Role::Call => {
                signature.0 = signature.0.wrapping_add(signatures[a].0);
                signature.1 = signature.1.wrapping_add(signatures[a].1);
            }
            Role::Return => {
                signature.0 = signature.0.wrapping_sub(signatures[a].0);
                signature.1 = signature.1.wrapping_sub(signatures[a].1);
            }
            _ => {}
        }
    }

    signature == (0, 0)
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
        // The loop requires a nonempty candidate list; this read-only scan
        // examines every entry, so max_by_key always returns Some.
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
#[path = "role_candidates_test.rs"]
mod tests;
