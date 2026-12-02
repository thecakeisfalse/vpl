//! Bounded, proposal-only conformance planning for an already audited H.
//! `cached` must expose only paid oracle labels. No grammar derivation is a
//! label: the controller must query every fresh probe and compare both sides.
//! Exhausting either queue is inconclusive, and never an equivalence result.

use std::collections::{BTreeMap, BTreeSet};

pub const SHORT_LIMIT: usize = 512;
pub const FALLBACK_LIMIT: usize = 64;
const MAX_WORD: usize = 1024;
const MAX_SHORT_WORD: usize = 64;
const MAX_FALLBACK_WORD: usize = 128;
const MAX_SEEDS: usize = 96;
const EXTRA_ANCHORS: usize = 16;
const POSITIVE_SAMPLE: usize = 256;
const SHORT_WORK: usize = 32_768;
const POOL_LIMIT: usize = 4096;
const SLOT_WORK: usize = 8192;
const CONTEXT_LIMIT: usize = 128;
const FALLBACK_WORK: usize = 4096;
const DEPTH_LIMIT: usize = 6;
const DEPTH_PROBES: usize = FALLBACK_LIMIT.div_ceil(DEPTH_LIMIT);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    FalseNegative,
    FalsePositive,
    Other,
    Grammar,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Probe {
    pub word: Vec<usize>,
    pub predicted: bool,
    pub lane: Lane,
    /// Zero for short edits/substitutions; positive for recursive derivations.
    pub depth: usize,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub anchors: usize,
    pub extra_anchors: usize,
    pub factor_lookups: usize,
    pub short_work: usize,
    pub short_pool: usize,
    pub cached_skipped: usize,
    pub fallback_work: usize,
    pub fallback_depth: usize,
    pub short_word_limit: usize,
    pub fallback_word_limit: usize,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub short: Vec<Probe>,
    pub fallback: Vec<Probe>,
    pub stats: Stats,
    fallback_state: Option<FallbackState>,
}

#[derive(Debug, PartialEq, Eq)]
struct FallbackState {
    anchors: Vec<Vec<usize>>,
    contexts: Vec<(Vec<usize>, Vec<usize>)>,
    word_limit: usize,
}

fn features(word: &[usize]) -> BTreeSet<(usize, usize)> {
    word.windows(2).map(|p| (p[0], p[1])).collect()
}

/// Pure planning: no new membership queries and no full-ledger traversal.
/// Call only after publication_audit has accepted the supplied prediction H.
/// The caller supplies a bounded positive sample; only its first 256 rows are
/// inspected, and at most 16 diverse extras join the first 96 supplied seeds.
/// Empty `supplied` works directly from known paid positives. Elective anchor
/// selection skips words over 64 atoms; this never changes bootstrap/audit
/// obligations for any paid seed. Prediction input is bounded by 4096*64
/// symbols in this phase and 64*128 symbols in the optional fallback phase.
pub fn short_plan(
    alphabet: usize,
    supplied: &[Vec<usize>],
    paid_positives: &[Vec<usize>],
    word_limit: usize,
    mut predict: impl FnMut(&[usize]) -> bool,
    mut cached: impl FnMut(&[usize]) -> Option<bool>,
) -> Result<Plan, String> {
    if alphabet > 128 {
        return Err("directed planner alphabet exceeds 128".into());
    }
    let word_limit = word_limit.min(MAX_WORD);
    let valid =
        |w: &[usize]| w.len() <= word_limit.min(MAX_SHORT_WORD) && w.iter().all(|&a| a < alphabet);
    let mut result = Plan::default();
    let mut anchors = Vec::new();
    let mut covered = BTreeSet::new();
    for word in supplied.iter().take(MAX_SEEDS) {
        if valid(word) && cached(word) == Some(true) && !anchors.contains(word) {
            covered.extend(features(word));
            anchors.push(word.clone());
        }
    }
    let mut options = Vec::new();
    for word in paid_positives.iter().take(POSITIVE_SAMPLE) {
        if valid(word)
            && cached(word) == Some(true)
            && !anchors.contains(word)
            && !options.iter().any(|(w, _)| w == word)
        {
            options.push((word.clone(), features(word)));
        }
    }
    if anchors.is_empty() && !options.is_empty() {
        let (word, pairs) = options.remove(0);
        covered.extend(pairs);
        anchors.push(word);
        result.stats.extra_anchors += 1;
    }
    // Include singleton diversity as well: pair-only ranking misses atoms.
    let mut atoms: BTreeSet<_> = anchors.iter().flatten().copied().collect();
    for _ in result.stats.extra_anchors..EXTRA_ANCHORS {
        let Some(id) = (0..options.len()).max_by_key(|&i| {
            let (w, pairs) = &options[i];
            (
                pairs.difference(&covered).count()
                    + w.iter()
                        .copied()
                        .collect::<BTreeSet<_>>()
                        .difference(&atoms)
                        .count(),
                std::cmp::Reverse(w.len()),
                std::cmp::Reverse(i),
            )
        }) else {
            break;
        };
        let (word, pairs) = options.remove(id);
        let novel =
            pairs.difference(&covered).next().is_some() || word.iter().any(|a| !atoms.contains(a));
        if !anchors.is_empty() && !novel {
            break;
        }
        atoms.extend(word.iter().copied());
        covered.extend(pairs);
        anchors.push(word);
        result.stats.extra_anchors += 1;
    }
    result.stats.anchors = anchors.len();
    if anchors.is_empty() {
        return Ok(result);
    }
    let longest = anchors.iter().map(Vec::len).max().unwrap().max(1);
    let short_limit = longest
        .saturating_mul(2)
        .min(word_limit)
        .min(MAX_SHORT_WORD);
    let fallback_limit = longest
        .saturating_mul(4)
        .min(word_limit)
        .min(MAX_FALLBACK_WORD);
    result.stats.short_word_limit = short_limit;
    result.stats.fallback_word_limit = fallback_limit;

    // Round-robin, shortest-first factor scans bound cache lookups even for
    // long anchors. An observed True factor supplies a witnessed context.
    let mut slots = vec![Vec::new(); anchors.len()];
    let mut spans = vec![(1usize, 0usize); anchors.len()];
    let mut contexts = Vec::new();
    let mut context_seen = BTreeSet::new();
    loop {
        let mut active = false;
        for (id, word) in anchors.iter().enumerate() {
            let (width, lo) = spans[id];
            if width > word.len() {
                continue;
            }
            active = true;
            let hi = lo + width;
            result.stats.factor_lookups += 1;
            if cached(&word[lo..hi]) == Some(true) {
                slots[id].push((lo, hi));
                // Identity contexts cannot make deeper recursive probes.
                if width < word.len() && contexts.len() < CONTEXT_LIMIT {
                    let context = (word[..lo].to_vec(), word[hi..].to_vec());
                    if context_seen.insert(context.clone()) {
                        contexts.push(context);
                    }
                }
            }
            spans[id] = if hi == word.len() {
                (width + 1, 0)
            } else {
                (width, lo + 1)
            };
            if result.stats.factor_lookups == SLOT_WORK {
                break;
            }
        }
        if !active || result.stats.factor_lookups == SLOT_WORK {
            break;
        }
    }

    // Each cursor is one diagnostic proposal stream: deletion, insertion or
    // paid-positive factor substitution. Streams get one turn per round.
    let mut streams: Vec<_> = (0..anchors.len())
        .flat_map(|anchor| (0..3).map(move |kind| (anchor, kind, 0usize)))
        .collect();
    let mut pool: BTreeMap<Vec<usize>, u8> = BTreeMap::new();
    while !streams.is_empty() && result.stats.short_work < SHORT_WORK && pool.len() < POOL_LIMIT {
        let mut active = Vec::new();
        for (id, kind, turn) in streams {
            let word = &anchors[id];
            let proposal = match kind {
                0 if turn < word.len() => {
                    Some((join(&word[..turn], &[], &word[turn + 1..], short_limit), 1))
                }
                1 if turn < alphabet.saturating_mul(word.len() + 1) => {
                    let atom = turn / (word.len() + 1);
                    let gap = turn % (word.len() + 1);
                    Some((join(&word[..gap], &[atom], &word[gap..], short_limit), 1))
                }
                2 if turn < anchors.len().saturating_mul(slots[id].len()) => {
                    let donor = &anchors[turn / slots[id].len()];
                    let (lo, hi) = slots[id][turn % slots[id].len()];
                    Some((join(&word[..lo], donor, &word[hi..], short_limit), 2))
                }
                _ => None,
            };
            let Some((proposal, origin)) = proposal else {
                continue;
            };
            active.push((id, kind, turn + 1));
            result.stats.short_work += 1;
            if let Some(word) = proposal {
                if cached(&word).is_none() {
                    *pool.entry(word).or_default() |= origin;
                } else {
                    result.stats.cached_skipped += 1;
                }
            }
            if result.stats.short_work == SHORT_WORK || pool.len() == POOL_LIMIT {
                break;
            }
        }
        streams = active;
    }
    result.stats.short_pool = pool.len();
    let mut ranked: Vec<_> = pool
        .into_iter()
        .map(|(word, origin)| {
            let novelty = features(&word).difference(&covered).count();
            let predicted = predict(&word);
            (word, origin, novelty, predicted)
        })
        .collect();
    ranked.sort_by(|a, b| {
        a.0.len()
            .cmp(&b.0.len())
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    let negative: Vec<_> = ranked
        .iter()
        .enumerate()
        .filter_map(|(id, item)| (!item.3 && item.1 & 2 != 0).then_some(id))
        .collect();
    let positive: Vec<_> = ranked
        .iter()
        .enumerate()
        .filter_map(|(id, item)| (item.3 && item.1 & 1 != 0).then_some(id))
        .collect();
    let mut order = Vec::new();
    let mut selected = BTreeSet::new();
    for turn in 0..negative.len().max(positive.len()) {
        for (lane, ids) in [
            (Lane::FalseNegative, &negative),
            (Lane::FalsePositive, &positive),
        ] {
            if let Some(&id) = ids.get(turn) {
                selected.insert(id);
                order.push((id, lane));
            }
        }
    }
    order.extend(
        (0..ranked.len())
            .filter(|id| !selected.contains(id))
            .map(|id| (id, Lane::Other)),
    );
    for (id, lane) in order.into_iter().take(SHORT_LIMIT) {
        let item = &ranked[id];
        result.short.push(Probe {
            word: item.0.clone(),
            predicted: item.3,
            lane,
            depth: 0,
        });
    }

    result.fallback_state = Some(FallbackState {
        anchors,
        contexts,
        word_limit: fallback_limit,
    });
    Ok(result)
}

/// Build the recursive queue only after the short queue has been exhausted.
/// Reuse exactly the same audited H as `short_plan`; a refit requires a new
/// Plan. The paid cache may grow during the short phase, and those new labels
/// exclude additional words here. Consumes the pending state, so repeated
/// calls perform no work and make no extra predictions.
pub fn fallback_plan(
    result: &mut Plan,
    mut predict: impl FnMut(&[usize]) -> bool,
    mut cached: impl FnMut(&[usize]) -> Option<bool>,
) {
    let Some(FallbackState {
        anchors,
        contexts,
        word_limit,
    }) = result.fallback_state.take()
    else {
        return;
    };
    // A small context grammar: witnessed L[_]R contexts become productions
    // S -> L S R, with paid positives as terminal fragments. This is only an
    // empirical proposal grammar; recursive fragments have NO inferred label.
    // Every depth gets a quota, so shallow words cannot starve deeper probes.
    let mut seen: BTreeSet<_> = result.short.iter().map(|p| p.word.clone()).collect();
    let mut derived: BTreeSet<_> = anchors.iter().cloned().collect();
    let mut frontier = anchors.clone();
    for depth in 1..=DEPTH_LIMIT {
        if frontier.is_empty() || contexts.is_empty() {
            break;
        }
        let mut next = Vec::new();
        let mut emitted = 0;
        // Diagonals distribute the bounded work across donors and contexts.
        for diagonal in 0..frontier
            .len()
            .saturating_add(contexts.len())
            .saturating_sub(1)
        {
            for donor in 0..frontier.len() {
                let Some(context) = diagonal.checked_sub(donor).filter(|&c| c < contexts.len())
                else {
                    continue;
                };
                if result.stats.fallback_work == FALLBACK_WORK {
                    break;
                }
                result.stats.fallback_work += 1;
                let (left, right) = &contexts[context];
                if let Some(word) = join(left, &frontier[donor], right, word_limit) {
                    if derived.insert(word.clone()) && next.len() < 128 {
                        next.push(word.clone());
                    }
                    if emitted < DEPTH_PROBES
                        && result.fallback.len() < FALLBACK_LIMIT
                        && seen.insert(word.clone())
                    {
                        if cached(&word).is_none() {
                            let predicted = predict(&word);
                            result.fallback.push(Probe {
                                word,
                                predicted,
                                lane: Lane::Grammar,
                                depth,
                            });
                            emitted += 1;
                            result.stats.fallback_depth = depth;
                        } else {
                            result.stats.cached_skipped += 1;
                        }
                    }
                }
            }
            // Reserve work for all remaining depths, even with many contexts.
            if result.stats.fallback_work >= depth * (FALLBACK_WORK / DEPTH_LIMIT)
                || result.stats.fallback_work == FALLBACK_WORK
            {
                break;
            }
        }
        frontier = next;
    }
}

fn join(left: &[usize], middle: &[usize], right: &[usize], limit: usize) -> Option<Vec<usize>> {
    let len = left
        .len()
        .checked_add(middle.len())?
        .checked_add(right.len())?;
    if len > limit {
        return None;
    }
    let mut word = Vec::with_capacity(len);
    word.extend_from_slice(left);
    word.extend_from_slice(middle);
    word.extend_from_slice(right);
    Some(word)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_lanes_find_actual_disagreements_from_a_cache_consistent_h() {
        let positives = vec![vec![0], vec![0, 0], vec![1, 0, 2]];
        let known: BTreeMap<_, _> = positives.iter().cloned().map(|w| (w, true)).collect();
        let hyp = |w: &[usize]| known.contains_key(w) || w == [1, 2];
        let actual = |w: &[usize]| known.contains_key(w) || w == [1, 0, 0, 2];
        assert!(known.iter().all(|(w, &v)| hyp(w) == v));
        let mut p = short_plan(3, &positives, &[], 64, hyp, |w| known.get(w).copied()).unwrap();
        fallback_plan(&mut p, hyp, |w| known.get(w).copied());
        assert!(p.short.iter().any(|probe| probe.lane == Lane::FalseNegative
            && probe.word == [1, 0, 0, 2]
            && actual(&probe.word) != probe.predicted));
        assert!(p.short.iter().any(|probe| probe.lane == Lane::FalsePositive
            && probe.word == [1, 2]
            && actual(&probe.word) != probe.predicted));
        assert!(
            p.short
                .iter()
                .chain(&p.fallback)
                .all(|probe| !known.contains_key(&probe.word))
        );
    }

    #[test]
    fn seedless_recursive_fallback_reaches_deeper_than_one_substitution() {
        let positives = vec![vec![0], vec![1, 0, 2]];
        let known: BTreeMap<_, _> = positives.iter().cloned().map(|w| (w, true)).collect();
        let mut p = short_plan(
            3,
            &[],
            &positives,
            100,
            |w| known.contains_key(w),
            |w| known.get(w).copied(),
        )
        .unwrap();
        assert!(p.fallback.is_empty());
        assert_eq!(p.stats.fallback_work, 0);
        fallback_plan(&mut p, |w| known.contains_key(w), |w| known.get(w).copied());
        assert_eq!(p.stats.anchors, 2);
        assert!(
            p.fallback
                .iter()
                .any(|probe| probe.depth >= 2 && probe.word == [1, 1, 1, 0, 2, 2, 2])
        );
        assert!(p.fallback.iter().all(|probe| probe.lane == Lane::Grammar));
        assert!(p.fallback.iter().all(|probe| probe.word.len() <= 12));
        assert!(
            p.fallback
                .iter()
                .all(|probe| !p.short.iter().any(|s| s.word == probe.word))
        );
    }

    #[test]
    fn deterministic_finite_cost_and_no_unpaid_anchors() {
        let positives: Vec<_> = (0..300).map(|i| vec![i % 8; 20 + i % 8]).collect();
        let cache = |w: &[usize]| (w.len() >= 20).then_some(true);
        let run = || {
            let mut p = short_plan(8, &[], &positives, 100, |_| false, cache).unwrap();
            fallback_plan(&mut p, |_| false, cache);
            p
        };
        let p = run();
        assert_eq!(p, run());
        assert!(p.short.len() <= SHORT_LIMIT && p.fallback.len() <= FALLBACK_LIMIT);
        assert!(p.stats.extra_anchors <= EXTRA_ANCHORS);
        assert!(p.stats.factor_lookups <= SLOT_WORK);
        assert!(p.stats.short_work <= SHORT_WORK && p.stats.short_pool <= POOL_LIMIT);
        assert!(p.stats.fallback_work <= FALLBACK_WORK && p.stats.fallback_depth <= DEPTH_LIMIT);
        let rejected =
            short_plan(8, &positives, &positives, 100, |_| false, |_| Some(false)).unwrap();
        assert_eq!(rejected.stats.anchors, 0);
        assert!(rejected.short.is_empty() && rejected.fallback.is_empty());
    }

    #[test]
    fn recursive_predictions_are_lazy_and_fallback_is_built_once() {
        let positives = vec![vec![0], vec![1, 0, 2]];
        let known: BTreeMap<_, _> = positives.iter().cloned().map(|w| (w, true)).collect();
        let mut short_predictions = 0;
        let mut p = short_plan(
            3,
            &positives,
            &[],
            64,
            |_| {
                short_predictions += 1;
                false
            },
            |w| known.get(w).copied(),
        )
        .unwrap();
        assert_eq!(short_predictions, p.stats.short_pool);
        assert_eq!(p.stats.fallback_work, 0);
        let mut recursive_predictions = 0;
        fallback_plan(
            &mut p,
            |_| {
                recursive_predictions += 1;
                false
            },
            |w| known.get(w).copied(),
        );
        assert_eq!(recursive_predictions, p.fallback.len());
        assert!(recursive_predictions > 0);
        let snapshot = format!("{:?}", p);
        fallback_plan(
            &mut p,
            |_| panic!("second fallback prediction"),
            |_| panic!("second fallback lookup"),
        );
        assert_eq!(snapshot, format!("{:?}", p));
    }

    #[test]
    fn long_anchors_are_skipped_and_prediction_symbol_work_is_bounded() {
        let mut positives = vec![vec![0; 65]];
        positives.extend((0..256).map(|i| (0..64).map(|j| (i + j * 7) % 128).collect()));
        let mut known: BTreeMap<_, _> = positives.iter().cloned().map(|w| (w, true)).collect();
        for atom in 0..128 {
            known.insert(vec![atom], true);
        }
        let mut short_symbols = 0;
        let mut p = short_plan(
            128,
            &positives,
            &positives,
            1024,
            |w| {
                short_symbols += w.len();
                false
            },
            |w| known.get(w).copied(),
        )
        .unwrap();
        assert!(p.fallback.is_empty());
        assert!(p.stats.anchors > 0);
        assert_eq!(p.stats.short_word_limit, MAX_SHORT_WORD);
        assert!(short_symbols <= POOL_LIMIT * MAX_SHORT_WORD);
        // Simulate real, agreeing answers from exhausting the short queue.
        for probe in &p.short {
            known.insert(probe.word.clone(), probe.predicted);
        }
        let mut fallback_symbols = 0;
        fallback_plan(
            &mut p,
            |w| {
                fallback_symbols += w.len();
                false
            },
            |w| known.get(w).copied(),
        );
        assert!(fallback_symbols <= FALLBACK_LIMIT * MAX_FALLBACK_WORD);
        assert!(
            p.fallback
                .iter()
                .all(|probe| !known.contains_key(&probe.word))
        );
        let skipped =
            short_plan(128, &[vec![0; 65]], &[], 1024, |_| false, |_| Some(true)).unwrap();
        assert_eq!(skipped.stats.anchors, 0);
    }
}
