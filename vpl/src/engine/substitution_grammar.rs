//! Empirical substitution grammar used exclusively as an MQ proposal engine.
//! Rows are finite Boolean observations, not proved syntactic congruences.
//! Every emitted complete word is labeled by the real callback, including
//! recursively derived and simultaneous multi-hole substitutions.

use crate::engine::algebra::Hyp;
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_QUERIES: usize = 350_000;
const MATRIX_QUERIES: usize = 125_000;
const MAX_WORD: usize = 1_024;
const MAX_FACTORS: usize = 2_048;
const MAX_CONTEXTS: usize = 4_096;
const MAX_CELLS: usize = 2_000_000;
const MAX_WORK: usize = 2_000_000;
const MAX_FRAGMENTS: usize = 8_192;
const BANK_SIZE: usize = 48;
const MAX_COLUMN_TRIALS: usize = 128;
const MAX_BASIS_CONTEXTS: usize = 64;

/// Proposal-only contexts retained from real paid training observations.
/// Labels and row equivalence are deliberately rebuilt in every invocation.
#[derive(Debug, Default)]
pub struct ContextBasis {
    alphabet: Option<usize>,
    contexts: Vec<(Vec<usize>, Vec<usize>)>,
}
impl ContextBasis {
    pub fn len(&self) -> usize {
        self.contexts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.contexts.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct Counterexample {
    pub word: Vec<usize>,
    pub actual: bool,
    pub predicted: bool,
    pub phase: &'static str,
}
#[derive(Debug)]
pub struct ClassSummary {
    pub representative: Vec<usize>,
    pub factor_count: usize,
    pub accepting_contexts: Vec<usize>,
    pub observed_contexts: usize,
    pub root: bool,
}
#[derive(Debug, Clone)]
pub struct Production {
    pub parent: usize,
    pub left: usize,
    pub right: usize,
    pub witness_factor: usize,
}
#[derive(Debug)]
pub struct Report {
    pub queries: usize,
    pub seed_queries: usize,
    pub matrix_queries: usize,
    pub composition_queries: usize,
    pub callback_attempts: usize,
    pub cached_queries: usize,
    pub matrix_factor_count: usize,
    pub matrix_context_count: usize,
    pub matrix_cells_total: usize,
    pub matrix_cells_observed: usize,
    pub matrix_complete: bool,
    pub catalog_complete: bool,
    /// Catalog IDs used by ClassSummary::accepting_contexts.
    pub seed_contexts: Vec<(Vec<usize>, Vec<usize>)>,
    pub production_complete: bool,
    pub classes: Vec<ClassSummary>,
    pub productions: Vec<Production>,
    pub generated_fragments: usize,
    pub composition_proposals: usize,
    pub false_negative_counterexamples: usize,
    pub false_positive_counterexamples: usize,
    pub counterexamples: Vec<Counterexample>,
    /// At most eight actual MQ-True/H-False words, selected for token diversity.
    pub positive_counterexamples: Vec<Vec<usize>>,
    pub evidence: Vec<(Vec<usize>, bool)>,
    pub oracle_error: Option<String>,
    pub query_cap_reached: bool,
    pub work_cap_reached: bool,
}

struct Oracle<F> {
    probe: F,
    evidence: Vec<(Vec<usize>, bool)>,
    index: BTreeMap<(u64, u64), Vec<usize>>,
    queries: [usize; 3],
    attempts: usize,
    cached: usize,
    cap: usize,
    error: Option<String>,
    ces: Vec<(usize, usize, bool)>,
    fn_count: usize,
    fp_count: usize,
}
impl<F: FnMut(&[usize]) -> Result<bool, String>> Oracle<F> {
    fn total(&self) -> usize {
        self.queries.iter().sum()
    }
    fn label(&self, word: &[usize]) -> Option<bool> {
        self.index
            .get(&fingerprint(word))?
            .iter()
            .find_map(|&id| (self.evidence[id].0 == word).then_some(self.evidence[id].1))
    }
    fn ask(&mut self, word: Vec<usize>, phase: usize, hyp: Option<&Hyp>) -> Option<bool> {
        if word.len() > MAX_WORD {
            return None;
        }
        let hash = fingerprint(&word);
        if let Some(ids) = self.index.get(&hash)
            && let Some(&id) = ids.iter().find(|&&id| self.evidence[id].0 == word)
        {
            self.cached += 1;
            return Some(self.evidence[id].1);
        }
        if self.total() >= self.cap || self.error.is_some() {
            return None;
        }
        self.attempts += 1;
        match (self.probe)(&word) {
            Err(error) => {
                self.error = Some(error);
                None
            }
            Ok(actual) => {
                self.queries[phase] += 1;
                let predicted = hyp.map(|h| h.accepts(&word));
                let id = self.evidence.len();
                self.evidence.push((word, actual));
                self.index.entry(hash).or_default().push(id);
                if let Some(predicted) = predicted.filter(|&predicted| actual != predicted) {
                    if actual {
                        self.fn_count += 1;
                    } else {
                        self.fp_count += 1;
                    }
                    // Bound CE bookkeeping independently of the complete paid ledger.
                    if self.ces.len() < 8_192 {
                        self.ces.push((id, phase, predicted));
                    }
                }
                Some(actual)
            }
        }
    }
}

pub fn search(
    alphabet: usize,
    seeds: &[Vec<usize>],
    hyp: &Hyp,
    probe: impl FnMut(&[usize]) -> Result<bool, String>,
) -> Result<Report, String> {
    search_with_budget(alphabet, seeds, hyp, MAX_QUERIES, probe)
}

pub fn search_with_budget(
    alphabet: usize,
    seeds: &[Vec<usize>],
    hyp: &Hyp,
    budget: usize,
    probe: impl FnMut(&[usize]) -> Result<bool, String>,
) -> Result<Report, String> {
    search_adaptive(
        alphabet,
        seeds,
        Some(hyp),
        budget,
        &mut ContextBasis::default(),
        probe,
    )
}

pub fn search_adaptive(
    alphabet: usize,
    seeds: &[Vec<usize>],
    hyp: Option<&Hyp>,
    budget: usize,
    basis: &mut ContextBasis,
    probe: impl FnMut(&[usize]) -> Result<bool, String>,
) -> Result<Report, String> {
    if alphabet > 128
        || hyp.is_some_and(|h| h.roles.len() != alphabet)
        || seeds
            .iter()
            .any(|w| w.len() > MAX_WORD || w.iter().any(|&a| a >= alphabet))
    {
        return Err("substitution grammar alphabet/word/role limits".into());
    }
    if basis.alphabet.is_some_and(|previous| previous != alphabet) {
        return Err("substitution grammar context basis alphabet changed".into());
    }
    basis.alphabet = Some(alphabet);
    let mut oracle = Oracle {
        probe,
        evidence: Vec::new(),
        index: BTreeMap::new(),
        queries: [0; 3],
        attempts: 0,
        cached: 0,
        cap: budget.min(MAX_QUERIES),
        error: None,
        ces: Vec::new(),
        fn_count: 0,
        fp_count: 0,
    };
    let mut originals = Vec::new();
    for seed in seeds {
        if originals.contains(seed) {
            continue;
        }
        if oracle.ask(seed.clone(), 0, hyp) == Some(true) {
            originals.push(seed.clone());
        }
        if oracle.total() >= oracle.cap || oracle.error.is_some() {
            break;
        }
    }
    let mut factors = Vec::new();
    let mut factor_index = BTreeMap::new();
    let mut contexts = Vec::new();
    let mut context_index = BTreeMap::new();
    let mut catalog_complete = true;
    // Carried columns get priority, but all their cells are queried again.
    for context in basis
        .contexts
        .iter()
        .cloned()
        .chain(std::iter::once((Vec::new(), Vec::new())))
    {
        if !context_index.contains_key(&context) {
            context_index.insert(context.clone(), contexts.len());
            contexts.push(context);
        }
    }
    add_factor(
        Vec::new(),
        &mut factors,
        &mut factor_index,
        &mut catalog_complete,
    );
    if !originals.is_empty() {
        for atom in 0..alphabet {
            add_factor(
                vec![atom],
                &mut factors,
                &mut factor_index,
                &mut catalog_complete,
            );
        }
    }
    for word in &originals {
        add_factor(
            word.clone(),
            &mut factors,
            &mut factor_index,
            &mut catalog_complete,
        );
        for &a in word {
            add_factor(
                vec![a],
                &mut factors,
                &mut factor_index,
                &mut catalog_complete,
            );
        }
    }
    let mut spans: Vec<_> = originals.iter().map(|w| Spans::new(w.len())).collect();
    let mut catalog_work = 0;
    loop {
        let mut active = false;
        for (source, word) in originals.iter().enumerate() {
            if let Some((lo, hi)) = spans[source].next() {
                active = true;
                catalog_work += 1;
                add_factor(
                    word[lo..hi].to_vec(),
                    &mut factors,
                    &mut factor_index,
                    &mut catalog_complete,
                );
                let context = (word[..lo].to_vec(), word[hi..].to_vec());
                if !context_index.contains_key(&context) {
                    if contexts.len() < MAX_CONTEXTS {
                        context_index.insert(context.clone(), contexts.len());
                        contexts.push(context);
                    } else {
                        catalog_complete = false;
                    }
                }
            }
        }
        if !active {
            break;
        }
        if catalog_work >= MAX_WORK
            || (factors.len() == MAX_FACTORS && contexts.len() == MAX_CONTEXTS)
        {
            catalog_complete = false;
            break;
        }
    }
    if originals.len() < seeds.iter().collect::<BTreeSet<_>>().len() {
        // False seeds are intentionally excluded; an interrupted seed scan is
        // incomplete, while ordinary rejected seeds do not become evidence.
        if oracle.total() >= oracle.cap || oracle.error.is_some() {
            catalog_complete = false;
        }
    }
    let width = contexts.len().div_ceil(64);
    let mut known = vec![vec![0u64; width]; factors.len()];
    let mut truth = known.clone();
    let cells_total = factors.len().saturating_mul(contexts.len());
    let matrix_cap = MATRIX_QUERIES.min(oracle.cap.saturating_mul(2) / 5);
    let mut observed = 0;
    let mut matrix_work = 0;
    let context_step = coprime_step(contexts.len());
    // Interleave old and fresh columns so a large retained basis cannot spend
    // the entire matrix allowance before any new context is explored.
    let mut pending = Vec::new();
    let carried = basis.contexts.len();
    for offset in 0..carried.max(contexts.len() - carried) {
        if offset < carried {
            pending.push(offset);
        }
        if carried + offset < contexts.len() {
            pending.push(carried + offset);
        }
    }
    let mut groups = vec![0; factors.len()];
    let mut tested_columns = 0;
    let mut retained = Vec::new();
    'matrix: while !pending.is_empty() && tested_columns < MAX_COLUMN_TRIALS {
        // A bounded lookahead uses only labels already present in the paid
        // ledger. Every fourth turn explores the next catalog column instead.
        let next = if tested_columns % 4 == 0 {
            0
        } else {
            let (next, work) = choose_column(&pending, &contexts, &factors, &groups, &oracle);
            matrix_work += work;
            next
        };
        let context = pending.remove(next);
        if oracle.error.is_some() || matrix_work.saturating_add(factors.len() * 2) > MAX_CELLS {
            break;
        }
        // Do not turn a normal quota boundary into a partially observed shared
        // column. Cache lookup is read-only and never supplies a guessed label.
        let mut needed = 0;
        for factor in &factors {
            matrix_work += 1;
            if let Some(word) = join(&contexts[context].0, factor, &contexts[context].1) {
                needed += usize::from(oracle.label(&word).is_none());
            }
        }
        if needed > matrix_cap.saturating_sub(oracle.queries[1])
            || needed > oracle.cap.saturating_sub(oracle.total())
        {
            break;
        }
        tested_columns += 1;
        let mut labels = Vec::new();
        for factor in 0..factors.len() {
            if oracle.error.is_some() || matrix_work >= MAX_CELLS {
                break 'matrix;
            }
            matrix_work += 1;
            let (left, right) = &contexts[context];
            if let Some(word) = join(left, &factors[factor], right)
                && let Some(answer) = oracle.ask(word, 1, hyp)
            {
                known[factor][context / 64] |= 1 << (context % 64);
                if answer {
                    truth[factor][context / 64] |= 1 << (context % 64);
                }
                observed += 1;
                labels.push((factor, answer));
            }
        }
        if labels.len() == factors.len() {
            let mut signatures = BTreeMap::new();
            let mut next_groups = Vec::new();
            for &(factor, answer) in &labels {
                let key = (groups[factor], answer);
                let next_id = signatures.len();
                next_groups.push(*signatures.entry(key).or_insert(next_id));
            }
            let split = signatures.len() > groups.iter().copied().max().map_or(0, |id| id + 1);
            // Both labels of any discriminator, and every accepting cell,
            // came through ask(). A carry-over never imports a guessed label.
            if split || labels.iter().any(|&(_, answer)| answer) {
                retained.push((!split, contexts[context].clone()));
            }
            groups = next_groups;
        }
    }
    retained.sort_by_key(|(accepting_only, _)| *accepting_only);
    for (_, context) in retained.into_iter().rev() {
        if let Some(id) = basis.contexts.iter().position(|old| *old == context) {
            basis.contexts.remove(id);
        }
        basis.contexts.insert(0, context);
    }
    basis.contexts.truncate(MAX_BASIS_CONTEXTS);
    let matrix_complete = catalog_complete && observed == cells_total;
    let mut class_map = BTreeMap::new();
    let mut factor_class = Vec::new();
    let mut classes = Vec::new();
    for (id, factor) in factors.iter().enumerate() {
        // A missing shared cell never serves as equality evidence. Incomplete
        // rows stay private even if their observed masks happen to match.
        let incomplete = tested_columns == 0
            || known[id]
                .iter()
                .map(|v| v.count_ones() as usize)
                .sum::<usize>()
                < tested_columns;
        let key = (
            known[id].clone(),
            truth[id].clone(),
            incomplete.then_some(id),
        );
        let class = if let Some(&class) = class_map.get(&key) {
            class
        } else {
            let class = classes.len();
            class_map.insert(key, class);
            classes.push(ClassSummary {
                representative: factor.clone(),
                factor_count: 0,
                accepting_contexts: (0..contexts.len())
                    .filter(|&c| truth[id][c / 64] >> (c % 64) & 1 != 0)
                    .collect(),
                observed_contexts: known[id].iter().map(|v| v.count_ones() as usize).sum(),
                root: false,
            });
            class
        };
        classes[class].factor_count += 1;
        if factor.len() < classes[class].representative.len() {
            classes[class].representative = factor.clone();
        }
        factor_class.push(class);
    }
    for seed in &originals {
        if let Some(&id) = factor_index.get(seed) {
            classes[factor_class[id]].root = true;
        }
    }
    let mut productions = Vec::new();
    let mut rule_set = BTreeSet::new();
    let mut production_complete = catalog_complete;
    'rules: for (id, factor) in factors.iter().enumerate() {
        for split in 1..factor.len() {
            if let (Some(&left), Some(&right)) = (
                factor_index.get(&factor[..split]),
                factor_index.get(&factor[split..]),
            ) {
                let key = (factor_class[id], factor_class[left], factor_class[right]);
                if rule_set.insert(key) {
                    productions.push(Production {
                        parent: key.0,
                        left: key.1,
                        right: key.2,
                        witness_factor: id,
                    });
                    if productions.len() >= 8_192 {
                        production_complete = false;
                        break 'rules;
                    }
                }
            } else {
                production_complete = false;
            }
        }
    }
    let mut banks = vec![Vec::<Fragment>::new(); classes.len()];
    let mut terminals = vec![Vec::<Vec<usize>>::new(); classes.len()];
    let mut fragments = Vec::new();
    let mut fragment_seen = BTreeSet::new();
    for (id, word) in factors.iter().enumerate() {
        let class = factor_class[id];
        if word.len() == 1 {
            terminals[class].push(word.clone());
        }
        admit(
            class,
            word.clone(),
            0,
            &mut banks,
            &mut fragments,
            &mut fragment_seen,
        );
    }
    let initial_fragments = fragments.len();
    let mut composition_work = 0;
    let mut grammar_turn = 0;
    let mut context_turn = 0;
    let mut multihole_turn = 0;
    while composition_work < MAX_WORK && oracle.total() < oracle.cap && oracle.error.is_none() {
        let lane = composition_work % 3;
        composition_work += 1;
        match lane {
            0 if !productions.is_empty() => {
                let rule = &productions[grammar_turn % productions.len()];
                let wave = grammar_turn / productions.len();
                grammar_turn += 1;
                let (left_len, right_len) = (banks[rule.left].len(), banks[rule.right].len());
                if left_len == 0 || right_len == 0 {
                    continue;
                }
                let (a, b) = diagonal_pair(wave);
                // Alternate the canonical grid with frontier partners. This
                // shares turns across rules and puts new derivations to work.
                let i = if wave % 4 == 0 {
                    canonical(&banks[rule.left])
                } else if wave % 2 == 0 {
                    a % left_len
                } else {
                    left_len - 1 - a % left_len
                };
                let j = if wave % 4 == 1 {
                    canonical(&banks[rule.right])
                } else {
                    b % right_len
                };
                let depth = 1 + banks[rule.left][i].depth.max(banks[rule.right][j].depth);
                if depth > 6 {
                    continue;
                }
                if let Some(word) = join(&banks[rule.left][i].word, &banks[rule.right][j].word, &[])
                {
                    admit(
                        rule.parent,
                        word.clone(),
                        depth,
                        &mut banks,
                        &mut fragments,
                        &mut fragment_seen,
                    );
                    if classes[rule.parent].root {
                        oracle.ask(word, 2, hyp);
                    }
                }
            }
            1 if !fragments.is_empty() && !contexts.is_empty() => {
                let fragment = context_turn % fragments.len();
                let wave = context_turn / fragments.len();
                context_turn += 1;
                let (class, word, _) = &fragments[fragment];
                let accepting = &classes[*class].accepting_contexts;
                let context = if !accepting.is_empty() && wave % 2 == 0 {
                    accepting[(fragment + wave / 2) % accepting.len()]
                } else {
                    (fragment + wave * context_step) % contexts.len()
                };
                if let Some(word) = join(&contexts[context].0, word, &contexts[context].1) {
                    oracle.ask(word, 2, hyp);
                }
            }
            _ if !originals.is_empty() => {
                if let Some(word) = multi_hole(
                    multihole_turn,
                    &originals,
                    &factor_index,
                    &factor_class,
                    &terminals,
                    &banks,
                ) {
                    oracle.ask(word, 2, hyp);
                }
                multihole_turn += 1;
            }
            _ => break,
        }
    }
    let counterexamples = choose_ces(&oracle);
    let positive_counterexamples = counterexamples
        .iter()
        .filter(|ce| ce.actual)
        .map(|ce| ce.word.clone())
        .take(8)
        .collect();
    Ok(Report {
        queries: oracle.total(),
        seed_queries: oracle.queries[0],
        matrix_queries: oracle.queries[1],
        composition_queries: oracle.queries[2],
        callback_attempts: oracle.attempts,
        cached_queries: oracle.cached,
        matrix_factor_count: factors.len(),
        matrix_context_count: contexts.len(),
        matrix_cells_total: cells_total,
        matrix_cells_observed: observed,
        matrix_complete,
        catalog_complete,
        classes,
        productions,
        seed_contexts: contexts,
        production_complete,
        generated_fragments: fragments.len().saturating_sub(initial_fragments),
        composition_proposals: composition_work,
        false_negative_counterexamples: oracle.fn_count,
        false_positive_counterexamples: oracle.fp_count,
        counterexamples,
        positive_counterexamples,
        query_cap_reached: oracle.total() >= oracle.cap,
        work_cap_reached: composition_work >= MAX_WORK
            || matrix_work >= MAX_CELLS
            || catalog_work >= MAX_WORK,
        oracle_error: oracle.error,
        evidence: oracle.evidence,
    })
}

fn choose_column<F: FnMut(&[usize]) -> Result<bool, String>>(
    pending: &[usize],
    contexts: &[(Vec<usize>, Vec<usize>)],
    factors: &[Vec<usize>],
    groups: &[usize],
    oracle: &Oracle<F>,
) -> (usize, usize) {
    let mut best = (0, 0, std::cmp::Reverse(0));
    let mut selected = 0;
    let mut work = 0;
    for (candidate, &context) in pending.iter().take(16).enumerate() {
        let mut group_answers = BTreeMap::<usize, u8>::new();
        let mut positives = 0;
        for (factor, word) in factors.iter().take(32).enumerate() {
            work += 1;
            if let Some(word) = join(&contexts[context].0, word, &contexts[context].1)
                && let Some(answer) = oracle.label(&word)
            {
                *group_answers.entry(groups[factor]).or_default() |= if answer { 2 } else { 1 };
                positives += usize::from(answer);
            }
        }
        let score = (
            group_answers.values().filter(|&&bits| bits == 3).count(),
            positives,
            std::cmp::Reverse(candidate),
        );
        if score > best {
            best = score;
            selected = candidate;
        }
    }
    (selected, work)
}

fn add_factor(
    word: Vec<usize>,
    factors: &mut Vec<Vec<usize>>,
    index: &mut BTreeMap<Vec<usize>, usize>,
    complete: &mut bool,
) {
    if !index.contains_key(&word) {
        if factors.len() < MAX_FACTORS {
            index.insert(word.clone(), factors.len());
            factors.push(word);
        } else {
            *complete = false;
        }
    }
}

#[derive(Clone)]
struct Fragment {
    word: Vec<usize>,
    depth: usize,
    score: i64,
}
fn admit(
    class: usize,
    word: Vec<usize>,
    depth: usize,
    banks: &mut [Vec<Fragment>],
    fragments: &mut Vec<(usize, Vec<usize>, usize)>,
    seen: &mut BTreeSet<(usize, u64, u64)>,
) {
    if fragments.len() >= MAX_FRAGMENTS {
        return;
    }
    let hash = fingerprint(&word);
    if !seen.insert((class, hash.0, hash.1)) {
        return;
    }
    let score = diversity(&word, depth);
    let bank = &mut banks[class];
    if bank.len() < BANK_SIZE {
        bank.push(Fragment {
            word: word.clone(),
            depth,
            score,
        });
    } else {
        let shortest = canonical(bank);
        let worst = bank
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != shortest)
            .min_by_key(|(_, f)| f.score)
            .map(|(i, _)| i)
            .unwrap();
        if word.len() >= bank[shortest].word.len() && score <= bank[worst].score {
            return;
        }
        bank[worst] = Fragment {
            word: word.clone(),
            depth,
            score,
        };
    }
    fragments.push((class, word, depth));
}
fn canonical(bank: &[Fragment]) -> usize {
    bank.iter()
        .enumerate()
        .min_by_key(|(_, fragment)| fragment.word.len())
        .map(|(i, _)| i)
        .unwrap_or(0)
}
fn diversity(word: &[usize], depth: usize) -> i64 {
    let tokens: BTreeSet<_> = word.iter().collect();
    let pairs: BTreeSet<_> = word.windows(2).map(|p| (p[0], p[1])).collect();
    tokens.len() as i64 * 32 + pairs.len().min(32) as i64 * 4
        - depth as i64 * 4
        - word.len() as i64 / 4
}

fn multi_hole(
    cursor: usize,
    seeds: &[Vec<usize>],
    factor_index: &BTreeMap<Vec<usize>, usize>,
    classes: &[usize],
    terminals: &[Vec<Vec<usize>>],
    banks: &[Vec<Fragment>],
) -> Option<Vec<usize>> {
    if seeds.is_empty() {
        return None;
    }
    let seed = &seeds[cursor % seeds.len()];
    // Keep the terminal-only stream in its original order, interleaving a
    // compound stream for each seed. Its first two-hole turn already uses
    // length>1 fragments at both positions whenever their banks provide them.
    let serial = cursor / seeds.len();
    let compound = !serial.is_multiple_of(2);
    let serial = serial / 2;
    let count = 2 + serial % 2;
    let serial = serial / 2;
    if seed.len() < count {
        return None;
    }
    let combinations = choose(seed.len(), count);
    let (position_rank, variant) = diagonal_pair(serial);
    let positions = unrank(seed.len(), count, position_rank % combinations);
    let mut result = Vec::new();
    let mut previous = 0;
    for (slot, &position) in positions.iter().enumerate() {
        let factor = *factor_index.get(&seed[position..position + 1])?;
        let class = classes[factor];
        let choices = &terminals[class];
        let mut compounds: Vec<_> = if compound {
            banks[class]
                .iter()
                .filter(|fragment| fragment.word.len() > 1)
                .map(|fragment| &fragment.word)
                .collect()
        } else {
            Vec::new()
        };
        // Full seed factors can enter banks first; shortest-first prevents
        // oversized replacements from delaying the small compound frontier.
        compounds.sort_by_key(|word| word.len());
        let replacement = if !compounds.is_empty() {
            let i = if variant % 2 == 0 {
                variant / 2 + slot * (variant / (2 * compounds.len()))
            } else {
                (variant / 2) / compounds.len().pow(slot as u32)
            };
            compounds[i % compounds.len()]
        } else if !choices.is_empty() {
            // Alternating grid and offset combinations exposes complementary
            // terminal choices early, instead of pumping one replacement.
            let i = if variant % 2 == 0 {
                variant / 2 + slot * (1 + variant / (2 * choices.len()))
            } else {
                (variant / 2) / choices.len().pow(slot as u32)
            };
            &choices[i % choices.len()]
        } else {
            &banks[class]
                .get((variant + slot) % banks[class].len().max(1))?
                .word
        };
        if result.len() + position - previous + replacement.len() > MAX_WORD {
            return None;
        }
        result.extend_from_slice(&seed[previous..position]);
        result.extend_from_slice(replacement);
        previous = position + 1;
    }
    if result.len() + seed.len() - previous > MAX_WORD {
        return None;
    }
    result.extend_from_slice(&seed[previous..]);
    Some(result)
}
fn choose(n: usize, k: usize) -> usize {
    if n < k {
        return 0;
    }
    (0..k).fold(1, |v, i| v * (n - i) / (i + 1))
}
fn unrank(n: usize, k: usize, mut rank: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut start = 0;
    for remaining in (1..=k).rev() {
        for value in start..=n - remaining {
            let count = choose(n - value - 1, remaining - 1);
            if rank < count {
                out.push(value);
                start = value + 1;
                break;
            }
            rank -= count;
        }
    }
    out
}
fn diagonal_pair(index: usize) -> (usize, usize) {
    let mut diagonal = 0;
    let mut base = 0;
    while base + diagonal < index {
        diagonal += 1;
        base += diagonal;
    }
    let left = index - base;
    (left, diagonal - left)
}
fn join(left: &[usize], middle: &[usize], right: &[usize]) -> Option<Vec<usize>> {
    if left.len() + middle.len() + right.len() > MAX_WORD {
        return None;
    }
    let mut word = left.to_vec();
    word.extend_from_slice(middle);
    word.extend_from_slice(right);
    Some(word)
}
fn fingerprint(word: &[usize]) -> (u64, u64) {
    let mut a = 0xcbf29ce484222325u64;
    let mut b = 0x9e3779b97f4a7c15u64;
    for &x in word {
        a = (a ^ (x as u64 + 1)).wrapping_mul(0x100000001b3);
        b = b
            .rotate_left(11)
            .wrapping_add(x as u64)
            .wrapping_mul(0xbf58476d1ce4e5b9);
    }
    (
        a ^ word.len() as u64,
        b ^ (word.len() as u64).rotate_left(23),
    )
}
fn coprime_step(size: usize) -> usize {
    let mut step = size / 2 + 1;
    while size > 1 && gcd(step, size) != 1 {
        step += 1;
    }
    step
}
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
struct Spans {
    len: usize,
    diagonal: usize,
    rank: usize,
    emitted: usize,
}
impl Spans {
    fn new(len: usize) -> Self {
        Self {
            len,
            diagonal: 0,
            rank: 0,
            emitted: 0,
        }
    }
    fn next(&mut self) -> Option<(usize, usize)> {
        if self.emitted >= (self.len + 1) * (self.len + 2) / 2 {
            return None;
        }
        loop {
            if self.rank > self.diagonal.min(self.len) {
                self.diagonal += 1;
                self.rank = 0;
            }
            let rank = self.rank;
            self.rank += 1;
            let size = if rank.is_multiple_of(2) {
                rank / 2
            } else {
                self.len - rank / 2
            };
            let position = self.diagonal - rank;
            let count = self.len - size + 1;
            if position >= count {
                continue;
            }
            let lo = position * coprime_step(count) % count;
            self.emitted += 1;
            return Some((lo, lo + size));
        }
    }
}

fn choose_ces<F>(oracle: &Oracle<F>) -> Vec<Counterexample> {
    let mut out = Vec::new();
    for actual in [true, false] {
        let mut bank: Vec<_> = oracle
            .ces
            .iter()
            .copied()
            .filter(|&(id, _, _)| oracle.evidence[id].1 == actual)
            .collect();
        let mut tokens = BTreeSet::new();
        let mut pairs = BTreeSet::new();
        let mut phases = BTreeSet::new();
        for _ in 0..8 {
            let Some(best) = bank
                .iter()
                .enumerate()
                .max_by_key(|(_, (id, phase, _))| {
                    let word = &oracle.evidence[*id].0;
                    let novel = word.iter().filter(|a| !tokens.contains(*a)).count().min(16)
                        + word
                            .windows(2)
                            .filter(|p| !pairs.contains(&(p[0], p[1])))
                            .count()
                            .min(24)
                            * 2
                        + usize::from(!phases.contains(phase)) * 16;
                    (novel, std::cmp::Reverse(word.len()))
                })
                .map(|(i, _)| i)
            else {
                break;
            };
            let (id, phase, predicted) = bank.swap_remove(best);
            let word = &oracle.evidence[id].0;
            tokens.extend(word.iter().copied());
            pairs.extend(word.windows(2).map(|p| (p[0], p[1])));
            phases.insert(phase);
            out.push(Counterexample {
                word: word.clone(),
                actual,
                predicted,
                phase: ["seed", "matrix", "composition"][phase],
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tree::{Op, signature};

    #[test]
    fn shared_columns_distinguish_rows_without_a_model_or_fabricated_ces() {
        let mut basis = ContextBasis::default();
        let report = search_adaptive(3, &[vec![0, 1]], None, 100, &mut basis, |w| {
            Ok(w == [0, 1] || w == [2, 1])
        })
        .unwrap();
        assert!(report.matrix_complete);
        assert!(
            report
                .classes
                .iter()
                .any(|c| c.representative == [0] && c.factor_count == 2)
        );
        assert!(report.classes.iter().any(|c| c.representative == [1]));
        assert!(report.counterexamples.is_empty());
        assert!(report.positive_counterexamples.is_empty());
        assert_eq!(
            report.false_negative_counterexamples + report.false_positive_counterexamples,
            0
        );
        assert!(
            report
                .evidence
                .iter()
                .all(|(w, answer)| *answer == (w == &[0, 1] || w == &[2, 1]))
        );
        assert!(!basis.is_empty());
    }

    #[test]
    fn adaptive_choice_prefers_a_paid_discriminator_without_new_queries() {
        let mut oracle = Oracle {
            probe: |w: &[usize]| Ok(w == [2, 1]),
            evidence: Vec::new(),
            index: BTreeMap::new(),
            queries: [0; 3],
            attempts: 0,
            cached: 0,
            cap: 10,
            error: None,
            ces: Vec::new(),
            fn_count: 0,
            fp_count: 0,
        };
        for word in [vec![0], vec![1], vec![2, 0], vec![2, 1]] {
            oracle.ask(word, 0, None);
        }
        let (choice, work) = choose_column(
            &[0, 1],
            &[(vec![], vec![]), (vec![2], vec![])],
            &[vec![0], vec![1]],
            &[0, 0],
            &oracle,
        );
        assert_eq!(choice, 1);
        assert_eq!(work, 4);
        assert_eq!(oracle.total(), 4);
        assert!(oracle.ces.is_empty());
    }

    #[test]
    fn missing_shared_cells_stay_private_and_budget_zero_is_empty() {
        let mut basis = ContextBasis::default();
        let report =
            search_adaptive(3, &[vec![0, 1]], None, 3, &mut basis, |w| Ok(w == [0, 1])).unwrap();
        assert!(report.queries <= 3);
        assert!(!report.matrix_complete);
        assert_eq!(report.classes.len(), report.matrix_factor_count);
        let boundary = search_adaptive(
            3,
            &[vec![0, 1]],
            None,
            12,
            &mut ContextBasis::default(),
            |_| Ok(true),
        )
        .unwrap();
        assert_eq!(boundary.matrix_queries, 4);
        assert_eq!(boundary.classes.len(), 1);
        assert!(!boundary.matrix_complete);
        let empty = search_adaptive(
            3,
            &[vec![0, 1]],
            None,
            0,
            &mut ContextBasis::default(),
            |_| panic!("zero budget called membership"),
        )
        .unwrap();
        assert_eq!(empty.queries, 0);
        assert_eq!(empty.callback_attempts, 0);
    }

    #[test]
    fn carry_over_reprobes_paid_contexts_and_checks_alphabet() {
        let mut basis = ContextBasis::default();
        search_adaptive(3, &[vec![0, 1]], None, 100, &mut basis, |w| {
            Ok(w == [0, 1] || w == [2, 1])
        })
        .unwrap();
        let retained = basis.contexts.clone();
        assert!(retained.iter().any(|c| c == &(vec![0], vec![])));
        let mut calls = Vec::new();
        let report = search_adaptive(3, &[vec![2, 1]], None, 100, &mut basis, |w| {
            calls.push(w.to_vec());
            Ok(w == [0, 1] || w == [2, 1])
        })
        .unwrap();
        assert_eq!(report.queries, calls.len());
        assert!(calls.contains(&vec![0, 1]));
        assert_eq!(&report.seed_contexts[..retained.len()], retained.as_slice());
        assert!(search_adaptive(2, &[], None, 1, &mut basis, |_| Ok(false)).is_err());
    }

    fn missing_three() -> Hyp {
        let roles = vec![0; 6];
        let mut dims = vec![0; 14];
        dims[0] = 7;
        dims[1] = 1;
        let rows = signature(&roles)
            .into_iter()
            .map(|op| {
                let row = match op {
                    Op::E(_) => vec![1],
                    Op::U(_) => vec![1; 7],
                    Op::I(_, atom) => (0..7)
                        .map(|mask| {
                            let bit = if atom % 2 == 1 { 1 << (atom / 2) } else { 0 };
                            let next = mask | bit;
                            if next == 7 { 0 } else { 1 << next }
                        })
                        .collect(),
                    _ => unreachable!(),
                };
                (op, row)
            })
            .collect();
        Hyp {
            n: 8,
            roles,
            dims,
            rows,
            final_: 1,
        }
    }

    #[test]
    fn composition_recovers_simultaneous_changes_unseen_by_complete_matrix() {
        let seeds = vec![vec![0, 2, 4], vec![1, 2, 4], vec![0, 3, 4], vec![0, 2, 5]];
        let h = missing_three();
        let mut calls = BTreeSet::new();
        let report = search_with_budget(6, &seeds, &h, 6_000, |word| {
            assert!(calls.insert(word.to_vec()));
            Ok(true)
        })
        .unwrap();
        assert!(report.matrix_complete);
        assert_eq!(report.matrix_cells_total, report.matrix_cells_observed);
        assert_eq!(report.queries, calls.len());
        assert_eq!(
            report.queries,
            report.seed_queries + report.matrix_queries + report.composition_queries
        );
        assert!(
            report
                .counterexamples
                .iter()
                .all(|ce| ce.phase == "composition")
        );
        assert!(!report.positive_counterexamples.is_empty());
        assert!(report.positive_counterexamples.len() <= 8);
        for word in &report.positive_counterexamples {
            assert!(word.contains(&1) && word.contains(&3) && word.contains(&5));
            assert!(!h.accepts(word));
        }
    }

    #[test]
    fn multi_hole_interleaves_early_simultaneous_compounds_with_terminal_stream() {
        let seeds = vec![vec![7, 11, 13], vec![13, 11, 7]];
        let factors = BTreeMap::from([(vec![7], 0), (vec![11], 1), (vec![13], 2)]);
        let classes = vec![0, 1, 2];
        let terminals = vec![
            vec![vec![7], vec![17]],
            vec![vec![11], vec![19]],
            vec![vec![13], vec![23]],
        ];
        let banks: Vec<_> = [vec![29, 31], vec![37, 41], vec![43, 47]]
            .into_iter()
            .enumerate()
            .map(|(class, compound)| {
                vec![
                    Fragment {
                        word: terminals[class][0].clone(),
                        depth: 0,
                        score: 0,
                    },
                    Fragment {
                        word: vec![53; MAX_WORD],
                        depth: 0,
                        score: 0,
                    },
                    Fragment {
                        word: compound,
                        depth: 1,
                        score: 0,
                    },
                ]
            })
            .collect();
        let proposals: Vec<_> = (0..8 * seeds.len())
            .map(|cursor| multi_hole(cursor, &seeds, &factors, &classes, &terminals, &banks))
            .collect();
        // Every seed gets a compound turn after one sweep of terminal turns,
        // even though every position also has available terminal alternatives.
        assert_eq!(proposals[seeds.len()], Some(vec![29, 31, 37, 41, 13]));
        assert_eq!(proposals[seeds.len() + 1], Some(vec![43, 47, 37, 41, 7]));
        assert_eq!(
            proposals[3 * seeds.len()],
            Some(vec![29, 31, 37, 41, 43, 47])
        );
        // The first four legacy turns for seed zero retain their exact order.
        for (turn, expected) in [
            vec![7, 19, 13],
            vec![7, 19, 13],
            vec![7, 11, 13],
            vec![7, 11, 13],
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(
                proposals[2 * turn * seeds.len()].as_ref().unwrap(),
                expected
            );
        }
        for (cursor, expected) in proposals.iter().enumerate() {
            assert_eq!(
                &multi_hole(cursor, &seeds, &factors, &classes, &terminals, &banks),
                expected
            );
            assert!(expected.as_ref().is_none_or(|word| word.len() <= MAX_WORD));
        }
    }

    #[test]
    fn multi_hole_compounds_preserve_word_limit() {
        let factors = BTreeMap::from([(vec![7], 0)]);
        let terminals = vec![vec![vec![7]]];
        let banks = vec![vec![Fragment {
            word: vec![7, 11],
            depth: 1,
            score: 0,
        }]];
        let below = vec![vec![7; MAX_WORD - 2]];
        assert_eq!(
            multi_hole(1, &below, &factors, &[0], &terminals, &banks)
                .unwrap()
                .len(),
            MAX_WORD
        );
        let full = vec![vec![7; MAX_WORD]];
        assert_eq!(
            multi_hole(0, &full, &factors, &[0], &terminals, &banks)
                .unwrap()
                .len(),
            MAX_WORD
        );
        assert!(multi_hole(1, &full, &factors, &[0], &terminals, &banks).is_none());
        assert!(multi_hole(0, &[], &factors, &[0], &terminals, &banks).is_none());
    }

    #[test]
    fn low_budget_and_transport_failure_preserve_paid_accounting() {
        let h = missing_three();
        let capped = search_with_budget(6, &[vec![0, 2, 4]], &h, 4, |_| Ok(true)).unwrap();
        assert!(capped.queries <= 4);
        assert!(!capped.matrix_complete);
        let mut attempts = 0;
        let failed = search_with_budget(6, &[vec![0, 2, 4]], &h, 100, |_| {
            attempts += 1;
            if attempts == 5 {
                Err("transport".into())
            } else {
                Ok(true)
            }
        })
        .unwrap();
        assert_eq!(failed.queries, 4);
        assert_eq!(failed.callback_attempts, 5);
        assert_eq!(failed.evidence.len(), 4);
        assert_eq!(failed.oracle_error.as_deref(), Some("transport"));
    }
}
