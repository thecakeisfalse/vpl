//! Empirical substitution grammar used exclusively as an MQ proposal learner.
//! Rows are finite Boolean observations, not proved syntactic congruences.
//! Every emitted complete word is labeled by the real callback, including
//! recursively derived and simultaneous multi-hole substitutions.

use crate::Error;
use crate::words::join;
use kernel::{Kernel, PACKED_BITS};
use model::Model;
use std::collections::{BTreeMap, BTreeSet};

// Bounded proposal/admission work, separate from the packed-bit representation.
const PLANNER_ALPHABET_LIMIT: usize = 128;
const COUNTEREXAMPLE_LIMIT: usize = 8192;
const PRODUCTION_LIMIT: usize = 8192;
const COLUMN_ORDER_PERIOD: usize = 4;
const COMPOSITION_ORDER_PERIOD: usize = 4;
const DERIVATION_DEPTH_LIMIT: usize = 6;
const COLUMN_CANDIDATES: usize = 16;
const COLUMN_FACTORS: usize = 32;
const COUNTEREXAMPLE_SAMPLE_LIMIT: usize = 8;
const NOVEL_TOKEN_CAP: usize = 16;
const NOVEL_PAIR_CAP: usize = 24;
const NEW_PHASE_BONUS: usize = 16;

// Ranking weights: higher coverage, shorter and shallower derivations.
const TOKEN_DIVERSITY_WEIGHT: i64 = 32;
const PAIR_DIVERSITY_CAP: usize = 32;
const PAIR_DIVERSITY_WEIGHT: i64 = 4;
const DEPTH_PENALTY: i64 = 4;
const LENGTH_PENALTY_DIVISOR: i64 = 4;

/// Maximum callback allowance accepted by one grammar discovery invocation.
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

/// A paid word whose actual label disagrees with the supplied model.
#[derive(Debug, Clone)]
pub struct Counterexample {
    /// Word with a verified prediction disagreement.
    pub word: Vec<usize>,
    /// Actual membership label, never a grammar prediction.
    pub actual: bool,
    /// Query phase that exposed this disagreement.
    pub phase: QueryPhase,
}

/// A finite empirical row class, without a congruence claim.
#[derive(Debug)]
pub struct ClassSummary {
    /// Representative fragment in this empirical class.
    pub representative: Vec<usize>,
    /// Fragments sharing the observed row.
    pub factor_count: usize,
    /// Indices into the report context catalog with a true observation.
    pub accepting_contexts: Vec<usize>,
    /// Whether the class has an accepting whole-word observation.
    pub root: bool,
}

/// An empirically supported binary composition of fragment classes.
#[derive(Debug, Clone)]
pub struct Production {
    /// Result class of the observed composition.
    pub parent: usize,
    /// Class of the left fragment.
    pub left: usize,
    /// Class of the right fragment.
    pub right: usize,
}

/// Paid discovery evidence and finite empirical grammar diagnostics.
#[derive(Debug)]
pub struct Report {
    /// Successful distinct membership callback calls.
    pub queries: usize,
    /// Successful calls in the seed phase.
    pub seed_queries: usize,
    /// Successful calls filling factor/context observations.
    pub matrix_queries: usize,
    /// Successful calls testing empirical compositions.
    pub composition_queries: usize,
    /// Callback invocations, including a final failing invocation.
    pub callback_attempts: usize,
    /// Fragments represented in the empirical observation matrix.
    pub matrix_factor_count: usize,
    /// Contexts represented in the empirical observation matrix.
    pub matrix_context_count: usize,
    /// Cells in the complete finite matrix shape.
    pub matrix_cells_total: usize,
    /// Cells whose labels were actually observed.
    pub matrix_cells_observed: usize,
    /// Whether all cells of this finite matrix were observed.
    pub matrix_complete: bool,
    /// Catalog IDs used by ClassSummary::accepting_contexts.
    pub seed_contexts: Vec<(Vec<usize>, Vec<usize>)>,
    /// Finite row classes supported by the observed cells.
    pub classes: Vec<ClassSummary>,
    /// Empirically supported compositions between row classes.
    pub productions: Vec<Production>,
    /// Observed positive words rejected by the supplied model.
    pub false_negative_counterexamples: usize,
    /// Observed negative words accepted by the supplied model.
    pub false_positive_counterexamples: usize,
    /// Verified disagreements sampled across discovery phases.
    pub counterexamples: Vec<Counterexample>,
    /// At most eight actual MQ-True/H-False words, selected for token diversity.
    pub positive_counterexamples: Vec<Vec<usize>>,
    /// Actual distinct callback labels in observation order.
    pub evidence: Vec<(Vec<usize>, bool)>,
    /// Original callback or prediction failure, after recording any served label.
    pub failure: Option<Error>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
/// Discovery stage responsible for an actual membership observation.
pub enum QueryPhase {
    /// Initial positive proposals and retained contexts.
    Seed,
    /// Fragment/context observation matrix.
    Matrix,
    /// Recursive and simultaneous compositions.
    Composition,
}

impl QueryPhase {
    fn index(self) -> usize {
        match self {
            Self::Seed => 0,
            Self::Matrix => 1,
            Self::Composition => 2,
        }
    }
}

#[derive(Clone, Copy)]
enum CompositionLane {
    Production,
    Context,
    MultiHole,
}

struct Oracle<F> {
    probe: F,
    evidence: Vec<(Vec<usize>, bool)>,
    index: BTreeMap<(u64, u64), Vec<usize>>,
    queries: [usize; 3],
    attempts: usize,
    cap: usize,
    error: Option<Error>,
    ces: Vec<(usize, QueryPhase)>,
    fn_count: usize,
    fp_count: usize,
}

impl<F: FnMut(&[usize]) -> Result<bool, Error>> Oracle<F> {
    fn total(&self) -> usize {
        self.queries.iter().sum()
    }

    fn label(&self, word: &[usize]) -> Option<bool> {
        self.index
            .get(&fingerprint(word))?
            .iter()
            .find_map(|&id| (self.evidence[id].0 == word).then_some(self.evidence[id].1))
    }

    fn ask<K: Kernel>(
        &mut self,
        word: Vec<usize>,
        phase: QueryPhase,
        hyp: Option<&Model<'_, K>>,
    ) -> Option<bool> {
        if word.len() > MAX_WORD {
            return None;
        }

        let hash = fingerprint(&word);

        if let Some(ids) = self.index.get(&hash)
            && let Some(&id) = ids.iter().find(|&&id| self.evidence[id].0 == word)
        {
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
                self.queries[phase.index()] += 1;

                let prediction = hyp.map(|model| model.accepts_indices(&word)).transpose();
                let id = self.evidence.len();

                self.evidence.push((word, actual));
                self.index.entry(hash).or_default().push(id);

                let predicted = match prediction {
                    Ok(predicted) => predicted,
                    Err(error) => {
                        self.error = Some(Error::from(error));
                        return Some(actual);
                    }
                };

                if predicted.is_some_and(|predicted| actual != predicted) {
                    if actual {
                        self.fn_count += 1;
                    } else {
                        self.fp_count += 1;
                    }

                    // Bound CE bookkeeping independently of the complete paid ledger.
                    if self.ces.len() < COUNTEREXAMPLE_LIMIT {
                        self.ces.push((id, phase));
                    }
                }

                Some(actual)
            }
        }
    }
}

/// Discover empirical fragment classes and test recursive compositions against membership.
/// The optional checked model guides verified counterexample collection only.
///
/// # Errors
/// Rejects invalid alphabet, word or model shapes and incompatible retained contexts.
/// Callback failures are returned in the report alongside labels already served.
pub fn search_adaptive_with_kernel<K: Kernel>(
    alphabet: usize,
    seeds: &[Vec<usize>],
    hyp: Option<&Model<'_, K>>,
    budget: usize,
    basis: &mut ContextBasis,
    probe: impl FnMut(&[usize]) -> Result<bool, Error>,
    kernel: &K,
) -> Result<Report, Error> {
    if alphabet > PLANNER_ALPHABET_LIMIT
        || hyp.is_some_and(|h| h.roles().len() != alphabet)
        || seeds
            .iter()
            .any(|w| w.len() > MAX_WORD || w.iter().any(|&a| a >= alphabet))
    {
        return Err(Error::grammar_input());
    }

    if basis.alphabet.is_some_and(|previous| previous != alphabet) {
        return Err(Error::basis_alphabet_changed());
    }

    basis.alphabet = Some(alphabet);

    let mut oracle = Oracle {
        probe,
        evidence: Vec::new(),
        index: BTreeMap::new(),
        queries: [0; 3],
        attempts: 0,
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

        if oracle.ask(seed.clone(), QueryPhase::Seed, hyp) == Some(true) {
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

    let mut spans: Vec<_> = originals
        .iter()
        .map(|w| Spans::new(w.len(), kernel))
        .collect();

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

    let width = contexts.len().div_ceil(PACKED_BITS);
    let mut known = vec![vec![0u64; width]; factors.len()];
    let mut truth = known.clone();
    let cells_total = factors.len().saturating_mul(contexts.len());
    let matrix_cap = MATRIX_QUERIES.min(oracle.cap.saturating_mul(2) / 5);
    let mut observed = 0;
    let mut matrix_work = 0;
    let context_step = coprime_step(contexts.len(), kernel);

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
        let next = if tested_columns % COLUMN_ORDER_PERIOD == 0 {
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

            if let Some(word) = join(&contexts[context].0, factor, &contexts[context].1, MAX_WORD) {
                needed += usize::from(oracle.label(&word).is_none());
            }
        }

        if needed > matrix_cap.saturating_sub(oracle.queries[QueryPhase::Matrix.index()])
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

            if let Some(word) = join(left, &factors[factor], right, MAX_WORD)
                && let Some(answer) = oracle.ask(word, QueryPhase::Matrix, hyp)
            {
                known[factor][context / PACKED_BITS] |= 1 << (context % PACKED_BITS);

                if answer {
                    truth[factor][context / PACKED_BITS] |= 1 << (context % PACKED_BITS);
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
                    .filter(|&c| truth[id][c / PACKED_BITS] >> (c % PACKED_BITS) & 1 != 0)
                    .collect(),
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
                    });

                    if productions.len() >= PRODUCTION_LIMIT {
                        break 'rules;
                    }
                }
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

    let mut composition_work = 0;
    let mut grammar_turn = 0;
    let mut context_turn = 0;
    let mut multihole_turn = 0;

    while composition_work < MAX_WORK && oracle.total() < oracle.cap && oracle.error.is_none() {
        let lane = [
            CompositionLane::Production,
            CompositionLane::Context,
            CompositionLane::MultiHole,
        ][composition_work % 3];

        composition_work += 1;

        match lane {
            CompositionLane::Production if !productions.is_empty() => {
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
                let i = if wave % COMPOSITION_ORDER_PERIOD == 0 {
                    canonical(&banks[rule.left])
                } else if wave % 2 == 0 {
                    a % left_len
                } else {
                    left_len - 1 - a % left_len
                };

                let j = if wave % COMPOSITION_ORDER_PERIOD == 1 {
                    canonical(&banks[rule.right])
                } else {
                    b % right_len
                };

                let depth = 1 + banks[rule.left][i].depth.max(banks[rule.right][j].depth);

                if depth > DERIVATION_DEPTH_LIMIT {
                    continue;
                }

                if let Some(word) = join(
                    &banks[rule.left][i].word,
                    &banks[rule.right][j].word,
                    &[],
                    MAX_WORD,
                ) {
                    admit(
                        rule.parent,
                        word.clone(),
                        depth,
                        &mut banks,
                        &mut fragments,
                        &mut fragment_seen,
                    );

                    if classes[rule.parent].root {
                        oracle.ask(word, QueryPhase::Composition, hyp);
                    }
                }
            }
            CompositionLane::Context if !fragments.is_empty() && !contexts.is_empty() => {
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

                if let Some(word) = join(&contexts[context].0, word, &contexts[context].1, MAX_WORD)
                {
                    oracle.ask(word, QueryPhase::Composition, hyp);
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
                    oracle.ask(word, QueryPhase::Composition, hyp);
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
        .take(COUNTEREXAMPLE_SAMPLE_LIMIT)
        .collect();

    Ok(Report {
        queries: oracle.total(),
        seed_queries: oracle.queries[QueryPhase::Seed.index()],
        matrix_queries: oracle.queries[QueryPhase::Matrix.index()],
        composition_queries: oracle.queries[QueryPhase::Composition.index()],
        callback_attempts: oracle.attempts,
        matrix_factor_count: factors.len(),
        matrix_context_count: contexts.len(),
        matrix_cells_total: cells_total,
        matrix_cells_observed: observed,
        matrix_complete,
        classes,
        productions,
        seed_contexts: contexts,
        false_negative_counterexamples: oracle.fn_count,
        false_positive_counterexamples: oracle.fp_count,
        counterexamples,
        positive_counterexamples,
        failure: oracle.error,
        evidence: oracle.evidence,
    })
}

fn choose_column<F: FnMut(&[usize]) -> Result<bool, Error>>(
    pending: &[usize],
    contexts: &[(Vec<usize>, Vec<usize>)],
    factors: &[Vec<usize>],
    groups: &[usize],
    oracle: &Oracle<F>,
) -> (usize, usize) {
    let mut best = (0, 0, std::cmp::Reverse(0));
    let mut selected = 0;
    let mut work = 0;

    for (candidate, &context) in pending.iter().take(COLUMN_CANDIDATES).enumerate() {
        let mut group_answers = BTreeMap::<usize, u8>::new();
        let mut positives = 0;

        for (factor, word) in factors.iter().take(COLUMN_FACTORS).enumerate() {
            work += 1;

            if let Some(word) = join(&contexts[context].0, word, &contexts[context].1, MAX_WORD)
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

        // This arm has at least BANK_SIZE entries. BANK_SIZE is greater than
        // one; excluding the single canonical entry leaves a nonempty scan.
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
    tokens.len() as i64 * TOKEN_DIVERSITY_WEIGHT
        + pairs.len().min(PAIR_DIVERSITY_CAP) as i64 * PAIR_DIVERSITY_WEIGHT
        - depth as i64 * DEPTH_PENALTY
        - word.len() as i64 / LENGTH_PENALTY_DIVISOR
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

fn coprime_step(size: usize, kernel: &impl Kernel) -> usize {
    let mut step = size / 2 + 1;
    while size > 1 && kernel.gcd(step as u128, size as u128) != 1 {
        step += 1;
    }
    step
}

struct Spans<'k, K: Kernel> {
    kernel: &'k K,
    len: usize,
    diagonal: usize,
    rank: usize,
    emitted: usize,
}

impl<'k, K: Kernel> Spans<'k, K> {
    fn new(len: usize, kernel: &'k K) -> Self {
        Self {
            kernel,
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

            let lo = position * coprime_step(count, self.kernel) % count;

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
            .filter(|&(id, _)| oracle.evidence[id].1 == actual)
            .collect();

        let mut tokens = BTreeSet::new();
        let mut pairs = BTreeSet::new();
        let mut phases = BTreeSet::new();

        for _ in 0..COUNTEREXAMPLE_SAMPLE_LIMIT {
            let Some(best) = bank
                .iter()
                .enumerate()
                .max_by_key(|(_, (id, phase))| {
                    let word = &oracle.evidence[*id].0;

                    let novel = word
                        .iter()
                        .filter(|a| !tokens.contains(*a))
                        .count()
                        .min(NOVEL_TOKEN_CAP)
                        + word
                            .windows(2)
                            .filter(|p| !pairs.contains(&(p[0], p[1])))
                            .count()
                            .min(NOVEL_PAIR_CAP)
                            * 2
                        + usize::from(!phases.contains(phase)) * NEW_PHASE_BONUS;

                    (novel, std::cmp::Reverse(word.len()))
                })
                .map(|(i, _)| i)
            else {
                break;
            };

            let (id, phase) = bank.swap_remove(best);
            let word = &oracle.evidence[id].0;

            tokens.extend(word.iter().copied());
            pairs.extend(word.windows(2).map(|p| (p[0], p[1])));
            phases.insert(phase);
            out.push(Counterexample {
                word: word.clone(),
                actual,
                phase,
            });
        }
    }

    out
}

#[cfg(test)]
#[path = "substitution_grammar_test.rs"]
mod tests;
