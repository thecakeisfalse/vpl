//! Bounded observation-table proposal fitter for a supplied visibility map.
//!
//! Rows are TRUE membership labels of string contexts u[balanced prefix]v,
//! separately for Root and each call's single-entry body module. This is a
//! deterministic SEVPA *hypothesis family*, not a complete general-VPA learner:
//! bottom returns and pending calls reject; finite zero rows are pruned. Roles
//! are proposals, not inferred facts. Finite closure/admission is NOT EQ.
//!
//! No target/token semantics or evaluation data are read. The caller must
//! journal each paid callback answer before returning it; even callback errors
//! can then retain the paid prefix. Provided evidence is never queried again.
//! Limits can prevent a model, including with a valid target/role assignment.

use crate::error::{Error, Failure, Limit};
use crate::tree::{Op, signature};
use crate::{hypothesis::Hyp, membership::MembershipCache};
use kernel::{Kernel, MAX_DIMENSION, Role};
use std::collections::{BTreeMap, BTreeSet};

const SEED_SOURCE_LIMIT: usize = 24;
const PLANNER_ALPHABET_LIMIT: usize = 128;
const INITIAL_CONTEXT_LIMIT: usize = 4;

/// Maximum membership callback allowance of one context-table fitting attempt.
pub const MAX_QUERIES: usize = 90_000;
const MAX_WORD: usize = 512;
const MAX_WORK: usize = 2_000_000;
const MAX_ACCESS: usize = 768;
const MAX_CONTEXTS: usize = 48;
const MAX_CELLS: usize = 2_000_000;
const MAX_ROUNDS: usize = 256;
const MAX_ROW_PREFIXES: usize = 16_384;

/// Whether completed row prefixes are retained between table passes.
#[derive(Clone, Copy)]
pub enum RowCache {
    /// Rebuild row prefixes on each table pass.
    Disabled,
    /// Retain completed row prefixes between table passes.
    Enabled,
}

/// A bounded deterministic-table proposal and the work used to construct it.
#[derive(Debug)]
pub struct FitResult<'k, K: Kernel> {
    /// A candidate admitted against supplied and freshly queried labels.
    pub hypothesis: Option<Hyp<'k, K>>,
    /// Distinct callback calls made by this fitting attempt.
    pub queries: usize,
    /// Distinct representative words retained by the finite table.
    pub access_words: usize,
    /// Sum of candidate component dimensions, or zero without a candidate.
    pub states: usize,
    /// Distinguishing-context additions made during this attempt.
    pub refinements: usize,
    /// None means finite constructor closure and paid-evidence admission;
    /// arbitrary-row congruence/global equivalence have not been established.
    pub stopped: Option<Limit>,
}

type Word = Vec<usize>;
type Context = (Word, Word);
type Row = Vec<bool>;

struct Term {
    s: usize,
    op: Op,
    kids: Vec<usize>,
    literal: Option<Word>,
    state: u64,
}

fn term_tree(roles: &[Role], w: &[usize]) -> Option<(Vec<Term>, usize)> {
    fn add(nodes: &mut Vec<Term>, s: usize, op: Op, kids: Vec<usize>) -> usize {
        let id = nodes.len();

        nodes.push(Term {
            s,
            op,
            kids,
            literal: None,
            state: 0,
        });
        id
    }

    let mut nodes = vec![];
    let mut s = 0;
    let mut current = add(&mut nodes, 0, Op::E(0), vec![]);
    let mut stack = vec![];

    for &a in w {
        match roles[a] {
            Role::Internal => current = add(&mut nodes, s, Op::I(s, a), vec![current]),
            Role::Call => {
                stack.push((s, current, a));
                s = a + 1;
                current = add(&mut nodes, s, Op::E(s), vec![]);
            }
            Role::Return => {
                let (parent, prefix, c) = stack.pop()?;

                current = add(
                    &mut nodes,
                    parent,
                    Op::P(parent, c, a),
                    vec![prefix, current],
                );
                s = parent;
            }
        }
    }

    stack.is_empty().then_some((nodes, current))
}

// None is a unique hole marker. Every term has exactly one tree occurrence.
fn render(nodes: &[Term], id: usize, hole: Option<usize>, out: &mut Vec<Option<usize>>) {
    if hole == Some(id) {
        out.push(None);
        return;
    }

    if let Some(word) = &nodes[id].literal {
        out.extend(word.iter().map(|&a| Some(a)));
        return;
    }

    match nodes[id].op {
        Op::E(_) => {}
        Op::I(_, a) => {
            render(nodes, nodes[id].kids[0], hole, out);
            out.push(Some(a));
        }
        Op::P(_, c, r) => {
            render(nodes, nodes[id].kids[0], hole, out);
            out.push(Some(c));
            render(nodes, nodes[id].kids[1], hole, out);
            out.push(Some(r));
        }
        _ => unreachable!(),
    }
}

struct Oracle<F> {
    cache: MembershipCache<F>,
    work: usize,
}

impl<F: FnMut(&[usize]) -> Result<bool, Error>> Oracle<F> {
    fn ask(&mut self, word: Word) -> Result<bool, Error> {
        if self.work >= MAX_WORK {
            return Err(Failure::Stopped(Limit::TableWorkLimit).into());
        }

        self.work += 1;

        if word.len() > MAX_WORD {
            return Err(Failure::Stopped(Limit::TableWordLimit).into());
        }

        self.cache
            .ask(word)
            .map_err(|source| Failure::Oracle {
                source: source.into(),
            })?
            .ok_or_else(|| Failure::Stopped(Limit::TableQueryLimit))
            .map_err(Error::from)
    }
}

struct Table<'k, K: Kernel, F> {
    kernel: &'k K,
    roles: Vec<Role>,
    modules: Vec<usize>,
    access: Vec<BTreeSet<Word>>,
    contexts: Vec<Vec<Context>>,
    row_prefixes: Option<BTreeMap<(usize, Word), Row>>,
    oracle: Oracle<F>,
    refinements: usize,
}

fn joined(u: &[usize], x: &[usize], v: &[usize]) -> Word {
    u.iter().chain(x).chain(v).copied().collect()
}

/// Every returned x is a balanced prefix from that occurrence's module entry.
/// u is the ORIGINAL outer prefix, not merely a stack or a call symbol.
fn decompositions(roles: &[Role], w: &[usize]) -> Option<Vec<(usize, Word, Context)>> {
    let mut result = vec![(0, vec![], (vec![], w.to_vec()))];
    let mut module = 0;
    let mut entry = 0;
    let mut stack = Vec::new();

    for (i, &a) in w.iter().enumerate() {
        match roles[a] {
            Role::Internal => {}
            Role::Call => {
                stack.push((module, entry));
                module = a + 1;
                entry = i + 1;
            }
            Role::Return => {
                (module, entry) = stack.pop()?;
            }
        }

        result.push((
            module,
            w[entry..i + 1].to_vec(),
            (w[..entry].to_vec(), w[i + 1..].to_vec()),
        ));
    }

    stack.is_empty().then_some(result)
}

impl<'k, K: Kernel, F: FnMut(&[usize]) -> Result<bool, Error>> Table<'k, K, F> {
    fn add_access(&mut self, s: usize, w: Word) -> Result<bool, Error> {
        if w.len() > MAX_WORD {
            return Err(Failure::Stopped(Limit::TableWordLimit).into());
        }

        if self.access[s].contains(&w) {
            return Ok(false);
        }

        if self.access.iter().map(BTreeSet::len).sum::<usize>() >= MAX_ACCESS {
            return Err(Failure::Stopped(Limit::TableAccessLimit).into());
        }

        self.access[s].insert(w);
        Ok(true)
    }

    fn add_context(&mut self, s: usize, context: Context) -> Result<bool, Error> {
        if self.contexts[s].contains(&context) {
            return Ok(false);
        }

        if self.contexts[s].len() >= MAX_CONTEXTS {
            return Err(Failure::Stopped(Limit::TableContextLimit).into());
        }

        if context.0.len() + context.1.len() > MAX_WORD {
            return Err(Failure::Stopped(Limit::TableWordLimit).into());
        }

        self.contexts[s].push(context);
        Ok(true)
    }

    fn row(&mut self, s: usize, word: &[usize]) -> Result<Row, Error> {
        // Contexts are append-only for the lifetime of this Table. Store only
        // actual completed bool observations, indexed by that immutable prefix.
        let cache = self
            .row_prefixes
            .as_mut()
            .filter(|_| word.len() <= MAX_WORD);
        let Some(cache) = cache else {
            let contexts = self.contexts[s].clone();
            return contexts
                .iter()
                .map(|(u, v)| self.oracle.ask(joined(u, word, v)))
                .collect();
        };

        let key = (s, word.to_vec());
        let mut row = cache.get(&key).cloned().unwrap_or_default();

        for i in row.len()..self.contexts[s].len() {
            let (u, v) = &self.contexts[s][i];
            let query = joined(u, word, v);
            row.push(self.oracle.ask(query)?);
        }

        // A failed suffix query never stores a guessed/partial bool. Previously
        // paid labels remain in the local cache and the caller's paid journal.
        if cache.contains_key(&key) || cache.len() < MAX_ROW_PREFIXES {
            cache.insert(key, row.clone());
        }

        Ok(row)
    }

    fn representatives(&mut self) -> Result<Vec<Vec<(Row, Word)>>, Error> {
        let mut reps = vec![vec![]; self.roles.len() + 1];
        let mut states = 1; // one-dimensional F_root in addition to all B_s.

        for s in self.modules.clone() {
            let row = self.row(s, &[])?;

            if row.iter().any(|b| *b) {
                states += 1;

                if states > MAX_DIMENSION {
                    return Err(Failure::Stopped(Limit::TableRankLimit).into());
                }

                reps[s].push((row, vec![]));
            }
        }

        // Canonical constructor witnesses ONLY, in append order. Arbitrary
        // observed access words must not become reps: without global table
        // consistency their computed H state can differ from their row. These
        // witnesses inductively evaluate to their assigned one-hot state, so
        // every CE substitution below really preserves the computed state.
        loop {
            let mut added = false;

            for s in self.modules.clone() {
                for (_, parent) in reps[s].clone() {
                    for a in 0..self.roles.len() {
                        if self.roles[a] == Role::Internal {
                            let word = joined(&parent, &[a], &[]);
                            let row = self.row(s, &word)?;

                            if row.iter().any(|b| *b) && !reps[s].iter().any(|(r, _)| *r == row) {
                                states += 1;

                                if states > MAX_DIMENSION {
                                    return Err(Failure::Stopped(Limit::TableRankLimit).into());
                                }

                                self.add_access(s, word.clone())?;
                                reps[s].push((row, word));
                                added = true;
                            }
                        }
                    }

                    for c in 0..self.roles.len() {
                        if self.roles[c] == Role::Call {
                            for (_, child) in reps[c + 1].clone() {
                                for r in 0..self.roles.len() {
                                    if self.roles[r] == Role::Return {
                                        let word =
                                            joined(&parent, &joined(&[c], &child, &[r]), &[]);
                                        let row = self.row(s, &word)?;

                                        if row.iter().any(|b| *b)
                                            && !reps[s].iter().any(|(r, _)| *r == row)
                                        {
                                            states += 1;

                                            if states > MAX_DIMENSION {
                                                return Err(Failure::Stopped(
                                                    Limit::TableRankLimit,
                                                )
                                                .into());
                                            }

                                            self.add_access(s, word.clone())?;
                                            reps[s].push((row, word));
                                            added = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if !added {
                break;
            }
        }

        Ok(reps)
    }

    fn target(
        &mut self,
        s: usize,
        word: Word,
        reps: &[Vec<(Row, Word)>],
    ) -> Result<Option<u64>, Error> {
        let row = self.row(s, &word)?;

        if !row.iter().any(|b| *b) {
            return Ok(Some(0));
        }

        if let Some(i) = reps[s].iter().position(|(r, _)| *r == row) {
            return Ok(Some(1 << i));
        }

        self.add_access(s, word)?;
        Ok(None)
    }

    /// Closure and finite one-hot tensor export. None requests another round.
    fn close(&mut self, reps: &[Vec<(Row, Word)>]) -> Result<Option<Hyp<'k, K>>, Error> {
        let mut dims = vec![0; 2 * (self.roles.len() + 1)];

        dims[1] = 1;

        for &s in &self.modules {
            dims[2 * s] = reps[s].len();
        }

        let mut rows = BTreeMap::new();
        let mut cells = 0usize;

        for op in signature(&self.roles) {
            let size = op
                .table_rows(&dims)
                .ok_or(Failure::Stopped(Limit::TableTensorLimit))?;

            cells = cells.saturating_add(size);

            if cells > MAX_CELLS {
                return Err(Failure::Stopped(Limit::TableTensorLimit).into());
            }

            let mut values = Vec::with_capacity(size);

            match op {
                Op::E(s) => {
                    let Some(v) = self.target(s, vec![], reps)? else {
                        return Ok(None);
                    };
                    values.push(v);
                }
                Op::I(s, a) => {
                    for (_, x) in &reps[s] {
                        let Some(v) = self.target(s, joined(x, &[a], &[]), reps)? else {
                            return Ok(None);
                        };
                        values.push(v);
                    }
                }
                Op::P(s, c, r) => {
                    for (_, x) in &reps[s] {
                        for (_, y) in &reps[c + 1] {
                            let middle = joined(&[c], y, &[r]);
                            let Some(v) = self.target(s, joined(x, &middle, &[]), reps)? else {
                                return Ok(None);
                            };
                            values.push(v);
                        }
                    }
                }
                Op::U(0) => {
                    for (_, x) in &reps[0] {
                        values.push(u64::from(self.oracle.ask(x.clone())?));
                    }
                }
                // Zero bottom-return tensor, no nonroot F sorts: pending reject.
                _ => values.resize(size, 0),
            }

            rows.insert(op, values);
        }

        Ok(Some(Hyp::new(
            self.kernel,
            model::ModelData {
                roles: self.roles.clone(),
                dimensions: dims,
                tables: rows,
                final_vector: 1,
            },
        )?))
    }

    /// Telescope a saved CE through actual whole-word membership labels.
    /// Children are canonical reps before their parent is visited, so each
    /// replacement t -> rep has equal OLD rows by constructor closure. Any
    /// observed label flip is a genuinely new context splitting that row.
    fn refine_ce(
        &mut self,
        model: &Hyp<'k, K>,
        reps: &[Vec<(Row, Word)>],
        w: &[usize],
        label: bool,
    ) -> Result<(), Error> {
        let (mut nodes, root) = term_tree(&self.roles, w)
            .ok_or(Failure::Stopped(Limit::TableRolesRefutedByPositive))?;
        let mut current_label = label;
        let mut best: Option<(usize, Word, Context, Option<Word>)> = None;

        for id in 0..nodes.len() {
            let x = nodes[id].kids.first().map_or(0, |&i| nodes[i].state);
            let y = nodes[id].kids.get(1).map_or(0, |&i| nodes[i].state);
            let state = model.apply(nodes[id].op, x, y);

            nodes[id].state = state;

            let mut raw = vec![];

            render(&nodes, id, None, &mut raw);

            let term: Word = raw
                .into_iter()
                .collect::<Option<_>>()
                .ok_or(Failure::Invariant {
                    operation: "unexpected term hole",
                })?;
            let mut outer = vec![];

            render(&nodes, root, Some(id), &mut outer);

            let hole = outer
                .iter()
                .position(Option::is_none)
                .ok_or(Failure::TableMissingCeHole)?;

            let context: Context =
                (
                    outer[..hole].iter().copied().collect::<Option<_>>().ok_or(
                        Failure::Invariant {
                            operation: "multiple context holes",
                        },
                    )?,
                    outer[hole + 1..]
                        .iter()
                        .copied()
                        .collect::<Option<_>>()
                        .ok_or(Failure::Invariant {
                            operation: "multiple context holes",
                        })?,
                );

            if state == 0 {
                if current_label {
                    // This positive enclosing context restores an all-false
                    // pruned state. No fabricated representative for zero.
                    let candidate = (nodes[id].s, term, context, None);

                    if best.as_ref().is_none_or(|b| {
                        candidate.2.0.len() + candidate.2.1.len() < b.2.0.len() + b.2.1.len()
                    }) {
                        best = Some(candidate);
                    }
                }

                break;
            }

            if state.count_ones() != 1 {
                return Err(Failure::TableNonDeterministicExport.into());
            }

            let rep = reps[nodes[id].s]
                .get(state.trailing_zeros() as usize)
                .ok_or(Failure::TableBadRepresentative)?
                .1
                .clone();

            let next_label = self.oracle.ask(joined(&context.0, &rep, &context.1))?;

            if next_label != current_label {
                let candidate = (nodes[id].s, term, context, Some(rep.clone()));
                if best.as_ref().is_none_or(|b| {
                    candidate.2.0.len() + candidate.2.1.len() < b.2.0.len() + b.2.1.len()
                }) {
                    best = Some(candidate);
                }
            }

            current_label = next_label;
            nodes[id].literal = Some(rep);
        }

        let (s, term, context, representative) = best.ok_or(Failure::TableCeTelescopeNoWitness)?;

        // Check the strict-progress premise against actual cached membership
        // rows/whole labels before accepting the split. No inferred label is
        // substituted for a paid observation, including the zero-state case.
        let row = self.row(s, &term)?;
        let actual = self.oracle.ask(joined(&context.0, &term, &context.1))?;

        if let Some(rep) = representative {
            if row != self.row(s, &rep)?
                || actual == self.oracle.ask(joined(&context.0, &rep, &context.1))?
            {
                return Err(Failure::TableCeInvalidSplitWitness.into());
            }
        } else if row.iter().any(|b| *b) || !actual {
            return Err(Failure::TableCeInvalidZeroWitness.into());
        }

        if !self.add_context(s, context)? {
            return Err(Failure::TableCeContextNotNew.into());
        }

        self.add_access(s, term)?;
        self.refinements += 1;
        Ok(())
    }

    fn run(&mut self) -> Result<Hyp<'k, K>, Error> {
        for _ in 1..=MAX_ROUNDS {
            let reps = self.representatives()?;
            let Some(model) = self.close(&reps)? else {
                continue;
            };

            // Includes ALL fresh labels, not just the original seed records.
            let discrepancy = self
                .oracle
                .cache
                .shortest_discrepancy(|word| model.accepts(word));

            if let Some((w, positive)) = discrepancy {
                if !self.kernel.balanced(&w, &self.roles) {
                    if positive {
                        return Err(Failure::Stopped(Limit::TableRolesRefutedByPositive).into());
                    }

                    return Err(Failure::TableInternalMalformedFalsePositive.into());
                }

                self.refine_ce(&model, &reps, &w, positive)?;
                continue;
            }

            return Ok(model);
        }

        Err(Failure::Stopped(Limit::TableRoundLimit).into())
    }
}

fn seed_sources(mut words: Vec<Word>) -> Vec<Word> {
    words.sort_by_key(|w| (w.len(), w.clone()));
    words.dedup();

    let mut selected = vec![];
    let mut symbols = BTreeSet::new();
    let mut pairs = BTreeSet::new();

    while !words.is_empty() && selected.len() < SEED_SOURCE_LIMIT {
        // The shortest word exposing any unseen atom/adjacency gets priority;
        // IDs remain opaque. This is coverage priority, never a grammar claim.
        let i = words
            .iter()
            .position(|w| {
                w.iter().any(|a| !symbols.contains(a))
                    || w.windows(2).any(|p| !pairs.contains(&(p[0], p[1])))
            })
            .unwrap_or(0);

        let word = words.remove(i);

        symbols.extend(word.iter().copied());
        pairs.extend(word.windows(2).map(|p| (p[0], p[1])));
        selected.push(word);
    }

    selected
}

/// Fit a bounded finite deterministic single-entry candidate to paid evidence.
///
/// `roles` uses the shared visibility enum. A callback is only a fresh paid
/// membership query, never a model label. Callback errors propagate. Other
/// finite-resource/family failures yield a result with no candidate and retain
/// every successful label in `evidence`. A returned model is checked against
/// every supplied and newly paid word using the existing Hyp<'k, K> evaluator.
pub fn fit_with_kernel<'k, K: Kernel>(
    roles: &[Role],
    paid: &[(Word, bool)],
    probe: impl FnMut(&[usize]) -> Result<bool, Error>,
    row_cache: RowCache,
    kernel: &'k K,
) -> Result<FitResult<'k, K>, Error> {
    if roles.is_empty() || roles.len() > PLANNER_ALPHABET_LIMIT {
        return Err(Failure::ContextTableInvalidRoleAlphabetProposal.into());
    }

    let modules: Vec<_> = std::iter::once(0)
        .chain(
            roles
                .iter()
                .enumerate()
                .filter_map(|(a, &r)| (r == Role::Call).then_some(a + 1)),
        )
        .collect();

    let mut table = Table {
        kernel,
        roles: roles.to_vec(),
        modules,
        access: vec![BTreeSet::new(); roles.len() + 1],
        contexts: vec![vec![]; roles.len() + 1],
        oracle: Oracle {
            cache: MembershipCache::new(probe, MAX_WORD, MAX_QUERIES),
            work: 0,
        },
        refinements: 0,
        row_prefixes: match row_cache {
            RowCache::Disabled => None,
            RowCache::Enabled => Some(BTreeMap::new()),
        },
    };

    for (w, b) in paid {
        if w.iter().any(|&a| a >= roles.len()) {
            return Err(Failure::ContextTableEvidenceAlphabet.into());
        }

        table
            .oracle
            .cache
            .seed(w, *b)
            .map_err(|_| Failure::ContextTableConflictingPaidLabels)?;
    }

    let result = (|| {
        if paid
            .iter()
            .any(|(w, b)| *b && !table.kernel.balanced(w, roles))
        {
            return Err(Failure::Stopped(Limit::TableRolesRefutedByPositive).into());
        }

        table.add_context(0, (vec![], vec![]))?;

        for s in table.modules.clone() {
            table.add_access(s, vec![])?;
        }

        let positives = seed_sources(
            paid.iter()
                .filter(|(w, b)| *b && w.len() <= MAX_WORD)
                .map(|(w, _)| w.clone())
                .collect(),
        );

        if positives.is_empty() {
            return Err(Failure::Stopped(Limit::TableNoPaidPositive).into());
        }

        // Round-robin source decompositions so short/diverse seeds get a turn
        // before any single long seed exhausts all supplemental contexts.
        let plans: Vec<_> = positives
            .iter()
            .map(|w| {
                decompositions(roles, w)
                    .ok_or_else(|| Failure::Stopped(Limit::TableRolesRefutedByPositive))
            })
            .collect::<Result<_, _>>()?;

        for depth in 0..=MAX_WORD {
            for plan in &plans {
                if let Some((s, _, context)) = plan.get(depth)
                    && table.contexts[*s].len() < INITIAL_CONTEXT_LIMIT
                {
                    table.add_context(*s, context.clone())?;
                }
            }
        }

        table.run()
    })();

    let (hypothesis, stopped) = match result.map_err(Error::into_kind) {
        Ok(hypothesis) => (Some(hypothesis), None),
        Err(Failure::Stopped(
            reason @ (Limit::TableWorkLimit
            | Limit::TableWordLimit
            | Limit::TableQueryLimit
            | Limit::TableAccessLimit
            | Limit::TableContextLimit
            | Limit::TableRankLimit
            | Limit::TableTensorLimit
            | Limit::TableRoundLimit
            | Limit::TableRolesRefutedByPositive
            | Limit::TableNoPaidPositive),
        )) => (None, Some(reason)),
        Err(Failure::Oracle { source }) => return Err(source.as_ref().clone()),
        Err(error) => {
            return Err(Failure::InvariantContext {
                operation: "context table export",
                source: Error::from(error).into(),
            }
            .into());
        }
    };

    let states = hypothesis.as_ref().map_or(0, |h| h.model.rank());

    let queries = table.oracle.cache.queries();

    Ok(FitResult {
        hypothesis,
        queries,
        access_words: table.access.iter().map(BTreeSet::len).sum(),
        states,
        refinements: table.refinements,
        stopped,
    })
}

#[cfg(test)]
#[path = "context_table_test.rs"]
mod tests;
