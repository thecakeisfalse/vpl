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

use crate::run_error::{RunError, StopReason};
use crate::tree::{Op, signature};
use crate::{algebra::Hyp, membership::MembershipCache};
use kernel::Role;
use kernel::SharedKernel;
use std::collections::{BTreeMap, BTreeSet};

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
    Disabled,
    Enabled,
}

#[derive(Debug)]
pub struct FitResult {
    pub hypothesis: Option<Hyp>,
    pub evidence: Vec<(Vec<usize>, bool)>,
    pub queries: usize,
    pub access_words: usize,
    pub states: usize,
    pub refinements: usize,
    /// None means finite constructor closure and paid-evidence admission;
    /// arbitrary-row congruence/global equivalence have not been established.
    pub stopped: Option<StopReason>,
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

impl<F: FnMut(&[usize]) -> Result<bool, RunError>> Oracle<F> {
    fn ask(&mut self, word: Word) -> Result<bool, RunError> {
        if self.work >= MAX_WORK {
            return Err(RunError::Stopped(StopReason::TableWorkLimit));
        }

        self.work += 1;

        if word.len() > MAX_WORD {
            return Err(RunError::Stopped(StopReason::TableWordLimit));
        }

        self.cache
            .ask(word)
            .map_err(|source| RunError::Oracle {
                source: source.into(),
            })?
            .ok_or_else(|| RunError::Stopped(StopReason::TableQueryLimit))
    }
}

struct Table<F> {
    kernel: SharedKernel,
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

impl<F: FnMut(&[usize]) -> Result<bool, RunError>> Table<F> {
    fn add_access(&mut self, s: usize, w: Word) -> Result<bool, RunError> {
        if w.len() > MAX_WORD {
            return Err(RunError::Stopped(StopReason::TableWordLimit));
        }

        if self.access[s].contains(&w) {
            return Ok(false);
        }

        if self.access.iter().map(BTreeSet::len).sum::<usize>() >= MAX_ACCESS {
            return Err(RunError::Stopped(StopReason::TableAccessLimit));
        }

        self.access[s].insert(w);
        Ok(true)
    }

    fn add_context(&mut self, s: usize, context: Context) -> Result<bool, RunError> {
        if self.contexts[s].contains(&context) {
            return Ok(false);
        }

        if self.contexts[s].len() >= MAX_CONTEXTS {
            return Err(RunError::Stopped(StopReason::TableContextLimit));
        }

        if context.0.len() + context.1.len() > MAX_WORD {
            return Err(RunError::Stopped(StopReason::TableWordLimit));
        }

        self.contexts[s].push(context);
        Ok(true)
    }

    fn row(&mut self, s: usize, word: &[usize]) -> Result<Row, RunError> {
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
        // paid labels remain in Oracle.evidence and the caller's paid journal.
        if cache.contains_key(&key) || cache.len() < MAX_ROW_PREFIXES {
            cache.insert(key, row.clone());
        }

        Ok(row)
    }

    fn representatives(&mut self) -> Result<Vec<Vec<(Row, Word)>>, RunError> {
        let mut reps = vec![vec![]; self.roles.len() + 1];
        let mut states = 1; // one-dimensional F_root in addition to all B_s.

        for s in self.modules.clone() {
            let row = self.row(s, &[])?;

            if row.iter().any(|b| *b) {
                states += 1;

                if states > 63 {
                    return Err(RunError::Stopped(StopReason::TableRankLimit));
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

                                if states > 63 {
                                    return Err(RunError::Stopped(StopReason::TableRankLimit));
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

                                            if states > 63 {
                                                return Err(RunError::Stopped(
                                                    StopReason::TableRankLimit,
                                                ));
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
    ) -> Result<Option<u64>, RunError> {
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
    fn close(&mut self, reps: &[Vec<(Row, Word)>]) -> Result<Option<Hyp>, RunError> {
        let mut dims = vec![0; 2 * (self.roles.len() + 1)];

        dims[1] = 1;

        for &s in &self.modules {
            dims[2 * s] = reps[s].len();
        }

        let mut rows = BTreeMap::new();
        let mut cells = 0;

        for op in signature(&self.roles) {
            let size = op
                .input_sorts()
                .iter()
                .fold(1usize, |n, &s| n.saturating_mul(dims[s]));

            cells += size;

            if cells > MAX_CELLS {
                return Err(RunError::Stopped(StopReason::TableTensorLimit));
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

        Ok(Some(Hyp {
            kernel: self.kernel.clone(),
            n: dims.iter().sum(),
            roles: self.roles.clone(),
            dims,
            rows,
            final_: 1,
        }))
    }

    /// Telescope a saved CE through actual whole-word membership labels.
    /// Children are canonical reps before their parent is visited, so each
    /// replacement t -> rep has equal OLD rows by constructor closure. Any
    /// observed label flip is a genuinely new context splitting that row.
    fn refine_ce(
        &mut self,
        model: &Hyp,
        reps: &[Vec<(Row, Word)>],
        w: &[usize],
        label: bool,
    ) -> Result<(), RunError> {
        let (mut nodes, root) = term_tree(&self.roles, w)
            .ok_or(RunError::Stopped(StopReason::TableRolesRefutedByPositive))?;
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
                .ok_or(RunError::Invariant {
                    operation: "unexpected term hole",
                })?;
            let mut outer = vec![];

            render(&nodes, root, Some(id), &mut outer);

            let hole = outer
                .iter()
                .position(Option::is_none)
                .ok_or(RunError::TableMissingCeHole)?;

            let context: Context = (
                outer[..hole].iter().copied().collect::<Option<_>>().ok_or(
                    RunError::Invariant {
                        operation: "multiple context holes",
                    },
                )?,
                outer[hole + 1..]
                    .iter()
                    .copied()
                    .collect::<Option<_>>()
                    .ok_or(RunError::Invariant {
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
                return Err(RunError::TableNonDeterministicExport);
            }

            let rep = reps[nodes[id].s]
                .get(state.trailing_zeros() as usize)
                .ok_or(RunError::TableBadRepresentative)?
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

        let (s, term, context, representative) = best.ok_or(RunError::TableCeTelescopeNoWitness)?;

        // Check the strict-progress premise against actual cached membership
        // rows/whole labels before accepting the split. No inferred label is
        // substituted for a paid observation, including the zero-state case.
        let row = self.row(s, &term)?;
        let actual = self.oracle.ask(joined(&context.0, &term, &context.1))?;

        if let Some(rep) = representative {
            if row != self.row(s, &rep)?
                || actual == self.oracle.ask(joined(&context.0, &rep, &context.1))?
            {
                return Err(RunError::TableCeInvalidSplitWitness);
            }
        } else if row.iter().any(|b| *b) || !actual {
            return Err(RunError::TableCeInvalidZeroWitness);
        }

        if !self.add_context(s, context)? {
            return Err(RunError::TableCeContextNotNew);
        }

        self.add_access(s, term)?;
        self.refinements += 1;
        Ok(())
    }

    fn run(&mut self) -> Result<Hyp, RunError> {
        for _ in 1..=MAX_ROUNDS {
            let reps = self.representatives()?;
            let Some(model) = self.close(&reps)? else {
                continue;
            };

            // Includes ALL fresh labels, not just the original seed records.
            let mut order: Vec<_> = (0..self.oracle.cache.evidence().len()).collect();

            order.sort_by_key(|&i| self.oracle.cache.evidence()[i].0.len());

            let discrepancy = order.into_iter().find_map(|i| {
                let (w, b) = &self.oracle.cache.evidence()[i];
                (model.accepts(w) != *b).then(|| (w.clone(), *b))
            });

            if let Some((w, positive)) = discrepancy {
                if !self.kernel.balanced(&w, &self.roles) {
                    if positive {
                        return Err(RunError::Stopped(StopReason::TableRolesRefutedByPositive));
                    }

                    return Err(RunError::TableInternalMalformedFalsePositive);
                }

                self.refine_ce(&model, &reps, &w, positive)?;
                continue;
            }

            return Ok(model);
        }

        Err(RunError::Stopped(StopReason::TableRoundLimit))
    }
}

fn seed_sources(mut words: Vec<Word>) -> Vec<Word> {
    words.sort_by_key(|w| (w.len(), w.clone()));
    words.dedup();

    let mut selected = vec![];
    let mut symbols = BTreeSet::new();
    let mut pairs = BTreeSet::new();

    while !words.is_empty() && selected.len() < 24 {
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
/// every supplied and newly paid word using the existing Hyp evaluator.
pub fn fit_with_kernel(
    roles: &[Role],
    paid: &[(Word, bool)],
    probe: impl FnMut(&[usize]) -> Result<bool, RunError>,
    row_cache: RowCache,
    kernel: SharedKernel,
) -> Result<FitResult, RunError> {
    if roles.is_empty() || roles.len() > 128 {
        return Err(RunError::ContextTableInvalidRoleAlphabetProposal);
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
            return Err(RunError::ContextTableEvidenceAlphabet);
        }

        table
            .oracle
            .cache
            .seed(w, *b)
            .map_err(|_| RunError::ContextTableConflictingPaidLabels)?;
    }

    let result = (|| {
        if paid
            .iter()
            .any(|(w, b)| *b && !table.kernel.balanced(w, roles))
        {
            return Err(RunError::Stopped(StopReason::TableRolesRefutedByPositive));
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
            return Err(RunError::Stopped(StopReason::TableNoPaidPositive));
        }

        // Round-robin source decompositions so short/diverse seeds get a turn
        // before any single long seed exhausts all supplemental contexts.
        let plans: Vec<_> = positives
            .iter()
            .map(|w| {
                decompositions(roles, w)
                    .ok_or_else(|| RunError::Stopped(StopReason::TableRolesRefutedByPositive))
            })
            .collect::<Result<_, _>>()?;

        for depth in 0..=MAX_WORD {
            for plan in &plans {
                if let Some((s, _, context)) = plan.get(depth)
                    && table.contexts[*s].len() < 4
                {
                    table.add_context(*s, context.clone())?;
                }
            }
        }

        table.run()
    })();

    let (hypothesis, stopped) = match result {
        Ok(hypothesis) => (Some(hypothesis), None),
        Err(RunError::Stopped(
            reason @ (StopReason::TableWorkLimit
            | StopReason::TableWordLimit
            | StopReason::TableQueryLimit
            | StopReason::TableAccessLimit
            | StopReason::TableContextLimit
            | StopReason::TableRankLimit
            | StopReason::TableTensorLimit
            | StopReason::TableRoundLimit
            | StopReason::TableRolesRefutedByPositive
            | StopReason::TableNoPaidPositive),
        )) => (None, Some(reason)),
        Err(RunError::Oracle { source }) => return Err(source.as_ref().clone()),
        Err(error) => {
            return Err(RunError::InvariantContext {
                operation: "context table export",
                source: error.into(),
            });
        }
    };

    let states = hypothesis.as_ref().map_or(0, |h| h.n);

    Ok(FitResult {
        hypothesis,
        evidence: table.oracle.cache.take_evidence(),
        queries: table.oracle.cache.queries(),
        access_words: table.access.iter().map(BTreeSet::len).sum(),
        states,
        refinements: table.refinements,
        stopped,
    })
}

#[cfg(test)]
#[path = "context_table_test.rs"]
mod tests;
