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

use crate::engine::algebra::Hyp;
use crate::engine::tree::{Op, signature};
use std::collections::{BTreeMap, BTreeSet};

// Only for a standalone synthetic test executable, never a production module.

pub const MAX_QUERIES: usize = 90_000;
const MAX_WORD: usize = 512;
const MAX_WORK: usize = 2_000_000;
const MAX_ACCESS: usize = 768;
const MAX_CONTEXTS: usize = 48;
const MAX_CELLS: usize = 2_000_000;
const MAX_ROUNDS: usize = 256;
const MAX_ROW_PREFIXES: usize = 16_384;

#[derive(Debug)]
pub struct FitResult {
    pub hypothesis: Option<Hyp>,
    pub evidence: Vec<(Vec<usize>, bool)>,
    pub queries: usize,
    pub cache_hits: usize,
    /// Row-membership slots visited (cache hits included), not CPU instructions
    /// or complete input-processing cost. Access/context/rank/round caps also
    /// bound structural loops; reading/retaining the supplied input is linear.
    pub work: usize,
    pub rounds: usize,
    pub contexts: usize,
    pub access_words: usize,
    pub states: usize,
    pub refinements: usize,
    /// None means finite constructor closure and paid-evidence admission;
    /// arbitrary-row congruence/global equivalence have not been established.
    pub stopped: Option<String>,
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

fn balanced(roles: &[u8], w: &[usize]) -> bool {
    let mut depth = 0usize;
    for &a in w {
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

fn term_tree(roles: &[u8], w: &[usize]) -> Option<(Vec<Term>, usize)> {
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
            0 => current = add(&mut nodes, s, Op::I(s, a), vec![current]),
            1 => {
                stack.push((s, current, a));
                s = a + 1;
                current = add(&mut nodes, s, Op::E(s), vec![]);
            }
            2 => {
                let (parent, prefix, c) = stack.pop()?;
                current = add(
                    &mut nodes,
                    parent,
                    Op::P(parent, c, a),
                    vec![prefix, current],
                );
                s = parent;
            }
            _ => return None,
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
    probe: F,
    labels: BTreeMap<Word, bool>,
    evidence: Vec<(Word, bool)>,
    queries: usize,
    cache_hits: usize,
    work: usize,
}

impl<F: FnMut(&[usize]) -> Result<bool, String>> Oracle<F> {
    fn ask(&mut self, word: Word) -> Result<bool, String> {
        if self.work >= MAX_WORK {
            return Err("table_work_limit".into());
        }
        self.work += 1;
        if word.len() > MAX_WORD {
            return Err("table_word_limit".into());
        }
        if let Some(&answer) = self.labels.get(&word) {
            self.cache_hits += 1;
            return Ok(answer);
        }
        if self.queries >= MAX_QUERIES {
            return Err("table_query_limit".into());
        }
        self.queries += 1;
        let answer = (self.probe)(&word).map_err(|e| format!("oracle:{e}"))?;
        self.labels.insert(word.clone(), answer);
        self.evidence.push((word, answer));
        Ok(answer)
    }
}

struct Table<F> {
    roles: Vec<u8>,
    modules: Vec<usize>,
    access: Vec<BTreeSet<Word>>,
    contexts: Vec<Vec<Context>>,
    row_prefixes: BTreeMap<(usize, Word), Row>,
    oracle: Oracle<F>,
    refinements: usize,
    rounds: usize,
}

fn joined(u: &[usize], x: &[usize], v: &[usize]) -> Word {
    u.iter().chain(x).chain(v).copied().collect()
}

/// Every returned x is a balanced prefix from that occurrence's module entry.
/// u is the ORIGINAL outer prefix, not merely a stack or a call symbol.
fn decompositions(roles: &[u8], w: &[usize]) -> Option<Vec<(usize, Word, Context)>> {
    let mut result = vec![(0, vec![], (vec![], w.to_vec()))];
    let mut module = 0;
    let mut entry = 0;
    let mut stack = Vec::new();
    for (i, &a) in w.iter().enumerate() {
        match roles[a] {
            0 => {}
            1 => {
                stack.push((module, entry));
                module = a + 1;
                entry = i + 1;
            }
            2 => {
                (module, entry) = stack.pop()?;
            }
            _ => return None,
        }
        result.push((
            module,
            w[entry..i + 1].to_vec(),
            (w[..entry].to_vec(), w[i + 1..].to_vec()),
        ));
    }
    stack.is_empty().then_some(result)
}

impl<F: FnMut(&[usize]) -> Result<bool, String>> Table<F> {
    fn add_access(&mut self, s: usize, w: Word) -> Result<bool, String> {
        if w.len() > MAX_WORD {
            return Err("table_word_limit".into());
        }
        if self.access[s].contains(&w) {
            return Ok(false);
        }
        if self.access.iter().map(BTreeSet::len).sum::<usize>() >= MAX_ACCESS {
            return Err("table_access_limit".into());
        }
        self.access[s].insert(w);
        Ok(true)
    }

    fn add_context(&mut self, s: usize, context: Context) -> Result<bool, String> {
        if self.contexts[s].contains(&context) {
            return Ok(false);
        }
        if self.contexts[s].len() >= MAX_CONTEXTS {
            return Err("table_context_limit".into());
        }
        if context.0.len() + context.1.len() > MAX_WORD {
            return Err("table_word_limit".into());
        }
        self.contexts[s].push(context);
        Ok(true)
    }

    fn row(&mut self, s: usize, word: &[usize]) -> Result<Row, String> {
        // Contexts are append-only for the lifetime of this Table. Store only
        // actual completed bool observations, indexed by that immutable prefix.
        if word.len() > MAX_WORD {
            let contexts = self.contexts[s].clone();
            return contexts
                .iter()
                .map(|(u, v)| self.oracle.ask(joined(u, word, v)))
                .collect();
        }
        let key = (s, word.to_vec());
        let mut row = self.row_prefixes.get(&key).cloned().unwrap_or_default();
        for i in row.len()..self.contexts[s].len() {
            let (u, v) = &self.contexts[s][i];
            let query = joined(u, word, v);
            row.push(self.oracle.ask(query)?);
        }
        // A failed suffix query never stores a guessed/partial bool. Previously
        // paid labels remain in Oracle.evidence and the caller's paid journal.
        if self.row_prefixes.contains_key(&key) || self.row_prefixes.len() < MAX_ROW_PREFIXES {
            self.row_prefixes.insert(key, row.clone());
        }
        Ok(row)
    }

    fn representatives(&mut self) -> Result<Vec<Vec<(Row, Word)>>, String> {
        let mut reps = vec![vec![]; self.roles.len() + 1];
        let mut states = 1; // one-dimensional F_root in addition to all B_s.
        for s in self.modules.clone() {
            let row = self.row(s, &[])?;
            if row.iter().any(|b| *b) {
                states += 1;
                if states > 63 {
                    return Err("table_rank_limit".into());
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
                        if self.roles[a] == 0 {
                            let word = joined(&parent, &[a], &[]);
                            let row = self.row(s, &word)?;
                            if row.iter().any(|b| *b) && !reps[s].iter().any(|(r, _)| *r == row) {
                                states += 1;
                                if states > 63 {
                                    return Err("table_rank_limit".into());
                                }
                                self.add_access(s, word.clone())?;
                                reps[s].push((row, word));
                                added = true;
                            }
                        }
                    }
                    for c in 0..self.roles.len() {
                        if self.roles[c] == 1 {
                            for (_, child) in reps[c + 1].clone() {
                                for r in 0..self.roles.len() {
                                    if self.roles[r] == 2 {
                                        let word =
                                            joined(&parent, &joined(&[c], &child, &[r]), &[]);
                                        let row = self.row(s, &word)?;
                                        if row.iter().any(|b| *b)
                                            && !reps[s].iter().any(|(r, _)| *r == row)
                                        {
                                            states += 1;
                                            if states > 63 {
                                                return Err("table_rank_limit".into());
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
    ) -> Result<Option<u64>, String> {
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
    fn close(&mut self, reps: &[Vec<(Row, Word)>]) -> Result<Option<Hyp>, String> {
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
                return Err("table_tensor_limit".into());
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
    ) -> Result<(), String> {
        let (mut nodes, root) =
            term_tree(&self.roles, w).ok_or("table_roles_refuted_by_positive")?;
        let mut current_label = label;
        let mut best: Option<(usize, Word, Context, Option<Word>)> = None;
        for id in 0..nodes.len() {
            let x = nodes[id].kids.first().map_or(0, |&i| nodes[i].state);
            let y = nodes[id].kids.get(1).map_or(0, |&i| nodes[i].state);
            let state = model.apply(nodes[id].op, x, y);
            nodes[id].state = state;
            let mut raw = vec![];
            render(&nodes, id, None, &mut raw);
            let term: Word = raw.into_iter().map(Option::unwrap).collect();
            let mut outer = vec![];
            render(&nodes, root, Some(id), &mut outer);
            let hole = outer
                .iter()
                .position(Option::is_none)
                .ok_or("table_missing_CE_hole")?;
            let context: Context = (
                outer[..hole].iter().map(|a| a.unwrap()).collect(),
                outer[hole + 1..].iter().map(|a| a.unwrap()).collect(),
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
                return Err("table_non_deterministic_export".into());
            }
            let rep = reps[nodes[id].s]
                .get(state.trailing_zeros() as usize)
                .ok_or("table_bad_representative")?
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
        let (s, term, context, representative) = best.ok_or("table_CE_telescope_no_witness")?;
        // Check the strict-progress premise against actual cached membership
        // rows/whole labels before accepting the split. No inferred label is
        // substituted for a paid observation, including the zero-state case.
        let row = self.row(s, &term)?;
        let actual = self.oracle.ask(joined(&context.0, &term, &context.1))?;
        if let Some(rep) = representative {
            if row != self.row(s, &rep)?
                || actual == self.oracle.ask(joined(&context.0, &rep, &context.1))?
            {
                return Err("table_CE_invalid_split_witness".into());
            }
        } else if row.iter().any(|b| *b) || !actual {
            return Err("table_CE_invalid_zero_witness".into());
        }
        if !self.add_context(s, context)? {
            return Err("table_CE_context_not_new".into());
        }
        self.add_access(s, term)?;
        self.refinements += 1;
        Ok(())
    }

    fn run(&mut self) -> Result<(Hyp, usize), String> {
        for round in 1..=MAX_ROUNDS {
            self.rounds = round;
            let reps = self.representatives()?;
            let Some(model) = self.close(&reps)? else {
                continue;
            };
            // Includes ALL fresh labels, not just the original seed records.
            let mut order: Vec<_> = (0..self.oracle.evidence.len()).collect();
            order.sort_by_key(|&i| self.oracle.evidence[i].0.len());
            let discrepancy = order.into_iter().find_map(|i| {
                let (w, b) = &self.oracle.evidence[i];
                (model.accepts(w) != *b).then(|| (w.clone(), *b))
            });
            if let Some((w, positive)) = discrepancy {
                if !balanced(&self.roles, &w) {
                    if positive {
                        return Err("table_roles_refuted_by_positive".into());
                    }
                    return Err("table_internal_malformed_false_positive".into());
                }
                self.refine_ce(&model, &reps, &w, positive)?;
                continue;
            }
            return Ok((model, round));
        }
        Err("table_round_limit".into())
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
/// `roles`: 0 internal / 1 call / 2 return. A callback is only a fresh paid
/// membership query, never a model label. Callback errors propagate. Other
/// finite-resource/family failures yield a result with no candidate and retain
/// every successful label in `evidence`. A returned model is checked against
/// every supplied and newly paid word using the existing Hyp evaluator.
pub fn fit(
    roles: &[u8],
    paid: &[(Word, bool)],
    probe: impl FnMut(&[usize]) -> Result<bool, String>,
) -> Result<FitResult, String> {
    if roles.is_empty() || roles.len() > 128 || roles.iter().any(|&r| r > 2) {
        return Err("context_table invalid role/alphabet proposal".into());
    }
    let modules: Vec<_> = std::iter::once(0)
        .chain(
            roles
                .iter()
                .enumerate()
                .filter_map(|(a, &r)| (r == 1).then_some(a + 1)),
        )
        .collect();
    let mut table = Table {
        roles: roles.to_vec(),
        modules,
        access: vec![BTreeSet::new(); roles.len() + 1],
        contexts: vec![vec![]; roles.len() + 1],
        oracle: Oracle {
            probe,
            labels: BTreeMap::new(),
            evidence: vec![],
            queries: 0,
            cache_hits: 0,
            work: 0,
        },
        refinements: 0,
        rounds: 0,
        row_prefixes: BTreeMap::new(),
    };
    for (w, b) in paid {
        if w.iter().any(|&a| a >= roles.len()) {
            return Err("context_table evidence alphabet".into());
        }
        match table.oracle.labels.insert(w.clone(), *b) {
            Some(old) if old != *b => return Err("context_table conflicting paid labels".into()),
            None => table.oracle.evidence.push((w.clone(), *b)),
            _ => {}
        }
    }
    let result = (|| {
        if paid.iter().any(|(w, b)| *b && !balanced(roles, w)) {
            return Err("table_roles_refuted_by_positive".into());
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
            return Err("table_no_paid_positive".into());
        }
        // Round-robin source decompositions so short/diverse seeds get a turn
        // before any single long seed exhausts all supplemental contexts.
        let plans: Vec<_> = positives
            .iter()
            .map(|w| {
                decompositions(roles, w)
                    .ok_or_else(|| "table_roles_refuted_by_positive".to_string())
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
    if let Err(e) = &result {
        match e.as_str() {
            "table_work_limit"
            | "table_word_limit"
            | "table_query_limit"
            | "table_access_limit"
            | "table_context_limit"
            | "table_rank_limit"
            | "table_tensor_limit"
            | "table_round_limit"
            | "table_roles_refuted_by_positive"
            | "table_no_paid_positive" => (),
            _ if e.starts_with("oracle:") => return Err(e.clone()),
            _ => return Err(format!("BUG:{e}")),
        }
    }
    let (hypothesis, rounds, stopped) = match result {
        Ok((h, rounds)) => (Some(h), rounds, None),
        Err(e) => (None, table.rounds, Some(e)),
    };
    let states = hypothesis.as_ref().map_or(0, |h| h.n);
    Ok(FitResult {
        hypothesis,
        evidence: table.oracle.evidence,
        queries: table.oracle.queries,
        cache_hits: table.oracle.cache_hits,
        work: table.oracle.work,
        rounds,
        contexts: table.contexts.iter().map(Vec::len).sum(),
        access_words: table.access.iter().map(BTreeSet::len).sum(),
        states,
        refinements: table.refinements,
        stopped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two distinct call modules, recursive mixed nesting, matching call/return
    // types, and an even number of internal atoms within EACH module body.
    fn recursive(w: &[usize]) -> bool {
        let mut parity = false;
        let mut stack = vec![];
        for &a in w {
            match a {
                0 => parity = !parity,
                1 | 2 => {
                    stack.push((a, parity));
                    parity = false;
                }
                3 | 4 => {
                    let Some((c, p)) = stack.pop() else {
                        return false;
                    };
                    if parity || c + 2 != a {
                        return false;
                    }
                    parity = p;
                }
                _ => return false,
            }
        }
        stack.is_empty() && !parity
    }

    fn enumerate(alphabet: usize, max: usize, mut check: impl FnMut(&[usize])) -> usize {
        let mut count = 0;
        let mut words = vec![vec![]];
        for depth in 0..=max {
            let mut next = vec![];
            for w in words {
                check(&w);
                count += 1;
                if depth < max {
                    for a in 0..alphabet {
                        let mut n = w.clone();
                        n.push(a);
                        next.push(n);
                    }
                }
            }
            words = next;
        }
        count
    }

    #[test]
    fn multi_call_recursive_and_paid_admission() {
        let seeds: Vec<_> = [
            vec![],
            vec![0, 0],
            vec![1, 3],
            vec![2, 4],
            vec![1, 0, 0, 3],
            vec![2, 0, 0, 4],
            vec![1, 2, 4, 3],
            vec![2, 1, 3, 4],
            vec![0, 1, 3, 0],
            vec![1, 3, 2, 4],
        ]
        .into_iter()
        .map(|w| (w, true))
        .collect();
        let mut physical = BTreeSet::new();
        let supplied: BTreeSet<_> = seeds.iter().map(|(w, _)| w.clone()).collect();
        let r = fit(&[0, 1, 1, 2, 2], &seeds, |w| {
            assert!(!supplied.contains(w), "already paid word queried again");
            assert!(physical.insert(w.to_vec()));
            Ok(recursive(w))
        })
        .unwrap();
        let h = r
            .hypothesis
            .as_ref()
            .unwrap_or_else(|| panic!("{:?}", r.stopped));
        assert_eq!(h.dims.iter().sum::<usize>(), h.n);
        assert!(h.n <= 63);
        let count = enumerate(5, 6, |w| assert_eq!(h.accepts(w), recursive(w), "{w:?}"));
        assert_eq!(count, 19531);
        assert_eq!(r.queries, physical.len());
        assert!(r.evidence.iter().all(|(w, b)| h.accepts(w) == *b));
        assert!(r.queries <= MAX_QUERIES);
        println!(
            "recursive: queries={} states={} refinements={} comparisons={count}",
            r.queries, r.states, r.refinements
        );
    }

    #[test]
    fn sequential_context_remembers_distant_first_symbol() {
        // A regular language whose matching first/last bits are hidden behind
        // an arbitrary number of identical separator atoms: bigrams cannot fit.
        let oracle = |w: &[usize]| {
            w.len() >= 2
                && w[0] < 2
                && w[w.len() - 1] == w[0]
                && w[1..w.len() - 1].iter().all(|&a| a == 2)
        };
        let seeds = [
            vec![0, 0],
            vec![1, 1],
            vec![0, 2, 0],
            vec![1, 2, 1],
            vec![0, 2, 2, 0],
            vec![1, 2, 2, 1],
        ]
        .into_iter()
        .map(|w| (w, true))
        .collect::<Vec<_>>();
        let r = fit(&[0, 0, 0], &seeds, |w| Ok(oracle(w))).unwrap();
        let h = r
            .hypothesis
            .as_ref()
            .unwrap_or_else(|| panic!("{:?}", r.stopped));
        let count = enumerate(3, 8, |w| assert_eq!(h.accepts(w), oracle(w), "{w:?}"));
        assert_eq!(count, 9841);
        assert!(r.refinements > 0);
        println!(
            "sequential: queries={} states={} refinements={} comparisons={count}",
            r.queries, r.states, r.refinements
        );
    }

    #[test]
    fn malformed_roles_conflicts_and_callback_errors_are_visible() {
        assert!(fit(&[0], &[(vec![0], true), (vec![0], false)], |_| Ok(true)).is_err());
        assert!(
            fit(&[0], &[(vec![0], true)], |_| Err("transport".into()))
                .unwrap_err()
                .contains("transport")
        );
        let r = fit(&[1, 2], &[(vec![1], true)], |_| {
            panic!("no query for refuted roles")
        })
        .unwrap();
        assert!(r.hypothesis.is_none());
        assert_eq!(r.queries, 0);
    }

    #[test]
    fn thousands_of_repetitive_positive_rows_do_not_saturate_accesses() {
        let oracle = |w: &[usize]| {
            w.len() >= 2
                && w[0] < 2
                && w[w.len() - 1] == w[0]
                && w[1..w.len() - 1].iter().all(|&a| a == 2)
        };
        let mut paid = vec![];
        for n in 0..=450 {
            for bit in 0..2 {
                let w = joined(&[bit], &vec![2; n], &[bit]);
                for _ in 0..4 {
                    paid.push((w.clone(), true));
                }
            }
        }
        assert_eq!(paid.len(), 3608);
        let r = fit(&[0, 0, 0], &paid, |w| Ok(oracle(w))).unwrap();
        let h = r
            .hypothesis
            .as_ref()
            .unwrap_or_else(|| panic!("{:?}", r.stopped));
        assert!(paid.iter().all(|(w, b)| h.accepts(w) == *b));
        assert!(h.n <= 63 && h.dims.iter().all(|&d| d <= 63));
        assert_eq!(h.dims.iter().sum::<usize>(), h.n);
        assert!(r.access_words < 64);
        assert!(r.queries < 2000);
        assert!(h.accepts(&joined(&[1], &vec![2; 451], &[1])));
        assert!(!h.accepts(&joined(&[1], &vec![2; 451], &[0])));
        println!(
            "repetitive: supplied={} distinct-retained={} queries={} accesses={} states={}",
            paid.len(),
            r.evidence.len() - r.queries,
            r.queries,
            r.access_words,
            r.states
        );
    }
}
