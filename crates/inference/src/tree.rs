//! Interned typed terms, context construction and checked word decoding.

use crate::error::{Error, Failure, Limit};
use kernel::Role;
use std::collections::{BTreeMap, BTreeSet};
/// Arena-local handle; only handles returned by the same arena may be supplied.
pub type Id = usize;
/// A typed term or inference operation result.
pub type Result<T> = std::result::Result<T, Error>;

// A paused streaming parse. In a context the current prefix may be Hole;
// saved frames remain ground until that prefix is folded into them.
struct StreamState {
    s: usize,
    entry: usize,
    base: Id,
    stack: Vec<(usize, Id, usize)>,
}

pub use model::{ModelOperation as Op, signature};

/// Whether an operation belongs to the well-matched constructor signature.
pub fn wm_op(op: Op) -> bool {
    !matches!(op, Op::D(_) | Op::K(..) | Op::U(1..))
}

#[derive(Clone, Debug)]
struct Node {
    op: Op,
    kids: Vec<Id>,
    sort: Option<usize>,
    len: usize,
    height: usize,
    holes: usize,
}

/// An owned decomposition; changing it cannot mutate the interned tree.
pub struct Term {
    /// Constructor of the detached term.
    pub op: Op,
    /// Owned child handles in the original arena.
    pub kids: Vec<Id>,
    /// Checked output sort, or None for an ill-sorted term.
    pub sort: Option<usize>,
}

/// Interned typed terms with bounded node count and height.
/// Handles are stable within this arena and must not be used with another arena.
pub struct Arena {
    nodes: Vec<Node>,
    index: BTreeMap<(Op, Vec<Id>), Id>,
    cap: usize,
    height_cap: usize,
}

impl Arena {
    fn feed_stream(&mut self, p: &mut StreamState, w: &[usize], roles: &[Role]) -> Result<()> {
        for &a in w {
            match roles.get(a) {
                Some(Role::Internal) => p.base = self.add(Op::I(p.s, a), &[p.base])?,
                Some(Role::Call) => {
                    p.stack.push((p.s, p.base, a));
                    p.s = a + 1;
                    p.base = self.add(Op::E(p.s), &[])?;
                }
                Some(Role::Return) => {
                    if let Some((s, base, c)) = p.stack.pop() {
                        p.base = self.add(Op::P(s, c, a), &[base, p.base])?;
                        p.s = s;
                    } else {
                        if p.s != 0 || p.entry != 0 {
                            return Err(Failure::Invariant {
                                operation: "transfer body underflow",
                            }
                            .into());
                        }

                        p.base = self.add(Op::D(a), &[p.base])?;
                    }
                }
                _ => {
                    return Err(Failure::Invariant {
                        operation: "transfer unknown symbol",
                    }
                    .into());
                }
            }
        }

        Ok(())
    }

    fn fold_stream(&mut self, p: &StreamState, mut t: Id) -> Result<Id> {
        for &(s, base, c) in p.stack.iter().rev() {
            t = self.add(Op::K(s, c), &[base, t])?;
        }
        Ok(t)
    }

    fn finish_stream(&mut self, p: &StreamState) -> Result<Id> {
        let t = self.add(Op::U(p.s), &[p.base])?;
        self.fold_stream(p, t)
    }

    /// Encode a raw fragment as a representative of the requested signature sort.
    ///
    /// # Errors
    /// Returns symbol, sort, arena or height failures.
    pub fn encode_fragment(&mut self, w: &[usize], roles: &[Role], sort: usize) -> Result<Id> {
        let s = sort / 2;

        if s > 0 && roles.get(s - 1) != Some(&Role::Call) {
            return Err(Failure::Invariant {
                operation: "transfer absent module",
            }
            .into());
        }

        let base = self.add(Op::E(s), &[])?;

        let mut p = StreamState {
            s,
            entry: s,
            base,
            stack: vec![],
        };

        self.feed_stream(&mut p, w, roles)?;

        if sort % 2 == 1 {
            self.finish_stream(&p)
        } else {
            if !p.stack.is_empty() || p.s != s {
                return Err(Failure::Invariant {
                    operation: "transfer pending base",
                }
                .into());
            }

            Ok(p.base)
        }
    }

    /// Encode a word prefix/suffix as a context for the requested hole sort.
    ///
    /// # Errors
    /// Returns invalid role, context-shape, arena or height failures.
    pub fn raw_context(
        &mut self,
        u: &[usize],
        v: &[usize],
        roles: &[Role],
        sort: usize,
    ) -> Result<Id> {
        if sort == 1 {
            if !u.is_empty() || !v.is_empty() {
                return Err(Failure::Invariant {
                    operation: "transfer full root shape",
                }
                .into());
            }

            return Ok(1);
        }

        if sort == 0 {
            if !u.is_empty() {
                return Err(Failure::Invariant {
                    operation: "transfer base root shape",
                }
                .into());
            }

            let mut p = StreamState {
                s: 0,
                entry: 0,
                base: 1,
                stack: vec![],
            };

            self.feed_stream(&mut p, v, roles)?;
            return self.finish_stream(&p);
        }

        let s = sort / 2;

        if u.last() != Some(&(s - 1)) || roles.get(s - 1) != Some(&Role::Call) {
            return Err(Failure::Invariant {
                operation: "transfer body shape",
            }
            .into());
        }

        let mut p = StreamState {
            s: 0,
            entry: 0,
            base: 0,
            stack: vec![],
        };

        self.feed_stream(&mut p, u, roles)?;

        if p.s != s || self.nodes[p.base].op != Op::E(s) {
            return Err(Failure::Invariant {
                operation: "transfer entry prefix",
            }
            .into());
        }

        if sort % 2 == 1 {
            if !v.is_empty() {
                return Err(Failure::Invariant {
                    operation: "transfer full body suffix",
                }
                .into());
            }

            self.fold_stream(&p, 1)
        } else {
            p.base = 1;
            self.feed_stream(&mut p, v, roles)?;
            self.finish_stream(&p)
        }
    }

    fn visit_context(
        &self,
        t: Id,
        left: &mut Vec<usize>,
        right: &mut Vec<usize>,
        after: &mut bool,
    ) {
        let n = &self.nodes[t];
        let push = |c, left: &mut Vec<usize>, right: &mut Vec<usize>, after: bool| {
            if after { right.push(c) } else { left.push(c) }
        };

        match n.op {
            Op::E(_) => (),
            Op::Hole => *after = true,
            Op::U(_) => self.visit_context(n.kids[0], left, right, after),
            Op::I(_, c) | Op::D(c) => {
                self.visit_context(n.kids[0], left, right, after);
                push(c, left, right, *after);
            }
            Op::P(_, c, r) => {
                self.visit_context(n.kids[0], left, right, after);
                push(c, left, right, *after);
                self.visit_context(n.kids[1], left, right, after);
                push(r, left, right, *after);
            }
            Op::K(_, c) => {
                self.visit_context(n.kids[0], left, right, after);
                push(c, left, right, *after);
                self.visit_context(n.kids[1], left, right, after);
            }
        }
    }

    /// Decode a one-hole context into its raw prefix and suffix.
    ///
    /// # Errors
    /// Returns missing-hole or decoded-word-limit failures.
    ///
    /// # Panics
    /// The handle must belong to this arena.
    pub fn split_context(&self, t: Id, max: usize) -> Result<(Vec<usize>, Vec<usize>)> {
        if self.nodes[t].holes != 1 {
            return Err(Failure::Invariant {
                operation: "transfer context holes",
            }
            .into());
        }

        if self.nodes[t].len > max {
            return Err(Failure::Stopped(Limit::WordLimit).into());
        }

        let (mut left, mut right, mut after) = (vec![], vec![], false);

        self.visit_context(t, &mut left, &mut right, &mut after);

        if !after {
            return Err(Failure::Invariant {
                operation: "transfer missing hole",
            }
            .into());
        }

        Ok((left, right))
    }

    /// Determine an operation output sort from its argument sorts.
    ///
    /// # Panics
    /// Every child handle must belong to this arena.
    pub fn operation_type(&self, op: Op, kids: &[Id]) -> Option<usize> {
        if kids.len() != op.arity()
            || !kids
                .iter()
                .zip(op.input_sorts())
                .all(|(&id, sort)| self.nodes[id].sort == Some(sort))
        {
            return None;
        }
        op.output_sort()
    }

    /// Return the number of retained interned nodes, including reserved constants.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether no interned nodes are retained; constructed arenas contain reserved constants.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Copy term metadata without exposing mutable interned storage.
    ///
    /// # Panics
    /// The handle must belong to this arena.
    pub fn decompose(&self, id: Id) -> Term {
        let node = &self.nodes[id];

        Term {
            op: node.op,
            kids: node.kids.clone(),
            sort: node.sort,
        }
    }

    /// Return the checked output sort of an interned term.
    ///
    /// # Panics
    /// The handle must belong to this arena.
    pub fn sort(&self, id: Id) -> Option<usize> {
        self.nodes[id].sort
    }

    /// Check whether a term is ground and has the requested representative sort.
    ///
    /// # Panics
    /// The handle must belong to this arena.
    pub fn is_representative(&self, id: Id, sort: usize) -> bool {
        let node = &self.nodes[id];

        node.holes == 0 && node.sort == Some(sort)
    }

    /// Check that every reachable constructor belongs to the well-matched signature.
    ///
    /// # Panics
    /// The root handle must belong to this arena.
    pub fn is_well_matched(&self, root: Id) -> bool {
        self.subtrees(root)
            .into_iter()
            .all(|id| wm_op(self.nodes[id].op))
    }

    /// Decode a ground full-word term suitable for membership observation.
    ///
    /// # Errors
    /// Rejects holes, other output sorts and words exceeding the supplied limit.
    ///
    /// # Panics
    /// The handle must belong to this arena.
    pub fn query_word(&self, id: Id, max: usize) -> Result<Vec<usize>> {
        if self.nodes[id].holes != 0 {
            return Err(Failure::Invariant {
                operation: "query hole",
            }
            .into());
        }

        if self.nodes[id].sort != Some(1) {
            return Err(Failure::Invariant {
                operation: "non output observation",
            }
            .into());
        }

        self.decode(id, max)
    }

    /// Stable, dependency-ordered export of precisely the requested tree support.
    pub fn certificate_nodes(&self, roots: impl IntoIterator<Item = Id>) -> Vec<(Id, Op, Vec<Id>)> {
        let ids = roots
            .into_iter()
            .flat_map(|root| self.subtrees(root))
            .collect::<BTreeSet<_>>();

        ids.into_iter()
            .map(|id| (id, self.nodes[id].op, self.nodes[id].kids.clone()))
            .collect()
    }

    /// Interpret well-sorted terms without exposing the arena's storage or metadata.
    pub fn fold<T: Copy>(&self, root: Id, invalid: T, mut apply: impl FnMut(Op, &[T]) -> T) -> T {
        fn visit<T: Copy>(
            arena: &Arena,
            id: Id,
            invalid: T,
            apply: &mut impl FnMut(Op, &[T]) -> T,
            memo: &mut BTreeMap<Id, T>,
        ) -> T {
            if let Some(&value) = memo.get(&id) {
                return value;
            }

            let node = &arena.nodes[id];

            if node.sort.is_none() {
                return invalid;
            }

            let values = node
                .kids
                .iter()
                .map(|&kid| visit(arena, kid, invalid, apply, memo))
                .collect::<Vec<_>>();
            let value = apply(node.op, &values);

            memo.insert(id, value);
            value
        }

        visit(self, root, invalid, &mut apply, &mut BTreeMap::new())
    }

    /// Create an arena with the empty fragment and hole already interned.
    ///
    /// # Panics
    /// Requires at least two node slots and a positive height limit.
    pub fn new(cap: usize, height_cap: usize) -> Self {
        assert!(
            cap >= 2 && height_cap > 0,
            "arena requires two nodes and positive height"
        );

        let mut a = Self {
            nodes: vec![],
            index: BTreeMap::new(),
            cap,
            height_cap,
        };
        // Both constants have arity zero and height one. The constructor's
        // preconditions reserve their two slots; neither add can fail.
        a.add(Op::E(0), &[]).expect("first reserved constant fits");
        a.add(Op::Hole, &[]).expect("second reserved constant fits");
        a
    }

    /// Intern a constructor application, retaining existing equal terms.
    ///
    /// # Errors
    /// Rejects arity, multiple-hole, node-count and height violations.
    ///
    /// # Panics
    /// Every child handle must belong to this arena.
    pub fn add(&mut self, op: Op, kids: &[Id]) -> Result<Id> {
        if kids.len() != op.arity() {
            return Err(Failure::Arity.into());
        }

        let key = (op, kids.to_vec());

        if let Some(&id) = self.index.get(&key) {
            return Ok(id);
        }

        if self.nodes.len() >= self.cap {
            return Err(Failure::Stopped(Limit::ArenaLimit).into());
        }

        let height = 1 + kids
            .iter()
            .map(|&i| self.nodes[i].height)
            .max()
            .unwrap_or(0);

        if height > self.height_cap {
            return Err(Failure::Stopped(Limit::HeightLimit).into());
        }

        let holes = if op == Op::Hole {
            1
        } else {
            kids.iter().map(|&i| self.nodes[i].holes).sum()
        };

        if holes > 1 {
            return Err(Failure::MultipleHoles.into());
        }

        let own = match op {
            Op::E(_) | Op::U(_) | Op::Hole => 0usize,
            Op::P(..) => 2,
            _ => 1,
        };

        let len = kids
            .iter()
            .fold(own, |n, &i| n.saturating_add(self.nodes[i].len));
        let sort = self.operation_type(op, kids);

        let id = self.nodes.len();

        self.nodes.push(Node {
            op,
            kids: kids.to_vec(),
            sort,
            len,
            height,
            holes,
        });
        self.index.insert(key, id);
        Ok(id)
    }

    fn plug_term(&mut self, c: Id, t: Id, memo: &mut BTreeMap<Id, Id>) -> Result<Id> {
        if self.nodes[c].holes == 0 {
            return Ok(c);
        }

        if c == 1 {
            return Ok(t);
        }

        if let Some(&v) = memo.get(&c) {
            return Ok(v);
        }

        let n = self.nodes[c].clone();
        let mut kids = vec![];

        for k in n.kids {
            kids.push(self.plug_term(k, t, memo)?);
        }

        let v = self.add(n.op, &kids)?;

        memo.insert(c, v);
        Ok(v)
    }

    /// Substitute a term into the unique hole of a context.
    ///
    /// # Errors
    /// Rejects a value without exactly one context hole or bounded construction failures.
    ///
    /// # Panics
    /// Both handles must belong to this arena.
    pub fn plug(&mut self, c: Id, t: Id) -> Result<Id> {
        if self.nodes[c].holes != 1 {
            return Err(Failure::NotContext.into());
        }

        self.plug_term(c, t, &mut BTreeMap::new())
    }

    fn decode_into(&self, t: Id, w: &mut Vec<usize>) {
        let n = &self.nodes[t];

        match n.op {
            Op::E(_) => (),
            Op::U(_) => self.decode_into(n.kids[0], w),
            Op::I(_, s) | Op::D(s) => {
                self.decode_into(n.kids[0], w);
                w.push(s);
            }
            Op::P(_, c, r) => {
                self.decode_into(n.kids[0], w);
                w.push(c);
                self.decode_into(n.kids[1], w);
                w.push(r);
            }
            Op::K(_, c) => {
                self.decode_into(n.kids[0], w);
                w.push(c);
                self.decode_into(n.kids[1], w);
            }
            Op::Hole => unreachable!(),
        }
    }

    /// Decode a term without requiring the full-word membership sort.
    ///
    /// # Errors
    /// Returns a failure when the decoded word exceeds the supplied limit.
    ///
    /// # Panics
    /// The handle must belong to this arena.
    pub fn decode(&self, t: Id, max: usize) -> Result<Vec<usize>> {
        if self.nodes[t].holes != 0 {
            return Err(Failure::QueryHasHole.into());
        }

        if self.nodes[t].len > max {
            return Err(Failure::Stopped(Limit::WordLimit).into());
        }

        let mut w = Vec::with_capacity(self.nodes[t].len);

        self.decode_into(t, &mut w);
        Ok(w)
    }

    /// Encode a raw word using the supplied visibility assignment.
    ///
    /// # Errors
    /// Rejects out-of-alphabet symbols and bounded arena construction failures.
    pub fn encode(&mut self, w: &[usize], roles: &[Role]) -> Result<Id> {
        let mut matches = vec![None; w.len()];
        let mut stack = vec![];

        for (i, &a) in w.iter().enumerate() {
            match roles.get(a) {
                Some(Role::Call) => stack.push(i),
                Some(Role::Return) => {
                    if let Some(j) = stack.pop() {
                        matches[j] = Some(i);
                    }
                }
                Some(Role::Internal) => (),
                _ => return Err(Failure::UnknownSymbolOrRole.into()),
            }
        }

        fn go(
            a: &mut Arena,
            w: &[usize],
            roles: &[Role],
            ms: &[Option<usize>],
            range: std::ops::Range<usize>,
            s: usize,
            full: bool,
        ) -> Result<Id> {
            let mut t = a.add(Op::E(s), &[])?;
            let mut i = range.start;
            let hi = range.end;

            while i < hi {
                let c = w[i];

                match roles[c] {
                    Role::Internal => t = a.add(Op::I(s, c), &[t])?,
                    Role::Return => {
                        if s != 0 {
                            return Err(Failure::Invariant {
                                operation: "body bottom return",
                            }
                            .into());
                        }

                        t = a.add(Op::D(c), &[t])?;
                    }
                    Role::Call => {
                        if let Some(j) = ms[i].filter(|&j| j < hi) {
                            let u = go(a, w, roles, ms, i + 1..j, c + 1, false)?;
                            t = a.add(Op::P(s, c, w[j]), &[t, u])?;
                            i = j;
                        } else {
                            let u = go(a, w, roles, ms, i + 1..hi, c + 1, true)?;
                            return a.add(Op::K(s, c), &[t, u]);
                        }
                    }
                }

                i += 1;
            }

            if full { a.add(Op::U(s), &[t]) } else { Ok(t) }
        }

        go(self, w, roles, &matches, 0..w.len(), 0, true)
    }

    fn collect_subtrees(&self, t: Id, seen: &mut BTreeSet<Id>, out: &mut Vec<Id>) {
        if !seen.insert(t) {
            return;
        }

        for &k in &self.nodes[t].kids {
            self.collect_subtrees(k, seen, out);
        }

        out.push(t);
    }

    /// List unique reachable nodes in dependency-first traversal order.
    ///
    /// # Panics
    /// The root handle must belong to this arena.
    pub fn subtrees(&self, t: Id) -> Vec<Id> {
        let mut out = vec![];

        self.collect_subtrees(t, &mut BTreeSet::new(), &mut out);
        out
    }

    /// Collect symbol-role requirements of the reachable constructors.
    ///
    /// # Panics
    /// All roots must belong to this arena.
    pub fn support(&self, roots: &[Id]) -> Vec<(usize, Role)> {
        let mut out = BTreeSet::new();

        for &t in roots {
            for i in self.subtrees(t) {
                out.extend(self.nodes[i].op.requirements());
            }
        }

        out.into_iter().collect()
    }

    // Unique hole sort for a canonical F_Root-output context.
    fn resolve_context_sort(&self, c: Id, output: usize) -> Option<usize> {
        let node = &self.nodes[c];

        if node.op == Op::Hole {
            return Some(output);
        }

        if node.op.output_sort() != Some(output) {
            return None;
        }

        let mut answer = None;

        for (&kid, s) in node.kids.iter().zip(node.op.input_sorts()) {
            if self.nodes[kid].holes == 1 {
                answer = Some(self.resolve_context_sort(kid, s)?);
            } else if self.nodes[kid].sort != Some(s) {
                return None;
            }
        }

        answer
    }

    /// Resolve the sort of a context hole from its constructor requirements.
    ///
    /// # Panics
    /// The handle must belong to this arena.
    pub fn context_sort(&self, c: Id) -> Option<usize> {
        if self.nodes[c].holes != 1 {
            return None;
        }

        self.resolve_context_sort(c, 1)
    }
}

#[cfg(test)]
#[path = "tree_test.rs"]
mod tests;
