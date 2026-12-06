//! Interned typed terms, context construction and checked word decoding.

use crate::Result;
use crate::error::{Error, Failure, Limit};
use kernel::Role;
use std::collections::{BTreeMap, BTreeSet};

/// An arena-local term handle, distinct from symbol and sort indices.
/// Handles must still belong to the arena supplied to each operation.
///
/// A symbol index cannot be used as a term handle:
///
/// ```compile_fail
/// use inference::tree::{Arena, Op};
///
/// let mut arena = Arena::new(8, 8);
/// let symbol = 0usize;
/// let _ = arena.add(Op::Finish { module: 0 }, &[symbol]);
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, serde::Serialize)]
#[serde(transparent)]
pub struct TermId(usize);

impl TermId {
    /// The empty root prefix reserved by every arena.
    pub const EMPTY: Self = Self(0);
    /// The unique context hole reserved by every arena.
    pub const HOLE: Self = Self(1);

    /// Numeric position for diagnostics and serialized certificates.
    pub fn index(self) -> usize {
        self.0
    }
}

struct StreamState {
    s: usize,
    entry: usize,
    base: TermId,
    stack: Vec<(usize, TermId, usize)>,
}

pub use model::{ModelOperation as Op, signature};

/// Whether an operation belongs to the well-matched constructor signature.
pub fn wm_op(op: Op) -> bool {
    !matches!(
        op,
        Op::BottomReturn { .. } | Op::PendingCall { .. } | Op::Finish { module: 1.. }
    )
}

#[derive(Clone, Debug)]
struct Node {
    op: Op,
    kids: Vec<TermId>,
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
    pub kids: Vec<TermId>,
    /// Checked output sort, or None for an ill-sorted term.
    pub sort: Option<usize>,
}

/// Interned typed terms with bounded node count and height.
/// Handles are stable within this arena and must not be used with another arena.
pub struct Arena {
    nodes: Vec<Node>,
    index: BTreeMap<(Op, Vec<TermId>), TermId>,
    cap: usize,
    height_cap: usize,
}

impl Arena {
    fn feed_stream(&mut self, p: &mut StreamState, w: &[usize], roles: &[Role]) -> Result<()> {
        for &a in w {
            match roles.get(a) {
                Some(Role::Internal) => {
                    p.base = self.add(
                        Op::Internal {
                            module: p.s,
                            symbol: a,
                        },
                        &[p.base],
                    )?
                }
                Some(Role::Call) => {
                    p.stack.push((p.s, p.base, a));
                    p.s = a + 1;
                    p.base = self.add(Op::Empty { module: p.s }, &[])?;
                }
                Some(Role::Return) => {
                    if let Some((s, base, c)) = p.stack.pop() {
                        p.base = self.add(
                            Op::MatchedCall {
                                module: s,
                                call: c,
                                return_symbol: a,
                            },
                            &[base, p.base],
                        )?;
                        p.s = s;
                    } else {
                        if p.s != 0 || p.entry != 0 {
                            return Err(Failure::Invariant {
                                operation: "transfer body underflow",
                            }
                            .into());
                        }

                        p.base = self.add(Op::BottomReturn { symbol: a }, &[p.base])?;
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

    fn fold_stream(&mut self, p: &StreamState, mut t: TermId) -> Result<TermId> {
        for &(s, base, c) in p.stack.iter().rev() {
            t = self.add(Op::PendingCall { module: s, call: c }, &[base, t])?;
        }
        Ok(t)
    }

    fn finish_stream(&mut self, p: &StreamState) -> Result<TermId> {
        let t = self.add(Op::Finish { module: p.s }, &[p.base])?;
        self.fold_stream(p, t)
    }

    /// Encode a raw fragment as a representative of the requested signature sort.
    ///
    /// # Errors
    /// Returns symbol, sort, arena or height failures.
    pub fn encode_fragment(&mut self, w: &[usize], roles: &[Role], sort: usize) -> Result<TermId> {
        let s = sort / 2;

        if s > 0 && roles.get(s - 1) != Some(&Role::Call) {
            return Err(Failure::Invariant {
                operation: "transfer absent module",
            }
            .into());
        }

        let base = self.add(Op::Empty { module: s }, &[])?;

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
    ) -> Result<TermId> {
        if sort == 1 {
            if !u.is_empty() || !v.is_empty() {
                return Err(Failure::Invariant {
                    operation: "transfer full root shape",
                }
                .into());
            }

            return Ok(TermId::HOLE);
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
                base: TermId::HOLE,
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
            base: TermId::EMPTY,
            stack: vec![],
        };

        self.feed_stream(&mut p, u, roles)?;

        if p.s != s || self.nodes[p.base.index()].op != (Op::Empty { module: s }) {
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

            self.fold_stream(&p, TermId::HOLE)
        } else {
            p.base = TermId::HOLE;
            self.feed_stream(&mut p, v, roles)?;
            self.finish_stream(&p)
        }
    }

    fn visit_context(
        &self,
        t: TermId,
        left: &mut Vec<usize>,
        right: &mut Vec<usize>,
        after: &mut bool,
    ) {
        let n = &self.nodes[t.index()];
        let push = |c, left: &mut Vec<usize>, right: &mut Vec<usize>, after: bool| {
            if after { right.push(c) } else { left.push(c) }
        };

        match n.op {
            Op::Empty { .. } => (),
            Op::Hole => *after = true,
            Op::Finish { .. } => self.visit_context(n.kids[0], left, right, after),
            Op::Internal { symbol: c, .. } | Op::BottomReturn { symbol: c } => {
                self.visit_context(n.kids[0], left, right, after);
                push(c, left, right, *after);
            }
            Op::MatchedCall {
                call: c,
                return_symbol: r,
                ..
            } => {
                self.visit_context(n.kids[0], left, right, after);
                push(c, left, right, *after);
                self.visit_context(n.kids[1], left, right, after);
                push(r, left, right, *after);
            }
            Op::PendingCall { call: c, .. } => {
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
    pub fn split_context(&self, t: TermId, max: usize) -> Result<(Vec<usize>, Vec<usize>)> {
        if self.nodes[t.index()].holes != 1 {
            return Err(Failure::Invariant {
                operation: "transfer context holes",
            }
            .into());
        }

        if self.nodes[t.index()].len > max {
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
    pub fn operation_type(&self, op: Op, kids: &[TermId]) -> Option<usize> {
        if kids.len() != op.arity()
            || !kids
                .iter()
                .zip(op.input_sorts())
                .all(|(&id, sort)| self.nodes[id.index()].sort == Some(sort))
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
    pub fn decompose(&self, id: TermId) -> Term {
        let node = &self.nodes[id.index()];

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
    pub fn sort(&self, id: TermId) -> Option<usize> {
        self.nodes[id.index()].sort
    }

    /// Check whether a term is ground and has the requested representative sort.
    ///
    /// # Panics
    /// The handle must belong to this arena.
    pub fn is_representative(&self, id: TermId, sort: usize) -> bool {
        let node = &self.nodes[id.index()];

        node.holes == 0 && node.sort == Some(sort)
    }

    /// Check that every reachable constructor belongs to the well-matched signature.
    ///
    /// # Panics
    /// The root handle must belong to this arena.
    pub fn is_well_matched(&self, root: TermId) -> bool {
        self.subtrees(root)
            .into_iter()
            .all(|id| wm_op(self.nodes[id.index()].op))
    }

    /// Decode a ground full-word term suitable for membership observation.
    ///
    /// # Errors
    /// Rejects holes, other output sorts and words exceeding the supplied limit.
    ///
    /// # Panics
    /// The handle must belong to this arena.
    pub fn query_word(&self, id: TermId, max: usize) -> Result<Vec<usize>> {
        if self.nodes[id.index()].holes != 0 {
            return Err(Failure::Invariant {
                operation: "query hole",
            }
            .into());
        }

        if self.nodes[id.index()].sort != Some(1) {
            return Err(Failure::Invariant {
                operation: "non output observation",
            }
            .into());
        }

        self.decode(id, max)
    }

    /// Stable, dependency-ordered export of precisely the requested tree support.
    pub fn certificate_nodes(
        &self,
        roots: impl IntoIterator<Item = TermId>,
    ) -> Vec<(TermId, Op, Vec<TermId>)> {
        let ids = roots
            .into_iter()
            .flat_map(|root| self.subtrees(root))
            .collect::<BTreeSet<_>>();

        ids.into_iter()
            .map(|id| {
                (
                    id,
                    self.nodes[id.index()].op,
                    self.nodes[id.index()].kids.clone(),
                )
            })
            .collect()
    }

    /// Interpret well-sorted terms without exposing the arena's storage or metadata.
    pub fn fold<T: Copy>(
        &self,
        root: TermId,
        invalid: T,
        mut apply: impl FnMut(Op, &[T]) -> T,
    ) -> T {
        fn visit<T: Copy>(
            arena: &Arena,
            id: TermId,
            invalid: T,
            apply: &mut impl FnMut(Op, &[T]) -> T,
            memo: &mut BTreeMap<TermId, T>,
        ) -> T {
            if let Some(&value) = memo.get(&id) {
                return value;
            }

            let node = &arena.nodes[id.index()];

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
        a.add(Op::Empty { module: 0 }, &[])
            .expect("first reserved constant fits");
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
    pub fn add(&mut self, op: Op, kids: &[TermId]) -> Result<TermId> {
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
            .map(|&i| self.nodes[i.index()].height)
            .max()
            .unwrap_or(0);

        if height > self.height_cap {
            return Err(Failure::Stopped(Limit::HeightLimit).into());
        }

        let holes = if op == Op::Hole {
            1
        } else {
            kids.iter().map(|&i| self.nodes[i.index()].holes).sum()
        };

        if holes > 1 {
            return Err(Failure::MultipleHoles.into());
        }

        let own = match op {
            Op::Empty { .. } | Op::Finish { .. } | Op::Hole => 0usize,
            Op::MatchedCall { .. } => 2,
            _ => 1,
        };

        let len = kids
            .iter()
            .fold(own, |n, &i| n.saturating_add(self.nodes[i.index()].len));
        let sort = self.operation_type(op, kids);

        let id = TermId(self.nodes.len());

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

    fn plug_term(
        &mut self,
        c: TermId,
        t: TermId,
        memo: &mut BTreeMap<TermId, TermId>,
    ) -> Result<TermId> {
        if self.nodes[c.index()].holes == 0 {
            return Ok(c);
        }

        if c == TermId::HOLE {
            return Ok(t);
        }

        if let Some(&v) = memo.get(&c) {
            return Ok(v);
        }

        let n = self.nodes[c.index()].clone();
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
    pub fn plug(&mut self, c: TermId, t: TermId) -> Result<TermId> {
        if self.nodes[c.index()].holes != 1 {
            return Err(Failure::NotContext.into());
        }

        self.plug_term(c, t, &mut BTreeMap::new())
    }

    fn decode_into(&self, t: TermId, w: &mut Vec<usize>) {
        let n = &self.nodes[t.index()];

        match n.op {
            Op::Empty { .. } => (),
            Op::Finish { .. } => self.decode_into(n.kids[0], w),
            Op::Internal { symbol: s, .. } | Op::BottomReturn { symbol: s } => {
                self.decode_into(n.kids[0], w);
                w.push(s);
            }
            Op::MatchedCall {
                call: c,
                return_symbol: r,
                ..
            } => {
                self.decode_into(n.kids[0], w);
                w.push(c);
                self.decode_into(n.kids[1], w);
                w.push(r);
            }
            Op::PendingCall { call: c, .. } => {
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
    pub fn decode(&self, t: TermId, max: usize) -> Result<Vec<usize>> {
        if self.nodes[t.index()].holes != 0 {
            return Err(Failure::QueryHasHole.into());
        }

        if self.nodes[t.index()].len > max {
            return Err(Failure::Stopped(Limit::WordLimit).into());
        }

        let mut w = Vec::with_capacity(self.nodes[t.index()].len);

        self.decode_into(t, &mut w);
        Ok(w)
    }

    /// Encode a raw word using the supplied visibility assignment.
    ///
    /// # Errors
    /// Rejects out-of-alphabet symbols and bounded arena construction failures.
    pub fn encode(&mut self, w: &[usize], roles: &[Role]) -> Result<TermId> {
        model::Eta::new(roles)
            .fold(w, |operation, children| self.add(operation, children))
            .map_err(|error| match error {
                model::EncodingError::Symbol(_) => Error::from(Failure::UnknownSymbolOrRole),
                model::EncodingError::Transition(error) => error,
            })
    }

    fn collect_subtrees(&self, t: TermId, seen: &mut BTreeSet<TermId>, out: &mut Vec<TermId>) {
        if !seen.insert(t) {
            return;
        }

        for &k in &self.nodes[t.index()].kids {
            self.collect_subtrees(k, seen, out);
        }

        out.push(t);
    }

    /// List unique reachable nodes in dependency-first traversal order.
    ///
    /// # Panics
    /// The root handle must belong to this arena.
    pub fn subtrees(&self, t: TermId) -> Vec<TermId> {
        let mut out = vec![];

        self.collect_subtrees(t, &mut BTreeSet::new(), &mut out);
        out
    }

    /// Collect symbol-role requirements of the reachable constructors.
    ///
    /// # Panics
    /// All roots must belong to this arena.
    pub fn support(&self, roots: &[TermId]) -> Vec<(usize, Role)> {
        let mut out = BTreeSet::new();

        for &t in roots {
            for i in self.subtrees(t) {
                out.extend(self.nodes[i.index()].op.requirements());
            }
        }

        out.into_iter().collect()
    }

    fn resolve_context_sort(&self, c: TermId, output: usize) -> Option<usize> {
        let node = &self.nodes[c.index()];

        if node.op == Op::Hole {
            return Some(output);
        }

        if node.op.output_sort() != Some(output) {
            return None;
        }

        let mut answer = None;

        for (&kid, s) in node.kids.iter().zip(node.op.input_sorts()) {
            if self.nodes[kid.index()].holes == 1 {
                answer = Some(self.resolve_context_sort(kid, s)?);
            } else if self.nodes[kid.index()].sort != Some(s) {
                return None;
            }
        }

        answer
    }

    /// Resolve the sort of a context hole from its constructor requirements.
    ///
    /// # Panics
    /// The handle must belong to this arena.
    pub fn context_sort(&self, c: TermId) -> Option<usize> {
        if self.nodes[c.index()].holes != 1 {
            return None;
        }

        self.resolve_context_sort(c, 1)
    }
}

#[cfg(test)]
#[path = "tree_test.rs"]
mod tests;
