use crate::run_error::{RunError, StopReason};
use kernel::Role;
use std::collections::{BTreeMap, BTreeSet};
pub type Id = usize;
pub type Result<T> = std::result::Result<T, RunError>;

// A paused streaming parse. In a context the current prefix may be Hole;
// saved frames remain ground until that prefix is folded into them.
struct StreamState {
    s: usize,
    entry: usize,
    base: Id,
    stack: Vec<(usize, Id, usize)>,
}

// Logical modules: Root=0, Body(c)=c+1. Flat sorts: B_s=2s, F_s=2s+1.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, serde::Serialize)]
pub enum Op {
    E(usize),
    I(usize, usize),
    D(usize),
    P(usize, usize, usize),
    K(usize, usize),
    U(usize),
    Hole,
}

impl Op {
    pub fn output_sort(self) -> Option<usize> {
        match self {
            Self::E(s) | Self::I(s, _) | Self::P(s, _, _) => Some(2 * s),
            Self::K(s, _) | Self::U(s) => Some(2 * s + 1),
            Self::D(_) => Some(0),
            Self::Hole => None,
        }
    }

    pub fn input_sorts(self) -> Vec<usize> {
        match self {
            Self::E(_) | Self::Hole => vec![],
            Self::I(s, _) | Self::U(s) => vec![2 * s],
            Self::D(_) => vec![0],
            Self::P(s, c, _) => vec![2 * s, 2 * (c + 1)],
            Self::K(s, c) => vec![2 * s, 2 * (c + 1) + 1],
        }
    }

    pub fn arity(self) -> usize {
        match self {
            Self::E(_) | Self::Hole => 0,
            Self::P(..) | Self::K(..) => 2,
            _ => 1,
        }
    }

    pub fn code(self) -> (u8, usize, usize, usize) {
        match self {
            Self::E(s) => (0, s, 0, 0),
            Self::I(s, a) => (1, s, a, 0),
            Self::D(r) => (2, 0, r, 0),
            Self::P(s, c, r) => (3, s, c, r),
            Self::K(s, c) => (4, s, c, 0),
            Self::U(s) => (5, s, 0, 0),
            Self::Hole => (6, 0, 0, 0),
        }
    }

    pub fn requirements(self) -> Vec<(usize, Role)> {
        let mut req = BTreeSet::new();

        let parent = match self {
            Self::E(s) | Self::I(s, _) | Self::P(s, _, _) | Self::K(s, _) | Self::U(s) => s,
            _ => 0,
        };

        if parent > 0 {
            req.insert((parent - 1, Role::Call));
        }

        match self {
            Self::I(_, a) => {
                req.insert((a, Role::Internal));
            }
            Self::D(r) => {
                req.insert((r, Role::Return));
            }
            Self::P(_, c, r) => {
                req.insert((c, Role::Call));
                req.insert((r, Role::Return));
            }
            Self::K(_, c) => {
                req.insert((c, Role::Call));
            }
            _ => (),
        }

        req.into_iter().collect()
    }
}

pub fn result_type(op: Op, kids: &[Option<(usize, bool)>]) -> Option<(usize, bool)> {
    assert_eq!(kids.len(), op.arity());
    if kids
        .iter()
        .zip(op.input_sorts())
        .all(|(k, s)| *k == Some((s, false)))
    {
        op.output_sort().map(|s| (s, false))
    } else {
        None
    }
}

pub fn wm_op(op: Op) -> bool {
    !matches!(op, Op::D(_) | Op::K(..) | Op::U(1..))
}

pub fn signature(roles: &[Role]) -> Vec<Op> {
    let sorts = std::iter::once(0)
        .chain(
            roles
                .iter()
                .enumerate()
                .filter(|(_, r)| **r == Role::Call)
                .map(|(c, _)| c + 1),
        )
        .collect::<Vec<_>>();

    let mut ops = vec![];

    for s in sorts {
        ops.push(Op::E(s));
        ops.push(Op::U(s));

        for (a, &r) in roles.iter().enumerate() {
            if r == Role::Internal {
                ops.push(Op::I(s, a));
            }
        }

        for (c, &rc) in roles.iter().enumerate() {
            if rc == Role::Call {
                for (r, &rr) in roles.iter().enumerate() {
                    if rr == Role::Return {
                        ops.push(Op::P(s, c, r));
                    }
                }

                ops.push(Op::K(s, c));
            }
        }
    }

    for (r, &rr) in roles.iter().enumerate() {
        if rr == Role::Return {
            ops.push(Op::D(r));
        }
    }

    ops
}

#[derive(Clone, Debug)]
pub struct Node {
    pub op: Op,
    pub kids: Vec<Id>,
    pub mask: u8,
    pub sort: Option<(usize, bool)>,
    pub coarse: Option<usize>,
    pub len: usize,
    pub height: usize,
    pub holes: usize,
}

// The bool is a compatibility field, always false: canonical type is exactly the flat sort.
pub struct Arena {
    pub nodes: Vec<Node>,
    index: BTreeMap<(Op, Vec<Id>), Id>,
    pub cap: usize,
    pub height_cap: usize,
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
                            return Err(RunError::Invariant {
                                operation: "transfer body underflow",
                            });
                        }

                        p.base = self.add(Op::D(a), &[p.base])?;
                    }
                }
                _ => {
                    return Err(RunError::Invariant {
                        operation: "transfer unknown symbol",
                    });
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

    pub fn encode_fragment(&mut self, w: &[usize], roles: &[Role], sort: usize) -> Result<Id> {
        let s = sort / 2;

        if s > 0 && roles.get(s - 1) != Some(&Role::Call) {
            return Err(RunError::Invariant {
                operation: "transfer absent module",
            });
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
                return Err(RunError::Invariant {
                    operation: "transfer pending base",
                });
            }

            Ok(p.base)
        }
    }

    pub fn raw_context(
        &mut self,
        u: &[usize],
        v: &[usize],
        roles: &[Role],
        sort: usize,
    ) -> Result<Id> {
        if sort == 1 {
            if !u.is_empty() || !v.is_empty() {
                return Err(RunError::Invariant {
                    operation: "transfer full root shape",
                });
            }

            return Ok(1);
        }

        if sort == 0 {
            if !u.is_empty() {
                return Err(RunError::Invariant {
                    operation: "transfer base root shape",
                });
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
            return Err(RunError::Invariant {
                operation: "transfer body shape",
            });
        }

        let mut p = StreamState {
            s: 0,
            entry: 0,
            base: 0,
            stack: vec![],
        };

        self.feed_stream(&mut p, u, roles)?;

        if p.s != s || self.nodes[p.base].op != Op::E(s) {
            return Err(RunError::Invariant {
                operation: "transfer entry prefix",
            });
        }

        if sort % 2 == 1 {
            if !v.is_empty() {
                return Err(RunError::Invariant {
                    operation: "transfer full body suffix",
                });
            }

            self.fold_stream(&p, 1)
        } else {
            p.base = 1;
            self.feed_stream(&mut p, v, roles)?;
            self.finish_stream(&p)
        }
    }

    pub fn split_context(&self, t: Id, max: usize) -> Result<(Vec<usize>, Vec<usize>)> {
        if self.nodes[t].holes != 1 {
            return Err(RunError::Invariant {
                operation: "transfer context holes",
            });
        }

        if self.nodes[t].len > max {
            return Err(RunError::Stopped(StopReason::WordLimit));
        }

        fn visit(
            a: &Arena,
            t: Id,
            left: &mut Vec<usize>,
            right: &mut Vec<usize>,
            after: &mut bool,
        ) {
            let n = &a.nodes[t];
            let push = |c, left: &mut Vec<usize>, right: &mut Vec<usize>, after: bool| {
                if after { right.push(c) } else { left.push(c) }
            };

            match n.op {
                Op::E(_) => (),
                Op::Hole => *after = true,
                Op::U(_) => visit(a, n.kids[0], left, right, after),
                Op::I(_, c) | Op::D(c) => {
                    visit(a, n.kids[0], left, right, after);
                    push(c, left, right, *after);
                }
                Op::P(_, c, r) => {
                    visit(a, n.kids[0], left, right, after);
                    push(c, left, right, *after);
                    visit(a, n.kids[1], left, right, after);
                    push(r, left, right, *after);
                }
                Op::K(_, c) => {
                    visit(a, n.kids[0], left, right, after);
                    push(c, left, right, *after);
                    visit(a, n.kids[1], left, right, after);
                }
            }
        }

        let (mut left, mut right, mut after) = (vec![], vec![], false);

        visit(self, t, &mut left, &mut right, &mut after);

        if !after {
            return Err(RunError::Invariant {
                operation: "transfer missing hole",
            });
        }

        Ok((left, right))
    }

    pub fn operation_type(&self, op: Op, kids: &[Id]) -> Option<(usize, bool)> {
        result_type(
            op,
            &kids.iter().map(|&i| self.nodes[i].sort).collect::<Vec<_>>(),
        )
    }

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

    pub fn add(&mut self, op: Op, kids: &[Id]) -> Result<Id> {
        if kids.len() != op.arity() {
            return Err(RunError::Arity);
        }

        let key = (op, kids.to_vec());

        if let Some(&id) = self.index.get(&key) {
            return Ok(id);
        }

        if self.nodes.len() >= self.cap {
            return Err(RunError::Stopped(StopReason::ArenaLimit));
        }

        let height = 1 + kids
            .iter()
            .map(|&i| self.nodes[i].height)
            .max()
            .unwrap_or(0);

        if height > self.height_cap {
            return Err(RunError::Stopped(StopReason::HeightLimit));
        }

        let holes = if op == Op::Hole {
            1
        } else {
            kids.iter().map(|&i| self.nodes[i].holes).sum()
        };

        if holes > 1 {
            return Err(RunError::MultipleHoles);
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

        let coarse = if kids
            .iter()
            .zip(op.input_sorts())
            .all(|(&i, s)| self.nodes[i].coarse == Some(s))
        {
            op.output_sort()
        } else {
            None
        };

        let mask = if sort.is_some_and(|(s, _)| s == 1) {
            4
        } else {
            0
        };

        let id = self.nodes.len();

        self.nodes.push(Node {
            op,
            kids: kids.to_vec(),
            sort,
            coarse,
            mask,
            len,
            height,
            holes,
        });
        self.index.insert(key, id);
        Ok(id)
    }

    pub fn plug(&mut self, c: Id, t: Id) -> Result<Id> {
        fn go(a: &mut Arena, c: Id, t: Id, memo: &mut BTreeMap<Id, Id>) -> Result<Id> {
            if a.nodes[c].holes == 0 {
                return Ok(c);
            }

            if c == 1 {
                return Ok(t);
            }

            if let Some(&v) = memo.get(&c) {
                return Ok(v);
            }

            let n = a.nodes[c].clone();
            let mut kids = vec![];

            for k in n.kids {
                kids.push(go(a, k, t, memo)?);
            }

            let v = a.add(n.op, &kids)?;

            memo.insert(c, v);
            Ok(v)
        }

        if self.nodes[c].holes != 1 {
            return Err(RunError::NotContext);
        }

        go(self, c, t, &mut BTreeMap::new())
    }

    pub fn decode(&self, t: Id, max: usize) -> Result<Vec<usize>> {
        if self.nodes[t].holes != 0 {
            return Err(RunError::QueryHasHole);
        }

        if self.nodes[t].len > max {
            return Err(RunError::Stopped(StopReason::WordLimit));
        }

        fn go(a: &Arena, t: Id, w: &mut Vec<usize>) {
            let n = &a.nodes[t];

            match n.op {
                Op::E(_) => (),
                Op::U(_) => go(a, n.kids[0], w),
                Op::I(_, s) | Op::D(s) => {
                    go(a, n.kids[0], w);
                    w.push(s);
                }
                Op::P(_, c, r) => {
                    go(a, n.kids[0], w);
                    w.push(c);
                    go(a, n.kids[1], w);
                    w.push(r);
                }
                Op::K(_, c) => {
                    go(a, n.kids[0], w);
                    w.push(c);
                    go(a, n.kids[1], w);
                }
                Op::Hole => unreachable!(),
            }
        }

        let mut w = Vec::with_capacity(self.nodes[t].len);

        go(self, t, &mut w);
        Ok(w)
    }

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
                _ => return Err(RunError::UnknownSymbolOrRole),
            }
        }

        fn go(
            a: &mut Arena,
            w: &[usize],
            roles: &[Role],
            ms: &[Option<usize>],
            lo: usize,
            hi: usize,
            s: usize,
            full: bool,
        ) -> Result<Id> {
            let mut t = a.add(Op::E(s), &[])?;
            let mut i = lo;

            while i < hi {
                let c = w[i];

                match roles[c] {
                    Role::Internal => t = a.add(Op::I(s, c), &[t])?,
                    Role::Return => {
                        if s != 0 {
                            return Err(RunError::Invariant {
                                operation: "body bottom return",
                            });
                        }

                        t = a.add(Op::D(c), &[t])?;
                    }
                    Role::Call => {
                        if let Some(j) = ms[i].filter(|&j| j < hi) {
                            let u = go(a, w, roles, ms, i + 1, j, c + 1, false)?;
                            t = a.add(Op::P(s, c, w[j]), &[t, u])?;
                            i = j;
                        } else {
                            let u = go(a, w, roles, ms, i + 1, hi, c + 1, true)?;
                            return a.add(Op::K(s, c), &[t, u]);
                        }
                    }
                }

                i += 1;
            }

            if full { a.add(Op::U(s), &[t]) } else { Ok(t) }
        }

        go(self, w, roles, &matches, 0, w.len(), 0, true)
    }

    pub fn subtrees(&self, t: Id) -> Vec<Id> {
        fn go(a: &Arena, t: Id, seen: &mut BTreeSet<Id>, out: &mut Vec<Id>) {
            if !seen.insert(t) {
                return;
            }

            for &k in &a.nodes[t].kids {
                go(a, k, seen, out);
            }

            out.push(t);
        }

        let mut out = vec![];

        go(self, t, &mut BTreeSet::new(), &mut out);
        out
    }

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
    pub fn context_sort(&self, c: Id) -> Option<usize> {
        fn go(a: &Arena, c: Id, output: usize) -> Option<usize> {
            let node = &a.nodes[c];

            if node.op == Op::Hole {
                return Some(output);
            }

            if node.op.output_sort() != Some(output) {
                return None;
            }

            let mut answer = None;

            for (&kid, s) in node.kids.iter().zip(node.op.input_sorts()) {
                if a.nodes[kid].holes == 1 {
                    answer = Some(go(a, kid, s)?);
                } else if a.nodes[kid].coarse != Some(s) {
                    return None;
                }
            }

            answer
        }

        if self.nodes[c].holes != 1 {
            return None;
        }

        go(self, c, 1)
    }
}
