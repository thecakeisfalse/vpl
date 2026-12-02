//! Real labelled minors, symbolic transfer guards and new-worker bases.
use crate::engine::{
    algebra::inv,
    solver::Clause,
    tree::{Arena, Id, Op, Result, wm_op},
};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Guard {
    call: Option<usize>,
    rows: Vec<Vec<i128>>,
    disabled: bool,
}
#[derive(Clone, Debug)]
struct Block {
    sort: usize,
    n: usize,
    xs: Vec<Vec<usize>>,
    cs: Vec<(Vec<usize>, Vec<usize>)>,
    matrix: Vec<u64>,
    g: Guard,
    w: Guard,
}
fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}
fn row(out: &mut BTreeSet<Vec<i128>>, v: Vec<i128>) {
    let d = v.iter().fold(0, |d, &x| gcd(d, x.abs()));
    if d > 0 {
        out.insert(v.into_iter().map(|x| x / d).collect());
    }
}
fn constraints(w: &[usize], a: usize, kind: u8, out: &mut BTreeSet<Vec<i128>>) {
    // Every coefficient sum is at most an actual Vec length (usize), hence
    // strictly within i128 on the supported <=64-bit Rust targets.
    let mut counts = vec![0i128; a];
    if kind == 0 {
        for &x in w.iter().rev() {
            counts[x] += 1;
            row(out, counts.clone());
        }
    } else {
        for &x in w {
            counts[x] += 1;
            row(out, counts.iter().map(|&n| -n).collect());
        }
        if kind == 2 {
            row(out, counts);
        }
    }
}
fn make_guard(
    s: usize,
    xs: &[Vec<usize>],
    cs: &[(Vec<usize>, Vec<usize>)],
    a: usize,
    wm: bool,
) -> Guard {
    let call = if s >= 2 { Some(s / 2 - 1) } else { None };
    if wm && s >= 3 && s % 2 == 1 {
        return Guard {
            call,
            rows: vec![],
            disabled: true,
        };
    }
    let mut rows = BTreeSet::new();
    if wm {
        for x in xs {
            constraints(x, a, 2, &mut rows);
        }
        if s != 1 {
            for (u, v) in cs {
                let mut w = u.clone();
                w.extend(v);
                constraints(&w, a, 2, &mut rows);
            }
        }
    } else if s != 1 {
        let kind = if s == 0 {
            0
        } else if s % 2 == 1 {
            1
        } else {
            2
        };
        for x in xs {
            constraints(x, a, kind, &mut rows);
        }
    }
    Guard {
        call,
        rows: rows.into_iter().collect(),
        disabled: false,
    }
}
impl Guard {
    fn holds(&self, theta: &[u8]) -> bool {
        !self.disabled
            && self.call.is_none_or(|c| theta[c] == 1)
            && self.rows.iter().all(|r| {
                r.iter()
                    .zip(theta)
                    .map(|(&x, &v)| {
                        x * match v {
                            0 => 0,
                            1 => 1,
                            2 => -1,
                            _ => unreachable!(),
                        }
                    })
                    .sum::<i128>()
                    <= 0
            })
    }
    fn text(&self) -> String {
        if self.disabled {
            return "false".into();
        }
        let mut terms = vec![];
        if let Some(c) = self.call {
            terms.push(format!("(= r{c} 1)"));
        }
        for row in &self.rows {
            let terms_ = row
                .iter()
                .enumerate()
                .filter(|(_, c)| **c != 0)
                .map(|(i, c)| format!("(* {c} d{i})"))
                .collect::<Vec<_>>();
            terms.push(format!("(<= {} 0)", sum(&terms_)));
        }
        if terms.is_empty() {
            "true".into()
        } else if terms.len() == 1 {
            terms.pop().unwrap()
        } else {
            format!("(and {})", terms.join(" "))
        }
    }
}
fn sum(v: &[String]) -> String {
    if v.is_empty() {
        "0".into()
    } else if v.len() == 1 {
        v[0].clone()
    } else {
        format!("(+ {})", v.join(" "))
    }
}

pub struct Database {
    a: usize,
    blocks: Vec<Block>,
    cache: RefCell<BTreeMap<(Vec<u8>, bool), Vec<Option<usize>>>>,
    compiled: RefCell<Option<String>>,
    pub preparation_us: u128,
    pub checks: Cell<usize>,
    pub cache_hits: Cell<usize>,
    pub seed_certificates: usize,
    pub source_certificates: usize,
}
impl Database {
    pub fn new(a: usize) -> Self {
        Self {
            a,
            blocks: vec![],
            cache: RefCell::new(BTreeMap::new()),
            compiled: RefCell::new(None),
            preparation_us: 0,
            checks: Cell::new(0),
            cache_hits: Cell::new(0),
            seed_certificates: 0,
            source_certificates: 0,
        }
    }
    pub fn add(
        &mut self,
        arena: &Arena,
        c: &Clause,
        raw: &BTreeMap<Vec<usize>, bool>,
        max: usize,
    ) -> Result<()> {
        let start = Instant::now();
        let result = self.add_checked(arena, c, raw, max);
        self.preparation_us += start.elapsed().as_micros();
        result
    }
    fn add_checked(
        &mut self,
        arena: &Arena,
        c: &Clause,
        raw: &BTreeMap<Vec<usize>, bool>,
        max: usize,
    ) -> Result<()> {
        let n = c.order;
        if n == 0 || n > 63 || c.roots.len() != 2 * n || c.basis.len() != n {
            return Err("BUG:guard_certificate_size".into());
        }
        inv(&c.basis)?;
        if arena.support(&c.roots) != c.support {
            return Err("BUG:guard_certificate_support".into());
        }
        let mut offset = 0;
        let mut pending = vec![];
        let mut previous = None;
        for &(s, k) in &c.components {
            if s >= 2 * (self.a + 1) || k == 0 || offset + k > n || previous.is_some_and(|p| p >= s)
            {
                return Err("BUG:guard_component".into());
            }
            previous = Some(s);
            let mut xs = vec![];
            let mut cs = vec![];
            let mut matrix = vec![];
            for i in 0..k {
                let x = c.roots[offset + i];
                let e = c.roots[n + offset + i];
                if arena.nodes[x].holes != 0
                    || arena.nodes[x].sort != Some((s, false))
                    || arena.context_sort(e) != Some(s)
                {
                    return Err("BUG:guard_source_type".into());
                }
                let w = arena.decode(x, max)?;
                let (u, v) = arena.split_context(e, max)?;
                if w.iter()
                    .chain(u.iter())
                    .chain(v.iter())
                    .any(|&a| a >= self.a)
                {
                    return Err("BUG:guard_source_alphabet".into());
                }
                let shape = if s == 0 {
                    u.is_empty()
                } else if s == 1 {
                    u.is_empty() && v.is_empty() && k == 1
                } else {
                    u.last() == Some(&(s / 2 - 1)) && (s % 2 == 0 || v.is_empty())
                };
                if !shape {
                    return Err("BUG:guard_context_shape".into());
                }
                let mask = ((1u64 << k) - 1) << offset;
                if c.basis[offset + i] & !mask != 0 {
                    return Err("BUG:guard_cross_sort_entry".into());
                }
                matrix.push((c.basis[offset + i] >> offset) & ((1u64 << k) - 1));
                xs.push(w);
                cs.push((u, v));
            }
            inv(&matrix)?;
            for (i, x) in xs.iter().enumerate() {
                for (j, (u, v)) in cs.iter().enumerate() {
                    let mut w = u.clone();
                    w.extend(x);
                    w.extend(v);
                    if w.len() > max || raw.get(&w) != Some(&(matrix[i] >> j & 1 != 0)) {
                        return Err("BUG:guard_uncached_label".into());
                    }
                }
            }
            let g = make_guard(s, &xs, &cs, self.a, false);
            let w = make_guard(s, &xs, &cs, self.a, true);
            pending.push(Block {
                sort: s,
                n: k,
                xs,
                cs,
                matrix,
                g,
                w,
            });
            offset += k;
        }
        if offset != n {
            return Err("BUG:guard_component_total".into());
        }
        self.blocks.extend(pending);
        self.source_certificates += 1;
        self.cache.borrow_mut().clear();
        *self.compiled.borrow_mut() = None;
        Ok(())
    }
    fn best(&self, theta: &[u8], wm: bool) -> Vec<Option<usize>> {
        assert_eq!(theta.len(), self.a);
        assert!(theta.iter().all(|&r| r <= 2));
        let key = (theta.to_vec(), wm);
        if let Some(v) = self.cache.borrow().get(&key) {
            self.cache_hits.set(self.cache_hits.get() + 1);
            return v.clone();
        }
        let mut out = vec![None; 2 * (self.a + 1)];
        for (i, b) in self.blocks.iter().enumerate() {
            if out[b.sort].is_some_and(|old: usize| self.blocks[old].n >= b.n) {
                continue;
            }
            self.checks.set(self.checks.get() + 1);
            if (if wm { &b.w } else { &b.g }).holds(theta) {
                out[b.sort] = Some(i);
            }
        }
        self.cache.borrow_mut().insert(key, out.clone());
        out
    }
    pub fn dimensions(&self, theta: &[u8], wm: bool) -> Vec<usize> {
        self.best(theta, wm)
            .iter()
            .map(|b| b.map_or(0, |i| self.blocks[i].n))
            .collect()
    }
    pub fn excludes(&self, theta: &[u8], d: usize, wm: bool) -> bool {
        self.dimensions(theta, wm)
            .iter()
            .fold(0usize, |n, &m| n.saturating_add(m))
            > d
    }
    pub fn prefix(&self) -> String {
        if let Some(s) = self.compiled.borrow().as_ref() {
            return s.clone();
        }
        let mut s = String::from(
            "(set-logic QF_LIA)\n(set-option :timeout 1000)\n(set-option :random-seed 0)\n",
        );
        for i in 0..self.a {
            s += &format!(
                "(declare-const r{i} Int)\n(assert (and (<= 0 r{i}) (<= r{i} 2)))\n(define-fun d{i} () Int (ite (= r{i} 1) 1 (ite (= r{i} 2) (- 1) 0)))\n"
            );
        }
        for i in 0..2 * (self.a + 1) {
            s += &format!("(declare-const ell{i} Int)\n(assert (>= ell{i} 0))\n");
        }
        let mut distinct = BTreeMap::new();
        for b in &self.blocks {
            let n = distinct.entry((b.sort, b.g.clone())).or_insert(0usize);
            *n = (*n).max(b.n);
        }
        for ((sort, g), n) in distinct {
            s += &format!("(assert (=> {} (>= ell{sort} {n})))\n", g.text());
        }
        *self.compiled.borrow_mut() = Some(s.clone());
        s
    }
    pub fn cap_text(&self, d: usize) -> String {
        format!(
            "(assert (<= {} {d}))\n",
            sum(&(0..2 * (self.a + 1))
                .map(|i| format!("ell{i}"))
                .collect::<Vec<_>>())
        )
    }
    pub fn initialize(
        &self,
        arena: &mut Arena,
        theta: &[u8],
        wm: bool,
        seed: &[usize],
        cap: usize,
        max: usize,
        raw: &BTreeMap<Vec<usize>, bool>,
    ) -> Result<(Vec<Vec<Id>>, Vec<Vec<Id>>, usize)> {
        if raw.get(seed) != Some(&true) {
            return Err("BUG:transfer_nonpositive_seed".into());
        }
        if wm && !crate::engine::kernel::balanced(seed, theta) {
            return Err("conditional_ineligible".into());
        }
        let best = self.best(theta, wm);
        let size = best
            .iter()
            .enumerate()
            .map(|(s, b)| {
                if s == 1 {
                    1
                } else {
                    b.map_or(0, |i| self.blocks[i].n)
                }
            })
            .sum::<usize>();
        if size > cap {
            return Err("BUG:transfer_exceeds_admission_cap".into());
        }
        let mut xs = vec![vec![]; 2 * (self.a + 1)];
        let mut es = xs.clone();
        let mut rows = 0;
        xs[1].push(arena.encode(seed, theta)?);
        es[1].push(1);
        for (s, index) in best.into_iter().enumerate() {
            if s == 1 {
                continue;
            }
            let Some(i) = index else { continue };
            let b = &self.blocks[i];
            for x in &b.xs {
                xs[s].push(arena.encode_fragment(x, theta, s)?);
            }
            for (u, v) in &b.cs {
                es[s].push(arena.raw_context(u, v, theta, s)?);
            }
            for &x in &xs[s] {
                if arena.nodes[x].holes != 0 || arena.nodes[x].sort != Some((s, false)) {
                    return Err("BUG:transfer_representative_type".into());
                }
            }
            for &e in &es[s] {
                if arena.context_sort(e) != Some(s) {
                    return Err("BUG:transfer_context_type".into());
                }
            }
            if wm
                && xs[s]
                    .iter()
                    .chain(&es[s])
                    .any(|&t| arena.subtrees(t).iter().any(|&i| !wm_op(arena.nodes[i].op)))
            {
                return Err("BUG:transfer_wm_signature".into());
            }
            for (i, &x) in xs[s].iter().enumerate() {
                for (j, &e) in es[s].iter().enumerate() {
                    let q = arena.plug(e, x)?;
                    let w = arena.decode(q, max)?;
                    let mut original = b.cs[j].0.clone();
                    original.extend(&b.xs[i]);
                    original.extend(&b.cs[j].1);
                    if w != original || raw.get(&w) != Some(&(b.matrix[i] >> j & 1 != 0)) {
                        return Err("BUG:transfer_actual_grid".into());
                    }
                }
            }
            rows += b.n;
        }
        if xs.iter().map(Vec::len).sum::<usize>() != size {
            return Err("BUG:transfer_rank_total".into());
        }
        // Caller commits X/E only after this whole function succeeds.
        Ok((xs, es, rows))
    }
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }
    pub fn guard_rows(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| b.g.rows.len() + b.w.rows.len())
            .sum()
    }
    pub fn payload_bytes(&self) -> usize {
        // Logical initialized payload only; allocator/capacity/process RSS are
        // separate. Include both guard vectors and duplicated raw grid strings.
        self.blocks
            .iter()
            .map(|b| {
                (b.xs.iter().map(Vec::len).sum::<usize>()
                    + b.cs.iter().map(|(u, v)| u.len() + v.len()).sum::<usize>())
                    * std::mem::size_of::<usize>()
                    + (b.g
                        .rows
                        .iter()
                        .chain(&b.w.rows)
                        .map(Vec::len)
                        .sum::<usize>())
                        * std::mem::size_of::<i128>()
                    + b.matrix.len() * 8
            })
            .sum()
    }
}

pub fn seed_clause(arena: &mut Arena, a: usize, w: &[usize]) -> Result<Clause> {
    let theta = vec![0; a];
    let x = arena.encode(w, &theta)?;
    let mut e = 1;
    for &c in w {
        e = arena.add(Op::I(0, c), &[e])?;
    }
    e = arena.add(Op::U(0), &[e])?;
    let roots = vec![0, x, e, 1];
    let support = arena.support(&roots);
    Ok(Clause {
        order: 2,
        support,
        basis: vec![1, 2],
        roots,
        components: vec![(0, 1), (1, 1)],
    })
}
