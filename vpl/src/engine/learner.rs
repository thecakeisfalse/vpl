use crate::engine::kernel::{self, Cursor as KernelCursor, Kernel};
use crate::engine::{
    algebra::{Hyp, inv, lin},
    cursor::Cursor,
    solver::{self, Clause, Metrics},
    tree::{Arena, Id, Op, Result, signature},
};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    future::Future,
    pin::Pin,
    rc::Rc,
    task::{Context, Poll, Waker},
    time::{Duration, Instant, SystemTime},
};
#[derive(Clone, Debug)]
pub struct Limits {
    pub mq: usize,
    pub symbols: usize,
    pub polls: usize,
    pub nodes: usize,
    pub word: usize,
    pub height: usize,
    pub rank: usize,
    pub workers: usize,
    pub live_workers: usize,
    pub prefer_retained: bool,
    pub conditional: u8,
    pub transplant: bool,
    pub hybrid: bool,
    pub hybrid_trace: bool,
    pub adaptive_acquisition: bool,
    pub wall: Duration,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            mq: 2000,
            symbols: 512000,
            polls: 200000,
            nodes: 100000,
            word: 256,
            height: 256,
            rank: 32,
            workers: 9,
            live_workers: 9,
            prefer_retained: false,
            conditional: 0,
            transplant: false,
            hybrid: false,
            hybrid_trace: false,
            adaptive_acquisition: false,
            wall: Duration::from_secs(10),
        }
    }
}
#[derive(Default, Debug)]
pub struct Stats {
    pub mq: usize,
    pub symbols: usize,
    pub polls: usize,
    pub observations: usize,
    pub structural: usize,
    pub hits: usize,
    pub generator: usize,
    pub fits: usize,
    pub refinements: usize,
    pub audits: usize,
    pub withdrawals: usize,
    pub phases: usize,
    pub peak_running: usize,
    pub admission_solver_calls: usize,
    pub solver_admissions: usize,
    pub warm_resumes: usize,
    pub kernel_examined: usize,
    pub kernel_rows: usize,
    pub conditional_disables: usize,
    pub branch_mq: [usize; 2],
    pub branch_polls: [usize; 2],
    pub branch_observations: [usize; 2],
    pub kernel_events: Vec<(usize, usize)>,
    pub ceiling_events: Vec<(usize, usize, usize)>,
    pub reserve_events: Vec<(usize, usize, usize)>,
    pub admission_failures: Vec<(usize, Vec<u8>, String)>,
    pub native_refinements: usize,
    pub structural_refinements: usize,
    pub ill_sorted_terms: usize,
    pub guard_blocks: usize,
    pub guard_rows: usize,
    pub guard_checks: usize,
    pub guard_cache_hits: usize,
    pub guard_payload_bytes: usize,
    pub guard_preparation_us: u128,
    pub transfer_us: u128,
    pub transferred_workers: usize,
    pub transferred_rows: usize,
    pub initial_rank_sum: usize,
    pub seed_certificates: usize,
    pub seed_height_failures: usize,
    pub hybrid: HybridStats,
    pub adaptive_init_error: Option<String>,
    pub adaptive_cleanup_error: Option<String>,
}
#[derive(Clone)]
struct Published {
    hyp: Rc<Hyp>,
    revision: usize,
    level: usize,
}
struct Slot {
    branch: usize,
    wm: bool,
    disabled: bool,
    theta: Vec<u8>,
    xs: Vec<Vec<Id>>,
    es: Vec<Vec<Id>>,
    published: Option<Published>,
    mail: Option<(usize, Vec<usize>)>,
    revision: usize,
    stop: Option<String>,
}
struct Runtime<'a> {
    arena: Arena,
    raw: BTreeMap<Vec<usize>, bool>,
    oracle: Box<dyn FnMut(&[usize]) -> bool + 'a>,
    limits: Limits,
    stats: Stats,
    start: Instant,
    civil: SystemTime,
    slots: Vec<Slot>,
    zero: bool,
    positives: Vec<(usize, Vec<usize>)>,
    active_branch: Option<usize>,
}
type Shared<'a> = Rc<RefCell<Runtime<'a>>>;
impl Runtime<'_> {
    fn trace_work(&self) -> String {
        format!(
            r#"{{"mq":{},"symbols":{},"polls":{},"elapsed_us":{},"fits":{},"refinements":{},"audits":{},"generator":{},"search_steps":{},"score_calls":{},"cpu_us":null,"solver_us":null}}"#,
            self.stats.mq,
            self.stats.symbols,
            self.stats.polls,
            self.start.elapsed().as_micros(),
            self.stats.fits,
            self.stats.refinements,
            self.stats.audits,
            self.stats.generator,
            self.stats.hybrid.steps,
            self.stats.hybrid.scores
        )
    }
    fn check(&self) -> Result<()> {
        let elapsed = self.start.elapsed();
        let civil = self.civil.elapsed().map_err(|_| "clock_guard")?;
        if civil.abs_diff(elapsed) > Duration::from_secs(1) {
            return Err("clock_guard".into());
        }
        if elapsed >= self.limits.wall {
            Err("deadline".into())
        } else {
            Ok(())
        }
    }
    fn raw(&mut self, w: &[usize]) -> Result<bool> {
        self.check()?;
        if let Some(&v) = self.raw.get(w) {
            self.stats.hits += 1;
            return Ok(v);
        }
        if w.len() > self.limits.word {
            return Err("word_limit".into());
        }
        if self.stats.mq >= self.limits.mq {
            return Err("mq_limit".into());
        }
        if w.len() > self.limits.symbols.saturating_sub(self.stats.symbols) {
            return Err("symbol_limit".into());
        }
        let v = (self.oracle)(w);
        self.stats.mq += 1;
        self.stats.symbols += w.len();
        self.raw.insert(w.to_vec(), v);
        if let Some(b) = self.active_branch {
            self.stats.branch_mq[b] += 1;
        }
        if v {
            self.zero = false;
            self.positives.push((self.stats.mq, w.to_vec()));
        }
        let work = if self.limits.hybrid_trace {
            self.trace_work()
        } else {
            String::new()
        };
        if v && self.limits.hybrid_trace {
            eprintln!("E\t{{\"event\":\"positive_observed\",\"word\":{w:?},\"work\":{work}}}");
        }
        for (id, s) in self.slots.iter_mut().enumerate() {
            if v && s.branch == 1 && !s.disabled && !kernel::balanced(w, &s.theta) {
                s.disabled = true;
                s.stop = Some("conditional_ineligible".into());
                s.mail = None;
                self.stats.conditional_disables += 1;
                if let Some(p) = s.published.take() {
                    self.stats.withdrawals += 1;
                    if self.limits.hybrid_trace {
                        self.stats.audits += 1;
                        let predicted = p.hyp.accepts(w);
                        let event = if predicted != v {
                            "refutation"
                        } else {
                            "conditional_withdrawal"
                        };
                        eprintln!(
                            "E\t{{\"event\":\"{event}\",\"mq\":{},\"slot\":{id},\"revision\":{},\"predicted\":{predicted},\"actual\":{v},\"word\":{w:?},\"work\":{work}}}",
                            self.stats.mq, p.revision
                        );
                    }
                }
            }
        }
        // Atomic with respect to budget stops and output selection, even late.
        for (id, s) in self.slots.iter_mut().enumerate() {
            if let Some(p) = &s.published {
                self.stats.audits += 1;
                if p.hyp.accepts(w) != v {
                    let rev = p.revision;
                    if self.limits.hybrid_trace {
                        eprintln!(
                            "E\t{{\"event\":\"refutation\",\"mq\":{},\"slot\":{},\"revision\":{},\"predicted\":{},\"actual\":{},\"word\":{:?},\"work\":{work}}}",
                            self.stats.mq, id, rev, !v, v, w
                        );
                    }
                    s.published = None;
                    s.mail = Some((rev, w.to_vec()));
                    self.stats.withdrawals += 1;
                }
            }
        }
        self.check()?;
        Ok(v)
    }
    fn publication_audit(&mut self, h: &Hyp) -> Result<Option<Id>> {
        self.check()?;
        let mut ce = None;
        for (w, &label) in &self.raw {
            self.check()?;
            self.stats.audits += 1;
            if h.accepts(w) != label {
                ce = Some(w.clone());
                break;
            }
        }
        self.check()?;
        if let Some(w) = ce {
            self.arena.encode(&w, &h.roles).map(Some)
        } else {
            Ok(None)
        }
    }
    fn withdraw(&mut self, id: usize) {
        if self.slots[id].published.take().is_some() {
            self.stats.withdrawals += 1;
        }
    }
}
struct Yield(bool);
impl Future for Yield {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            Poll::Ready(())
        } else {
            self.0 = true;
            Poll::Pending
        }
    }
}
async fn tick(rt: &Shared<'_>) -> Result<()> {
    Yield(false).await;
    rt.borrow().check()
}
async fn mq(rt: &Shared<'_>, t: Id) -> Result<bool> {
    tick(rt).await?;
    let mut r = rt.borrow_mut();
    r.stats.observations += 1;
    if let Some(b) = r.active_branch {
        r.stats.branch_observations[b] += 1;
    }
    if r.arena.nodes[t].holes != 0 {
        return Err("BUG:query_hole".into());
    }
    if r.arena.nodes[t].mask & 4 == 0 {
        return Err("BUG:non_output_observation".into());
    }
    let w = r.arena.decode(t, r.limits.word)?;
    r.raw(&w)
}
fn add(rt: &Shared<'_>, op: Op, kids: &[Id]) -> Result<Id> {
    rt.borrow_mut().arena.add(op, kids)
}
fn plug(rt: &Shared<'_>, c: Id, t: Id) -> Result<Id> {
    rt.borrow_mut().arena.plug(c, t)
}
fn total(xs: &[Vec<Id>]) -> usize {
    xs.iter().map(Vec::len).sum()
}
fn initial(alphabet: usize, t: Id) -> Vec<Vec<Id>> {
    let mut v = vec![vec![]; 2 * (alphabet + 1)];
    v[1].push(t);
    v
}
async fn row(rt: &Shared<'_>, t: Id, es: &[Id]) -> Result<u64> {
    let mut v = 0;
    for (j, &e) in es.iter().enumerate() {
        let q = plug(rt, e, t)?;
        if mq(rt, q).await? {
            v |= 1 << j;
        }
    }
    Ok(v)
}
async fn blocks(rt: &Shared<'_>, xs: &[Vec<Id>], es: &[Vec<Id>]) -> Result<Vec<Vec<u64>>> {
    if xs.len() != es.len() {
        return Err("BUG:component_count".into());
    }
    let mut all = vec![];
    for s in 0..xs.len() {
        if xs[s].len() != es[s].len() {
            return Err("BUG:non_square_component".into());
        }
        {
            let r = rt.borrow();
            for &x in &xs[s] {
                let n = &r.arena.nodes[x];
                if n.holes != 0 || n.sort.map(|(t, _)| t) != Some(s) {
                    return Err("BUG:component_representative".into());
                }
            }
            for &e in &es[s] {
                if r.arena.context_sort(e) != Some(s) {
                    return Err("BUG:component_context".into());
                }
            }
        }
        let mut b = vec![];
        for &x in &xs[s] {
            b.push(row(rt, x, &es[s]).await?);
        }
        inv(&b)?;
        all.push(b);
    }
    Ok(all)
}
fn direct_sum(bs: &[Vec<u64>]) -> Result<Vec<u64>> {
    if bs.iter().map(Vec::len).sum::<usize>() > 63 {
        return Err("rank_limit".into());
    }
    let mut offset = 0;
    let mut rows = vec![];
    for b in bs {
        rows.extend(b.iter().map(|r| r << offset));
        offset += b.len();
    }
    inv(&rows)?;
    Ok(rows)
}
async fn fitted_row(
    rt: &Shared<'_>,
    op: Op,
    kids: &[Id],
    es: &[Id],
    inverse: &[u64],
) -> Result<u64> {
    if rt.borrow().arena.operation_type(op, kids).is_none() {
        return Err("BUG:ill_typed_fit".into());
    }
    let t = add(rt, op, kids)?;
    Ok(lin(row(rt, t, es).await?, inverse))
}
async fn fit(
    rt: &Shared<'_>,
    theta: &[u8],
    xs: &[Vec<Id>],
    es: &[Vec<Id>],
    bs: &[Vec<u64>],
    wm: bool,
) -> Result<Hyp> {
    let inverses = bs.iter().map(|b| inv(b)).collect::<Result<Vec<_>>>()?;
    let dims = xs.iter().map(Vec::len).collect::<Vec<_>>();
    let mut rows = BTreeMap::new();
    for op in signature(theta) {
        tick(rt).await?;
        if wm && !crate::engine::tree::wm_op(op) {
            let size = op.input_sorts().iter().map(|&s| dims[s]).product();
            rows.insert(op, vec![0; size]);
            continue;
        }
        let s = op.output_sort().ok_or("BUG:signature_hole")?;
        let mut table = vec![];
        match op.input_sorts().as_slice() {
            [] => table.push(fitted_row(rt, op, &[], &es[s], &inverses[s]).await?),
            [a] => {
                for &x in &xs[*a] {
                    table.push(fitted_row(rt, op, &[x], &es[s], &inverses[s]).await?);
                }
            }
            [a, b] => {
                for &x in &xs[*a] {
                    for &y in &xs[*b] {
                        table.push(fitted_row(rt, op, &[x, y], &es[s], &inverses[s]).await?);
                    }
                }
            }
            _ => unreachable!(),
        }
        rows.insert(op, table);
    }
    rt.borrow_mut().stats.fits += 1;
    Ok(Hyp {
        n: dims.iter().sum(),
        dims,
        roles: theta.to_vec(),
        rows,
        final_: bs[1]
            .iter()
            .enumerate()
            .fold(0, |v, (i, &x)| v | ((x & 1) << i)),
    })
}
fn hvalue(rt: &Shared<'_>, h: &Hyp, t: Id) -> bool {
    h.value(&rt.borrow().arena, t)
}
fn hvector(rt: &Shared<'_>, h: &Hyp, t: Id) -> u64 {
    h.vector(&rt.borrow().arena, t)
}
async fn refine(
    rt: &Shared<'_>,
    h: &Hyp,
    z: Id,
    xs: &mut [Vec<Id>],
    es: &mut [Vec<Id>],
    bs: &[Vec<u64>],
) -> Result<()> {
    let actual = mq(rt, z).await?;
    let predicted = hvalue(rt, h, z);
    if actual == predicted {
        return Err("BUG:non_counterexample".into());
    }
    let native = rt.borrow().arena.nodes[z].mask & 4 != 0;
    if native {
        let r = rt.borrow();
        let w = r.arena.decode(z, r.limits.word)?;
        if h.accepts(&w) != predicted || r.raw.get(&w) != Some(&actual) {
            return Err("BUG:native_discrepancy_replay".into());
        }
    }
    let nodes = rt.borrow().arena.subtrees(z);
    for p in nodes {
        let node = rt.borrow().arena.nodes[p].clone();
        let s = node.coarse.ok_or("BUG:ill_sorted_discrepancy")?;
        let observed = row(rt, p, &es[s]).await?;
        let predicted = lin(hvector(rt, h, p), &bs[s]);
        if observed == predicted {
            continue;
        }
        let ci = (observed ^ predicted).trailing_zeros() as usize;
        let c = es[s][ci];
        let inputs = node.op.input_sorts();
        let (child_sort, new_x, local) = match inputs.as_slice() {
            [a] => (*a, node.kids[0], add(rt, node.op, &[1])?),
            [a, b] => {
                let x = node.kids[0];
                let y = node.kids[1];
                let alpha = hvector(rt, h, x);
                let beta = hvector(rt, h, y);
                let mut vals = vec![];
                for &basis in &xs[*a] {
                    let t = add(rt, node.op, &[basis, y])?;
                    let q = plug(rt, c, t)?;
                    vals.push(mq(rt, q).await?);
                }
                let mid = vals
                    .iter()
                    .enumerate()
                    .fold(false, |v, (i, &x)| v ^ (alpha >> i & 1 != 0 && x));
                if (observed >> ci & 1 != 0) != mid {
                    (*a, x, add(rt, node.op, &[1, y])?)
                } else {
                    let mut found = None;
                    for (i, &basis) in xs[*a].iter().enumerate() {
                        if alpha >> i & 1 == 0 {
                            continue;
                        }
                        let mut v = false;
                        for (j, &by) in xs[*b].iter().enumerate() {
                            if beta >> j & 1 != 0 {
                                let t = add(rt, node.op, &[basis, by])?;
                                let q = plug(rt, c, t)?;
                                v ^= mq(rt, q).await?;
                            }
                        }
                        if vals[i] != v {
                            found = Some((*b, y, add(rt, node.op, &[basis, 1])?));
                            break;
                        }
                    }
                    found.ok_or("BUG:typed_telescoping")?
                }
            }
            _ => return Err("BUG:constant_discrepancy".into()),
        };
        if total(xs) >= rt.borrow().limits.rank.min(63) {
            return Err("rank_limit".into());
        }
        let e = plug(rt, c, local)?;
        if xs[child_sort].contains(&new_x) || es[child_sort].contains(&e) {
            return Err("BUG:duplicate_refinement".into());
        }
        xs[child_sort].push(new_x);
        es[child_sort].push(e);
        blocks(rt, xs, es).await?;
        let mut r = rt.borrow_mut();
        r.stats.refinements += 1;
        if native {
            r.stats.native_refinements += 1;
        } else {
            r.stats.structural_refinements += 1;
        }
        return Ok(());
    }
    Err("BUG:no_refinement".into())
}
fn pending(rt: &Shared<'_>, id: usize, h: &Hyp, revision: usize) -> Result<Option<Id>> {
    let message = rt.borrow_mut().slots[id].mail.take();
    if let Some((rev, w)) = message {
        let mut r = rt.borrow_mut();
        let v = *r.raw.get(&w).ok_or("BUG:uncached_refutation")?;
        if h.accepts(&w) != v {
            let _same_revision = rev == revision;
            return r.arena.encode(&w, &h.roles).map(Some);
        }
    }
    Ok(None)
}
async fn worker(rt: Shared<'_>, id: usize, ceiling: usize) -> Result<Clause> {
    let (theta, mut xs, mut es, wm) = {
        let r = rt.borrow();
        let s = &r.slots[id];
        (s.theta.clone(), s.xs.clone(), s.es.clone(), s.wm)
    };
    loop {
        if rt.borrow().slots[id].disabled {
            return Err("conditional_ineligible".into());
        }
        let bs = blocks(&rt, &xs, &es).await?;
        {
            let mut r = rt.borrow_mut();
            r.slots[id].xs = xs.clone();
            r.slots[id].es = es.clone();
        }
        if total(&xs) > ceiling {
            let roots = xs
                .iter()
                .flatten()
                .chain(es.iter().flatten())
                .copied()
                .collect::<Vec<_>>();
            let support = rt.borrow().arena.support(&roots);
            if support.iter().any(|&(a, role)| theta.get(a) != Some(&role)) {
                return Err("BUG:prefix_support_validation".into());
            }
            return Ok(Clause {
                order: total(&xs),
                support,
                basis: direct_sum(&bs)?,
                roots,
                components: xs
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| !v.is_empty())
                    .map(|(s, v)| (s, v.len()))
                    .collect(),
            });
        }
        let h = fit(&rt, &theta, &xs, &es, &bs, wm).await?;
        let mut ce = None;
        'basis: for s in 0..xs.len() {
            for (i, &x) in xs[s].iter().enumerate() {
                for (j, &e) in es[s].iter().enumerate() {
                    tick(&rt).await?;
                    let q = plug(&rt, e, x)?;
                    if hvalue(&rt, &h, q) != (bs[s][i] >> j & 1 != 0) {
                        ce = Some(q);
                        break 'basis;
                    }
                }
            }
        }
        if ce.is_none() {
            ce = rt.borrow_mut().publication_audit(&h)?;
        }
        if rt.borrow().slots[id].disabled {
            return Err("conditional_ineligible".into());
        }
        if ce.is_none() {
            let revision = {
                let mut r = rt.borrow_mut();
                let s = &mut r.slots[id];
                s.revision += 1;
                s.mail = None;
                let rev = s.revision;
                s.published = Some(Published {
                    hyp: Rc::new(h.clone()),
                    revision: rev,
                    level: 0,
                });
                if r.limits.hybrid_trace {
                    eprintln!(
                        "E\t{{\"event\":\"publication\",\"slot\":{id},\"revision\":{rev},\"rank\":{},\"roles\":{:?},\"work\":{}}}",
                        h.n,
                        h.roles,
                        r.trace_work()
                    );
                }
                rev
            };
            let mut level = 1;
            'search: loop {
                let mut cursor = Cursor::new(&core_signature(&theta, wm), level, &xs)?;
                loop {
                    tick(&rt).await?;
                    if let Some(z) = pending(&rt, id, &h, revision)? {
                        ce = Some(z);
                        break 'search;
                    }
                    let item = {
                        let mut r = rt.borrow_mut();
                        r.stats.generator += 1;
                        cursor.step(&mut r.arena)?
                    };
                    match item {
                        None => break,
                        Some(None) => continue,
                        Some(Some(t)) => {
                            let sort = rt.borrow().arena.nodes[t].coarse;
                            let s = sort.ok_or("BUG:ill_typed_cursor")?;
                            for &e in &es[s] {
                                let q = plug(&rt, e, t)?;
                                let v = mq(&rt, q).await?;
                                if v != hvalue(&rt, &h, q) {
                                    ce = Some(q);
                                    break 'search;
                                }
                            }
                        }
                    }
                }
                {
                    let mut r = rt.borrow_mut();
                    if let Some(p) = &mut r.slots[id].published
                        && p.revision == revision
                    {
                        p.level = level;
                    }
                }
                level += 1;
            }
        }
        rt.borrow_mut().withdraw(id);
        refine(&rt, &h, ce.ok_or("BUG:missing_ce")?, &mut xs, &mut es, &bs).await?;
    }
}
pub struct Outcome {
    pub acquisition: Option<AdaptiveSource>,
    pub hyp: Option<Hyp>,
    pub level: usize,
    pub stop: String,
    pub stats: Stats,
    pub solver: Metrics,
    pub raw: BTreeMap<Vec<usize>, bool>,
    pub positives: Vec<(usize, Vec<usize>)>,
    pub elapsed_us: u128,
    pub nodes: usize,
    pub clauses: Vec<Clause>,
    pub certificate_nodes: Vec<(Id, Op, Vec<Id>)>,
    pub slot_summary: Vec<(Vec<u8>, usize, Option<String>)>,
    pub slot_dimensions: Vec<Vec<usize>>,
    pub slot_branches: Vec<usize>,
    pub slot_wm: Vec<bool>,
    pub branch_summary: Vec<(usize, Option<String>)>,
    pub wm_certificates: Vec<bool>,
}
fn advance_word(w: &mut Vec<usize>, a: usize) -> bool {
    if a == 0 {
        return false;
    }
    for x in w.iter_mut().rev() {
        *x += 1;
        if *x < a {
            return true;
        }
        *x = 0;
    }
    w.insert(0, 0);
    true
}
mod hybrid;
// Included in learner.rs; all actual labels go through the original raw path.
#[derive(Default, Debug)]
pub struct HybridStats {
    pub steps: usize,
    pub generated: usize,
    pub cache_skips: usize,
    pub queue_skips: usize,
    pub length_skips: usize,
    pub copied_symbols: usize,
    pub peak_bytes: usize,
    pub bank_words: usize,
    pub fragments: usize,
    pub scores: usize,
    pub committee_scans: usize,
    pub model_rows_scanned: usize,
    pub committee_memory_skips: usize,
    pub score_us: u128,
    pub total_us: u128,
    pub mq: [usize; 5],
    pub positives: [usize; 5],
    pub refutations: [usize; 5],
    pub stop: Option<&'static str>,
}
impl HybridStats {
    pub fn json(&self) -> String {
        format!(
            r#"{{"steps":{},"generated":{},"cache_skips":{},"queue_skips":{},"length_skips":{},"copied_symbols":{},"peak_bytes":{},"bank_words":{},"fragments":{},"scores":{},"committee_scans":{},"model_rows_scanned":{},"committee_memory_skips":{},"score_us":{},"total_us":{},"source_mq":{:?},"source_positives":{:?},"source_withdrawals":{:?},"stop":{}}}"#,
            self.steps,
            self.generated,
            self.cache_skips,
            self.queue_skips,
            self.length_skips,
            self.copied_symbols,
            self.peak_bytes,
            self.bank_words,
            self.fragments,
            self.scores,
            self.committee_scans,
            self.model_rows_scanned,
            self.committee_memory_skips,
            self.score_us,
            self.total_us,
            self.mq,
            self.positives,
            self.refutations,
            self.stop
                .map(|s| format!("\"{s}\""))
                .unwrap_or("null".into())
        )
    }
}
struct QueueEntry {
    proposal: hybrid::Proposal,
    yes: usize,
}
struct HybridSearch {
    producer: hybrid::Producer,
    window: Vec<QueueEntry>,
    committee: Vec<(usize, usize, Rc<Hyp>)>,
    width: usize,
    queue_bytes: usize,
    cap: usize,
    model_bytes: usize,
    scoring: bool,
    ready: bool,
    score_word: usize,
    score_h: usize,
    split: bool,
    slot_cursor: usize,
}
impl HybridSearch {
    fn new(alphabet: usize, seed: &[usize], rt: &Shared<'_>) -> Self {
        let r = rt.borrow();
        let l = &r.limits;
        let width = l.live_workers;
        let cap = l.nodes.saturating_mul(std::mem::size_of::<usize>());
        let requested = width.saturating_mul(256usize.saturating_add(l.word.saturating_mul(8)));
        let queue_bytes = if requested <= cap { requested } else { 0 };
        let available = if requested <= cap {
            cap - queue_bytes
        } else {
            0
        };
        Self {
            producer: hybrid::Producer::new(alphabet, l.word, available, seed),
            window: vec![],
            committee: vec![],
            width,
            queue_bytes,
            cap,
            model_bytes: 0,
            scoring: false,
            ready: false,
            score_word: 0,
            score_h: 0,
            split: false,
            slot_cursor: 0,
        }
    }
    fn poll(&mut self, rt: &Shared<'_>) -> Result<()> {
        let begin = Instant::now();
        let answer = self.step(rt);
        let c = &self.producer.counts;
        let mut r = rt.borrow_mut();
        let s = &mut r.stats.hybrid;
        s.steps += 1;
        s.generated = c.generated;
        s.length_skips = c.length_skips;
        s.copied_symbols = c.copied_symbols;
        s.peak_bytes = s.peak_bytes.max(
            c.bytes
                .saturating_add(self.queue_bytes)
                .saturating_add(self.model_bytes),
        );
        s.bank_words = c.bank_words;
        s.fragments = c.fragments;
        s.stop = self.producer.stopped;
        s.total_us += begin.elapsed().as_micros();
        answer
    }
    fn snapshot(&mut self, rt: &Shared<'_>) {
        self.committee.clear();
        self.model_bytes = 0;
        let mut r = rt.borrow_mut();
        let n = r.slots.len();
        if n > 0 {
            for offset in 0..n {
                let id = (self.slot_cursor + offset) % n;
                r.stats.hybrid.committee_scans += 1;
                let slot = &r.slots[id];
                let p = if slot.disabled {
                    None
                } else {
                    slot.published.clone()
                };
                if let Some(p) = p {
                    // Charge the full retained model even while core also owns it:
                    // a subsequent withdrawal must not make retention unaccounted.
                    let h = &p.hyp;
                    let mut bytes = 256usize
                        .saturating_add(h.roles.capacity())
                        .saturating_add(h.dims.capacity().saturating_mul(8));
                    for table in h.rows.values() {
                        bytes = bytes.saturating_add(128 + table.capacity().saturating_mul(8));
                    }
                    r.stats.hybrid.model_rows_scanned += h.rows.len();
                    let used = self
                        .producer
                        .counts
                        .bytes
                        .saturating_add(self.queue_bytes)
                        .saturating_add(self.model_bytes);
                    if bytes <= self.cap.saturating_sub(used) {
                        self.model_bytes += bytes;
                        self.committee.push((id, p.revision, p.hyp));
                        if self.committee.len() == self.width {
                            break;
                        }
                    } else {
                        r.stats.hybrid.committee_memory_skips += 1;
                    }
                }
            }
            self.slot_cursor = (self
                .committee
                .last()
                .map(|x| x.0)
                .unwrap_or(self.slot_cursor)
                + 1)
                % n;
        }
        self.score_word = 0;
        self.score_h = 0;
        self.scoring = self.committee.len() >= 2;
        self.ready = !self.scoring;
    }
    fn step(&mut self, rt: &Shared<'_>) -> Result<()> {
        rt.borrow().check()?;
        if self.scoring {
            let e = &mut self.window[self.score_word];
            let (id, rev, h) = &self.committee[self.score_h];
            let start = Instant::now();
            let predicted = h.accepts(&e.proposal.word);
            e.yes += usize::from(predicted);
            let mut r = rt.borrow_mut();
            r.stats.hybrid.scores += 1;
            r.stats.hybrid.score_us += start.elapsed().as_micros();
            if r.limits.hybrid_trace {
                eprintln!(
                    "E\t{{\"event\":\"score\",\"slot\":{id},\"revision\":{rev},\"word\":{:?},\"predicted\":{predicted},\"work\":{}}}",
                    e.proposal.word,
                    r.trace_work()
                );
            }
            self.score_h += 1;
            if self.score_h == self.committee.len() {
                self.score_h = 0;
                self.score_word += 1;
            }
            if self.score_word == self.window.len() {
                self.scoring = false;
                self.ready = true;
            }
            return r.check();
        }
        if self.ready {
            let mut chosen = 0;
            let m = self.committee.len();
            if self.split {
                for i in 1..self.window.len() {
                    let score = |e: &QueueEntry| e.yes.min(m - e.yes);
                    if score(&self.window[i]) > score(&self.window[chosen]) {
                        chosen = i;
                    }
                }
            }
            self.split = !self.split;
            let e = self.window.remove(chosen);
            let q = e.proposal;
            let mut r = rt.borrow_mut();
            let cached = r.raw.contains_key(&q.word);
            let before = r.stats.mq;
            let withdrawn = r.stats.withdrawals;
            let answer = r.raw(&q.word);
            let actual = r.raw.get(&q.word).copied();
            let count = r.stats.mq - before;
            r.stats.hybrid.mq[q.source] += count;
            r.stats.hybrid.positives[q.source] += usize::from(actual == Some(true)) * count;
            r.stats.hybrid.refutations[q.source] += r.stats.withdrawals - withdrawn;
            if r.limits.hybrid_trace {
                eprintln!(
                    "E\t{{\"event\":\"dispatch\",\"source\":{},\"group\":{},\"ids\":{:?},\"word\":{:?},\"cached\":{cached},\"mq_before\":{before},\"mq_after\":{},\"actual\":{},\"work\":{}}}",
                    q.source,
                    q.group,
                    q.ids,
                    q.word,
                    r.stats.mq,
                    actual.map(|v| v.to_string()).unwrap_or("null".into()),
                    r.trace_work()
                );
            }
            if self.window.is_empty() {
                self.ready = false;
                self.committee.clear();
                self.model_bytes = 0;
            }
            answer?;
            return Ok(());
        }
        if self.producer.stopped.is_some() {
            if !self.window.is_empty() {
                self.snapshot(rt);
            }
            return Ok(());
        }
        if !self.producer.ingesting() {
            let r = rt.borrow();
            if let Some((mq, w)) = r.positives.get(self.producer.observed)
                && self.producer.begin_positive(w)
                && r.limits.hybrid_trace
            {
                eprintln!(
                    "E\t{{\"event\":\"positive_bank\",\"mq\":{mq},\"id\":{},\"word\":{w:?},\"work\":{}}}",
                    self.producer.observed - 1,
                    r.trace_work()
                );
            }
        }
        if let Some(q) = self.producer.step() {
            let mut r = rt.borrow_mut();
            if r.raw.contains_key(&q.word) {
                r.stats.hybrid.cache_skips += 1;
            } else if self.window.iter().any(|e| e.proposal.word == q.word) {
                r.stats.hybrid.queue_skips += 1;
            } else {
                self.window.push(QueueEntry {
                    proposal: q,
                    yes: 0,
                });
            }
        }
        if self.window.len() == self.width {
            self.snapshot(rt);
        }
        rt.borrow().check()
    }
}

mod adapter;
pub use adapter::AdaptiveSource;
fn conditional_reserve(nullity: usize, live: usize) -> usize {
    (0..nullity)
        .fold(1usize, |n, _| n.saturating_mul(3).min(5))
        .min(5)
        .min(live.saturating_sub(1))
}
// Included in learner.rs: shares the audited raw cache and fixed-theta core.
fn core_signature(theta: &[u8], wm: bool) -> Vec<Op> {
    signature(theta)
        .into_iter()
        .filter(|op| !wm || crate::engine::tree::wm_op(*op))
        .collect()
}
fn wm_certificate(arena: &Arena, c: &Clause) -> bool {
    c.roots.iter().all(|&t| {
        arena
            .subtrees(t)
            .iter()
            .all(|&i| crate::engine::tree::wm_op(arena.nodes[i].op))
    })
}
fn charge(rt: &Shared<'_>) -> Result<()> {
    let mut r = rt.borrow_mut();
    r.check()?;
    if r.stats.polls >= r.limits.polls {
        return Err("poll_limit".into());
    }
    r.stats.polls += 1;
    Ok(())
}
struct Branch {
    d: usize,
    cap: usize,
    live: usize,
    visited: BTreeSet<Vec<u8>>,
    exhausted: bool,
    admission: Option<KernelCursor>,
    full: Option<KernelCursor>,
    stopped: Option<String>,
}
impl Branch {
    fn new(cap: usize, live: usize, k: Option<&Kernel>) -> Self {
        Self {
            d: 1,
            cap,
            live,
            visited: BTreeSet::new(),
            exhausted: false,
            admission: k.map(KernelCursor::new),
            full: None,
            stopped: None,
        }
    }
    fn reset_scans(&mut self, k: Option<&Kernel>) {
        self.admission = k.map(KernelCursor::new);
        self.full = None;
        self.exhausted = false;
    }
    fn advance(&mut self, cap: usize, k: Option<&Kernel>) -> bool {
        self.d = self.d.saturating_mul(2);
        if self.d > cap {
            self.stopped = Some("ceiling_limit".into());
            return false;
        }
        self.visited.clear();
        self.reset_scans(k);
        true
    }
}
fn allowed(rt: &Runtime<'_>, theta: &[u8], branch: usize) -> bool {
    branch == 0 || rt.positives.iter().all(|(_, w)| kernel::balanced(w, theta))
}
fn retained_slot(
    rt: &Runtime<'_>,
    branch: usize,
    b: &Branch,
    bank: &crate::engine::guards::Database,
) -> Option<usize> {
    rt.slots
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.branch == branch
                && !s.disabled
                && !b.visited.contains(&s.theta)
                && allowed(rt, &s.theta, branch)
                && !bank.excludes(&s.theta, b.d, branch == 1 && rt.limits.conditional == 2)
        })
        .min_by_key(|(id, s)| (std::cmp::Reverse(total(&s.xs)), *id))
        .map(|(id, _)| id)
}

pub fn learn<'a>(
    alphabet: usize,
    oracle: impl FnMut(&[usize]) -> bool + 'a,
    limits: Limits,
    z3: &str,
    sequential: bool,
) -> Outcome {
    assert!(
        limits.nodes >= 2
            && limits.height > 0
            && limits.rank > 0
            && limits.rank <= 63
            && limits.live_workers > 0
            && limits.conditional <= 2
    );
    assert!(
        !limits.adaptive_acquisition || !limits.hybrid,
        "A-only arm excludes old hybrid"
    );
    let mode = limits.conditional;
    let dual = mode > 0 && limits.workers >= 2 && limits.live_workers >= 2 && !sequential;
    let rt = Rc::new(RefCell::new(Runtime {
        arena: Arena::new(limits.nodes, limits.height),
        raw: BTreeMap::new(),
        oracle: Box::new(oracle),
        limits,
        stats: Stats::default(),
        start: Instant::now(),
        civil: SystemTime::now(),
        slots: vec![],
        zero: true,
        positives: vec![],
        active_branch: None,
    }));
    let mut solver = Metrics::default();
    let mut clauses = vec![];
    let mut wm_certificates = vec![];
    let mut bank = crate::engine::guards::Database::new(alphabet);
    let mut stop = String::new();
    let mut positive = None;
    let mut w = vec![];
    let mut fatal = false;
    loop {
        if let Err(e) = charge(&rt) {
            fatal = e == "clock_guard";
            stop = e;
            break;
        }
        match rt.borrow_mut().raw(&w) {
            Ok(true) => {
                positive = Some(w.clone());
                break;
            }
            Ok(false) => (),
            Err(e) => {
                fatal = e == "clock_guard";
                stop = e;
                break;
            }
        }
        if !advance_word(&mut w, alphabet) {
            stop = "finite_empty_alphabet".into();
            break;
        }
    }
    // No state/cache import: A sees only this cold Runtime actual-positive prefix.
    let mut acquisition = if rt.borrow().limits.adaptive_acquisition {
        match AdaptiveSource::new(alphabet, &rt) {
            Ok(s) => Some(s),
            Err(e) => {
                rt.borrow_mut().stats.adaptive_init_error = Some(e);
                None
            }
        }
    } else {
        None
    };
    let mut branches = vec![];
    if alphabet == 0 && positive.is_some() {
        if rt.borrow().limits.rank < 2 {
            stop = "rank_limit".into();
        } else {
            let h = Hyp {
                n: 2,
                roles: vec![],
                dims: vec![1, 1],
                rows: [(Op::E(0), vec![1]), (Op::U(0), vec![1])]
                    .into_iter()
                    .collect(),
                final_: 1,
            };
            let x = rt.borrow_mut().arena.encode(&[], &[]);
            match x {
                Ok(x) => {
                    let context = rt.borrow_mut().arena.add(Op::U(0), &[1]);
                    match context {
                        Ok(e) => rt.borrow_mut().slots.push(Slot {
                            branch: 0,
                            wm: false,
                            disabled: false,
                            theta: vec![],
                            xs: vec![vec![0], vec![x]],
                            es: vec![vec![e], vec![1]],
                            published: Some(Published {
                                hyp: Rc::new(h),
                                revision: 1,
                                level: 0,
                            }),
                            mail: None,
                            revision: 1,
                            stop: None,
                        }),
                        Err(e) => stop = e,
                    }
                }
                Err(e) => stop = e,
            }
            if stop.is_empty() {
                stop = "finite_empty_alphabet".into();
            }
        }
        positive = None;
    }
    if let Some(seed) = positive.as_ref() {
        let created = {
            let mut r = rt.borrow_mut();
            crate::engine::guards::seed_clause(&mut r.arena, alphabet, seed)
        };
        let created = created.and_then(|c| {
            let r = rt.borrow();
            bank.add(&r.arena, &c, &r.raw, r.limits.word)?;
            Ok(c)
        });
        match created {
            Ok(c) => {
                bank.seed_certificates = 1;
                wm_certificates.push(true);
                clauses.push(c);
            }
            // This particular all-Inner source encoding may exceed a local
            // height cap even when a different role encoding fits. Record the
            // unavailable optimization and let ordinary admission continue;
            // no seed bound is asserted without its checked certificate.
            Err(e) if e == "height_limit" => rt.borrow_mut().stats.seed_height_failures += 1,
            Err(e) => {
                fatal = e.starts_with("BUG");
                stop = e;
                positive = None;
            }
        }
    }
    if let Some(seed) = positive {
        type Task<'b> = Pin<Box<dyn Future<Output = Result<Clause>> + 'b>>;
        let mut tasks: Vec<Option<Task<'a>>> = vec![];
        let mut kernel = if dual {
            Kernel::new(alphabet).ok()
        } else {
            None
        };
        {
            let r = rt.borrow();
            let l = &r.limits;
            if dual {
                branches.push(Branch::new(l.workers / 2, l.live_workers / 2, None));
                branches.push(Branch::new(
                    l.workers - l.workers / 2,
                    l.live_workers - l.live_workers / 2,
                    kernel.as_ref(),
                ));
                if kernel.is_none() {
                    branches[1].stopped = Some("kernel_alphabet_limit".into());
                }
            } else {
                branches.push(Branch::new(
                    l.workers,
                    if sequential { 1 } else { l.live_workers },
                    None,
                ));
            }
        }
        {
            let mut r = rt.borrow_mut();
            r.stats.phases = branches.len();
            for b in 0..branches.len() {
                let q = r.stats.mq;
                r.stats.ceiling_events.push((q, b, 1));
            }
        }
        let mut search = if rt.borrow().limits.hybrid {
            Some(HybridSearch::new(alphabet, &seed, &rt))
        } else {
            None
        };
        let mut processed = 0usize;
        let wake = Waker::noop();
        let mut cx = Context::from_waker(wake);
        'run: loop {
            macro_rules! paid {
                () => {
                    if let Err(e) = charge(&rt) {
                        fatal = e == "clock_guard";
                        stop = e;
                        break 'run;
                    }
                };
            }
            if let Err(e) = rt.borrow().check() {
                fatal = e == "clock_guard";
                stop = e;
                break;
            }
            if let Some(source) = &mut acquisition {
                paid!();
                if let Err(e) = source.round(&rt) {
                    fatal = e == "clock_guard" || e.starts_with("BUG");
                    stop = e;
                    break 'run;
                }
            }
            if let Some(search) = &mut search {
                paid!();
                if let Err(e) = search.poll(&rt) {
                    fatal = e == "clock_guard" || e.starts_with("BUG");
                    stop = e;
                    break 'run;
                }
            }
            // No branch can turn a new positive into a global role exclusion.
            if dual && branches[1].stopped.is_none() {
                while processed < rt.borrow().positives.len() {
                    paid!();
                    let (q, w) = rt.borrow().positives[processed].clone();
                    processed += 1;
                    match kernel.as_mut().unwrap().add(&w) {
                        Ok(changed) => {
                            let mut r = rt.borrow_mut();
                            r.stats.kernel_rows += 1;
                            r.stats
                                .kernel_events
                                .push((q, kernel.as_ref().unwrap().rank()));
                            if changed {
                                branches[1].reset_scans(kernel.as_ref());
                            }
                        }
                        Err(e) => {
                            if e != "kernel_arithmetic_limit" {
                                fatal = true;
                                stop = e;
                                break 'run;
                            }
                            branches[1].stopped = Some(e.clone());
                            kernel = None;
                            let mut r = rt.borrow_mut();
                            for id in 0..r.slots.len() {
                                if r.slots[id].branch == 1 {
                                    r.withdraw(id);
                                    r.slots[id].disabled = true;
                                    r.slots[id].stop = Some(e.clone());
                                    tasks[id] = None;
                                }
                            }
                            break;
                        }
                    }
                }
            }
            for id in 0..tasks.len() {
                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                }
            }
            if dual {
                let no_future = !tasks
                    .iter()
                    .enumerate()
                    .any(|(id, t)| t.is_some() && rt.borrow().slots[id].branch == 1);
                let all = rt.borrow().limits.live_workers;
                let b = if branches[1].stopped.is_some() && no_future {
                    0
                } else {
                    let nu = alphabet - kernel.as_ref().map(Kernel::rank).unwrap_or(0);
                    conditional_reserve(nu, all)
                };
                if branches[1].live != b {
                    let mut r = rt.borrow_mut();
                    let q = r.stats.mq;
                    r.stats.reserve_events.push((q, all - b, b));
                }
                branches[1].live = b;
                branches[0].live = all - b;
            }
            // One admission step per branch, followed by a fair poll of each live task.
            for branch in 0..branches.len() {
                if branches[branch].stopped.is_some() {
                    continue;
                }
                let live = tasks
                    .iter()
                    .enumerate()
                    .filter(|(i, t)| t.is_some() && rt.borrow().slots[*i].branch == branch)
                    .count();
                if live >= branches[branch].live || branches[branch].exhausted {
                    continue;
                }
                let count = rt
                    .borrow()
                    .slots
                    .iter()
                    .filter(|s| s.branch == branch)
                    .count();
                let capacity = count < branches[branch].cap;
                let retained = retained_slot(&rt.borrow(), branch, &branches[branch], &bank);
                if retained.is_none() && !capacity {
                    branches[branch].exhausted = true;
                    continue;
                }
                paid!();
                let theta = if let Some(id) = retained {
                    Some(rt.borrow().slots[id].theta.clone())
                } else if branch == 0 {
                    rt.borrow_mut().stats.admission_solver_calls += 1;
                    let visits = branches[branch].visited.iter().cloned().collect::<Vec<_>>();
                    match solver::solve(
                        alphabet,
                        &bank,
                        branches[branch].d,
                        &visits,
                        z3,
                        &mut solver,
                    ) {
                        Ok(None) => {
                            branches[branch].exhausted = true;
                            None
                        }
                        Ok(Some(t)) => Some(t),
                        Err(e) => {
                            if matches!(e.as_str(), "solver_unknown" | "solver_watchdog") {
                                branches[branch].stopped = Some(e);
                                continue;
                            }
                            fatal = true;
                            stop = e;
                            break 'run;
                        }
                    }
                } else {
                    rt.borrow_mut().stats.kernel_examined += 1;
                    match branches[branch]
                        .admission
                        .as_mut()
                        .unwrap()
                        .step(kernel.as_ref().unwrap())
                    {
                        Ok(None) => {
                            branches[branch].exhausted = true;
                            None
                        }
                        Ok(Some(t)) => t,
                        Err(e) => {
                            if e != "kernel_arithmetic_limit" {
                                fatal = true;
                                stop = e;
                                break 'run;
                            }
                            branches[branch].stopped = Some(e.clone());
                            kernel = None;
                            let mut r = rt.borrow_mut();
                            for id in 0..r.slots.len() {
                                if r.slots[id].branch == 1 {
                                    r.withdraw(id);
                                    r.slots[id].disabled = true;
                                    r.slots[id].stop = Some(e.clone());
                                    tasks[id] = None;
                                }
                            }
                            continue;
                        }
                    }
                };
                if let Some(theta) = theta {
                    if branches[branch].visited.contains(&theta)
                        || !allowed(&rt.borrow(), &theta, branch)
                        || bank.excludes(&theta, branches[branch].d, branch == 1 && mode == 2)
                    {
                        if branch == 0 {
                            fatal = true;
                            stop = "BUG:solver_model_validation".into();
                            break 'run;
                        }
                        continue;
                    }
                    let existing = rt
                        .borrow()
                        .slots
                        .iter()
                        .position(|s| s.branch == branch && s.theta == theta);
                    let id = if let Some(id) = existing {
                        id
                    } else {
                        if !capacity {
                            fatal = true;
                            stop = "BUG:admission_capacity".into();
                            break 'run;
                        }
                        let encoded = rt.borrow_mut().arena.encode(&seed, &theta);
                        let x = match encoded {
                            Ok(x) => x,
                            Err(e) => {
                                if matches!(e.as_str(), "height_limit" | "word_limit") {
                                    branches[branch].visited.insert(theta.clone());
                                    rt.borrow_mut()
                                        .stats
                                        .admission_failures
                                        .push((branch, theta, e));
                                    continue;
                                }
                                fatal = e.starts_with("BUG");
                                stop = e;
                                break 'run;
                            }
                        };
                        let bases = {
                            let mut r = rt.borrow_mut();
                            let begin = Instant::now();
                            let answer = if r.limits.transplant {
                                let Runtime {
                                    arena, raw, limits, ..
                                } = &mut *r;
                                bank.initialize(
                                    arena,
                                    &theta,
                                    branch == 1 && mode == 2,
                                    &seed,
                                    branches[branch].d,
                                    limits.word,
                                    raw,
                                )
                            } else {
                                Ok((initial(alphabet, x), initial(alphabet, 1), 0))
                            };
                            r.stats.transfer_us += begin.elapsed().as_micros();
                            answer
                        };
                        let (xs, es, reused) = match bases {
                            Ok(v) => v,
                            Err(e) => {
                                if matches!(e.as_str(), "height_limit" | "word_limit") {
                                    branches[branch].visited.insert(theta.clone());
                                    rt.borrow_mut()
                                        .stats
                                        .admission_failures
                                        .push((branch, theta, e));
                                    continue;
                                }
                                fatal = e.starts_with("BUG");
                                stop = e;
                                break 'run;
                            }
                        };
                        let mut r = rt.borrow_mut();
                        if let Err(e) = r.check() {
                            fatal = e == "clock_guard";
                            stop = e;
                            break 'run;
                        }
                        r.stats.initial_rank_sum += total(&xs);
                        if reused > 0 {
                            r.stats.transferred_workers += 1;
                            r.stats.transferred_rows += reused;
                        }
                        let id = r.slots.len();
                        r.slots.push(Slot {
                            branch,
                            wm: branch == 1 && mode == 2,
                            disabled: false,
                            theta: theta.clone(),
                            xs,
                            es,
                            published: None,
                            mail: None,
                            revision: 0,
                            stop: None,
                        });
                        tasks.push(None);
                        id
                    };
                    branches[branch].visited.insert(theta);
                    rt.borrow_mut().slots[id].stop = None;
                    tasks[id] = Some(Box::pin(worker(rt.clone(), id, branches[branch].d)));
                    let live = tasks.iter().filter(|t| t.is_some()).count();
                    let mut r = rt.borrow_mut();
                    r.stats.peak_running = r.stats.peak_running.max(live);
                    if retained.is_some() {
                        r.stats.warm_resumes += 1;
                    } else if branch == 0 {
                        r.stats.solver_admissions += 1;
                    }
                }
            }
            for id in 0..tasks.len() {
                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                }
                if tasks[id].is_none() {
                    continue;
                }
                paid!();
                let branch = rt.borrow().slots[id].branch;
                {
                    let mut r = rt.borrow_mut();
                    r.active_branch = Some(branch);
                    r.stats.branch_polls[branch] += 1;
                }
                let result = tasks[id].as_mut().unwrap().as_mut().poll(&mut cx);
                rt.borrow_mut().active_branch = None;
                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                    continue;
                }
                if let Poll::Ready(result) = result {
                    tasks[id] = None;
                    match result {
                        Ok(c) => {
                            if inv(&c.basis).is_err() {
                                fatal = true;
                                stop = "BUG:invalid_rank_certificate".into();
                                break 'run;
                            }
                            let wm = wm_certificate(&rt.borrow().arena, &c);
                            let added = {
                                let r = rt.borrow();
                                bank.add(&r.arena, &c, &r.raw, r.limits.word)
                            };
                            if let Err(e) = added {
                                fatal = e.starts_with("BUG");
                                stop = e;
                                break 'run;
                            }
                            wm_certificates.push(wm);
                            clauses.push(c);
                            let mut r = rt.borrow_mut();
                            for j in 0..r.slots.len() {
                                if r.slots[j].disabled {
                                    continue;
                                }
                                let b = r.slots[j].branch;
                                if bank.excludes(
                                    &r.slots[j].theta,
                                    branches[b].d,
                                    b == 1 && mode == 2,
                                ) {
                                    r.withdraw(j);
                                    r.slots[j].stop = Some("rank_clause".into());
                                    tasks[j] = None;
                                }
                            }
                        }
                        Err(e) => {
                            let global = matches!(
                                e.as_str(),
                                "mq_limit" | "symbol_limit" | "deadline" | "arena_limit"
                            );
                            let local = matches!(
                                e.as_str(),
                                "word_limit"
                                    | "height_limit"
                                    | "rank_limit"
                                    | "slp_level_limit"
                                    | "slp_size_overflow"
                                    | "conditional_ineligible"
                            );
                            rt.borrow_mut().slots[id].stop = Some(e.clone());
                            if global || !local {
                                fatal = !global;
                                stop = e;
                                break 'run;
                            }
                        }
                    }
                }
            }
            for branch in 0..branches.len() {
                if branches[branch].stopped.is_some() {
                    continue;
                }
                if tasks
                    .iter()
                    .enumerate()
                    .any(|(id, t)| t.is_some() && rt.borrow().slots[id].branch == branch)
                {
                    continue;
                }
                // Do not confuse a slow one-vector admission cursor with exhaustion.
                if !branches[branch].exhausted {
                    continue;
                }
                paid!();
                let feasible = if branch == 0 {
                    match solver::solve(alphabet, &bank, branches[branch].d, &[], z3, &mut solver) {
                        Ok(t) => Some(t.is_some()),
                        Err(e) => {
                            if matches!(e.as_str(), "solver_unknown" | "solver_watchdog") {
                                branches[branch].stopped = Some(e);
                                continue;
                            }
                            fatal = true;
                            stop = e;
                            break 'run;
                        }
                    }
                } else {
                    if branches[branch].full.is_none() {
                        branches[branch].full = Some(KernelCursor::new(kernel.as_ref().unwrap()));
                    }
                    rt.borrow_mut().stats.kernel_examined += 1;
                    match branches[branch]
                        .full
                        .as_mut()
                        .unwrap()
                        .step(kernel.as_ref().unwrap())
                    {
                        Ok(None) => Some(false),
                        Ok(Some(Some(t))) => {
                            if allowed(&rt.borrow(), &t, 1)
                                && !bank.excludes(&t, branches[branch].d, branch == 1 && mode == 2)
                            {
                                Some(true)
                            } else {
                                None
                            }
                        }
                        Ok(Some(None)) => None,
                        Err(e) => {
                            if e != "kernel_arithmetic_limit" {
                                fatal = true;
                                stop = e;
                                break 'run;
                            }
                            branches[branch].stopped = Some(e.clone());
                            kernel = None;
                            let mut r = rt.borrow_mut();
                            for id in 0..r.slots.len() {
                                if r.slots[id].branch == 1 {
                                    r.withdraw(id);
                                    r.slots[id].disabled = true;
                                    r.slots[id].stop = Some(e.clone());
                                    tasks[id] = None;
                                }
                            }
                            continue;
                        }
                    }
                };
                match feasible {
                    None => (),
                    Some(true) => branches[branch].stopped = Some("worker_resources".into()),
                    Some(false) => {
                        if !branches[branch].advance(
                            rt.borrow().limits.rank,
                            if branch == 1 { kernel.as_ref() } else { None },
                        ) {
                            continue;
                        }
                        let mut r = rt.borrow_mut();
                        r.stats.phases += 1;
                        let q = r.stats.mq;
                        r.stats.ceiling_events.push((q, branch, branches[branch].d));
                    }
                }
            }
            if branches.iter().all(|b| b.stopped.is_some()) {
                stop = if branches.len() == 1 {
                    branches[0].stopped.clone().unwrap()
                } else {
                    "branches_stopped".into()
                };
                break;
            }
        }
        drop(tasks);
    }
    // One bounded terminal quantum; remaining export/cleanup debt stays owned
    // and visible in Outcome, never represented as completed retirement.
    if let Some(source) = &mut acquisition
        && let Err(e) = source
            .request_stop("trajectory_stopped")
            .and_then(|_| source.cleanup_quantum(&rt.borrow().positives))
    {
        rt.borrow_mut().stats.adaptive_cleanup_error = Some(e);
    }
    let mut r = Rc::try_unwrap(rt)
        .ok()
        .expect("worker futures dropped")
        .into_inner();
    r.stats.guard_blocks = bank.block_count();
    r.stats.guard_rows = bank.guard_rows();
    r.stats.guard_checks = bank.checks.get();
    r.stats.guard_cache_hits = bank.cache_hits.get();
    r.stats.guard_payload_bytes = bank.payload_bytes();
    r.stats.guard_preparation_us = bank.preparation_us;
    r.stats.seed_certificates = bank.seed_certificates;
    let selected = r
        .slots
        .iter()
        .filter(|s| !s.disabled)
        .filter_map(|s| s.published.as_ref().map(|p| (p, s.branch)))
        .min_by_key(|(p, b)| (p.hyp.n, p.hyp.roles.clone(), *b));
    let (hyp, level) = if fatal {
        (None, 0)
    } else if let Some((p, _)) = selected {
        (Some(p.hyp.as_ref().clone()), p.level)
    } else if r.zero {
        (Some(Hyp::zero(alphabet)), 0)
    } else {
        (None, 0)
    };
    if stop.is_empty() {
        stop = "BUG:missing_stop".into();
    }
    let ids = clauses
        .iter()
        .flat_map(|c| c.roots.iter().flat_map(|&t| r.arena.subtrees(t)))
        .collect::<BTreeSet<_>>();
    let certificate_nodes = ids
        .into_iter()
        .map(|i| (i, r.arena.nodes[i].op, r.arena.nodes[i].kids.clone()))
        .collect();
    Outcome {
        acquisition,
        hyp,
        level,
        stop,
        stats: std::mem::take(&mut r.stats),
        solver,
        raw: r.raw,
        positives: r.positives,
        elapsed_us: r.start.elapsed().as_micros(),
        nodes: r.arena.nodes.len(),
        clauses,
        certificate_nodes,
        slot_branches: r.slots.iter().map(|s| s.branch).collect(),
        slot_wm: r.slots.iter().map(|s| s.wm).collect(),
        branch_summary: branches.into_iter().map(|b| (b.d, b.stopped)).collect(),
        wm_certificates,
        slot_dimensions: r
            .slots
            .iter()
            .map(|s| s.xs.iter().map(Vec::len).collect())
            .collect(),
        slot_summary: r
            .slots
            .into_iter()
            .map(|s| {
                let rank = total(&s.xs);
                (s.theta, rank, s.stop)
            })
            .collect(),
    }
}

/// Initial words are proposals, never trusted labels or a visibility partition.
#[derive(Debug, Default)]
pub struct SeedReport {
    pub supplied_words: usize,
    context_search: Option<String>,
    pub shape_checked_words: usize,
    pub label_checked_words: usize,
    pub positive_seed_words: usize,
    pub fresh_seed_mq: usize,
    pub cached_seed_labels: usize,
    pub bootstrap_mq: usize,
    pub bootstrap_us: u128,
    pub failure_index: Option<usize>,
    pub failure: Option<String>,
    pub empty_list_fallback: bool,
}

pub struct SeededOutcome {
    pub outcome: Outcome,
    pub seeds: SeedReport,
}

impl SeedReport {
    pub fn json(&self) -> String {
        // Failure codes originate only from fixed bootstrap/runtime error strings.
        let failure = self
            .failure
            .as_ref()
            .map(|s| format!("{s:?}"))
            .unwrap_or("null".into());
        let index = self
            .failure_index
            .map(|i| i.to_string())
            .unwrap_or("null".into());
        let mut report = format!(
            r#"{{"supplied_words":{},"shape_checked_words":{},"label_checked_words":{},"positive_seed_words":{},"fresh_seed_mq":{},"cached_seed_labels":{},"bootstrap_mq":{},"bootstrap_us":{},"failure_index":{},"failure":{},"empty_list_fallback":{}}}"#,
            self.supplied_words,
            self.shape_checked_words,
            self.label_checked_words,
            self.positive_seed_words,
            self.fresh_seed_mq,
            self.cached_seed_labels,
            self.bootstrap_mq,
            self.bootstrap_us,
            index,
            failure,
            self.empty_list_fallback
        );
        if let Some(context) = &self.context_search {
            report.pop();
            report.push_str(",\"context_search\":");
            report.push_str(context);
            report.push('}');
        }
        report
    }
}

/// Optional mode. An empty list delegates to the original seedless entry point.
/// All nonempty initial words must be positive under the real oracle. No labels,
/// cache, states or roles can be imported through this interface.
pub fn learn_with_seeds<'a>(
    alphabet: usize,
    oracle: impl FnMut(&[usize]) -> bool + 'a,
    limits: Limits,
    z3: &str,
    sequential: bool,
    seeds: &[Vec<usize>],
) -> SeededOutcome {
    learn_with_search(alphabet, oracle, limits, z3, sequential, seeds, false)
}

pub fn learn_with_search<'a>(
    alphabet: usize,
    oracle: impl FnMut(&[usize]) -> bool + 'a,
    limits: Limits,
    z3: &str,
    sequential: bool,
    seeds: &[Vec<usize>],
    use_context: bool,
) -> SeededOutcome {
    let mut report = SeedReport {
        supplied_words: seeds.len(),
        ..SeedReport::default()
    };
    let outcome = if seeds.is_empty() {
        report.empty_list_fallback = true;
        learn(alphabet, oracle, limits, z3, sequential)
    } else {
        learn_seeded_impl(
            alphabet,
            oracle,
            limits,
            z3,
            sequential,
            seeds,
            &mut report,
            use_context,
        )
    };
    SeededOutcome {
        outcome,
        seeds: report,
    }
}

fn seed_bootstrap(
    rt: &Shared<'_>,
    alphabet: usize,
    seeds: &[Vec<usize>],
    report: &mut SeedReport,
) -> Result<Vec<usize>> {
    let result: Result<Vec<usize>> = (|| {
        // Validate shape before any oracle call, with bounded chunks and paid polls.
        for (index, word) in seeds.iter().enumerate() {
            report.failure_index = Some(index);
            charge(rt)?;
            if word.len() > rt.borrow().limits.word {
                return Err("seed_word_limit".into());
            }
            for chunk in word.chunks(256) {
                charge(rt)?;
                if chunk.iter().any(|&symbol| symbol >= alphabet) {
                    return Err("seed_symbol_out_of_alphabet".into());
                }
            }
            report.shape_checked_words += 1;
        }
        report.failure_index = None;
        // Keep the original core's known-epsilon bootstrap invariant. Its label
        // need not be True and this physical MQ is part of the same global budget.
        charge(rt)?;
        rt.borrow_mut().raw(&[])?;
        for (index, word) in seeds.iter().enumerate() {
            report.failure_index = Some(index);
            charge(rt)?;
            let (before_mq, before_hits) = {
                let r = rt.borrow();
                (r.stats.mq, r.stats.hits)
            };
            let answer = rt.borrow_mut().raw(word);
            {
                let r = rt.borrow();
                report.fresh_seed_mq += r.stats.mq - before_mq;
                report.cached_seed_labels += r.stats.hits - before_hits;
                // A late deadline may occur after a paid label was cached.
                if let Some(&actual) = r.raw.get(word) {
                    report.label_checked_words += 1;
                    report.positive_seed_words += usize::from(actual);
                }
            }
            match answer {
                Ok(true) => (),
                Ok(false) => return Err("seed_rejected".into()),
                Err(error) => return Err(error),
            }
        }
        report.failure_index = None;
        Ok(seeds[0].clone())
    })();
    {
        let r = rt.borrow();
        report.bootstrap_mq = r.stats.mq;
        report.bootstrap_us = r.start.elapsed().as_micros();
    }
    if let Err(ref error) = result {
        report.failure = Some(error.clone());
    }
    result
}

fn learn_seeded_impl<'a>(
    alphabet: usize,
    oracle: impl FnMut(&[usize]) -> bool + 'a,
    limits: Limits,
    z3: &str,
    sequential: bool,
    seeds: &[Vec<usize>],
    report: &mut SeedReport,
    use_context: bool,
) -> Outcome {
    assert!(
        limits.nodes >= 2
            && limits.height > 0
            && limits.rank > 0
            && limits.rank <= 63
            && limits.live_workers > 0
            && limits.conditional <= 2
    );
    assert!(
        !limits.adaptive_acquisition || !limits.hybrid,
        "A-only arm excludes old hybrid"
    );
    let mode = limits.conditional;
    let dual = mode > 0 && limits.workers >= 2 && limits.live_workers >= 2 && !sequential;
    let rt = Rc::new(RefCell::new(Runtime {
        arena: Arena::new(limits.nodes, limits.height),
        raw: BTreeMap::new(),
        oracle: Box::new(oracle),
        limits,
        stats: Stats::default(),
        start: Instant::now(),
        civil: SystemTime::now(),
        slots: vec![],
        zero: true,
        positives: vec![],
        active_branch: None,
    }));
    let mut solver = Metrics::default();
    let mut clauses = vec![];
    let mut wm_certificates = vec![];
    let mut bank = crate::engine::guards::Database::new(alphabet);
    let mut stop = String::new();
    let mut fatal = false;
    let mut positive = match seed_bootstrap(&rt, alphabet, seeds, report) {
        Ok(word) => Some(word),
        Err(error) => {
            stop = error;
            fatal = true;
            None
        }
    };
    if use_context && positive.is_some() {
        let start_mq = rt.borrow().stats.mq;
        let result = crate::engine::context_search::discover(seeds, |word| {
            charge(&rt)?;
            rt.borrow_mut().raw(word)
        });
        let paid = rt.borrow().stats.mq - start_mq;
        match result {
            Ok(d) => {
                report.context_search = Some(format!(
                    r#"{{"fresh_mq":{},"queries":{},"cache_hits":{},"generated_positives":{},"contexts":{},"inferred_types":{},"local_constructors":{},"rounds":{},"budget_exhausted":{}}}"#,
                    paid,
                    d.queries,
                    d.cache_hits,
                    d.generated_positives,
                    d.contexts,
                    d.inferred_types,
                    d.local_constructors,
                    d.rounds,
                    d.budget_exhausted
                ));
            }
            Err(error) => {
                report.context_search =
                    Some(format!(r#"{{"fresh_mq":{},"interrupted":true}}"#, paid));
                stop = error;
                positive = None;
                fatal = true;
            }
        }
    }
    // No state/cache import: A sees only this cold Runtime actual-positive prefix.
    let mut acquisition = if rt.borrow().limits.adaptive_acquisition {
        match AdaptiveSource::new(alphabet, &rt) {
            Ok(s) => Some(s),
            Err(e) => {
                rt.borrow_mut().stats.adaptive_init_error = Some(e);
                None
            }
        }
    } else {
        None
    };
    let mut branches = vec![];
    if alphabet == 0 && positive.is_some() {
        if rt.borrow().limits.rank < 2 {
            stop = "rank_limit".into();
        } else {
            let h = Hyp {
                n: 2,
                roles: vec![],
                dims: vec![1, 1],
                rows: [(Op::E(0), vec![1]), (Op::U(0), vec![1])]
                    .into_iter()
                    .collect(),
                final_: 1,
            };
            let x = rt.borrow_mut().arena.encode(&[], &[]);
            match x {
                Ok(x) => {
                    let context = rt.borrow_mut().arena.add(Op::U(0), &[1]);
                    match context {
                        Ok(e) => rt.borrow_mut().slots.push(Slot {
                            branch: 0,
                            wm: false,
                            disabled: false,
                            theta: vec![],
                            xs: vec![vec![0], vec![x]],
                            es: vec![vec![e], vec![1]],
                            published: Some(Published {
                                hyp: Rc::new(h),
                                revision: 1,
                                level: 0,
                            }),
                            mail: None,
                            revision: 1,
                            stop: None,
                        }),
                        Err(e) => stop = e,
                    }
                }
                Err(e) => stop = e,
            }
            if stop.is_empty() {
                stop = "finite_empty_alphabet".into();
            }
        }
        positive = None;
    }
    if let Some(seed) = positive.as_ref() {
        let created = {
            let mut r = rt.borrow_mut();
            crate::engine::guards::seed_clause(&mut r.arena, alphabet, seed)
        };
        let created = created.and_then(|c| {
            let r = rt.borrow();
            bank.add(&r.arena, &c, &r.raw, r.limits.word)?;
            Ok(c)
        });
        match created {
            Ok(c) => {
                bank.seed_certificates = 1;
                wm_certificates.push(true);
                clauses.push(c);
            }
            // This particular all-Inner source encoding may exceed a local
            // height cap even when a different role encoding fits. Record the
            // unavailable optimization and let ordinary admission continue;
            // no seed bound is asserted without its checked certificate.
            Err(e) if e == "height_limit" => rt.borrow_mut().stats.seed_height_failures += 1,
            Err(e) => {
                fatal = e.starts_with("BUG");
                stop = e;
                positive = None;
            }
        }
    }
    if let Some(seed) = positive {
        type Task<'b> = Pin<Box<dyn Future<Output = Result<Clause>> + 'b>>;
        let mut tasks: Vec<Option<Task<'a>>> = vec![];
        let mut kernel = if dual {
            Kernel::new(alphabet).ok()
        } else {
            None
        };
        {
            let r = rt.borrow();
            let l = &r.limits;
            if dual {
                branches.push(Branch::new(l.workers / 2, l.live_workers / 2, None));
                branches.push(Branch::new(
                    l.workers - l.workers / 2,
                    l.live_workers - l.live_workers / 2,
                    kernel.as_ref(),
                ));
                if kernel.is_none() {
                    branches[1].stopped = Some("kernel_alphabet_limit".into());
                }
            } else {
                branches.push(Branch::new(
                    l.workers,
                    if sequential { 1 } else { l.live_workers },
                    None,
                ));
            }
        }
        {
            let mut r = rt.borrow_mut();
            r.stats.phases = branches.len();
            for b in 0..branches.len() {
                let q = r.stats.mq;
                r.stats.ceiling_events.push((q, b, 1));
            }
        }
        let mut search = if rt.borrow().limits.hybrid {
            Some(HybridSearch::new(alphabet, &seed, &rt))
        } else {
            None
        };
        let mut processed = 0usize;
        let wake = Waker::noop();
        let mut cx = Context::from_waker(wake);
        'run: loop {
            macro_rules! paid {
                () => {
                    if let Err(e) = charge(&rt) {
                        fatal = e == "clock_guard";
                        stop = e;
                        break 'run;
                    }
                };
            }
            if let Err(e) = rt.borrow().check() {
                fatal = e == "clock_guard";
                stop = e;
                break;
            }
            if let Some(source) = &mut acquisition {
                paid!();
                if let Err(e) = source.round(&rt) {
                    fatal = e == "clock_guard" || e.starts_with("BUG");
                    stop = e;
                    break 'run;
                }
            }
            if let Some(search) = &mut search {
                paid!();
                if let Err(e) = search.poll(&rt) {
                    fatal = e == "clock_guard" || e.starts_with("BUG");
                    stop = e;
                    break 'run;
                }
            }
            // No branch can turn a new positive into a global role exclusion.
            if dual && branches[1].stopped.is_none() {
                while processed < rt.borrow().positives.len() {
                    paid!();
                    let (q, w) = rt.borrow().positives[processed].clone();
                    processed += 1;
                    match kernel.as_mut().unwrap().add(&w) {
                        Ok(changed) => {
                            let mut r = rt.borrow_mut();
                            r.stats.kernel_rows += 1;
                            r.stats
                                .kernel_events
                                .push((q, kernel.as_ref().unwrap().rank()));
                            if changed {
                                branches[1].reset_scans(kernel.as_ref());
                            }
                        }
                        Err(e) => {
                            if e != "kernel_arithmetic_limit" {
                                fatal = true;
                                stop = e;
                                break 'run;
                            }
                            branches[1].stopped = Some(e.clone());
                            kernel = None;
                            let mut r = rt.borrow_mut();
                            for id in 0..r.slots.len() {
                                if r.slots[id].branch == 1 {
                                    r.withdraw(id);
                                    r.slots[id].disabled = true;
                                    r.slots[id].stop = Some(e.clone());
                                    tasks[id] = None;
                                }
                            }
                            break;
                        }
                    }
                }
            }
            for id in 0..tasks.len() {
                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                }
            }
            if dual {
                let no_future = !tasks
                    .iter()
                    .enumerate()
                    .any(|(id, t)| t.is_some() && rt.borrow().slots[id].branch == 1);
                let all = rt.borrow().limits.live_workers;
                let b = if branches[1].stopped.is_some() && no_future {
                    0
                } else {
                    let nu = alphabet - kernel.as_ref().map(Kernel::rank).unwrap_or(0);
                    conditional_reserve(nu, all)
                };
                if branches[1].live != b {
                    let mut r = rt.borrow_mut();
                    let q = r.stats.mq;
                    r.stats.reserve_events.push((q, all - b, b));
                }
                branches[1].live = b;
                branches[0].live = all - b;
            }
            // One admission step per branch, followed by a fair poll of each live task.
            for branch in 0..branches.len() {
                if branches[branch].stopped.is_some() {
                    continue;
                }
                let live = tasks
                    .iter()
                    .enumerate()
                    .filter(|(i, t)| t.is_some() && rt.borrow().slots[*i].branch == branch)
                    .count();
                if live >= branches[branch].live || branches[branch].exhausted {
                    continue;
                }
                let count = rt
                    .borrow()
                    .slots
                    .iter()
                    .filter(|s| s.branch == branch)
                    .count();
                let capacity = count < branches[branch].cap;
                let retained = retained_slot(&rt.borrow(), branch, &branches[branch], &bank);
                if retained.is_none() && !capacity {
                    branches[branch].exhausted = true;
                    continue;
                }
                paid!();
                let theta = if let Some(id) = retained {
                    Some(rt.borrow().slots[id].theta.clone())
                } else if branch == 0 {
                    rt.borrow_mut().stats.admission_solver_calls += 1;
                    let visits = branches[branch].visited.iter().cloned().collect::<Vec<_>>();
                    match solver::solve(
                        alphabet,
                        &bank,
                        branches[branch].d,
                        &visits,
                        z3,
                        &mut solver,
                    ) {
                        Ok(None) => {
                            branches[branch].exhausted = true;
                            None
                        }
                        Ok(Some(t)) => Some(t),
                        Err(e) => {
                            if matches!(e.as_str(), "solver_unknown" | "solver_watchdog") {
                                branches[branch].stopped = Some(e);
                                continue;
                            }
                            fatal = true;
                            stop = e;
                            break 'run;
                        }
                    }
                } else {
                    rt.borrow_mut().stats.kernel_examined += 1;
                    match branches[branch]
                        .admission
                        .as_mut()
                        .unwrap()
                        .step(kernel.as_ref().unwrap())
                    {
                        Ok(None) => {
                            branches[branch].exhausted = true;
                            None
                        }
                        Ok(Some(t)) => t,
                        Err(e) => {
                            if e != "kernel_arithmetic_limit" {
                                fatal = true;
                                stop = e;
                                break 'run;
                            }
                            branches[branch].stopped = Some(e.clone());
                            kernel = None;
                            let mut r = rt.borrow_mut();
                            for id in 0..r.slots.len() {
                                if r.slots[id].branch == 1 {
                                    r.withdraw(id);
                                    r.slots[id].disabled = true;
                                    r.slots[id].stop = Some(e.clone());
                                    tasks[id] = None;
                                }
                            }
                            continue;
                        }
                    }
                };
                if let Some(theta) = theta {
                    if branches[branch].visited.contains(&theta)
                        || !allowed(&rt.borrow(), &theta, branch)
                        || bank.excludes(&theta, branches[branch].d, branch == 1 && mode == 2)
                    {
                        if branch == 0 {
                            fatal = true;
                            stop = "BUG:solver_model_validation".into();
                            break 'run;
                        }
                        continue;
                    }
                    let existing = rt
                        .borrow()
                        .slots
                        .iter()
                        .position(|s| s.branch == branch && s.theta == theta);
                    let id = if let Some(id) = existing {
                        id
                    } else {
                        if !capacity {
                            fatal = true;
                            stop = "BUG:admission_capacity".into();
                            break 'run;
                        }
                        let encoded = rt.borrow_mut().arena.encode(&seed, &theta);
                        let x = match encoded {
                            Ok(x) => x,
                            Err(e) => {
                                if matches!(e.as_str(), "height_limit" | "word_limit") {
                                    branches[branch].visited.insert(theta.clone());
                                    rt.borrow_mut()
                                        .stats
                                        .admission_failures
                                        .push((branch, theta, e));
                                    continue;
                                }
                                fatal = e.starts_with("BUG");
                                stop = e;
                                break 'run;
                            }
                        };
                        let bases = {
                            let mut r = rt.borrow_mut();
                            let begin = Instant::now();
                            let answer = if r.limits.transplant {
                                let Runtime {
                                    arena, raw, limits, ..
                                } = &mut *r;
                                bank.initialize(
                                    arena,
                                    &theta,
                                    branch == 1 && mode == 2,
                                    &seed,
                                    branches[branch].d,
                                    limits.word,
                                    raw,
                                )
                            } else {
                                Ok((initial(alphabet, x), initial(alphabet, 1), 0))
                            };
                            r.stats.transfer_us += begin.elapsed().as_micros();
                            answer
                        };
                        let (xs, es, reused) = match bases {
                            Ok(v) => v,
                            Err(e) => {
                                if matches!(e.as_str(), "height_limit" | "word_limit") {
                                    branches[branch].visited.insert(theta.clone());
                                    rt.borrow_mut()
                                        .stats
                                        .admission_failures
                                        .push((branch, theta, e));
                                    continue;
                                }
                                fatal = e.starts_with("BUG");
                                stop = e;
                                break 'run;
                            }
                        };
                        let mut r = rt.borrow_mut();
                        if let Err(e) = r.check() {
                            fatal = e == "clock_guard";
                            stop = e;
                            break 'run;
                        }
                        r.stats.initial_rank_sum += total(&xs);
                        if reused > 0 {
                            r.stats.transferred_workers += 1;
                            r.stats.transferred_rows += reused;
                        }
                        let id = r.slots.len();
                        r.slots.push(Slot {
                            branch,
                            wm: branch == 1 && mode == 2,
                            disabled: false,
                            theta: theta.clone(),
                            xs,
                            es,
                            published: None,
                            mail: None,
                            revision: 0,
                            stop: None,
                        });
                        tasks.push(None);
                        id
                    };
                    branches[branch].visited.insert(theta);
                    rt.borrow_mut().slots[id].stop = None;
                    tasks[id] = Some(Box::pin(worker(rt.clone(), id, branches[branch].d)));
                    let live = tasks.iter().filter(|t| t.is_some()).count();
                    let mut r = rt.borrow_mut();
                    r.stats.peak_running = r.stats.peak_running.max(live);
                    if retained.is_some() {
                        r.stats.warm_resumes += 1;
                    } else if branch == 0 {
                        r.stats.solver_admissions += 1;
                    }
                }
            }
            for id in 0..tasks.len() {
                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                }
                if tasks[id].is_none() {
                    continue;
                }
                paid!();
                let branch = rt.borrow().slots[id].branch;
                {
                    let mut r = rt.borrow_mut();
                    r.active_branch = Some(branch);
                    r.stats.branch_polls[branch] += 1;
                }
                let result = tasks[id].as_mut().unwrap().as_mut().poll(&mut cx);
                rt.borrow_mut().active_branch = None;
                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                    continue;
                }
                if let Poll::Ready(result) = result {
                    tasks[id] = None;
                    match result {
                        Ok(c) => {
                            if inv(&c.basis).is_err() {
                                fatal = true;
                                stop = "BUG:invalid_rank_certificate".into();
                                break 'run;
                            }
                            let wm = wm_certificate(&rt.borrow().arena, &c);
                            let added = {
                                let r = rt.borrow();
                                bank.add(&r.arena, &c, &r.raw, r.limits.word)
                            };
                            if let Err(e) = added {
                                fatal = e.starts_with("BUG");
                                stop = e;
                                break 'run;
                            }
                            wm_certificates.push(wm);
                            clauses.push(c);
                            let mut r = rt.borrow_mut();
                            for j in 0..r.slots.len() {
                                if r.slots[j].disabled {
                                    continue;
                                }
                                let b = r.slots[j].branch;
                                if bank.excludes(
                                    &r.slots[j].theta,
                                    branches[b].d,
                                    b == 1 && mode == 2,
                                ) {
                                    r.withdraw(j);
                                    r.slots[j].stop = Some("rank_clause".into());
                                    tasks[j] = None;
                                }
                            }
                        }
                        Err(e) => {
                            let global = matches!(
                                e.as_str(),
                                "mq_limit" | "symbol_limit" | "deadline" | "arena_limit"
                            );
                            let local = matches!(
                                e.as_str(),
                                "word_limit"
                                    | "height_limit"
                                    | "rank_limit"
                                    | "slp_level_limit"
                                    | "slp_size_overflow"
                                    | "conditional_ineligible"
                            );
                            rt.borrow_mut().slots[id].stop = Some(e.clone());
                            if global || !local {
                                fatal = !global;
                                stop = e;
                                break 'run;
                            }
                        }
                    }
                }
            }
            for branch in 0..branches.len() {
                if branches[branch].stopped.is_some() {
                    continue;
                }
                if tasks
                    .iter()
                    .enumerate()
                    .any(|(id, t)| t.is_some() && rt.borrow().slots[id].branch == branch)
                {
                    continue;
                }
                // Do not confuse a slow one-vector admission cursor with exhaustion.
                if !branches[branch].exhausted {
                    continue;
                }
                paid!();
                let feasible = if branch == 0 {
                    match solver::solve(alphabet, &bank, branches[branch].d, &[], z3, &mut solver) {
                        Ok(t) => Some(t.is_some()),
                        Err(e) => {
                            if matches!(e.as_str(), "solver_unknown" | "solver_watchdog") {
                                branches[branch].stopped = Some(e);
                                continue;
                            }
                            fatal = true;
                            stop = e;
                            break 'run;
                        }
                    }
                } else {
                    if branches[branch].full.is_none() {
                        branches[branch].full = Some(KernelCursor::new(kernel.as_ref().unwrap()));
                    }
                    rt.borrow_mut().stats.kernel_examined += 1;
                    match branches[branch]
                        .full
                        .as_mut()
                        .unwrap()
                        .step(kernel.as_ref().unwrap())
                    {
                        Ok(None) => Some(false),
                        Ok(Some(Some(t))) => {
                            if allowed(&rt.borrow(), &t, 1)
                                && !bank.excludes(&t, branches[branch].d, branch == 1 && mode == 2)
                            {
                                Some(true)
                            } else {
                                None
                            }
                        }
                        Ok(Some(None)) => None,
                        Err(e) => {
                            if e != "kernel_arithmetic_limit" {
                                fatal = true;
                                stop = e;
                                break 'run;
                            }
                            branches[branch].stopped = Some(e.clone());
                            kernel = None;
                            let mut r = rt.borrow_mut();
                            for id in 0..r.slots.len() {
                                if r.slots[id].branch == 1 {
                                    r.withdraw(id);
                                    r.slots[id].disabled = true;
                                    r.slots[id].stop = Some(e.clone());
                                    tasks[id] = None;
                                }
                            }
                            continue;
                        }
                    }
                };
                match feasible {
                    None => (),
                    Some(true) => branches[branch].stopped = Some("worker_resources".into()),
                    Some(false) => {
                        if !branches[branch].advance(
                            rt.borrow().limits.rank,
                            if branch == 1 { kernel.as_ref() } else { None },
                        ) {
                            continue;
                        }
                        let mut r = rt.borrow_mut();
                        r.stats.phases += 1;
                        let q = r.stats.mq;
                        r.stats.ceiling_events.push((q, branch, branches[branch].d));
                    }
                }
            }
            if branches.iter().all(|b| b.stopped.is_some()) {
                stop = if branches.len() == 1 {
                    branches[0].stopped.clone().unwrap()
                } else {
                    "branches_stopped".into()
                };
                break;
            }
        }
        drop(tasks);
    }
    // One bounded terminal quantum; remaining export/cleanup debt stays owned
    // and visible in Outcome, never represented as completed retirement.
    if let Some(source) = &mut acquisition
        && let Err(e) = source
            .request_stop("trajectory_stopped")
            .and_then(|_| source.cleanup_quantum(&rt.borrow().positives))
    {
        rt.borrow_mut().stats.adaptive_cleanup_error = Some(e);
    }
    let mut r = Rc::try_unwrap(rt)
        .ok()
        .expect("worker futures dropped")
        .into_inner();
    r.stats.guard_blocks = bank.block_count();
    r.stats.guard_rows = bank.guard_rows();
    r.stats.guard_checks = bank.checks.get();
    r.stats.guard_cache_hits = bank.cache_hits.get();
    r.stats.guard_payload_bytes = bank.payload_bytes();
    r.stats.guard_preparation_us = bank.preparation_us;
    r.stats.seed_certificates = bank.seed_certificates;
    let selected = r
        .slots
        .iter()
        .filter(|s| !s.disabled)
        .filter_map(|s| s.published.as_ref().map(|p| (p, s.branch)))
        .min_by_key(|(p, b)| (p.hyp.n, p.hyp.roles.clone(), *b));
    let (hyp, level) = if fatal {
        (None, 0)
    } else if let Some((p, _)) = selected {
        (Some(p.hyp.as_ref().clone()), p.level)
    } else if r.zero {
        (Some(Hyp::zero(alphabet)), 0)
    } else {
        (None, 0)
    };
    if stop.is_empty() {
        stop = "BUG:missing_stop".into();
    }
    let ids = clauses
        .iter()
        .flat_map(|c| c.roots.iter().flat_map(|&t| r.arena.subtrees(t)))
        .collect::<BTreeSet<_>>();
    let certificate_nodes = ids
        .into_iter()
        .map(|i| (i, r.arena.nodes[i].op, r.arena.nodes[i].kids.clone()))
        .collect();
    Outcome {
        acquisition,
        hyp,
        level,
        stop,
        stats: std::mem::take(&mut r.stats),
        solver,
        raw: r.raw,
        positives: r.positives,
        elapsed_us: r.start.elapsed().as_micros(),
        nodes: r.arena.nodes.len(),
        clauses,
        certificate_nodes,
        slot_branches: r.slots.iter().map(|s| s.branch).collect(),
        slot_wm: r.slots.iter().map(|s| s.wm).collect(),
        branch_summary: branches.into_iter().map(|b| (b.d, b.stopped)).collect(),
        wm_certificates,
        slot_dimensions: r
            .slots
            .iter()
            .map(|s| s.xs.iter().map(Vec::len).collect())
            .collect(),
        slot_summary: r
            .slots
            .into_iter()
            .map(|s| {
                let rank = total(&s.xs);
                (s.theta, rank, s.stop)
            })
            .collect(),
    }
}

use crate::engine::search::{self, Plan};
type Revision = (usize, usize);
struct Queue {
    revision: Revision,
    hypothesis: Rc<Hyp>,
    plan: Plan,
    recursive: bool,
    position: usize,
}

#[derive(Default)]
struct Directed {
    active: Option<Queue>,
    started: BTreeSet<Revision>,
    first_model: Option<(usize, u128)>,
    short_mq: usize,
    recursive_mq: usize,
    false_negatives: usize,
    false_positives: usize,
    fallback_plans: usize,
    planning_us: u128,
    planning_skipped: usize,
    idle_rounds: usize,
}

impl Directed {
    fn json(&self) -> String {
        let (mq, us) = self
            .first_model
            .map(|(q, t)| (q.to_string(), t.to_string()))
            .unwrap_or_else(|| ("null".into(), "null".into()));
        format!(
            r#"{{"generator":"directed-dsc-v1","revisions":{},"first_observed_publication_mq":{mq},"first_observed_publication_us":{us},"short_mq":{},"recursive_mq":{},"fresh_mq":{},"false_negative_ce":{},"false_positive_ce":{},"fallback_plans":{},"planning_us":{},"planning_skipped":{}}}"#,
            self.started.len(),
            self.short_mq,
            self.recursive_mq,
            self.short_mq + self.recursive_mq,
            self.false_negatives,
            self.false_positives,
            self.fallback_plans,
            self.planning_us,
            self.planning_skipped
        )
    }

    fn round(&mut self, rt: &Shared<'_>, alphabet: usize, seeds: &[Vec<usize>]) -> Result<()> {
        let r = rt.borrow();
        // Keep the last 5% of wall and MQ for ordinary DSC refinement.
        if r.stats.mq >= r.limits.mq.saturating_sub(r.limits.mq / 20)
            || r.start.elapsed() >= r.limits.wall - r.limits.wall / 20
        {
            return Ok(());
        }
        let current = self.active.as_ref().is_some_and(|q| {
            let slot = &r.slots[q.revision.0];
            !slot.disabled
                && slot
                    .published
                    .as_ref()
                    .is_some_and(|p| p.revision == q.revision.1)
        });
        if !current {
            self.active = None;
            if self.idle_rounds > 0 {
                self.idle_rounds -= 1;
                return Ok(());
            }
            let selected = r
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.disabled)
                .filter_map(|(id, s)| s.published.as_ref().map(|p| (id, s.branch, p)))
                .filter(|(id, _, p)| !self.started.contains(&(*id, p.revision)))
                .min_by(|(ai, ab, a), (bi, bb, b)| {
                    (a.hyp.n, &a.hyp.roles, ab, ai).cmp(&(b.hyp.n, &b.hyp.roles, bb, bi))
                });
            let Some((id, _, p)) = selected else {
                self.idle_rounds = 7;
                return Ok(());
            };
            let revision = (id, p.revision);
            if !self.started.insert(revision) {
                return Ok(());
            }
            self.first_model
                .get_or_insert((r.stats.mq, r.start.elapsed().as_micros()));
            let start = Instant::now();
            let positives = r
                .positives
                .iter()
                .take(256)
                .map(|(_, w)| w.clone())
                .collect::<Vec<_>>();
            let plan = search::short_plan(
                alphabet,
                seeds,
                &positives,
                r.limits.word,
                |w| p.hyp.accepts(w),
                |w| r.raw.get(w).copied(),
            );
            self.planning_us += start.elapsed().as_micros();
            let plan = match plan {
                Ok(plan) => plan,
                Err(_) => {
                    self.planning_skipped += 1;
                    return Ok(());
                }
            };
            self.active = Some(Queue {
                revision,
                hypothesis: p.hyp.clone(),
                plan,
                recursive: false,
                position: 0,
            });
        }
        drop(r);

        // A paid disagreement immediately withdraws the published model in raw().
        // Return control to DSC so the slot can consume its revision's mailbox.
        for _ in 0..16 {
            let q = self.active.as_mut().unwrap();
            if !q.recursive && q.position == q.plan.short.len() {
                let r = rt.borrow();
                r.check()?;
                let start = Instant::now();
                search::fallback_plan(
                    &mut q.plan,
                    |w| q.hypothesis.accepts(w),
                    |w| r.raw.get(w).copied(),
                );
                self.planning_us += start.elapsed().as_micros();
                self.fallback_plans += 1;
                q.recursive = true;
                q.position = 0;
            }
            let probes = if q.recursive {
                &q.plan.fallback
            } else {
                &q.plan.short
            };
            let Some(probe) = probes.get(q.position) else {
                self.active = None;
                break;
            };
            q.position += 1;
            let r = rt.borrow();
            if r.stats.mq >= r.limits.mq.saturating_sub(r.limits.mq / 20)
                || r.start.elapsed() >= r.limits.wall - r.limits.wall / 20
            {
                break;
            }
            if r.raw.contains_key(probe.word.as_slice()) {
                continue;
            }
            drop(r);
            charge(rt)?;
            let mut r = rt.borrow_mut();
            let before = r.stats.mq;
            let answer = r.raw(&probe.word);
            let fresh = r.stats.mq - before;
            if q.recursive {
                self.recursive_mq += fresh;
            } else {
                self.short_mq += fresh;
            }
            if fresh > 0 && r.raw.get(&probe.word) == Some(&!probe.predicted) {
                if probe.predicted {
                    self.false_positives += 1;
                } else {
                    self.false_negatives += 1;
                }
            }
            answer?;
            if !r.slots[q.revision.0]
                .published
                .as_ref()
                .is_some_and(|p| p.revision == q.revision.1)
            {
                self.active = None;
                break;
            }
        }
        Ok(())
    }
}

// Included inside the private learner namespace of the recovery profile only.
// A previously audited publication is evidence for spending bounded extra work,
// never a claim that its role assignment or language is correct.

fn next_ceiling(current: usize, cap: usize) -> Option<usize> {
    if current == 0 || current >= cap {
        return None;
    }
    Some(current.saturating_mul(2).min(cap))
}

impl Branch {
    fn advance_recovery(&mut self, cap: usize, kernel: Option<&Kernel>) -> bool {
        let Some(next) = next_ceiling(self.d, cap) else {
            self.stopped = Some("ceiling_limit".into());
            return false;
        };
        self.d = next;
        self.visited.clear();
        self.reset_scans(kernel);
        true
    }
}

fn recovery_slot_ceiling(slot: &Slot, branch_ceiling: usize, cap: usize) -> usize {
    // revision is incremented only after a full paid-journal publication audit.
    // The branch ceiling still applies to every never-published exploration.
    if slot.revision > 0 {
        cap
    } else {
        branch_ceiling
    }
}

#[derive(Default)]
struct RefitScheduler {
    after: Option<usize>,
}
impl RefitScheduler {
    // At most `quantum` bonus polls across all eligible slots in one round.
    // Caller first polls every normal task once, then rechecks liveness and
    // publication before each bonus poll. Cursor survives membership changes.
    fn extra_polls(&mut self, mut eligible: Vec<usize>, quantum: usize) -> Vec<usize> {
        eligible.sort_unstable();
        eligible.dedup();
        if eligible.is_empty() || quantum == 0 {
            return vec![];
        }
        let start = self
            .after
            .map(|last| eligible.partition_point(|&id| id <= last))
            .unwrap_or(0)
            % eligible.len();
        let out: Vec<_> = (0..quantum)
            .map(|offset| eligible[(start + offset) % eligible.len()])
            .collect();
        self.after = out.last().copied();
        out
    }
}

async fn recovery_worker(rt: Shared<'_>, id: usize, branch_ceiling: usize) -> Result<Clause> {
    let (theta, mut xs, mut es, wm) = {
        let r = rt.borrow();
        let s = &r.slots[id];
        (s.theta.clone(), s.xs.clone(), s.es.clone(), s.wm)
    };
    loop {
        if rt.borrow().slots[id].disabled {
            return Err("conditional_ineligible".into());
        }
        let bs = blocks(&rt, &xs, &es).await?;
        {
            let mut r = rt.borrow_mut();
            r.slots[id].xs = xs.clone();
            r.slots[id].es = es.clone();
        }
        let ceiling = {
            let r = rt.borrow();
            recovery_slot_ceiling(&r.slots[id], branch_ceiling, r.limits.rank)
        };
        if total(&xs) > ceiling {
            let roots = xs
                .iter()
                .flatten()
                .chain(es.iter().flatten())
                .copied()
                .collect::<Vec<_>>();
            let support = rt.borrow().arena.support(&roots);
            if support.iter().any(|&(a, role)| theta.get(a) != Some(&role)) {
                return Err("BUG:prefix_support_validation".into());
            }
            return Ok(Clause {
                order: total(&xs),
                support,
                basis: direct_sum(&bs)?,
                roots,
                components: xs
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| !v.is_empty())
                    .map(|(s, v)| (s, v.len()))
                    .collect(),
            });
        }
        let h = fit(&rt, &theta, &xs, &es, &bs, wm).await?;
        let mut ce = None;
        'basis: for s in 0..xs.len() {
            for (i, &x) in xs[s].iter().enumerate() {
                for (j, &e) in es[s].iter().enumerate() {
                    tick(&rt).await?;
                    let q = plug(&rt, e, x)?;
                    if hvalue(&rt, &h, q) != (bs[s][i] >> j & 1 != 0) {
                        ce = Some(q);
                        break 'basis;
                    }
                }
            }
        }
        if ce.is_none() {
            ce = rt.borrow_mut().publication_audit(&h)?;
        }
        if rt.borrow().slots[id].disabled {
            return Err("conditional_ineligible".into());
        }
        if ce.is_none() {
            let revision = {
                let mut r = rt.borrow_mut();
                let s = &mut r.slots[id];
                s.revision += 1;
                s.mail = None;
                let rev = s.revision;
                s.published = Some(Published {
                    hyp: Rc::new(h.clone()),
                    revision: rev,
                    level: 0,
                });
                if r.limits.hybrid_trace {
                    eprintln!(
                        "E\t{{\"event\":\"publication\",\"slot\":{id},\"revision\":{rev},\"rank\":{},\"roles\":{:?},\"work\":{}}}",
                        h.n,
                        h.roles,
                        r.trace_work()
                    );
                }
                rev
            };
            let mut level = 1;
            'search: loop {
                let mut cursor = Cursor::new(&core_signature(&theta, wm), level, &xs)?;
                loop {
                    tick(&rt).await?;
                    if let Some(z) = pending(&rt, id, &h, revision)? {
                        ce = Some(z);
                        break 'search;
                    }
                    let item = {
                        let mut r = rt.borrow_mut();
                        r.stats.generator += 1;
                        cursor.step(&mut r.arena)?
                    };
                    match item {
                        None => break,
                        Some(None) => continue,
                        Some(Some(t)) => {
                            let sort = rt.borrow().arena.nodes[t].coarse;
                            let s = sort.ok_or("BUG:ill_typed_cursor")?;
                            for &e in &es[s] {
                                let q = plug(&rt, e, t)?;
                                let v = mq(&rt, q).await?;
                                if v != hvalue(&rt, &h, q) {
                                    ce = Some(q);
                                    break 'search;
                                }
                            }
                        }
                    }
                }
                {
                    let mut r = rt.borrow_mut();
                    if let Some(p) = &mut r.slots[id].published
                        && p.revision == revision
                    {
                        p.level = level;
                    }
                }
                level += 1;
            }
        }
        rt.borrow_mut().withdraw(id);
        refine(&rt, &h, ce.ok_or("BUG:missing_ce")?, &mut xs, &mut es, &bs).await?;
    }
}

#[cfg(test)]
mod rank_recovery_tests {
    use super::*;

    #[test]
    fn every_positive_cap_is_reached_without_overshoot_or_repeat() {
        for cap in 1..=63 {
            let mut rank = 1;
            while let Some(next) = next_ceiling(rank, cap) {
                assert!(rank < next && next <= cap);
                rank = next;
            }
            assert_eq!(rank, cap);
        }
        assert_eq!(next_ceiling(32, 63), Some(63));
        assert_eq!(next_ceiling(32, 32), None);
        assert_eq!(next_ceiling(usize::MAX - 1, usize::MAX), Some(usize::MAX));
    }

    #[test]
    fn progression_preserves_retained_basis_and_only_resets_phase_scans() {
        let mut branch = Branch::new(9, 3, None);
        branch.d = 32;
        branch.visited.insert(vec![0]);
        branch.exhausted = true;
        assert!(branch.advance_recovery(63, None));
        assert_eq!(branch.d, 63);
        assert!(branch.visited.is_empty() && !branch.exhausted);
        assert!(!branch.advance_recovery(63, None));
        assert_eq!(branch.d, 63);
        assert_eq!(branch.stopped.as_deref(), Some("ceiling_limit"));
    }

    #[test]
    fn bonus_work_is_bounded_and_round_robin_even_for_small_quanta() {
        let mut schedule = RefitScheduler::default();
        assert_eq!(schedule.extra_polls(vec![], 64), vec![]);
        assert_eq!(schedule.extra_polls(vec![5, 2, 9, 2], 2), vec![2, 5]);
        assert_eq!(schedule.extra_polls(vec![2, 5, 9], 2), vec![9, 2]);
        assert_eq!(schedule.extra_polls(vec![5, 9], 1), vec![5]);
        assert_eq!(schedule.extra_polls(vec![5, 9], 0), vec![]);
        assert_eq!(schedule.extra_polls(vec![5, 9], 1), vec![9]);
        assert_eq!(schedule.extra_polls(vec![7], 64), vec![7; 64]);
    }

    fn periodic_runtime(period: usize, revision: usize) -> Shared<'static> {
        let limits = Limits {
            rank: 63,
            mq: 10_000,
            polls: 1_000_000,
            wall: Duration::from_secs(30),
            ..Limits::default()
        };
        let mut arena = Arena::new(limits.nodes, limits.height);
        let mut xs = vec![vec![]; 4];
        let mut es = xs.clone();
        for length in 0..period {
            xs[0].push(arena.encode_fragment(&vec![0; length], &[0], 0).unwrap());
            es[0].push(
                arena
                    .raw_context(&[], &vec![0; (period - length) % period], &[0], 0)
                    .unwrap(),
            );
        }
        xs[1].push(arena.encode(&[], &[0]).unwrap());
        es[1].push(1);
        Rc::new(RefCell::new(Runtime {
            arena,
            raw: BTreeMap::new(),
            oracle: Box::new(move |w| w.len() % period == 0),
            limits,
            stats: Stats::default(),
            start: Instant::now(),
            civil: SystemTime::now(),
            slots: vec![Slot {
                branch: 0,
                wm: false,
                disabled: false,
                theta: vec![0],
                xs,
                es,
                published: None,
                mail: None,
                revision,
                stop: None,
            }],
            zero: true,
            positives: vec![],
            active_branch: None,
        }))
    }

    #[test]
    fn previously_published_worker_refits_above_phase_ceiling_up_to_representation_cap() {
        // Independent unary periodic languages, with explicit invertible rows.
        // Includes a full 63-dimensional representation, no corpus/target input.
        for period in [2, 7, 32, 62] {
            let rt = periodic_runtime(period, 1);
            let mut task = Box::pin(recovery_worker(rt.clone(), 0, 1));
            let mut cx = Context::from_waker(Waker::noop());
            for _ in 0..100_000 {
                assert!(task.as_mut().poll(&mut cx).is_pending());
                if rt.borrow().slots[0].published.is_some() {
                    break;
                }
            }
            let r = rt.borrow();
            let h = &r.slots[0]
                .published
                .as_ref()
                .expect("retained basis must reach audited publication")
                .hyp;
            assert_eq!(h.n, period + 1);
            assert!(r.raw.iter().all(|(w, &v)| h.accepts(w) == v));
            for len in 0..3 * period {
                assert_eq!(h.accepts(&vec![0; len]), len % period == 0);
            }
        }
    }

    #[test]
    fn real_paid_refutation_mailbox_keeps_the_same_task_alive_past_its_phase() {
        let period = 33;
        let rt = periodic_runtime(1, 0);
        rt.borrow_mut().oracle = Box::new(move |w| w.len() % period == 0);
        let mut task = Box::pin(recovery_worker(rt.clone(), 0, 2));
        let mut cx = Context::from_waker(Waker::noop());
        let mut refuted = false;
        let mut checked_revision = 0;
        let mut completed = false;
        for _ in 0..2_000_000 {
            match task.as_mut().poll(&mut cx) {
                Poll::Pending => (),
                Poll::Ready(result) => panic!("surviving task ended before repair: {result:?}"),
            }
            let publication = rt.borrow().slots[0].published.clone();
            let Some(p) = publication else {
                continue;
            };
            if p.revision == checked_revision {
                continue;
            }
            checked_revision = p.revision;
            if !refuted {
                // The first publication accepts epsilon but misses one full
                // period. This is a new physical MQ, not injected feedback.
                assert_eq!(p.hyp.n, 2);
                assert!(!p.hyp.accepts(&vec![0; period]));
                assert!(rt.borrow_mut().raw(&vec![0; period]).unwrap());
                let r = rt.borrow();
                assert!(r.slots[0].published.is_none());
                assert_eq!(r.slots[0].mail.as_ref().unwrap().0, p.revision);
                refuted = true;
                continue;
            }
            for len in 0..3 * period {
                rt.borrow_mut().raw(&vec![0; len]).unwrap();
            }
            if rt.borrow().slots[0].published.is_some() && p.hyp.n > 32 {
                completed = true;
                assert!(
                    (0..4 * period).all(|len| p.hyp.accepts(&vec![0; len]) == (len % period == 0))
                );
                break;
            }
        }
        assert!(
            refuted && completed,
            "a genuine refuted task must republish above its old rank ceiling"
        );
        assert!(rt.borrow().stats.withdrawals >= 1);
        assert!(rt.borrow().stats.refinements > 30);
    }

    #[test]
    fn never_published_exploration_still_returns_a_checked_rank_clause() {
        let rt = periodic_runtime(7, 0);
        let mut task = Box::pin(recovery_worker(rt.clone(), 0, 4));
        let mut cx = Context::from_waker(Waker::noop());
        let mut clause = None;
        for _ in 0..10_000 {
            if let Poll::Ready(result) = task.as_mut().poll(&mut cx) {
                clause = Some(result.unwrap());
                break;
            }
        }
        let clause = clause.expect("ordinary worker must retain rank exclusion behavior");
        assert_eq!(clause.order, 8);
        inv(&clause.basis).unwrap();
        assert!(clause.excludes(&[0], 4));
        assert!(!clause.excludes(&[0], 63));
        assert_eq!(rt.borrow().stats.fits, 0);
        assert!(rt.borrow().slots[0].published.is_none());
    }
}

/// Alternative to a resource-limited SAT call. One quantum tries 32 concrete
/// maps against exactly the same checked guards. Only a full pass is exhaustion.
#[derive(Default)]
struct Admission {
    key: Option<(usize, bool)>,
    cursor: Option<Vec<u8>>,
    switches: usize,
    examined: usize,
}
enum Step {
    Found(Vec<u8>),
    Pending,
    Exhausted,
}
impl Admission {
    fn step(
        &mut self,
        a: usize,
        bank: &crate::engine::guards::Database,
        b: &Branch,
        with_visits: bool,
        z3: &str,
        metrics: &mut Metrics,
    ) -> Result<Step> {
        let key = (b.d, with_visits);
        if self.key != Some(key) {
            let visits = if with_visits {
                b.visited.iter().cloned().collect()
            } else {
                vec![]
            };
            match solver::solve(a, bank, b.d, &visits, z3, metrics) {
                Ok(Some(t)) => return Ok(Step::Found(t)),
                Ok(None) => return Ok(Step::Exhausted),
                Err(e) if matches!(e.as_str(), "solver_unknown" | "solver_watchdog") => {
                    self.key = Some(key);
                    self.cursor = Some(vec![0; a]);
                    self.switches += 1;
                }
                Err(e) => return Err(e),
            }
        }
        for _ in 0..32 {
            let Some(t) = self.cursor.as_mut() else {
                return Ok(Step::Exhausted);
            };
            self.examined += 1;
            let accepted =
                (!with_visits || !b.visited.contains(t)) && !bank.excludes(t, b.d, false);
            let result = accepted.then(|| t.clone());
            let mut carry = true;
            for digit in t.iter_mut().rev() {
                if *digit < 2 {
                    *digit += 1;
                    carry = false;
                    break;
                }
                *digit = 0;
            }
            if carry {
                self.cursor = None;
            }
            if let Some(t) = result {
                return Ok(Step::Found(t));
            }
        }
        Ok(Step::Pending)
    }
}

mod coverage;
mod structural;
fn run_recovery<'a>(
    alphabet: usize,
    oracle: impl FnMut(&[usize]) -> bool + 'a,
    limits: Limits,
    z3: &str,
    sequential: bool,
    seeds: &[Vec<usize>],
    report: &mut SeedReport,
) -> Outcome {
    assert!(
        limits.nodes >= 2
            && limits.height > 0
            && limits.rank > 0
            && limits.rank <= 63
            && limits.live_workers > 0
            && limits.conditional <= 2
    );
    assert!(
        !limits.adaptive_acquisition || !limits.hybrid,
        "A-only arm excludes old hybrid"
    );
    let mode = limits.conditional;
    let dual = mode > 0 && limits.workers >= 2 && limits.live_workers >= 2 && !sequential;
    let rt = Rc::new(RefCell::new(Runtime {
        arena: Arena::new(limits.nodes, limits.height),
        raw: BTreeMap::new(),
        oracle: Box::new(oracle),
        limits,
        stats: Stats::default(),
        start: Instant::now(),
        civil: SystemTime::now(),
        slots: vec![],
        zero: true,
        positives: vec![],
        active_branch: None,
    }));
    let mut solver = Metrics::default();
    let mut clauses = vec![];
    let mut wm_certificates = vec![];
    let mut bank = crate::engine::guards::Database::new(alphabet);
    let mut stop = String::new();
    let mut positive = None;
    let mut w = vec![];
    let mut fatal = false;
    let mut recovery = Recovery::default();
    let mut directed = Directed::default();
    let mut admission = Admission::default();
    let mut repaired = None;
    if seeds.is_empty() {
        loop {
            if let Err(e) = charge(&rt) {
                fatal = e == "clock_guard";
                stop = e;
                break;
            }
            match rt.borrow_mut().raw(&w) {
                Ok(true) => {
                    positive = Some(w.clone());
                    break;
                }
                Ok(false) => (),
                Err(e) => {
                    fatal = e == "clock_guard";
                    stop = e;
                    break;
                }
            }
            if !advance_word(&mut w, alphabet) {
                stop = "finite_empty_alphabet".into();
                break;
            }
        }
    } else {
        match seed_bootstrap(&rt, alphabet, seeds, report) {
            Ok(word) => positive = Some(word),
            Err(e) => {
                fatal = true;
                stop = e;
            }
        }
    }
    if let Some(first) = positive.as_deref()
        && seeds.is_empty()
        && let Err(e) = recovery.discover(&rt, alphabet, first)
        && e != "coverage_slice"
    {
        fatal = e == "clock_guard" || e.starts_with("BUG");
        stop = e;
        positive = None;
    }
    // No state/cache import: A sees only this cold Runtime actual-positive prefix.
    let mut acquisition = if rt.borrow().limits.adaptive_acquisition {
        match AdaptiveSource::new(alphabet, &rt) {
            Ok(s) => Some(s),
            Err(e) => {
                rt.borrow_mut().stats.adaptive_init_error = Some(e);
                None
            }
        }
    } else {
        None
    };
    let mut branches = vec![];
    if alphabet == 0 && positive.is_some() {
        if rt.borrow().limits.rank < 2 {
            stop = "rank_limit".into();
        } else {
            let h = Hyp {
                n: 2,
                roles: vec![],
                dims: vec![1, 1],
                rows: [(Op::E(0), vec![1]), (Op::U(0), vec![1])]
                    .into_iter()
                    .collect(),
                final_: 1,
            };
            let x = rt.borrow_mut().arena.encode(&[], &[]);
            match x {
                Ok(x) => {
                    let context = rt.borrow_mut().arena.add(Op::U(0), &[1]);
                    match context {
                        Ok(e) => rt.borrow_mut().slots.push(Slot {
                            branch: 0,
                            wm: false,
                            disabled: false,
                            theta: vec![],
                            xs: vec![vec![0], vec![x]],
                            es: vec![vec![e], vec![1]],
                            published: Some(Published {
                                hyp: Rc::new(h),
                                revision: 1,
                                level: 0,
                            }),
                            mail: None,
                            revision: 1,
                            stop: None,
                        }),
                        Err(e) => stop = e,
                    }
                }
                Err(e) => stop = e,
            }
            if stop.is_empty() {
                stop = "finite_empty_alphabet".into();
            }
        }
        positive = None;
    }
    if let Some(seed) = positive.as_ref() {
        let created = {
            let mut r = rt.borrow_mut();
            crate::engine::guards::seed_clause(&mut r.arena, alphabet, seed)
        };
        let created = created.and_then(|c| {
            let r = rt.borrow();
            bank.add(&r.arena, &c, &r.raw, r.limits.word)?;
            Ok(c)
        });
        match created {
            Ok(c) => {
                bank.seed_certificates = 1;
                wm_certificates.push(true);
                clauses.push(c);
            }
            // This particular all-Inner source encoding may exceed a local
            // height cap even when a different role encoding fits. Record the
            // unavailable optimization and let ordinary admission continue;
            // no seed bound is asserted without its checked certificate.
            Err(e) if e == "height_limit" => rt.borrow_mut().stats.seed_height_failures += 1,
            Err(e) => {
                fatal = e.starts_with("BUG");
                stop = e;
                positive = None;
            }
        }
    }
    if let Some(seed) = positive {
        type Task<'b> = Pin<Box<dyn Future<Output = Result<Clause>> + 'b>>;
        let mut tasks: Vec<Option<Task<'a>>> = vec![];
        let mut kernel = if dual {
            Kernel::new(alphabet).ok()
        } else {
            None
        };
        {
            let r = rt.borrow();
            let l = &r.limits;
            if dual {
                branches.push(Branch::new(l.workers / 2, l.live_workers / 2, None));
                branches.push(Branch::new(
                    l.workers - l.workers / 2,
                    l.live_workers - l.live_workers / 2,
                    kernel.as_ref(),
                ));
                if kernel.is_none() {
                    branches[1].stopped = Some("kernel_alphabet_limit".into());
                }
            } else {
                branches.push(Branch::new(
                    l.workers,
                    if sequential { 1 } else { l.live_workers },
                    None,
                ));
            }
        }
        {
            let mut r = rt.borrow_mut();
            r.stats.phases = branches.len();
            for b in 0..branches.len() {
                let q = r.stats.mq;
                r.stats.ceiling_events.push((q, b, 1));
            }
        }
        let mut search = if rt.borrow().limits.hybrid {
            Some(HybridSearch::new(alphabet, &seed, &rt))
        } else {
            None
        };
        let mut processed = 0usize;
        let mut refit_scheduler = RefitScheduler::default();
        let wake = Waker::noop();
        let mut cx = Context::from_waker(wake);
        'run: loop {
            macro_rules! paid {
                () => {
                    if let Err(e) = charge(&rt) {
                        fatal = e == "clock_guard";
                        stop = e;
                        break 'run;
                    }
                };
            }
            if let Err(e) = rt.borrow().check() {
                fatal = e == "clock_guard";
                stop = e;
                break;
            }

            let anchors = if seeds.is_empty() {
                recovery.anchors.as_slice()
            } else {
                seeds
            };
            if let Err(e) = directed.round(&rt, alphabet, anchors) {
                fatal = e == "clock_guard" || e.starts_with("BUG");
                stop = e;
                break 'run;
            }
            if recovery.needs_alternate(&rt) {
                match recovery.try_alternate(&rt, alphabet, seeds) {
                    Ok(Some(h)) => {
                        repaired = Some(h);
                        stop = "recovery_audited".into();
                        break 'run;
                    }
                    Ok(None) => (),
                    Err(e) => {
                        fatal = e == "clock_guard" || e.starts_with("BUG");
                        stop = e;
                        break 'run;
                    }
                }
            }
            if let Some(source) = &mut acquisition {
                paid!();
                if let Err(e) = source.round(&rt) {
                    fatal = e == "clock_guard" || e.starts_with("BUG");
                    stop = e;
                    break 'run;
                }
            }
            if let Some(search) = &mut search {
                paid!();
                if let Err(e) = search.poll(&rt) {
                    fatal = e == "clock_guard" || e.starts_with("BUG");
                    stop = e;
                    break 'run;
                }
            }
            // No branch can turn a new positive into a global role exclusion.
            if dual && branches[1].stopped.is_none() {
                while processed < rt.borrow().positives.len() {
                    paid!();
                    let (q, w) = rt.borrow().positives[processed].clone();
                    processed += 1;
                    match kernel.as_mut().unwrap().add(&w) {
                        Ok(changed) => {
                            let mut r = rt.borrow_mut();
                            r.stats.kernel_rows += 1;
                            r.stats
                                .kernel_events
                                .push((q, kernel.as_ref().unwrap().rank()));
                            if changed {
                                branches[1].reset_scans(kernel.as_ref());
                            }
                        }
                        Err(e) => {
                            if e != "kernel_arithmetic_limit" {
                                fatal = true;
                                stop = e;
                                break 'run;
                            }
                            branches[1].stopped = Some(e.clone());
                            kernel = None;
                            let mut r = rt.borrow_mut();
                            for id in 0..r.slots.len() {
                                if r.slots[id].branch == 1 {
                                    r.withdraw(id);
                                    r.slots[id].disabled = true;
                                    r.slots[id].stop = Some(e.clone());
                                    tasks[id] = None;
                                }
                            }
                            break;
                        }
                    }
                }
            }
            for id in 0..tasks.len() {
                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                }
            }
            if dual {
                let no_future = !tasks
                    .iter()
                    .enumerate()
                    .any(|(id, t)| t.is_some() && rt.borrow().slots[id].branch == 1);
                let all = rt.borrow().limits.live_workers;
                let b = if branches[1].stopped.is_some() && no_future {
                    0
                } else {
                    let nu = alphabet - kernel.as_ref().map(Kernel::rank).unwrap_or(0);
                    conditional_reserve(nu, all)
                };
                if branches[1].live != b {
                    let mut r = rt.borrow_mut();
                    let q = r.stats.mq;
                    r.stats.reserve_events.push((q, all - b, b));
                }
                branches[1].live = b;
                branches[0].live = all - b;
            }
            // One admission step per branch, followed by a fair poll of each live task.
            for branch in 0..branches.len() {
                if branches[branch].stopped.is_some() {
                    continue;
                }
                let live = tasks
                    .iter()
                    .enumerate()
                    .filter(|(i, t)| t.is_some() && rt.borrow().slots[*i].branch == branch)
                    .count();
                if live >= branches[branch].live || branches[branch].exhausted {
                    continue;
                }
                let count = rt
                    .borrow()
                    .slots
                    .iter()
                    .filter(|s| s.branch == branch)
                    .count();
                let capacity = count < branches[branch].cap;
                let retained = retained_slot(&rt.borrow(), branch, &branches[branch], &bank);
                if retained.is_none() && !capacity {
                    branches[branch].exhausted = true;
                    continue;
                }
                paid!();
                let theta = if let Some(id) = retained {
                    Some(rt.borrow().slots[id].theta.clone())
                } else if branch == 0 {
                    rt.borrow_mut().stats.admission_solver_calls += 1;
                    match admission.step(alphabet, &bank, &branches[branch], true, z3, &mut solver)
                    {
                        Ok(Step::Found(t)) => Some(t),
                        Ok(Step::Exhausted) => {
                            branches[branch].exhausted = true;
                            None
                        }
                        Ok(Step::Pending) => continue,
                        Err(e) => {
                            fatal = true;
                            stop = e;
                            break 'run;
                        }
                    }
                } else {
                    rt.borrow_mut().stats.kernel_examined += 1;
                    match branches[branch]
                        .admission
                        .as_mut()
                        .unwrap()
                        .step(kernel.as_ref().unwrap())
                    {
                        Ok(None) => {
                            branches[branch].exhausted = true;
                            None
                        }
                        Ok(Some(t)) => t,
                        Err(e) => {
                            if e != "kernel_arithmetic_limit" {
                                fatal = true;
                                stop = e;
                                break 'run;
                            }
                            branches[branch].stopped = Some(e.clone());
                            kernel = None;
                            let mut r = rt.borrow_mut();
                            for id in 0..r.slots.len() {
                                if r.slots[id].branch == 1 {
                                    r.withdraw(id);
                                    r.slots[id].disabled = true;
                                    r.slots[id].stop = Some(e.clone());
                                    tasks[id] = None;
                                }
                            }
                            continue;
                        }
                    }
                };
                if let Some(theta) = theta {
                    if branches[branch].visited.contains(&theta)
                        || !allowed(&rt.borrow(), &theta, branch)
                        || bank.excludes(&theta, branches[branch].d, branch == 1 && mode == 2)
                    {
                        if branch == 0 {
                            fatal = true;
                            stop = "BUG:solver_model_validation".into();
                            break 'run;
                        }
                        continue;
                    }
                    let existing = rt
                        .borrow()
                        .slots
                        .iter()
                        .position(|s| s.branch == branch && s.theta == theta);
                    let id = if let Some(id) = existing {
                        id
                    } else {
                        if !capacity {
                            fatal = true;
                            stop = "BUG:admission_capacity".into();
                            break 'run;
                        }
                        let encoded = rt.borrow_mut().arena.encode(&seed, &theta);
                        let x = match encoded {
                            Ok(x) => x,
                            Err(e) => {
                                if matches!(e.as_str(), "height_limit" | "word_limit") {
                                    branches[branch].visited.insert(theta.clone());
                                    rt.borrow_mut()
                                        .stats
                                        .admission_failures
                                        .push((branch, theta, e));
                                    continue;
                                }
                                fatal = e.starts_with("BUG");
                                stop = e;
                                break 'run;
                            }
                        };
                        let bases = {
                            let mut r = rt.borrow_mut();
                            let begin = Instant::now();
                            let answer = if r.limits.transplant {
                                let Runtime {
                                    arena, raw, limits, ..
                                } = &mut *r;
                                bank.initialize(
                                    arena,
                                    &theta,
                                    branch == 1 && mode == 2,
                                    &seed,
                                    branches[branch].d,
                                    limits.word,
                                    raw,
                                )
                            } else {
                                Ok((initial(alphabet, x), initial(alphabet, 1), 0))
                            };
                            r.stats.transfer_us += begin.elapsed().as_micros();
                            answer
                        };
                        let (xs, es, reused) = match bases {
                            Ok(v) => v,
                            Err(e) => {
                                if matches!(e.as_str(), "height_limit" | "word_limit") {
                                    branches[branch].visited.insert(theta.clone());
                                    rt.borrow_mut()
                                        .stats
                                        .admission_failures
                                        .push((branch, theta, e));
                                    continue;
                                }
                                fatal = e.starts_with("BUG");
                                stop = e;
                                break 'run;
                            }
                        };
                        let mut r = rt.borrow_mut();
                        if let Err(e) = r.check() {
                            fatal = e == "clock_guard";
                            stop = e;
                            break 'run;
                        }
                        r.stats.initial_rank_sum += total(&xs);
                        if reused > 0 {
                            r.stats.transferred_workers += 1;
                            r.stats.transferred_rows += reused;
                        }
                        let id = r.slots.len();
                        r.slots.push(Slot {
                            branch,
                            wm: branch == 1 && mode == 2,
                            disabled: false,
                            theta: theta.clone(),
                            xs,
                            es,
                            published: None,
                            mail: None,
                            revision: 0,
                            stop: None,
                        });
                        tasks.push(None);
                        id
                    };
                    branches[branch].visited.insert(theta);
                    rt.borrow_mut().slots[id].stop = None;
                    tasks[id] = Some(Box::pin(recovery_worker(
                        rt.clone(),
                        id,
                        branches[branch].d,
                    )));
                    let live = tasks.iter().filter(|t| t.is_some()).count();
                    let mut r = rt.borrow_mut();
                    r.stats.peak_running = r.stats.peak_running.max(live);
                    if retained.is_some() {
                        r.stats.warm_resumes += 1;
                    } else if branch == 0 {
                        r.stats.solver_admissions += 1;
                    }
                }
            }
            // Ordinary fairness is unchanged: every live task gets its normal
            // poll before at most 64 total round-robin refit polls. These do
            // not admit new tasks, resurrect completed tasks or query targets
            // outside the same paid Runtime and deadline.
            let eligible = {
                let r = rt.borrow();
                tasks
                    .iter()
                    .enumerate()
                    .filter(|(id, t)| {
                        t.is_some()
                            && !r.slots[*id].disabled
                            && r.slots[*id].revision > 0
                            && r.slots[*id].published.is_none()
                    })
                    .map(|(id, _)| id)
                    .collect()
            };
            let bonus = refit_scheduler.extra_polls(eligible, 64);
            let order = (0..tasks.len())
                .map(|id| (id, false))
                .chain(bonus.into_iter().map(|id| (id, true)));
            for (id, extra) in order {
                if extra && rt.borrow().slots[id].published.is_some() {
                    continue;
                }
                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                }
                if tasks[id].is_none() {
                    continue;
                }
                paid!();
                let branch = rt.borrow().slots[id].branch;
                {
                    let mut r = rt.borrow_mut();
                    r.active_branch = Some(branch);
                    r.stats.branch_polls[branch] += 1;
                }
                let result = tasks[id].as_mut().unwrap().as_mut().poll(&mut cx);
                rt.borrow_mut().active_branch = None;
                if rt.borrow().slots[id].disabled {
                    tasks[id] = None;
                    continue;
                }
                if let Poll::Ready(result) = result {
                    tasks[id] = None;
                    match result {
                        Ok(c) => {
                            if inv(&c.basis).is_err() {
                                fatal = true;
                                stop = "BUG:invalid_rank_certificate".into();
                                break 'run;
                            }
                            let wm = wm_certificate(&rt.borrow().arena, &c);
                            let added = {
                                let r = rt.borrow();
                                bank.add(&r.arena, &c, &r.raw, r.limits.word)
                            };
                            if let Err(e) = added {
                                fatal = e.starts_with("BUG");
                                stop = e;
                                break 'run;
                            }
                            wm_certificates.push(wm);
                            clauses.push(c);
                            let mut r = rt.borrow_mut();
                            for j in 0..r.slots.len() {
                                if r.slots[j].disabled {
                                    continue;
                                }
                                let b = r.slots[j].branch;
                                if bank.excludes(
                                    &r.slots[j].theta,
                                    recovery_slot_ceiling(
                                        &r.slots[j],
                                        branches[b].d,
                                        r.limits.rank,
                                    ),
                                    b == 1 && mode == 2,
                                ) {
                                    r.withdraw(j);
                                    r.slots[j].stop = Some("rank_clause".into());
                                    tasks[j] = None;
                                }
                            }
                        }
                        Err(e) => {
                            let global = matches!(
                                e.as_str(),
                                "mq_limit" | "symbol_limit" | "deadline" | "arena_limit"
                            );
                            let local = matches!(
                                e.as_str(),
                                "word_limit"
                                    | "height_limit"
                                    | "rank_limit"
                                    | "slp_level_limit"
                                    | "slp_size_overflow"
                                    | "conditional_ineligible"
                            );
                            rt.borrow_mut().slots[id].stop = Some(e.clone());
                            if global || !local {
                                fatal = !global;
                                stop = e;
                                break 'run;
                            }
                        }
                    }
                }
            }
            for branch in 0..branches.len() {
                if branches[branch].stopped.is_some() {
                    continue;
                }
                if tasks
                    .iter()
                    .enumerate()
                    .any(|(id, t)| t.is_some() && rt.borrow().slots[id].branch == branch)
                {
                    continue;
                }
                // Do not confuse a slow one-vector admission cursor with exhaustion.
                if !branches[branch].exhausted {
                    continue;
                }
                paid!();
                let feasible = if branch == 0 {
                    match admission.step(alphabet, &bank, &branches[branch], false, z3, &mut solver)
                    {
                        Ok(Step::Found(_)) => Some(true),
                        Ok(Step::Exhausted) => Some(false),
                        Ok(Step::Pending) => None,
                        Err(e) => {
                            fatal = true;
                            stop = e;
                            break 'run;
                        }
                    }
                } else {
                    if branches[branch].full.is_none() {
                        branches[branch].full = Some(KernelCursor::new(kernel.as_ref().unwrap()));
                    }
                    rt.borrow_mut().stats.kernel_examined += 1;
                    match branches[branch]
                        .full
                        .as_mut()
                        .unwrap()
                        .step(kernel.as_ref().unwrap())
                    {
                        Ok(None) => Some(false),
                        Ok(Some(Some(t))) => {
                            if allowed(&rt.borrow(), &t, 1)
                                && !bank.excludes(&t, branches[branch].d, branch == 1 && mode == 2)
                            {
                                Some(true)
                            } else {
                                None
                            }
                        }
                        Ok(Some(None)) => None,
                        Err(e) => {
                            if e != "kernel_arithmetic_limit" {
                                fatal = true;
                                stop = e;
                                break 'run;
                            }
                            branches[branch].stopped = Some(e.clone());
                            kernel = None;
                            let mut r = rt.borrow_mut();
                            for id in 0..r.slots.len() {
                                if r.slots[id].branch == 1 {
                                    r.withdraw(id);
                                    r.slots[id].disabled = true;
                                    r.slots[id].stop = Some(e.clone());
                                    tasks[id] = None;
                                }
                            }
                            continue;
                        }
                    }
                };
                match feasible {
                    None => (),
                    Some(true) => branches[branch].stopped = Some("worker_resources".into()),
                    Some(false) => {
                        if !branches[branch].advance_recovery(
                            rt.borrow().limits.rank,
                            if branch == 1 { kernel.as_ref() } else { None },
                        ) {
                            continue;
                        }
                        let mut r = rt.borrow_mut();
                        r.stats.phases += 1;
                        let q = r.stats.mq;
                        r.stats.ceiling_events.push((q, branch, branches[branch].d));
                    }
                }
            }
            if branches.iter().all(|b| b.stopped.is_some()) {
                stop = if branches.len() == 1 {
                    branches[0].stopped.clone().unwrap()
                } else {
                    "branches_stopped".into()
                };
                break;
            }
        }
        drop(tasks);
    }
    // One bounded terminal quantum; remaining export/cleanup debt stays owned
    // and visible in Outcome, never represented as completed retirement.
    if let Some(source) = &mut acquisition
        && let Err(e) = source
            .request_stop("trajectory_stopped")
            .and_then(|_| source.cleanup_quantum(&rt.borrow().positives))
    {
        rt.borrow_mut().stats.adaptive_cleanup_error = Some(e);
    }

    if repaired.is_none()
        && !fatal
        && !recovery.tried
        && !rt.borrow().zero
        && matches!(
            stop.as_str(),
            "branches_stopped" | "worker_resources" | "ceiling_limit"
        )
        && rt.borrow().slots.iter().all(|s| s.published.is_none())
    {
        match recovery.try_alternate(&rt, alphabet, seeds) {
            Ok(Some(h)) => {
                repaired = Some(h);
                stop = "recovery_audited".into();
            }
            Ok(None) => (),
            Err(e) => {
                fatal = e == "clock_guard" || e.starts_with("BUG");
                stop = e;
            }
        }
    }
    report.context_search = Some(recovery.json(&directed, &admission));
    let mut r = Rc::try_unwrap(rt)
        .ok()
        .expect("worker futures dropped")
        .into_inner();
    r.stats.guard_blocks = bank.block_count();
    r.stats.guard_rows = bank.guard_rows();
    r.stats.guard_checks = bank.checks.get();
    r.stats.guard_cache_hits = bank.cache_hits.get();
    r.stats.guard_payload_bytes = bank.payload_bytes();
    r.stats.guard_preparation_us = bank.preparation_us;
    r.stats.seed_certificates = bank.seed_certificates;
    let selected = r
        .slots
        .iter()
        .filter(|s| !s.disabled)
        .filter_map(|s| s.published.as_ref().map(|p| (p, s.branch)))
        .min_by_key(|(p, b)| (p.hyp.n, p.hyp.roles.clone(), *b));
    let (hyp, level) = if fatal {
        (None, 0)
    } else if let Some(h) = repaired {
        (Some(h), 0)
    } else if let Some((p, _)) = selected {
        (Some(p.hyp.as_ref().clone()), p.level)
    } else if r.zero {
        (Some(Hyp::zero(alphabet)), 0)
    } else {
        (None, 0)
    };
    if stop.is_empty() {
        stop = "BUG:missing_stop".into();
    }
    let ids = clauses
        .iter()
        .flat_map(|c| c.roots.iter().flat_map(|&t| r.arena.subtrees(t)))
        .collect::<BTreeSet<_>>();
    let certificate_nodes = ids
        .into_iter()
        .map(|i| (i, r.arena.nodes[i].op, r.arena.nodes[i].kids.clone()))
        .collect();
    Outcome {
        acquisition,
        hyp,
        level,
        stop,
        stats: std::mem::take(&mut r.stats),
        solver,
        raw: r.raw,
        positives: r.positives,
        elapsed_us: r.start.elapsed().as_micros(),
        nodes: r.arena.nodes.len(),
        clauses,
        certificate_nodes,
        slot_branches: r.slots.iter().map(|s| s.branch).collect(),
        slot_wm: r.slots.iter().map(|s| s.wm).collect(),
        branch_summary: branches.into_iter().map(|b| (b.d, b.stopped)).collect(),
        wm_certificates,
        slot_dimensions: r
            .slots
            .iter()
            .map(|s| s.xs.iter().map(Vec::len).collect())
            .collect(),
        slot_summary: r
            .slots
            .into_iter()
            .map(|s| {
                let rank = total(&s.xs);
                (s.theta, rank, s.stop)
            })
            .collect(),
    }
}

#[derive(Default)]
struct Recovery {
    anchors: Vec<Vec<usize>>,
    coverage_mq: usize,
    tried: bool,
    recovery_mq: usize,
    trigger_mq: Option<usize>,
    reason: String,
}
impl Recovery {
    fn discover(&mut self, rt: &Shared<'_>, alphabet: usize, first: &[usize]) -> Result<()> {
        let r = rt.borrow();
        let start = r.stats.mq;
        let allowance = (r.limits.mq.saturating_sub(start) / 6).min(150_000);
        let end = r.start.elapsed() + (r.limits.wall.saturating_sub(r.start.elapsed())) / 8;
        let word_limit = r.limits.word;
        drop(r);
        let result = coverage::acquire(alphabet, first, allowance, word_limit, |w| {
            if rt.borrow().start.elapsed() >= end {
                return Err("coverage_slice".into());
            }
            charge(rt)?;
            rt.borrow_mut().raw(w)
        });
        self.coverage_mq = rt.borrow().stats.mq - start;
        if let Ok(evidence) = &result {
            self.anchors = evidence.anchors.clone();
        }
        if self.anchors.is_empty() {
            self.anchors.push(first.to_vec());
        }
        result.map(|_| ())
    }

    fn needs_alternate(&self, rt: &Shared<'_>) -> bool {
        if self.tried {
            return false;
        }
        let r = rt.borrow();
        // 32 is the last full doubling band before the u64 basis cap of 63.
        // A genuine refutation here puts an entire near-cap refit at risk.
        r.slots.iter().any(|s| {
            s.revision > 0
                && s.published.is_none()
                && s.stop.is_none()
                && !s.disabled
                && total(&s.xs).next_power_of_two() >= 32
        }) && r.slots.iter().all(|s| s.published.is_none())
    }

    fn try_alternate(
        &mut self,
        rt: &Shared<'_>,
        alphabet: usize,
        seeds: &[Vec<usize>],
    ) -> Result<Option<Hyp>> {
        self.tried = true;
        let start = rt.borrow().stats.mq;
        self.trigger_mq = Some(start);
        let anchors = if seeds.is_empty() {
            &self.anchors[..]
        } else {
            seeds
        };
        let result = structural::recover(rt, alphabet, anchors);
        self.recovery_mq = rt.borrow().stats.mq - start;
        match result {
            Ok((h, reason)) => {
                self.reason = reason;
                if let Some(h) = &h {
                    let r = rt.borrow();
                    if r.limits.hybrid_trace {
                        eprintln!(
                            "RECOVERY\t{{\"event\":\"global_publication\",\"rank\":{},\"work\":{}}}",
                            h.n,
                            r.trace_work()
                        );
                    }
                }
                Ok(h)
            }
            Err(e)
                if matches!(
                    e.as_str(),
                    "structural_slice" | "word_limit" | "height_limit" | "rank_limit"
                ) =>
            {
                self.reason = e;
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    fn json(&self, directed: &Directed, admission: &Admission) -> String {
        format!(
            r#"{{"generator":"recovery-dsc-v1","coverage_mq":{},"coverage_anchors":{},"structural_attempt":{},"trigger_mq":{},"structural_mq":{},"structural_stop":{:?},"solver_fallbacks":{},"role_maps_checked":{},"directed":{}}}"#,
            self.coverage_mq,
            self.anchors.len(),
            self.tried,
            self.trigger_mq
                .map(|q| q.to_string())
                .unwrap_or("null".into()),
            self.recovery_mq,
            self.reason,
            admission.switches,
            admission.examined,
            directed.json()
        )
    }
}
pub fn learn_recovery<'a>(
    alphabet: usize,
    oracle: impl FnMut(&[usize]) -> bool + 'a,
    limits: Limits,
    z3: &str,
    sequential: bool,
    seeds: &[Vec<usize>],
) -> SeededOutcome {
    let mut report = SeedReport {
        supplied_words: seeds.len(),
        empty_list_fallback: seeds.is_empty(),
        ..Default::default()
    };
    let outcome = run_recovery(alphabet, oracle, limits, z3, sequential, seeds, &mut report);
    SeededOutcome {
        outcome,
        seeds: report,
    }
}

#[cfg(test)]
mod recovery_tests {
    use super::*;
    #[test]
    fn fallback_role_cursor_yields_and_preserves_every_unvisited_assignment() {
        let bank = crate::engine::guards::Database::new(4);
        let mut b = Branch::new(81, 1, None);
        let deliberately_visited = vec![0; 4];
        b.visited.insert(deliberately_visited.clone());
        let mut cursor = Admission {
            key: Some((1, true)),
            cursor: Some(vec![0; 4]),
            ..Default::default()
        };
        let mut found = BTreeSet::new();
        loop {
            match cursor
                .step(4, &bank, &b, true, "unused", &mut Metrics::default())
                .unwrap()
            {
                Step::Found(t) => {
                    assert!(found.insert(t));
                }
                Step::Pending => (),
                Step::Exhausted => break,
            }
        }
        assert_eq!(found.len(), 80);
        assert!(!found.contains(&deliberately_visited));
        assert_eq!(cursor.examined, 81);
    }
}
