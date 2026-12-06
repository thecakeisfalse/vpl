//! Real labelled minors, symbolic transfer guards and new-worker bases.

use crate::error::{Error, Failure, Limit};
use crate::{
    Basis, Result, TermDomain,
    roles::{RoleBound, RoleGuard as Guard, RoleRow},
    tree::{Arena, Op, TermId},
};
use gf2::Matrix;
use kernel::{Kernel, MAX_DIMENSION, Role};
use std::{
    cell::OnceCell,
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

/// A rank obstruction witnessed by actual labelled observations.
#[derive(Clone, Debug)]
pub struct RankCertificate {
    /// Order of the nonsingular labelled observation minor.
    pub order: usize,
    /// Symbol roles required by this witness.
    pub support: Vec<(usize, Role)>,
    /// Packed rows of the labelled observation matrix.
    pub basis: Vec<u64>,
    /// Arena-local roots needed to reconstruct the witness.
    pub roots: Vec<TermId>,
    /// Component indices and their witnessed dimensions.
    pub components: Vec<(usize, usize)>,
}

#[derive(Clone, Debug)]
struct Block {
    sort: usize,
    xs: Vec<Vec<usize>>,
    cs: Vec<(Vec<usize>, Vec<usize>)>,
    matrix: Matrix,
    g: Guard,
    w: Guard,
}

impl Block {
    fn guard(&self, domain: TermDomain) -> &Guard {
        match domain {
            TermDomain::General => &self.g,
            TermDomain::WellMatched => &self.w,
        }
    }
}

fn row(kernel: &impl Kernel, out: &mut BTreeSet<Vec<i128>>, v: Vec<i128>) {
    let d = v.iter().fold(0, |d, &x| kernel.gcd(d, x.unsigned_abs())) as i128;
    if d > 0 {
        out.insert(v.into_iter().map(|x| x / d).collect());
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConstraintKind {
    Suffix,
    Prefix,
    Balanced,
}

fn constraints(
    kernel: &impl Kernel,
    w: &[usize],
    a: usize,
    kind: ConstraintKind,
    out: &mut BTreeSet<Vec<i128>>,
) {
    let mut counts = vec![0i128; a];

    if kind == ConstraintKind::Suffix {
        for &x in w.iter().rev() {
            counts[x] += 1;
            row(kernel, out, counts.clone());
        }
    } else {
        for &x in w {
            counts[x] += 1;
            row(kernel, out, counts.iter().map(|&n| -n).collect());
        }

        if kind == ConstraintKind::Balanced {
            row(kernel, out, counts);
        }
    }
}

fn make_guard(
    s: usize,
    xs: &[Vec<usize>],
    cs: &[(Vec<usize>, Vec<usize>)],
    a: usize,
    wm: bool,
    kernel: &impl Kernel,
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
            constraints(kernel, x, a, ConstraintKind::Balanced, &mut rows);
        }

        if s != 1 {
            for (u, v) in cs {
                let mut w = u.clone();
                w.extend(v);
                constraints(kernel, &w, a, ConstraintKind::Balanced, &mut rows);
            }
        }
    } else if s != 1 {
        let kind = if s == 0 {
            ConstraintKind::Suffix
        } else if s % 2 == 1 {
            ConstraintKind::Prefix
        } else {
            ConstraintKind::Balanced
        };

        for x in xs {
            constraints(kernel, x, a, kind, &mut rows);
        }
    }

    Guard {
        call,
        rows: rows.into_iter().map(RoleRow::new).collect(),
        disabled: false,
    }
}

#[derive(Clone, Copy)]
struct SelectedDimension {
    witness: usize,
    minimum: usize,
}

struct PlannedBound {
    witness: usize,
    condition: usize,
    minimum: usize,
}

struct ComponentPlan {
    sort: usize,
    call: Option<usize>,
    bounds: Vec<PlannedBound>,
}

struct SelectionPlan {
    components: Vec<ComponentPlan>,
    conditions: usize,
}

impl SelectionPlan {
    fn new(blocks: &[Block], domain: TermDomain) -> Self {
        let mut guards = BTreeMap::new();
        let mut strongest = BTreeMap::new();

        for (witness, block) in blocks.iter().enumerate() {
            let guard = block.guard(domain);

            if guard.disabled {
                continue;
            }

            let next = guards.len();
            let condition = *guards.entry(guard).or_insert(next);
            let selected = strongest.entry((block.sort, condition)).or_insert(witness);

            if block.matrix.shape().0 > blocks[*selected].matrix.shape().0 {
                *selected = witness;
            }
        }

        let mut components = BTreeMap::new();

        for ((sort, condition), witness) in strongest {
            let block = &blocks[witness];
            let call = block.guard(domain).call;
            let component = components.entry(sort).or_insert_with(|| ComponentPlan {
                sort,
                call,
                bounds: Vec::new(),
            });

            if component.call != call {
                component.call = None;
            }

            component.bounds.push(PlannedBound {
                witness,
                condition,
                minimum: block.matrix.shape().0,
            });
        }

        for component in components.values_mut() {
            component
                .bounds
                .sort_unstable_by_key(|bound| (Reverse(bound.minimum), bound.witness));
        }

        Self {
            components: components.into_values().collect(),
            conditions: guards.len(),
        }
    }

    fn advance(
        &self,
        blocks: &[Block],
        output: &mut RoleSelection,
        checks: &mut usize,
        rank_limit: Option<usize>,
    ) {
        if rank_limit.is_some_and(|rank| output.exceeds(rank)) {
            return;
        }

        while output.next_component < self.components.len() {
            let component = &self.components[output.next_component];
            output.next_component += 1;

            if component
                .call
                .is_some_and(|symbol| output.roles[symbol] != Role::Call)
            {
                continue;
            }

            for bound in &component.bounds {
                let holds = *output.evaluated[bound.condition].get_or_insert_with(|| {
                    *checks += 1;
                    blocks[bound.witness]
                        .guard(output.domain)
                        .holds(&output.roles)
                });

                if holds {
                    output.dimensions[component.sort] = Some(SelectedDimension {
                        witness: bound.witness,
                        minimum: bound.minimum,
                    });
                    output.total = output
                        .total
                        .and_then(|total| total.checked_add(bound.minimum));
                    break;
                }
            }

            if rank_limit.is_some_and(|rank| output.exceeds(rank)) {
                break;
            }
        }
    }
}

struct RoleSelection {
    roles: Vec<Role>,
    domain: TermDomain,
    dimensions: Vec<Option<SelectedDimension>>,
    evaluated: Vec<Option<bool>>,
    next_component: usize,
    total: Option<usize>,
}

impl RoleSelection {
    fn reset(&mut self, roles: &[Role], domain: TermDomain, conditions: usize) {
        self.roles.copy_from_slice(roles);
        self.domain = domain;
        self.evaluated.resize(conditions, None);
        self.evaluated.fill(None);
        self.dimensions.fill(None);
        self.next_component = 0;
        self.total = Some(0);
    }

    fn exceeds(&self, rank: usize) -> bool {
        self.total.is_none_or(|total| total > rank)
    }
}

/// Input restrictions and paid observations for a checked basis transfer.
pub struct Transfer<'a> {
    /// Visibility assignment receiving the transferred representatives.
    pub roles: &'a [Role],
    /// Constructor language required by the receiving basis.
    pub domain: TermDomain,
    /// An actually paid positive word anchoring the full-word sort.
    pub seed: &'a [usize],
    /// Maximum total dimension accepted by this transfer.
    pub dimension_limit: usize,
    /// Maximum decoded query length during paid-grid replay.
    pub word_limit: usize,
    /// Previously paid membership labels used to check every transferred cell.
    pub paid: &'a BTreeMap<Vec<usize>, bool>,
}

/// Reconstructed basis data committed only after complete validation.
pub struct TransferredBasis {
    /// The complete basis, retaining its checked roles and constructor language.
    pub basis: Basis,
    /// Retained observation rows reconstructed during transfer.
    pub rows: usize,
}

/// Labelled rank witnesses, guarded dimension bounds and checked basis transfer.
pub struct Database<'k, K: Kernel> {
    kernel: &'k K,
    a: usize,
    blocks: Vec<Block>,
    cache: Option<RoleSelection>,
    compiled: OnceCell<Vec<RoleBound>>,
    general_plan: OnceCell<SelectionPlan>,
    well_matched_plan: OnceCell<SelectionPlan>,
    /// Time spent preparing labelled blocks, in microseconds.
    pub preparation_us: u128,
    /// Guards actually evaluated during dimension selection.
    pub checks: usize,
    /// Role/mode selections served from the retained cache.
    pub cache_hits: usize,
    seed_certificates: usize,
    /// Certificates successfully committed to the database.
    pub source_certificates: usize,
}

impl<'k, K: Kernel> Database<'k, K> {
    /// Start an empty certificate database for the fixed alphabet.
    pub fn new(a: usize, kernel: &'k K) -> Self {
        Self {
            kernel,
            a,
            blocks: vec![],
            cache: None,
            compiled: OnceCell::new(),
            general_plan: OnceCell::new(),
            well_matched_plan: OnceCell::new(),
            preparation_us: 0,
            checks: 0,
            cache_hits: 0,
            seed_certificates: 0,
            source_certificates: 0,
        }
    }

    /// Construct and commit a certificate from a previously paid positive seed.
    ///
    /// # Errors
    /// Rejects invalid encodings, dimensions or disagreements with the paid observation grid.
    /// A failed operation does not commit certificate blocks or counters.
    pub fn add_seed(
        &mut self,
        arena: &mut Arena,
        word: &[usize],
        raw: &BTreeMap<Vec<usize>, bool>,
        max: usize,
    ) -> Result<RankCertificate> {
        let clause = seed_clause(arena, self.a, word)?;

        self.add(arena, &clause, raw, max)?;
        self.seed_certificates += 1;
        Ok(clause)
    }

    /// Return the number of successfully committed seed certificates.
    pub fn seed_certificates(&self) -> usize {
        self.seed_certificates
    }

    /// Validate and commit a labelled rank witness atomically.
    ///
    /// # Errors
    /// Rejects unsupported roles, malformed components, singular blocks or unpaid/mismatching cells.
    /// All term handles must belong to the supplied arena.
    pub fn add(
        &mut self,
        arena: &Arena,
        c: &RankCertificate,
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
        c: &RankCertificate,
        raw: &BTreeMap<Vec<usize>, bool>,
        max: usize,
    ) -> Result<()> {
        let n = c.order;

        if n == 0 || n > MAX_DIMENSION || c.roots.len() != 2 * n || c.basis.len() != n {
            return Err(Failure::Invariant {
                operation: "guard certificate size",
            }
            .into());
        }

        if arena.support(&c.roots) != c.support {
            return Err(Failure::Invariant {
                operation: "guard certificate support",
            }
            .into());
        }

        let mut offset = 0;
        let mut pending = vec![];
        let mut previous = None;

        for &(s, k) in &c.components {
            if s >= 2 * (self.a + 1) || k == 0 || k > n - offset || previous.is_some_and(|p| p >= s)
            {
                return Err(Failure::Invariant {
                    operation: "guard component",
                }
                .into());
            }

            previous = Some(s);

            let mut xs = vec![];
            let mut cs = vec![];
            let mut matrix = vec![];

            for i in 0..k {
                let x = c.roots[offset + i];
                let e = c.roots[n + offset + i];

                if !arena.is_representative(x, s) || arena.context_sort(e) != Some(s) {
                    return Err(Failure::Invariant {
                        operation: "guard source type",
                    }
                    .into());
                }

                let w = arena.decode(x, max)?;
                let (u, v) = arena.split_context(e, max)?;

                if w.iter()
                    .chain(u.iter())
                    .chain(v.iter())
                    .any(|&a| a >= self.a)
                {
                    return Err(Failure::Invariant {
                        operation: "guard source alphabet",
                    }
                    .into());
                }

                let shape = if s == 0 {
                    u.is_empty()
                } else if s == 1 {
                    u.is_empty() && v.is_empty() && k == 1
                } else {
                    u.last() == Some(&(s / 2 - 1)) && (s % 2 == 0 || v.is_empty())
                };

                if !shape {
                    return Err(Failure::Invariant {
                        operation: "guard context shape",
                    }
                    .into());
                }

                let mask = ((1u64 << k) - 1) << offset;

                if c.basis[offset + i] & !mask != 0 {
                    return Err(Failure::Invariant {
                        operation: "guard cross sort entry",
                    }
                    .into());
                }

                matrix.push((c.basis[offset + i] >> offset) & ((1u64 << k) - 1));
                xs.push(w);
                cs.push((u, v));
            }

            let matrix = Matrix::from_packed_rows(k, matrix).map_err(kernel::Error::from)?;

            self.kernel
                .invert(matrix.as_view())
                .map_err(Error::from_inversion)
                .map_err(|source| Failure::InvariantContext {
                    operation: "invalid rank certificate",
                    source: source.into(),
                })?;

            for (i, x) in xs.iter().enumerate() {
                for (j, (u, v)) in cs.iter().enumerate() {
                    let mut w = u.clone();
                    w.extend(x);
                    w.extend(v);
                    let expected = matrix.get(i, j).ok_or(Failure::Invariant {
                        operation: "guard matrix shape",
                    })?;

                    if w.len() > max || raw.get(&w) != Some(&expected) {
                        return Err(Failure::Invariant {
                            operation: "guard uncached label",
                        }
                        .into());
                    }
                }
            }

            let g = make_guard(s, &xs, &cs, self.a, false, self.kernel);
            let w = make_guard(s, &xs, &cs, self.a, true, self.kernel);

            pending.push(Block {
                sort: s,
                xs,
                cs,
                matrix,
                g,
                w,
            });
            offset += k;
        }

        if offset != n {
            return Err(Failure::Invariant {
                operation: "guard component total",
            }
            .into());
        }

        self.blocks.extend(pending);
        self.source_certificates += 1;
        self.cache = None;
        self.compiled.take();
        self.general_plan.take();
        self.well_matched_plan.take();
        Ok(())
    }

    fn selection(
        &mut self,
        theta: &[Role],
        domain: TermDomain,
        rank_limit: Option<usize>,
    ) -> &RoleSelection {
        assert_eq!(theta.len(), self.a);

        let cached = self
            .cache
            .as_ref()
            .is_some_and(|selection| selection.roles == theta && selection.domain == domain);

        let plan = match domain {
            TermDomain::General => self
                .general_plan
                .get_or_init(|| SelectionPlan::new(&self.blocks, domain)),
            TermDomain::WellMatched => self
                .well_matched_plan
                .get_or_init(|| SelectionPlan::new(&self.blocks, domain)),
        };
        let selection = self.cache.get_or_insert_with(|| RoleSelection {
            roles: vec![Role::Internal; self.a],
            domain,
            dimensions: vec![None; 2 * (self.a + 1)],
            evaluated: Vec::new(),
            next_component: 0,
            total: Some(0),
        });

        if cached {
            self.cache_hits += 1;
        } else {
            selection.reset(theta, domain, plan.conditions);
        }

        plan.advance(&self.blocks, selection, &mut self.checks, rank_limit);
        selection
    }

    fn best(&mut self, theta: &[Role], domain: TermDomain) -> &[Option<SelectedDimension>] {
        &self.selection(theta, domain, None).dimensions
    }

    /// Compute the strongest applicable witnessed dimension for each sort.
    /// Retains only the last role/domain selection; scanning candidates does not retain history.
    ///
    /// # Panics
    /// The role vector must match the database alphabet size.
    pub fn dimensions(&mut self, theta: &[Role], domain: TermDomain) -> Vec<usize> {
        self.best(theta, domain)
            .iter()
            .map(|b| b.map_or(0, |selection| selection.minimum))
            .collect()
    }

    /// Check whether certified dimensions exceed the requested total rank.
    ///
    /// # Panics
    /// The role vector must match the database alphabet size.
    pub fn excludes(&mut self, theta: &[Role], d: usize, domain: TermDomain) -> bool {
        self.selection(theta, domain, Some(d)).exceeds(d)
    }

    /// Compile solver-independent bounds for the general constructor signature.
    pub fn role_bounds(&self) -> &[RoleBound] {
        self.compiled
            .get_or_init(|| {
                let mut distinct = BTreeMap::new();

                for block in &self.blocks {
                    let n = distinct
                        .entry((block.sort, block.g.clone()))
                        .or_insert(0usize);
                    *n = (*n).max(block.matrix.shape().0);
                }

                distinct
                    .into_iter()
                    .map(|((sort, guard), minimum)| RoleBound {
                        sort,
                        guard,
                        minimum,
                    })
                    .collect()
            })
            .as_slice()
    }

    /// Reconstruct a basis after validating its complete paid observation grid.
    ///
    /// # Errors
    /// Rejects a nonpositive seed, incompatible roles, excessive dimensions or failed cell replay.
    /// No partially validated basis is returned.
    pub fn initialize(
        &mut self,
        arena: &mut Arena,
        transfer: Transfer<'_>,
    ) -> Result<TransferredBasis> {
        let Transfer {
            roles: theta,
            domain,
            seed,
            dimension_limit: cap,
            word_limit: max,
            paid: raw,
        } = transfer;
        let wm = domain == TermDomain::WellMatched;

        if raw.get(seed) != Some(&true) {
            return Err(Failure::Invariant {
                operation: "transfer nonpositive seed",
            }
            .into());
        }

        if wm && !self.kernel.balanced(seed, theta) {
            return Err(Failure::Stopped(Limit::ConditionalIneligible).into());
        }

        let best = self.best(theta, domain).to_vec();

        let size = best
            .iter()
            .enumerate()
            .map(|(s, b)| {
                if s == 1 {
                    1
                } else {
                    b.map_or(0, |selection| selection.minimum)
                }
            })
            .sum::<usize>();

        if size > cap {
            return Err(Failure::Invariant {
                operation: "transfer exceeds admission cap",
            }
            .into());
        }

        let mut xs = vec![vec![]; 2 * (self.a + 1)];
        let mut es = xs.clone();
        let mut rows = 0;

        xs[1].push(arena.encode(seed, theta)?);
        es[1].push(TermId::HOLE);

        for (s, index) in best.into_iter().enumerate() {
            if s == 1 {
                continue;
            }

            let Some(i) = index else { continue };
            let b = &self.blocks[i.witness];

            for x in &b.xs {
                xs[s].push(arena.encode_fragment(x, theta, s)?);
            }

            for (u, v) in &b.cs {
                es[s].push(arena.raw_context(u, v, theta, s)?);
            }

            for &x in &xs[s] {
                if !arena.is_representative(x, s) {
                    return Err(Failure::Invariant {
                        operation: "transfer representative type",
                    }
                    .into());
                }
            }

            for &e in &es[s] {
                if arena.context_sort(e) != Some(s) {
                    return Err(Failure::Invariant {
                        operation: "transfer context type",
                    }
                    .into());
                }
            }

            if wm
                && xs[s]
                    .iter()
                    .chain(&es[s])
                    .any(|&t| !arena.is_well_matched(t))
            {
                return Err(Failure::Invariant {
                    operation: "transfer wm signature",
                }
                .into());
            }

            for (i, &x) in xs[s].iter().enumerate() {
                for (j, &e) in es[s].iter().enumerate() {
                    let q = arena.plug(e, x)?;
                    let w = arena.decode(q, max)?;
                    let mut original = b.cs[j].0.clone();

                    original.extend(&b.xs[i]);
                    original.extend(&b.cs[j].1);

                    let expected = b.matrix.get(i, j).ok_or(Failure::Invariant {
                        operation: "transfer matrix shape",
                    })?;

                    if w != original || raw.get(&w) != Some(&expected) {
                        return Err(Failure::Invariant {
                            operation: "transfer actual grid",
                        }
                        .into());
                    }
                }
            }

            rows += b.matrix.shape().0;
        }

        if xs.iter().map(Vec::len).sum::<usize>() != size {
            return Err(Failure::Invariant {
                operation: "transfer rank total",
            }
            .into());
        }

        Ok(TransferredBasis {
            basis: Basis::from_components(theta.to_vec(), domain, xs, es),
            rows,
        })
    }

    /// Return the number of retained labelled matrix blocks.
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Return the number of retained general and well-matched guard rows.
    pub fn guard_rows(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| b.g.rows.len() + b.w.rows.len())
            .sum()
    }

    /// Estimate initialized certificate payload, excluding allocator and process overhead.
    pub fn payload_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| {
                (b.xs.iter().map(Vec::len).sum::<usize>()
                    + b.cs.iter().map(|(u, v)| u.len() + v.len()).sum::<usize>())
                    * std::mem::size_of::<usize>()
                    + b.g
                        .rows
                        .iter()
                        .chain(&b.w.rows)
                        .map(RoleRow::payload_bytes)
                        .sum::<usize>()
                    + b.matrix.shape().0 * std::mem::size_of::<u64>()
            })
            .sum()
    }
}

fn seed_clause(arena: &mut Arena, a: usize, w: &[usize]) -> Result<RankCertificate> {
    let theta = vec![Role::Internal; a];
    let x = arena.encode(w, &theta)?;
    let mut e = TermId::HOLE;

    for &c in w {
        e = arena.add(
            Op::Internal {
                module: 0,
                symbol: c,
            },
            &[e],
        )?;
    }

    e = arena.add(Op::Finish { module: 0 }, &[e])?;

    let roots = vec![TermId::EMPTY, x, e, TermId::HOLE];
    let support = arena.support(&roots);

    Ok(RankCertificate {
        order: 2,
        support,
        basis: vec![1, 2],
        roots,
        components: vec![(0, 1), (1, 1)],
    })
}

#[cfg(test)]
#[path = "rank_certificates_test.rs"]
mod tests;
