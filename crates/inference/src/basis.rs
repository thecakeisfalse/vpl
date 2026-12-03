//! Fixed-role observation bases and counterexample-driven multilinear fitting.

use crate::error::{Error, Failure, Limit};
use crate::hypothesis::{Hyp, inv};
use crate::term_enumeration::Cursor;
use crate::tree::{Arena, Id, Op, Result, signature, wm_op};
use kernel::{Kernel, MAX_DIMENSION, Role};
use std::{collections::BTreeMap, future::Future};

/// Constructor language used by one observation basis.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TermDomain {
    /// All native VPA constructors, including unmatched calls and returns.
    General,
    /// Only constructors preserving well-matched words.
    WellMatched,
}

/// Mathematical limits consulted by fitting and counterexample refinement.
#[derive(Clone, Copy, Debug)]
pub struct FitLimits {
    /// Maximum total basis dimension, additionally bounded by the kernel codec.
    pub rank: usize,
    /// Maximum decoded word length used to replay a native counterexample.
    pub word: usize,
}

/// Origin of a verified counterexample used to enlarge a basis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RefinementKind {
    /// A disagreement on a decoded native word.
    Native,
    /// A disagreement on a typed structural term.
    Structural,
}

/// Mathematical progress reported after the corresponding operation completes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FitEvent {
    /// Coefficients were fitted; checked model construction follows this event.
    FitAttempt,
    /// The enlarged observation matrices were verified to be invertible.
    Refined(RefinementKind),
}

/// Paid observations and cooperative execution supplied to inference.
///
/// Query and checkpoint calls preserve their order and propagate the caller's
/// failures. Arena access, cached labels and events must not perform queries or
/// add checkpoints. Arena handles must refer to this one retained arena.
/// Futures may be local: inference does not require threads or shared ownership.
/// The backend lifetime is independent of each method borrow, allowing a fitted
/// model to outlive this observation source while retaining its caller's kernel.
pub trait Observations<'k, K: Kernel + 'k> {
    /// Return the one borrowed mathematical backend.
    fn kernel(&self) -> &'k K;

    /// Temporarily access the arena; its borrow cannot cross a query or checkpoint.
    fn with_arena<T>(&self, action: impl FnOnce(&mut Arena) -> T) -> T;

    /// Return mathematical limits without charging work.
    fn limits(&self) -> FitLimits;

    /// Read an already paid native label, without evaluating membership.
    fn paid(&self, word: &[usize]) -> Option<bool>;

    /// Request a term observation, including the caller's query checkpoint.
    fn query(&self, term: Id) -> impl Future<Output = Result<bool>>;

    /// Yield to the caller's scheduler and check its execution limits.
    fn checkpoint(&self) -> impl Future<Output = Result<()>>;

    /// Record mathematical progress without querying or yielding.
    fn event(&self, event: FitEvent);
}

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
    pub roots: Vec<usize>,
    /// Component indices and their witnessed dimensions.
    pub components: Vec<(usize, usize)>,
}

/// Observation rows and their inverse share the same preparation lifetime.
#[derive(Debug)]
struct ObservationBlock {
    rows: Vec<u64>,
    inverse: Vec<u64>,
}

/// Representatives and distinguishing contexts for one fixed role assignment.
///
/// Fields remain private so an enlarged basis cannot accidentally reuse an old
/// grid. Term handles belong to the arena supplied through [`Observations`].
#[derive(Debug)]
pub struct Basis {
    roles: Vec<Role>,
    domain: TermDomain,
    representatives: Vec<Vec<Id>>,
    contexts: Vec<Vec<Id>>,
    prepared: Option<Vec<ObservationBlock>>,
}

impl Basis {
    /// Start a rank-one full-word basis from an actually paid positive term.
    /// Type and invertibility checks run during [`Self::prepare`].
    pub fn seed(roles: Vec<Role>, domain: TermDomain, positive: Id) -> Self {
        let mut representatives = vec![vec![]; 2 * (roles.len() + 1)];
        let mut contexts = representatives.clone();
        representatives[1].push(positive);
        contexts[1].push(1);
        Self::from_components(roles, domain, representatives, contexts)
    }

    /// Assemble retained representatives and contexts without performing observations.
    /// Type, shape and invertibility checks run during [`Self::prepare`].
    /// Every supplied handle must belong to the same observation arena.
    pub fn from_components(
        roles: Vec<Role>,
        domain: TermDomain,
        representatives: Vec<Vec<Id>>,
        contexts: Vec<Vec<Id>>,
    ) -> Self {
        Self {
            roles,
            domain,
            representatives,
            contexts,
            prepared: None,
        }
    }

    /// Retain the basis at a worker checkpoint without copying fitted grids.
    /// Resuming this snapshot deliberately replays observations in `prepare`.
    pub fn snapshot(&self) -> Self {
        Self::from_components(
            self.roles.clone(),
            self.domain,
            self.representatives.clone(),
            self.contexts.clone(),
        )
    }

    /// The fixed visibility assignment interpreted by this basis.
    pub fn roles(&self) -> &[Role] {
        &self.roles
    }

    /// The constructor language admitted by this basis.
    pub fn domain(&self) -> TermDomain {
        self.domain
    }

    /// Total dimension across the signature sorts.
    pub fn rank(&self) -> usize {
        basis_rank(&self.representatives)
    }

    /// Component dimensions in signature-sort order.
    pub fn dimensions(&self) -> impl Iterator<Item = usize> + '_ {
        self.representatives.iter().map(Vec::len)
    }

    /// Replay every grid in sort/representative/context order and verify invertibility.
    /// A resumed worker always repeats this operation, including cached queries.
    ///
    /// # Errors
    /// Returns type, singularity, arena, or original observation-source failures.
    pub async fn prepare<'k, K: Kernel + 'k>(
        &mut self,
        source: &impl Observations<'k, K>,
    ) -> Result<()> {
        self.prepared = None;

        if self.representatives.len() != 2 * (self.roles.len() + 1) {
            return Err(Failure::Invariant {
                operation: "basis signature components",
            }
            .into());
        }

        if self.rank() > MAX_DIMENSION {
            return Err(Limit::RankLimit.into());
        }

        self.prepared = Some(blocks(source, &self.representatives, &self.contexts).await?);
        Ok(())
    }

    fn prepared(&self) -> Result<&[ObservationBlock]> {
        self.prepared.as_deref().ok_or_else(|| {
            Failure::Invariant {
                operation: "basis not prepared",
            }
            .into()
        })
    }

    /// Fit checked GF(2) operation tables from the prepared observation basis.
    ///
    /// # Errors
    /// Requires successful preparation; propagates mathematical and source failures.
    pub async fn fit<'k, K: Kernel + 'k>(
        &self,
        source: &impl Observations<'k, K>,
    ) -> Result<Hyp<'k, K>> {
        fit(
            source,
            &self.roles,
            &self.representatives,
            &self.contexts,
            self.prepared()?,
            self.domain == TermDomain::WellMatched,
        )
        .await
    }

    /// Find a fitted-model disagreement on the prepared observation grids.
    ///
    /// # Errors
    /// Requires preparation and propagates checkpoints or bounded arena failures.
    pub async fn grid_counterexample<'k, K: Kernel + 'k>(
        &self,
        source: &impl Observations<'k, K>,
        hypothesis: &Hyp<'k, K>,
    ) -> Result<Option<Id>> {
        let grids = self.prepared()?;
        for (sort, xs) in self.representatives.iter().enumerate() {
            for (i, &x) in xs.iter().enumerate() {
                for (j, &e) in self.contexts[sort].iter().enumerate() {
                    source.checkpoint().await?;
                    let query = source.with_arena(|arena| arena.plug(e, x))?;
                    if hvalue(source, hypothesis, query) != (grids[sort].rows[i] >> j & 1 != 0) {
                        return Ok(Some(query));
                    }
                }
            }
        }
        Ok(None)
    }

    /// Query the distinguishing contexts of a generated term, stopping at a disagreement.
    ///
    /// # Errors
    /// Requires preparation; returns ill-typed terms, bounded construction or source failures.
    pub async fn term_counterexample<'k, K: Kernel + 'k>(
        &self,
        source: &impl Observations<'k, K>,
        hypothesis: &Hyp<'k, K>,
        term: Id,
    ) -> Result<Option<Id>> {
        self.prepared()?;

        let sort = source
            .with_arena(|arena| arena.sort(term))
            .ok_or(Failure::Invariant {
                operation: "ill typed cursor",
            })?;
        for &context in &self.contexts[sort] {
            let query = source.with_arena(|arena| arena.plug(context, term))?;
            let actual = source.query(query).await?;
            if actual != hvalue(source, hypothesis, query) {
                return Ok(Some(query));
            }
        }
        Ok(None)
    }

    /// Enlarge the basis using a verified disagreement and check the new grids.
    /// Preparation is invalidated even if refinement stops part way through.
    ///
    /// # Errors
    /// Requires preparation; propagates rank limits, invalid witnesses and source failures.
    pub async fn refine<'k, K: Kernel + 'k>(
        &mut self,
        source: &impl Observations<'k, K>,
        hypothesis: &Hyp<'k, K>,
        term: Id,
    ) -> Result<()> {
        let grids = self.prepared.take().ok_or(Failure::Invariant {
            operation: "basis not prepared",
        })?;
        refine(
            source,
            hypothesis,
            term,
            &mut self.representatives,
            &mut self.contexts,
            &grids,
        )
        .await
    }

    /// Construct a labelled rank witness from the prepared direct-sum matrices.
    ///
    /// # Errors
    /// Requires preparation and consistent role support; rejects excess packed dimensions.
    pub fn certificate<'k, K: Kernel + 'k>(
        &self,
        source: &impl Observations<'k, K>,
    ) -> Result<RankCertificate> {
        let grids = self.prepared()?;
        let roots: Vec<_> = self
            .representatives
            .iter()
            .flatten()
            .chain(self.contexts.iter().flatten())
            .copied()
            .collect();
        let support = source.with_arena(|arena| arena.support(&roots));
        if support
            .iter()
            .any(|&(symbol, role)| self.roles.get(symbol) != Some(&role))
        {
            return Err(Failure::Invariant {
                operation: "prefix support validation",
            }
            .into());
        }
        Ok(RankCertificate {
            order: self.rank(),
            support,
            basis: block_diagonal(grids)?,
            roots,
            components: self
                .dimensions()
                .enumerate()
                .filter(|&(_, n)| n != 0)
                .collect(),
        })
    }

    /// Enumerate one constructor level over this fixed basis.
    ///
    /// # Errors
    /// Requires preparation; rejects unsupported levels and enumeration arithmetic exhaustion.
    pub fn enumerate(&self, level: usize) -> Result<Enumeration> {
        self.prepared()?;

        let ops: Vec<_> = signature(&self.roles)
            .into_iter()
            .filter(|&op| self.domain == TermDomain::General || wm_op(op))
            .collect();
        Ok(Enumeration {
            cursor: Cursor::new(&ops, level, &self.representatives)?,
        })
    }
}

/// One bounded enumeration step, including work that does not emit a term.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EnumerationStep {
    /// The level has no further terms.
    Exhausted,
    /// An administrative step completed; caller should schedule again.
    Pending,
    /// A typed term was interned in the supplied arena.
    Term(Id),
}

/// Opaque constructor enumeration over a basis snapshot.
pub struct Enumeration {
    cursor: Cursor,
}

impl Enumeration {
    /// Perform one bounded administrative or term-producing step.
    ///
    /// # Errors
    /// Returns bounded arena-construction or enumeration failures.
    ///
    /// # Panics
    /// The arena must be the same one that owns the basis term handles.
    pub fn step(&mut self, arena: &mut Arena) -> Result<EnumerationStep> {
        Ok(match self.cursor.step(arena)? {
            None => EnumerationStep::Exhausted,
            Some(None) => EnumerationStep::Pending,
            Some(Some(term)) => EnumerationStep::Term(term),
        })
    }
}

fn basis_rank(xs: &[Vec<Id>]) -> usize {
    xs.iter().map(Vec::len).sum()
}

async fn row<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    t: Id,
    es: &[Id],
) -> Result<u64> {
    let mut v = 0;

    for (j, &e) in es.iter().enumerate() {
        let q = source.with_arena(|arena| arena.plug(e, t))?;
        if source.query(q).await? {
            v |= 1 << j;
        }
    }

    Ok(v)
}

async fn blocks<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    xs: &[Vec<Id>],
    es: &[Vec<Id>],
) -> Result<Vec<ObservationBlock>> {
    if xs.len() != es.len() {
        return Err(Failure::Invariant {
            operation: "component count",
        }
        .into());
    }

    let mut all = vec![];

    for s in 0..xs.len() {
        if xs[s].len() != es[s].len() {
            return Err(Failure::Invariant {
                operation: "non square component",
            }
            .into());
        }

        source.with_arena(|arena| -> Result<()> {
            for &x in &xs[s] {
                if !arena.is_representative(x, s) {
                    return Err(Failure::Invariant {
                        operation: "component representative",
                    }
                    .into());
                }
            }

            for &e in &es[s] {
                if arena.context_sort(e) != Some(s) {
                    return Err(Failure::Invariant {
                        operation: "component context",
                    }
                    .into());
                }
            }
            Ok(())
        })?;

        let mut b = vec![];

        for &x in &xs[s] {
            b.push(row(source, x, &es[s]).await?);
        }

        let inverse = inv(source.kernel(), &b)?;

        all.push(ObservationBlock { rows: b, inverse });
    }

    Ok(all)
}

fn block_diagonal(bs: &[ObservationBlock]) -> Result<Vec<u64>> {
    if bs.iter().map(|block| block.rows.len()).sum::<usize>() > MAX_DIMENSION {
        return Err(Error::from(Limit::RankLimit));
    }

    let mut offset = 0;
    let mut rows = vec![];

    for b in bs {
        rows.extend(b.rows.iter().map(|r| r << offset));
        offset += b.rows.len();
    }

    // Preparation already checked each component; disjoint shifts preserve rank.
    Ok(rows)
}

async fn fitted_row<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    op: Op,
    kids: &[Id],
    es: &[Id],
    inverse: &[u64],
) -> Result<u64> {
    if source
        .with_arena(|arena| arena.operation_type(op, kids))
        .is_none()
    {
        return Err(Failure::Invariant {
            operation: "ill typed fit",
        }
        .into());
    }

    let t = source.with_arena(|arena| arena.add(op, kids))?;
    let value = row(source, t, es).await?;

    Ok(source.kernel().combine(value, inverse))
}

async fn fit<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    theta: &[Role],
    xs: &[Vec<Id>],
    es: &[Vec<Id>],
    bs: &[ObservationBlock],
    wm: bool,
) -> Result<Hyp<'k, K>> {
    let dims = xs.iter().map(Vec::len).collect::<Vec<_>>();
    let mut rows = BTreeMap::new();

    for op in signature(theta) {
        source.checkpoint().await?;

        if wm && !wm_op(op) {
            let size = op.table_rows(&dims).ok_or(Failure::Invariant {
                operation: "operation table shape",
            })?;
            rows.insert(op, vec![0; size]);
            continue;
        }

        let s = op.output_sort().ok_or(Failure::Invariant {
            operation: "signature hole",
        })?;
        let mut table = vec![];

        match op.input_sorts().as_slice() {
            [] => table.push(fitted_row(source, op, &[], &es[s], &bs[s].inverse).await?),
            [a] => {
                for &x in &xs[*a] {
                    table.push(fitted_row(source, op, &[x], &es[s], &bs[s].inverse).await?);
                }
            }
            [a, b] => {
                for &x in &xs[*a] {
                    for &y in &xs[*b] {
                        table.push(fitted_row(source, op, &[x, y], &es[s], &bs[s].inverse).await?);
                    }
                }
            }
            _ => unreachable!(),
        }

        rows.insert(op, table);
    }

    source.event(FitEvent::FitAttempt);
    Hyp::new(
        source.kernel(),
        model::ModelData {
            roles: theta.to_vec(),
            dimensions: dims,
            tables: rows,
            final_vector: bs[1]
                .rows
                .iter()
                .enumerate()
                .fold(0, |v, (i, &x)| v | ((x & 1) << i)),
        },
    )
}

fn hvalue<'k, K: Kernel + 'k>(source: &impl Observations<'k, K>, h: &Hyp<'k, K>, t: Id) -> bool {
    source.with_arena(|arena| h.value(arena, t))
}

fn hvector<'k, K: Kernel + 'k>(source: &impl Observations<'k, K>, h: &Hyp<'k, K>, t: Id) -> u64 {
    source.with_arena(|arena| h.vector(arena, t))
}

async fn refine<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    h: &Hyp<'k, K>,
    z: Id,
    xs: &mut [Vec<Id>],
    es: &mut [Vec<Id>],
    bs: &[ObservationBlock],
) -> Result<()> {
    let actual = source.query(z).await?;
    let predicted = hvalue(source, h, z);

    if actual == predicted {
        return Err(Failure::Invariant {
            operation: "non counterexample",
        }
        .into());
    }

    let native = source.with_arena(|arena| arena.sort(z)) == Some(1);

    if native {
        let word_limit = source.limits().word;
        let w = source.with_arena(|arena| arena.decode(z, word_limit))?;
        if h.accepts(&w) != predicted || source.paid(&w) != Some(actual) {
            return Err(Failure::Invariant {
                operation: "native discrepancy replay",
            }
            .into());
        }
    }

    let nodes = source.with_arena(|arena| arena.subtrees(z));

    for p in nodes {
        let node = source.with_arena(|arena| arena.decompose(p));
        let s = node.sort.ok_or(Failure::Invariant {
            operation: "ill sorted discrepancy",
        })?;
        let observed = row(source, p, &es[s]).await?;
        let predicted = source.kernel().combine(hvector(source, h, p), &bs[s].rows);

        if observed == predicted {
            continue;
        }

        let ci = (observed ^ predicted).trailing_zeros() as usize;
        let c = es[s][ci];
        let inputs = node.op.input_sorts();

        let (child_sort, new_x, local) = match inputs.as_slice() {
            [a] => (
                *a,
                node.kids[0],
                source.with_arena(|arena| arena.add(node.op, &[1]))?,
            ),
            [a, b] => {
                let x = node.kids[0];
                let y = node.kids[1];
                let alpha = hvector(source, h, x);
                let beta = hvector(source, h, y);
                let mut vals = vec![];

                for &basis in &xs[*a] {
                    let t = source.with_arena(|arena| arena.add(node.op, &[basis, y]))?;
                    let q = source.with_arena(|arena| arena.plug(c, t))?;
                    vals.push(source.query(q).await?);
                }

                let mid = vals
                    .iter()
                    .enumerate()
                    .fold(false, |v, (i, &x)| v ^ (alpha >> i & 1 != 0 && x));

                if (observed >> ci & 1 != 0) != mid {
                    (
                        *a,
                        x,
                        source.with_arena(|arena| arena.add(node.op, &[1, y]))?,
                    )
                } else {
                    let mut found = None;

                    for (i, &basis) in xs[*a].iter().enumerate() {
                        if alpha >> i & 1 == 0 {
                            continue;
                        }

                        let mut v = false;

                        for (j, &by) in xs[*b].iter().enumerate() {
                            if beta >> j & 1 != 0 {
                                let t =
                                    source.with_arena(|arena| arena.add(node.op, &[basis, by]))?;
                                let q = source.with_arena(|arena| arena.plug(c, t))?;
                                v ^= source.query(q).await?;
                            }
                        }

                        if vals[i] != v {
                            found = Some((
                                *b,
                                y,
                                source.with_arena(|arena| arena.add(node.op, &[basis, 1]))?,
                            ));
                            break;
                        }
                    }

                    found.ok_or(Failure::Invariant {
                        operation: "typed telescoping",
                    })?
                }
            }
            _ => {
                return Err(Failure::Invariant {
                    operation: "constant discrepancy",
                }
                .into());
            }
        };

        if basis_rank(xs) >= source.limits().rank.min(MAX_DIMENSION) {
            return Err(Error::from(Limit::RankLimit));
        }

        let e = source.with_arena(|arena| arena.plug(c, local))?;

        if xs[child_sort].contains(&new_x) || es[child_sort].contains(&e) {
            return Err(Failure::Invariant {
                operation: "duplicate refinement",
            }
            .into());
        }

        xs[child_sort].push(new_x);
        es[child_sort].push(e);
        blocks(source, xs, es).await?;

        source.event(FitEvent::Refined(if native {
            RefinementKind::Native
        } else {
            RefinementKind::Structural
        }));

        return Ok(());
    }

    Err(Failure::Invariant {
        operation: "no refinement",
    }
    .into())
}

#[cfg(test)]
#[path = "basis_test.rs"]
mod tests;
