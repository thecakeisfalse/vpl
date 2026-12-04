//! GF(2) fitting, refinement and rank evidence for a fixed visibility partition.

use crate::error::{Error, Failure, Limit};
use crate::tree::{Op, TermId, signature, wm_op};
use crate::{
    Basis, Enumeration, FitEvent, Observations, RankCertificate, RecoveryAdapter, RefinementKind,
    Result, TermDomain, TreeLearner, TreeLearnerFactory, VpaTreeLearning,
};
use gf2::{Matrix, Vector};
use kernel::{Kernel, MAX_DIMENSION, Role};
use model::{LinearTreeAutomaton, TreeAutomaton};
use std::collections::BTreeMap;

/// Observation rows and their inverse share the same preparation lifetime.
#[derive(Debug)]
struct ObservationBlock {
    rows: Matrix,
    inverse: Matrix,
}

/// Linear observation learning with privately owned preparation caches.
#[derive(Debug)]
pub struct LinearTreeLearner {
    basis: Basis,
    prepared: Option<Vec<ObservationBlock>>,
}

impl LinearTreeLearner {
    /// Resume retained observations; preparation always starts afresh.
    pub fn from_basis(basis: Basis) -> Self {
        Self {
            basis,
            prepared: None,
        }
    }

    /// Retain representatives and contexts without copying prepared matrices.
    pub fn snapshot(&self) -> Basis {
        self.basis.clone()
    }

    /// Retained observations, without mutable access to fitting caches.
    pub fn basis(&self) -> &Basis {
        &self.basis
    }

    /// Total linear observation rank.
    pub fn rank(&self) -> usize {
        self.basis.rank()
    }

    /// Per-sort observation dimensions.
    pub fn dimensions(&self) -> impl Iterator<Item = usize> + '_ {
        self.basis.dimensions()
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

        if self.basis.representatives.len() != 2 * (self.basis.roles.len() + 1) {
            return Err(Failure::Invariant {
                operation: "basis signature components",
            }
            .into());
        }

        if self.rank() > MAX_DIMENSION {
            return Err(Limit::RankLimit.into());
        }

        self.prepared =
            Some(blocks(source, &self.basis.representatives, &self.basis.contexts).await?);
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
    ) -> Result<LinearTreeAutomaton<'k, K>> {
        fit(
            source,
            &self.basis.roles,
            &self.basis.representatives,
            &self.basis.contexts,
            self.prepared()?,
            self.basis.domain == TermDomain::WellMatched,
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
        hypothesis: &LinearTreeAutomaton<'k, K>,
    ) -> Result<Option<TermId>> {
        let grids = self.prepared()?;
        for (sort, xs) in self.basis.representatives.iter().enumerate() {
            for (i, &x) in xs.iter().enumerate() {
                for (j, &e) in self.basis.contexts[sort].iter().enumerate() {
                    source.checkpoint().await?;
                    let query = source.with_arena(|arena| arena.plug(e, x))?;
                    let observed = grids[sort].rows.get(i, j).ok_or(Failure::Invariant {
                        operation: "prepared grid shape",
                    })?;

                    if hvalue(source, hypothesis, query) != observed {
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
        hypothesis: &LinearTreeAutomaton<'k, K>,
        term: TermId,
    ) -> Result<Option<TermId>> {
        self.prepared()?;

        let sort = source
            .with_arena(|arena| arena.sort(term))
            .ok_or(Failure::Invariant {
                operation: "ill typed cursor",
            })?;
        for &context in &self.basis.contexts[sort] {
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
        hypothesis: &LinearTreeAutomaton<'k, K>,
        term: TermId,
    ) -> Result<()> {
        let grids = self.prepared.take().ok_or(Failure::Invariant {
            operation: "basis not prepared",
        })?;
        refine(
            source,
            hypothesis,
            &self.basis.roles,
            term,
            &mut self.basis.representatives,
            &mut self.basis.contexts,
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
            .basis
            .representatives
            .iter()
            .flatten()
            .chain(self.basis.contexts.iter().flatten())
            .copied()
            .collect();
        let support = source.with_arena(|arena| arena.support(&roots));
        if support
            .iter()
            .any(|&(symbol, role)| self.basis.roles.get(symbol) != Some(&role))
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

        let ops: Vec<_> = signature(&self.basis.roles)
            .into_iter()
            .filter(|&op| self.basis.domain == TermDomain::General || wm_op(op))
            .collect();
        Enumeration::new(&ops, level, &self.basis.representatives)
    }
}

/// Standard factory for the packed multilinear learning implementation.
#[derive(Clone, Copy, Debug, Default)]
pub struct LinearTreeFactory;

impl<'k, K: Kernel + 'k> TreeLearnerFactory<'k, K> for LinearTreeFactory {
    type Automaton = LinearTreeAutomaton<'k, K>;
    type Snapshot = Basis;
    type Certificate = RankCertificate;
    type Learner = LinearTreeLearner;

    fn restore(&self, snapshot: Basis) -> LinearTreeLearner {
        LinearTreeLearner::from_basis(snapshot)
    }
}

impl<'k, K: Kernel + 'k> VpaTreeLearning<'k, K> for LinearTreeFactory {
    fn constant(
        &self,
        kernel: &'k K,
        alphabet_size: usize,
        accepted: bool,
    ) -> Result<Self::Automaton> {
        LinearTreeAutomaton::constant(kernel, alphabet_size, accepted).map_err(Error::from)
    }

    fn recovery_adapter(&self) -> Option<RecoveryAdapter<'k, K, Self::Automaton>> {
        Some(std::convert::identity)
    }
}

impl<'k, K: Kernel + 'k> TreeLearner<'k, K> for LinearTreeLearner {
    type Automaton = LinearTreeAutomaton<'k, K>;
    type Snapshot = Basis;
    type Certificate = RankCertificate;
    type Enumeration = Enumeration;

    fn snapshot(&self) -> Basis {
        Self::snapshot(self)
    }

    fn size(&self) -> usize {
        self.rank()
    }

    async fn prepare(&mut self, source: &impl Observations<'k, K>) -> Result<()> {
        Self::prepare(self, source).await
    }

    async fn fit(&mut self, source: &impl Observations<'k, K>) -> Result<Self::Automaton> {
        Self::fit(self, source).await
    }

    async fn grid_counterexample(
        &self,
        source: &impl Observations<'k, K>,
        automaton: &Self::Automaton,
    ) -> Result<Option<TermId>> {
        Self::grid_counterexample(self, source, automaton).await
    }

    async fn term_counterexample(
        &self,
        source: &impl Observations<'k, K>,
        automaton: &Self::Automaton,
        term: TermId,
    ) -> Result<Option<TermId>> {
        Self::term_counterexample(self, source, automaton, term).await
    }

    async fn refine(
        &mut self,
        source: &impl Observations<'k, K>,
        automaton: &Self::Automaton,
        term: TermId,
    ) -> Result<()> {
        Self::refine(self, source, automaton, term).await
    }

    fn certificate(&self, source: &impl Observations<'k, K>) -> Result<RankCertificate> {
        Self::certificate(self, source)
    }

    fn enumerate(&self, level: usize) -> Result<Enumeration> {
        Self::enumerate(self, level)
    }
}

async fn observe_row<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    term: TermId,
    contexts: &[TermId],
) -> Result<Vector> {
    let mut row = Vector::zeros(contexts.len()).map_err(kernel::Error::from)?;

    for (index, &context) in contexts.iter().enumerate() {
        let query = source.with_arena(|arena| arena.plug(context, term))?;
        let label = source.query(query).await?;

        row.set(index, label).map_err(kernel::Error::from)?;
    }

    Ok(row)
}

async fn blocks<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    xs: &[Vec<TermId>],
    es: &[Vec<TermId>],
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
            b.push(observe_row(source, x, &es[s]).await?);
        }

        let rows = Matrix::from_rows(es[s].len(), b).map_err(kernel::Error::from)?;
        let inverse = source
            .kernel()
            .invert(rows.as_view())
            .map_err(Error::from_inversion)?;

        all.push(ObservationBlock { rows, inverse });
    }

    Ok(all)
}

fn block_diagonal(bs: &[ObservationBlock]) -> Result<Vec<u64>> {
    if bs.iter().map(|block| block.rows.shape().0).sum::<usize>() > MAX_DIMENSION {
        return Err(Error::from(Limit::RankLimit));
    }

    let mut offset = 0;
    let mut rows = vec![];

    for b in bs {
        rows.extend(b.rows.rows().map(|row| row.bits() << offset));
        offset += b.rows.shape().0;
    }

    Ok(rows)
}

async fn fitted_row<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    op: Op,
    kids: &[TermId],
    es: &[TermId],
    inverse: &Matrix,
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
    let value = observe_row(source, t, es).await?;

    Ok(source.kernel().combine(value, inverse.as_view())?.bits())
}

async fn fit<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    theta: &[Role],
    xs: &[Vec<TermId>],
    es: &[Vec<TermId>],
    bs: &[ObservationBlock],
    wm: bool,
) -> Result<LinearTreeAutomaton<'k, K>> {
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
    LinearTreeAutomaton::new(
        source.kernel(),
        theta,
        model::LinearTreeData {
            dimensions: dims,
            tables: rows,
            final_vector: bs[1].rows.column(0).map_or(0, Vector::bits),
        },
    )
    .map_err(Error::from)
}

fn hvalue<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    h: &LinearTreeAutomaton<'k, K>,
    t: TermId,
) -> bool {
    source.with_arena(|arena| arena.sort(t)) == Some(1) && h.is_accepting(&hvector(source, h, t))
}

fn hvector<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    h: &LinearTreeAutomaton<'k, K>,
    t: TermId,
) -> u64 {
    source.with_arena(|arena| {
        arena.fold(t, 0, |operation, children| {
            h.transition(operation, children)
                .expect("prepared terms obey the checked linear automaton signature")
        })
    })
}

async fn refine<'k, K: Kernel + 'k>(
    source: &impl Observations<'k, K>,
    h: &LinearTreeAutomaton<'k, K>,
    roles: &[Role],
    z: TermId,
    xs: &mut [Vec<TermId>],
    es: &mut [Vec<TermId>],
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
        let native_prediction =
            model::Eta::new(roles)
                .accepts(h, &w)
                .map_err(|error| match error {
                    model::EncodingError::Symbol(error) => Error::from(error),
                    model::EncodingError::Transition(error) => Error::from(error),
                })?;

        if native_prediction != predicted || source.paid(&w) != Some(actual) {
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
        let observed = observe_row(source, p, &es[s]).await?;
        let vector = Vector::from_bits(bs[s].rows.shape().0, hvector(source, h, p))
            .map_err(kernel::Error::from)?;
        let predicted = source.kernel().combine(vector, bs[s].rows.as_view())?;

        if observed == predicted {
            continue;
        }

        let ci = observed
            .xor(predicted)
            .map_err(kernel::Error::from)?
            .iter()
            .position(|different| different)
            .ok_or(Failure::Invariant {
                operation: "missing differing observation",
            })?;
        let c = es[s][ci];
        let inputs = node.op.input_sorts();

        let (child_sort, new_x, local) = match inputs.as_slice() {
            [a] => (
                *a,
                node.kids[0],
                source.with_arena(|arena| arena.add(node.op, &[TermId::HOLE]))?,
            ),
            [a, b] => {
                let x = node.kids[0];
                let y = node.kids[1];
                let alpha = Vector::from_bits(xs[*a].len(), hvector(source, h, x))
                    .map_err(kernel::Error::from)?;
                let beta = Vector::from_bits(xs[*b].len(), hvector(source, h, y))
                    .map_err(kernel::Error::from)?;
                let mut values = Vector::zeros(alpha.len()).map_err(kernel::Error::from)?;

                for (index, &basis) in xs[*a].iter().enumerate() {
                    let t = source.with_arena(|arena| arena.add(node.op, &[basis, y]))?;
                    let q = source.with_arena(|arena| arena.plug(c, t))?;
                    let label = source.query(q).await?;

                    values.set(index, label).map_err(kernel::Error::from)?;
                }

                let mid = alpha.dot(values).map_err(kernel::Error::from)?;

                if observed.get(ci) != Some(mid) {
                    (
                        *a,
                        x,
                        source.with_arena(|arena| arena.add(node.op, &[TermId::HOLE, y]))?,
                    )
                } else {
                    let mut found = None;

                    for (i, (&basis, selected)) in xs[*a].iter().zip(alpha.iter()).enumerate() {
                        if !selected {
                            continue;
                        }

                        let mut v = false;

                        for (&by, selected) in xs[*b].iter().zip(beta.iter()) {
                            if selected {
                                let t =
                                    source.with_arena(|arena| arena.add(node.op, &[basis, by]))?;
                                let q = source.with_arena(|arena| arena.plug(c, t))?;
                                v ^= source.query(q).await?;
                            }
                        }

                        if values.get(i) != Some(v) {
                            found = Some((
                                *b,
                                y,
                                source.with_arena(|arena| {
                                    arena.add(node.op, &[basis, TermId::HOLE])
                                })?,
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

        if xs.iter().map(Vec::len).sum::<usize>() >= source.limits().rank.min(MAX_DIMENSION) {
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
#[path = "linear_tree_learner_test.rs"]
mod tests;
