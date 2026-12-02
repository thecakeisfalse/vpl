//! Fixed-role observation basis, fitting and counterexample refinement.

use super::session::{Published, Shared, add, mq, plug, tick};
use super::{core_signature, recovery_slot_ceiling, total};
use crate::run_error::{RunError, StopReason};
use crate::{
    algebra::{Hyp, inv},
    cursor::Cursor,
    guards::Clause,
    tree::{Id, Op, Result, signature},
};
use kernel::Kernel;
use kernel::Role;
use std::{collections::BTreeMap, rc::Rc};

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
        return Err(RunError::Invariant {
            operation: "component count",
        });
    }

    let mut all = vec![];

    for s in 0..xs.len() {
        if xs[s].len() != es[s].len() {
            return Err(RunError::Invariant {
                operation: "non square component",
            });
        }

        {
            let r = rt.borrow();

            for &x in &xs[s] {
                let n = &r.arena.nodes[x];
                if n.holes != 0 || n.sort.map(|(t, _)| t) != Some(s) {
                    return Err(RunError::Invariant {
                        operation: "component representative",
                    });
                }
            }

            for &e in &es[s] {
                if r.arena.context_sort(e) != Some(s) {
                    return Err(RunError::Invariant {
                        operation: "component context",
                    });
                }
            }
        }

        let mut b = vec![];

        for &x in &xs[s] {
            b.push(row(rt, x, &es[s]).await?);
        }

        inv(rt.borrow().kernel.as_ref(), &b)?;
        all.push(b);
    }

    Ok(all)
}

fn direct_sum(kernel: &dyn Kernel, bs: &[Vec<u64>]) -> Result<Vec<u64>> {
    if bs.iter().map(Vec::len).sum::<usize>() > 63 {
        return Err(RunError::Stopped(StopReason::RankLimit));
    }

    let mut offset = 0;
    let mut rows = vec![];

    for b in bs {
        rows.extend(b.iter().map(|r| r << offset));
        offset += b.len();
    }

    inv(kernel, &rows)?;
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
        return Err(RunError::Invariant {
            operation: "ill typed fit",
        });
    }
    let t = add(rt, op, kids)?;
    let value = row(rt, t, es).await?;
    Ok(rt.borrow().kernel.combine(value, inverse))
}

async fn fit(
    rt: &Shared<'_>,
    theta: &[Role],
    xs: &[Vec<Id>],
    es: &[Vec<Id>],
    bs: &[Vec<u64>],
    wm: bool,
) -> Result<Hyp> {
    let inverses = bs
        .iter()
        .map(|b| inv(rt.borrow().kernel.as_ref(), b))
        .collect::<Result<Vec<_>>>()?;

    let dims = xs.iter().map(Vec::len).collect::<Vec<_>>();
    let mut rows = BTreeMap::new();

    for op in signature(theta) {
        tick(rt).await?;

        if wm && !crate::tree::wm_op(op) {
            let size = op.input_sorts().iter().map(|&s| dims[s]).product();
            rows.insert(op, vec![0; size]);
            continue;
        }

        let s = op.output_sort().ok_or(RunError::Invariant {
            operation: "signature hole",
        })?;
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
        kernel: rt.borrow().kernel.clone(),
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
        return Err(RunError::Invariant {
            operation: "non counterexample",
        });
    }

    let native = rt.borrow().arena.nodes[z].mask & 4 != 0;

    if native {
        let r = rt.borrow();
        let w = r.arena.decode(z, r.limits.word)?;
        if h.accepts(&w) != predicted || r.raw.get(&w) != Some(&actual) {
            return Err(RunError::Invariant {
                operation: "native discrepancy replay",
            });
        }
    }

    let nodes = rt.borrow().arena.subtrees(z);

    for p in nodes {
        let node = rt.borrow().arena.nodes[p].clone();
        let s = node.coarse.ok_or(RunError::Invariant {
            operation: "ill sorted discrepancy",
        })?;
        let observed = row(rt, p, &es[s]).await?;
        let predicted = rt.borrow().kernel.combine(hvector(rt, h, p), &bs[s]);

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

                    found.ok_or(RunError::Invariant {
                        operation: "typed telescoping",
                    })?
                }
            }
            _ => {
                return Err(RunError::Invariant {
                    operation: "constant discrepancy",
                });
            }
        };

        if total(xs) >= rt.borrow().limits.rank.min(63) {
            return Err(RunError::Stopped(StopReason::RankLimit));
        }

        let e = plug(rt, c, local)?;

        if xs[child_sort].contains(&new_x) || es[child_sort].contains(&e) {
            return Err(RunError::Invariant {
                operation: "duplicate refinement",
            });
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

    Err(RunError::Invariant {
        operation: "no refinement",
    })
}

fn pending(rt: &Shared<'_>, id: usize, h: &Hyp, revision: usize) -> Result<Option<Id>> {
    let message = rt.borrow_mut().slots[id].mail.take();

    if let Some((rev, w)) = message {
        let mut r = rt.borrow_mut();
        let v = *r.raw.get(&w).ok_or(RunError::Invariant {
            operation: "uncached refutation",
        })?;
        if h.accepts(&w) != v {
            let _same_revision = rev == revision;
            return r.arena.encode(&w, &h.roles).map(Some);
        }
    }

    Ok(None)
}

pub(super) async fn recovery_worker(
    rt: Shared<'_>,
    id: usize,
    branch_ceiling: usize,
) -> Result<Clause> {
    let (theta, mut xs, mut es, wm) = {
        let r = rt.borrow();
        let s = &r.slots[id];
        (s.theta.clone(), s.xs.clone(), s.es.clone(), s.wm)
    };

    loop {
        if rt.borrow().slots[id].disabled {
            return Err(RunError::Stopped(StopReason::ConditionalIneligible));
        }

        let bs = blocks(&rt, &xs, &es).await?;

        {
            let mut r = rt.borrow_mut();
            r.slots[id].xs = xs.clone();
            r.slots[id].es = es.clone();
        }

        let ceiling = {
            let r = rt.borrow();
            recovery_slot_ceiling(r.slots[id].revision, branch_ceiling, r.limits.rank)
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
                return Err(RunError::Invariant {
                    operation: "prefix support validation",
                });
            }

            return Ok(Clause {
                order: total(&xs),
                support,
                basis: direct_sum(rt.borrow().kernel.as_ref(), &bs)?,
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
            return Err(RunError::Stopped(StopReason::ConditionalIneligible));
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
                        "E\t{}",
                        serde_json::json!({
                            "event": "publication",
                            "slot": id,
                            "revision": rev,
                            "rank": h.n,
                            "roles": h.roles,
                            "work": r.trace_work(),
                        })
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
                            let s = sort.ok_or(RunError::Invariant {
                                operation: "ill typed cursor",
                            })?;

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
        refine(
            &rt,
            &h,
            ce.ok_or(RunError::Invariant {
                operation: "missing ce",
            })?,
            &mut xs,
            &mut es,
            &bs,
        )
        .await?;
    }
}
