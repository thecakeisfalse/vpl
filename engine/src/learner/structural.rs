use crate::run_error::{RunError, StopReason};
// The structural arm has its own observation-table working set. Every label
// goes through the same globally bounded DSC Runtime, including cache hits.
use super::{Hyp, Limits, Result, SeedReport, advance_word, charge};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
    time::Duration,
};

struct View<'a> {
    kernel: kernel::SharedKernel,
    parent: super::Shared<'a>,
    limits: Limits,
    stats: Work,
    expires: Duration,
    raw: BTreeMap<Vec<usize>, bool>,
    positives: Vec<(usize, Vec<usize>)>,
    checkpoint: Option<Hyp>,
}

type Shared<'a> = Rc<RefCell<View<'a>>>;

#[derive(Default)]
struct Work {
    mq: usize,
}

impl View<'_> {
    fn check(&self) -> Result<()> {
        let r = self.parent.borrow();
        r.check()?;
        if r.start.elapsed() >= self.expires {
            return Err(RunError::Stopped(StopReason::StructuralSlice));
        }
        Ok(())
    }

    fn trace_work(&self) -> serde_json::Value {
        self.parent.borrow().trace_work()
    }

    fn publication_audit(&self, h: &Hyp) -> Result<Option<()>> {
        for (i, (w, &value)) in self.raw.iter().enumerate() {
            if i % 256 == 0 {
                self.check()?;
            }

            if h.accepts(w) != value {
                return Ok(Some(()));
            }
        }

        Ok(None)
    }
}

fn ask(rt: &Shared<'_>, word: &[usize]) -> Result<bool> {
    let mut view = rt.borrow_mut();

    view.check()?;
    charge(&view.parent)?;

    if let Some(&v) = view.raw.get(word) {
        return Ok(v);
    }

    if view.stats.mq >= view.limits.mq {
        return Err(RunError::Stopped(StopReason::StructuralSlice));
    }

    let mut outer = view.parent.borrow_mut();
    let result = outer.raw(word);
    let known = outer.raw.get(word).copied();

    drop(outer);

    // A real label may already be committed when a late deadline is reported.
    if let Some(v) = known {
        if view
            .checkpoint
            .as_ref()
            .is_some_and(|h| h.accepts(word) != v)
        {
            view.checkpoint = None;
        }

        view.raw.insert(word.to_vec(), v);
        view.stats.mq += 1;

        if v {
            let i = view.stats.mq;
            view.positives.push((i, word.to_vec()));
        }
    }

    result
}

fn checkpoint(rt: &Shared<'_>, h: &Hyp) -> Result<bool> {
    let mut view = rt.borrow_mut();

    view.check()?;

    let mut outer = view.parent.borrow_mut();
    let valid = outer.publication_audit(h)?.is_none();

    drop(outer);

    if valid {
        view.checkpoint = Some(h.clone());
    }

    Ok(valid)
}

fn observation_snapshot(rt: &Shared<'_>) -> Vec<(Vec<usize>, bool)> {
    let rt = rt.borrow();
    let mut labels: Vec<_> = rt.raw.iter().map(|(w, &v)| (w.clone(), v)).collect();
    labels.sort_by(|(a, _), (b, _)| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    labels
}

fn challenge(
    rt: &Shared<'_>,
    h: &Hyp,
    seeds: &[Vec<usize>],
    pool: &[Vec<usize>],
) -> Result<Option<Vec<usize>>> {
    let mut seen = BTreeSet::new();
    let mut sources = Vec::new();

    for w in seeds.iter().chain(pool.iter().filter(|w| w.len() <= 64)) {
        if sources.len() == 96 {
            break;
        }

        if seen.insert(w) {
            sources.push(w);
        }
    }

    let test = |w: Vec<usize>| -> Result<Option<Vec<usize>>> {
        if w.len() > rt.borrow().limits.word {
            return Ok(None);
        }

        Ok((ask(rt, &w)? != h.accepts(&w)).then_some(w))
    };

    for w in seeds {
        for i in 0..w.len() {
            for a in 0..h.roles.len() {
                let mut v = w.clone();
                v[i] = a;
                if let Some(ce) = test(v)? {
                    return Ok(Some(ce));
                }
            }
        }
    }

    // A reproducible xorshift sequence samples nonadjacent seed pairs. The choices use only supplied strings and lengths.
    let mut cursor = 0x08e3_3d91_039d_u64;

    let mut draw = |n: usize| {
        cursor ^= cursor << 13;
        cursor ^= cursor >> 7;
        cursor ^= cursor << 17;
        (cursor as usize) % n
    };

    for _ in 0..12_000 {
        let a = sources[draw(sources.len())];
        let b = sources[draw(sources.len())];

        if a.is_empty() || b.is_empty() {
            continue;
        }

        let i = draw(a.len());

        let positions: Vec<_> = b
            .iter()
            .enumerate()
            .filter(|(_, s)| **s == a[i])
            .map(|(j, _)| j)
            .collect();

        if positions.is_empty() {
            continue;
        }

        let j = positions[draw(positions.len())];
        let w = a[..i].iter().chain(&b[j..]).copied().collect();

        if let Some(ce) = test(w)? {
            return Ok(Some(ce));
        }
    }

    Ok(None)
}

fn bootstrap_candidate(
    rt: &Shared<'_>,
    alphabet: usize,
    seeds: &[Vec<usize>],
    report: &mut SeedReport,
) -> Result<Option<Hyp>> {
    let backend = rt.borrow().kernel.clone();
    let d = crate::context_search::discover(seeds, |w| ask(rt, w))?;
    let pre = observation_snapshot(rt);
    let local =
        crate::local_model::search_with_kernel(alphabet, &pre, |w| ask(rt, w), backend.clone())?;
    let roles = crate::role_candidates::propose_with_kernel(
        alphabet,
        &d.positives,
        &local.bracket_hints,
        backend.as_ref(),
    );

    let mut attempts = Vec::new();
    let mut accepted = None;

    for h in local.hypotheses {
        // Earlier challenge queries may have refuted another local candidate.
        if rt.borrow_mut().publication_audit(&h)?.is_some() {
            continue;
        }

        if challenge(rt, &h, seeds, &d.positives)?.is_none() {
            accepted = Some(h);
            break;
        }
    }

    for role in roles {
        if accepted.is_some() {
            break;
        }

        // Never fit a provisional partition contradicted by a paid positive.
        if rt
            .borrow()
            .positives
            .iter()
            .any(|(_, w)| !backend.balanced(w, &role))
        {
            continue;
        }

        for _ in 0..4 {
            let evidence = observation_snapshot(rt);

            let result = crate::context_table::fit_with_kernel(
                &role,
                &evidence,
                |w| ask(rt, w),
                crate::context_table::RowCache::Disabled,
                backend.clone(),
            )?;

            let label = result
                .stopped
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_else(|| "consistent".into());

            let log = serde_json::json!({
                "roles": role,
                "reason": label,
                "queries": result.queries,
                "refinements": result.refinements,
                "rank": result.states,
            });

            eprintln!("TABLLOCAL_E\t{log}");
            attempts.push(log);

            let Some(h) = result.hypothesis else { break };

            if challenge(rt, &h, seeds, &d.positives)?.is_none() {
                accepted = Some(h);
                break;
            }
        }
    }

    if let Some(ref h) = accepted {
        let r = rt.borrow_mut();

        if r.publication_audit(h)?.is_some() {
            return Err(RunError::Invariant {
                operation: "structure publication audit",
            });
        }

        eprintln!(
            "LOCAL_CHECKPOINT\t{}",
            serde_json::json!({
                "event": "publication",
                "slot": 0,
                "revision": 1,
                "rank": h.n,
                "roles": h.roles,
                "work": r.trace_work(),
            })
        );
    }

    report.context_search = Some(serde_json::json!({
        "queries": d.queries,
        "generated_positives": d.generated_positives,
        "contexts": d.contexts,
        "local_queries": local.queries,
        "table_attempts": attempts,
    }));
    Ok(accepted)
}

fn ledger_disagreements(rt: &Shared<'_>, h: &Hyp, limit: usize) -> Result<Vec<(Vec<usize>, bool)>> {
    let r = rt.borrow();
    let mut counterexamples = Vec::new();

    for (i, (w, &actual)) in r.raw.iter().enumerate() {
        if i % 256 == 0 {
            r.check()?;
        }

        if actual != h.accepts(w) {
            counterexamples.push((w.clone(), actual));

            if counterexamples.len() == limit {
                break;
            }
        }
    }

    counterexamples.sort_by_key(|(w, _)| w.len());
    Ok(counterexamples)
}

fn refit_factor(
    rt: &Shared<'_>,
    previous: &Hyp,
    seeds: &[Vec<usize>],
    base_labels: &[(Vec<usize>, bool)],
) -> Result<Option<Hyp>> {
    let backend = rt.borrow().kernel.clone();

    let positives: Vec<_> = rt
        .borrow()
        .positives
        .iter()
        .map(|(_, w)| w.clone())
        .collect();

    let mut assignments = vec![previous.roles.clone()];

    for roles in crate::role_candidates::propose_with_kernel(
        previous.roles.len(),
        &positives,
        &[],
        backend.as_ref(),
    ) {
        if roles != previous.roles {
            assignments.push(roles);
        }
    }

    // Keep an explicit working set. Every final fit is checked on the larger
    // paid ledger, and each disagreement is added before it can be returned.
    let mut working: BTreeMap<_, _> = base_labels.iter().cloned().collect();

    for w in seeds {
        working.insert(w.clone(), true);
    } // already bootstrap-verified

    for roles in assignments {
        if positives.iter().any(|w| !backend.balanced(w, &roles)) {
            continue;
        }

        loop {
            let paid: Vec<_> = working.iter().map(|(w, &b)| (w.clone(), b)).collect();

            let fit = crate::context_table::fit_with_kernel(
                &roles,
                &paid,
                |w| ask(rt, w),
                crate::context_table::RowCache::Enabled,
                backend.clone(),
            )?;

            eprintln!(
                "REFIT\t{}",
                serde_json::json!({
                    "roles": roles,
                    "queries": fit.queries,
                    "refinements": fit.refinements,
                    "rank": fit.states,
                    "reason": fit.stopped.as_ref().map(ToString::to_string).unwrap_or_else(|| "consistent".into()),
                })
            );

            let Some(h) = fit.hypothesis else {
                break;
            };
            let missed = ledger_disagreements(rt, &h, 24)?;

            if missed.is_empty() {
                return Ok(Some(h));
            }

            for (w, v) in missed {
                if working.insert(w, v).is_some() {
                    return Err(RunError::Invariant {
                        operation: "repeated factor counterexample",
                    });
                }
            }
        }
    }

    Ok(None)
}

fn shingles(w: &[usize]) -> BTreeSet<Vec<usize>> {
    (1..=4)
        .flat_map(|k| w.windows(k).map(|s| s.to_vec()))
        .collect()
}

fn select_frontier(seeds: &[Vec<usize>], corrections: &[(Vec<usize>, bool)]) -> Vec<Vec<usize>> {
    let mut features: BTreeSet<_> = seeds.iter().flat_map(|w| shingles(w)).collect();

    let mut pool: Vec<_> = corrections
        .iter()
        .filter(|(w, b)| *b && !seeds.contains(w))
        .map(|(w, _)| (w, shingles(w)))
        .collect();

    let mut selected = Vec::new();

    while selected.len() < 8 && !pool.is_empty() {
        // The loop requires a nonempty pool, so 0..pool.len() has a maximum.
        let id = (0..pool.len())
            .max_by_key(|&i| {
                (
                    pool[i].1.difference(&features).count(),
                    std::cmp::Reverse(pool[i].0.len()),
                    std::cmp::Reverse(i),
                )
            })
            .unwrap();

        let (word, extra) = pool.remove(id);

        features.extend(extra);
        selected.push(word.clone());
    }

    selected
}

// Select a bounded, spread-out sample of real positives in discovery order.
// The first word is retained even when a long run produces many similar words.
fn discovery_anchors(rt: &Shared<'_>, existing: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let r = rt.borrow();
    let stride = r.positives.len().div_ceil(256).max(1);
    let mut candidates = Vec::new();

    for (_, word) in r
        .positives
        .iter()
        .step_by(stride)
        .chain(r.positives.iter().rev().take(8))
    {
        if !candidates.iter().any(|(w, _)| w == word) {
            candidates.push((word.clone(), true));
        }
    }

    let mut anchors = existing.to_vec();

    if anchors.is_empty()
        && let Some((_, first)) = r.positives.first()
    {
        anchors.push(first.clone());
    }

    anchors.extend(select_frontier(&anchors, &candidates));
    anchors
}

fn find_anchors(rt: &Shared<'_>, alphabet: usize) -> Result<Vec<Vec<usize>>> {
    let limits = rt.borrow().limits.clone();
    let mut word = Vec::new();

    // Before the first positive, shortlex needs no model or external examples.
    // After that, also cover short words with different atoms before fitting.
    let mut first = None;
    let extra = (2 * alphabet * alphabet).min(limits.mq / 32);

    while rt.borrow().stats.mq < limits.mq {
        let positive = ask(rt, &word)?;
        let mq = rt.borrow().stats.mq;

        if positive {
            first.get_or_insert(mq);
        }

        if first.is_some_and(|start| mq - start >= extra) {
            break;
        }

        if !advance_word(&mut word, alphabet) || word.len() > limits.word {
            break;
        }
    }

    let mut anchors = discovery_anchors(rt, &[]);

    if anchors.is_empty() {
        return Err(RunError::Stopped(StopReason::NoPositiveWithinBudget));
    }

    // Insert arbitrary alphabet atoms and test all one-pair enclosures, so
    // punctuation absent from a first positive can still enter an anchor.
    let allowance = (limits.mq.saturating_sub(rt.borrow().stats.mq) / 32).min(8192);
    let mut remaining = allowance;

    'sources: for base in &anchors {
        if base.len() < limits.word {
            for i in 0..=base.len() {
                for a in 0..alphabet {
                    if remaining == 0 {
                        break 'sources;
                    }

                    let mut trial = base.clone();

                    trial.insert(i, a);
                    ask(rt, &trial)?;
                    remaining -= 1;
                }
            }
        }

        if base.len() + 2 <= limits.word {
            for a in 0..alphabet {
                for b in 0..alphabet {
                    if remaining == 0 {
                        break 'sources;
                    }

                    let mut trial = Vec::with_capacity(base.len() + 2);

                    trial.push(a);
                    trial.extend_from_slice(base);
                    trial.push(b);
                    ask(rt, &trial)?;
                    remaining -= 1;
                }
            }
        }
    }

    anchors = discovery_anchors(rt, &anchors);
    Ok(anchors)
}

fn search_structure(
    rt: &Shared<'_>,
    alphabet: usize,
    supplied: &[Vec<usize>],
    report: &mut SeedReport,
) -> Result<Option<Hyp>> {
    let backend = rt.borrow().kernel.clone();
    let mut basis = crate::substitution_grammar::ContextBasis::default();

    let mut anchors = if supplied.is_empty() {
        find_anchors(rt, alphabet)?
    } else {
        supplied.to_vec()
    };

    let discovered_mq = if supplied.is_empty() {
        rt.borrow().stats.mq
    } else {
        0
    };

    let mut current = if supplied.is_empty() {
        None
    } else {
        bootstrap_candidate(rt, alphabet, &anchors, report)?
    };

    let mut premodel = serde_json::Value::Null;

    if current.is_none() {
        let before = rt.borrow().stats.mq;
        let budget = (rt.borrow().limits.mq.saturating_sub(before) / 32).min(12_000);

        let evidence = crate::substitution_grammar::search_adaptive_with_kernel(
            alphabet,
            &anchors,
            None,
            budget,
            &mut basis,
            |w| ask(rt, w),
            backend.clone(),
        )?;

        if let Some(error) = evidence.oracle_error {
            return Err(error);
        }

        let positive_count = evidence.evidence.iter().filter(|(_, label)| *label).count();
        let initial_count = anchors.len();

        anchors = discovery_anchors(rt, &anchors);
        premodel = serde_json::json!({
            "initial_anchors": initial_count,
            "expanded_anchors": anchors.len(),
            "fresh_mq": rt.borrow().stats.mq - before,
            "verified_positives": positive_count,
        });
        drop(evidence);
        current = bootstrap_candidate(rt, alphabet, &anchors, report)?;
    }

    if let Some(h) = &current {
        checkpoint(rt, h)?;
    }

    let bootstrap = report
        .context_search
        .take()
        .unwrap_or(serde_json::Value::Null);

    let mut waves = Vec::new();

    if current.is_some() {
        let mut working = observation_snapshot(rt);

        working.truncate(2048);

        for _ in 0..2 {
            let Some(h) = current.take() else {
                break;
            };

            let (before, budget) = {
                let r = rt.borrow();
                (r.stats.mq, (r.limits.mq - r.stats.mq) / 2)
            };

            // Leave room for refitting when the shared global budget is small.
            let evidence = crate::substitution_grammar::search_adaptive_with_kernel(
                alphabet,
                &anchors,
                Some(&h),
                budget.min(350_000),
                &mut basis,
                |w| ask(rt, w),
                backend.clone(),
            )?;

            if let Some(error) = evidence.oracle_error {
                return Err(error);
            }

            let physical = rt.borrow().stats.mq - before;

            let info = serde_json::json!({
                "anchors": anchors.len(),
                "fresh_mq": physical,
                "matrix_factors": evidence.matrix_factor_count,
                "matrix_contexts": evidence.matrix_context_count,
                "matrix_cells": evidence.matrix_cells_observed,
                "matrix_complete": evidence.matrix_complete,
                "classes": evidence.classes.len(),
                "rules": evidence.productions.len(),
                "composition_queries": evidence.composition_queries,
                "positive_ce": evidence.false_negative_counterexamples,
                "negative_ce": evidence.false_positive_counterexamples,
            });

            eprintln!("GRAMMAR\t{info}");
            waves.push(info);

            let total_ce =
                evidence.false_negative_counterexamples + evidence.false_positive_counterexamples;
            let ce: Vec<_> = evidence
                .counterexamples
                .into_iter()
                .map(|ce| (ce.word, ce.actual))
                .collect();

            if ce.is_empty() && total_ce > 0 {
                return Err(RunError::Invariant {
                    operation: "empty grammar CE batch",
                });
            }

            drop(evidence.evidence);

            if ce.is_empty() {
                current = Some(h);
                break;
            }

            let added = select_frontier(&anchors, &ce);

            working.extend(ce);
            current = refit_factor(rt, &h, &anchors, &working)?;

            if let Some(h) = &current {
                checkpoint(rt, h)?;
            }

            if added.is_empty() {
                break;
            }

            anchors.extend(added);
        }
    }

    report.context_search = Some(serde_json::json!({
        "generator": "aligned-substitution-grammar-v2",
        "discovery_mq": discovered_mq,
        "premodel": premodel,
        "bootstrap": bootstrap,
        "waves": waves,
    }));

    if let Some(ref h) = current {
        let r = rt.borrow_mut();

        if r.publication_audit(h)?.is_some() {
            return Err(RunError::Invariant {
                operation: "grammar publication audit",
            });
        }

        eprintln!(
            "LOCAL_E\t{}",
            serde_json::json!({
                "event": "publication",
                "slot": 0,
                "revision": 1,
                "rank": h.n,
                "roles": h.roles,
                "work": r.trace_work(),
            })
        );
    }

    Ok(current)
}

pub(super) fn recover(
    global: &super::Shared<'_>,
    alphabet: usize,
    seeds: &[Vec<usize>],
) -> Result<(Option<Hyp>, String)> {
    let r = global.borrow();
    let mut limits = r.limits.clone();
    let free_time = limits.wall.saturating_sub(r.start.elapsed());
    let expires = limits.wall - free_time / 16;
    let remaining = limits.mq.saturating_sub(r.stats.mq);

    limits.mq = remaining - remaining / 16;

    let kernel = r.kernel.clone();

    drop(r);

    let rt = Rc::new(RefCell::new(View {
        kernel,
        parent: global.clone(),
        limits,
        stats: Work::default(),
        expires,
        raw: BTreeMap::new(),
        positives: Vec::new(),
        checkpoint: None,
    }));

    // Seeds have already been checked by DSC. Initialize this arm's table
    // using paid cache reads, in the same order as a fresh structural learner.
    ask(&rt, &[])?;

    for word in seeds {
        if !ask(&rt, word)? {
            return Err(RunError::Invariant {
                operation: "recovery unverified seed",
            });
        }
    }

    let mut report = SeedReport::default();
    let attempt = search_structure(&rt, alphabet, seeds, &mut report);

    let audited = attempt.and_then(|candidate| match candidate {
        Some(h) => checkpoint(&rt, &h).map(|ok| if ok { "audited" } else { "global_disagreement" }),
        None => Ok("structure_exhausted"),
    });

    let reason = match audited {
        Ok(reason) => reason,
        Err(e)
            if matches!(
                e,
                RunError::Stopped(StopReason::StructuralSlice)
                    | RunError::Stopped(StopReason::Deadline)
                    | RunError::Stopped(StopReason::MqLimit)
                    | RunError::Stopped(StopReason::SymbolLimit)
                    | RunError::Stopped(StopReason::PollLimit)
            ) =>
        {
            if matches!(e, RunError::Stopped(StopReason::StructuralSlice)) {
                "structural_slice"
            } else {
                "shared_resource_stop"
            }
        }
        Err(e) => return Err(e),
    };

    let best = rt.borrow_mut().checkpoint.take();

    Ok((best, reason.into()))
}

#[cfg(test)]
#[path = "structural_test.rs"]
mod tests;
