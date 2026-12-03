use crate::run_error::{RunError, StopReason};
use kernel::Kernel;
// The structural arm has its own observation-table working set. Every label
// goes through the same globally bounded DSC Runtime, including cache hits.
use crate::run_error::Result;
use crate::{config::Limits, session::bootstrap::SeedReport, session::charge};
use inference::hypothesis::Hyp;
use search::advance_word;
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
    time::Duration,
};

// Bounded checkpoints and search windows; these are heuristic policy values.
const AUDIT_CHECK_INTERVAL: usize = 256;
const CHALLENGE_WORD_LIMIT: usize = 64;
const CHALLENGE_SOURCE_LIMIT: usize = 96;
const CHALLENGE_STEPS: usize = 12_000;
const TABLE_FIT_ATTEMPTS: usize = 4;
const REFIT_COUNTEREXAMPLE_LIMIT: usize = 24;
const SHINGLE_WIDTH: usize = 4;
const FRONTIER_LIMIT: usize = 8;
const ANCHOR_SAMPLE_LIMIT: usize = 256;
const RECENT_ANCHOR_LIMIT: usize = 8;
const DISCOVERY_MQ_DIVISOR: usize = 32;
const ANCHOR_MQ_CAP: usize = 8192;
const GRAMMAR_MQ_DIVISOR: usize = 32;
const GRAMMAR_WAVE_MQ_CAP: usize = 12_000;
const WORKING_WORD_LIMIT: usize = 2048;
const TERMINAL_RESERVE_DIVISOR: u32 = 16;

struct View<'o, 'k, K: Kernel> {
    kernel: &'k K,
    parent: crate::session::Shared<'o, 'k, K>,
    limits: Limits,
    mq: usize,
    expires: Duration,
    raw: BTreeMap<Vec<usize>, bool>,
    positives: Vec<(usize, Vec<usize>)>,
    checkpoint: Option<Hyp<'k, K>>,
}

type Shared<'o, 'k, K> = Rc<RefCell<View<'o, 'k, K>>>;

impl<'o, 'k, K: Kernel> View<'o, 'k, K> {
    fn check(&self) -> Result<()> {
        let r = self.parent.borrow();
        r.check()?;
        if r.start.elapsed() >= self.expires {
            return Err(RunError::Stopped(StopReason::StructuralSlice));
        }
        Ok(())
    }

    fn publication_audit(&self, h: &Hyp<'k, K>) -> Result<Option<()>> {
        for (i, (w, &value)) in self.raw.iter().enumerate() {
            if i % AUDIT_CHECK_INTERVAL == 0 {
                self.check()?;
            }

            if h.accepts(w) != value {
                return Ok(Some(()));
            }
        }

        Ok(None)
    }
}

fn ask<'k, K: Kernel>(rt: &Shared<'_, 'k, K>, word: &[usize]) -> Result<bool> {
    let mut view = rt.borrow_mut();

    view.check()?;
    charge(&view.parent)?;

    if let Some(&v) = view.raw.get(word) {
        return Ok(v);
    }

    if view.mq >= view.limits.mq {
        return Err(RunError::Stopped(StopReason::StructuralSlice));
    }

    let observation = view.parent.borrow_mut().observe(word)?;
    let actual = observation.label;

    if view
        .checkpoint
        .as_ref()
        .is_some_and(|h| h.accepts(word) != actual)
    {
        view.checkpoint = None;
    }

    // This local budget counts imported observations, including global cache hits.
    view.raw.insert(word.to_vec(), actual);
    view.mq += 1;

    if actual {
        let i = view.mq;

        view.positives.push((i, word.to_vec()));
    }

    observation.finish()
}

fn checkpoint<'k, K: Kernel>(rt: &Shared<'_, 'k, K>, h: &Hyp<'k, K>) -> Result<bool> {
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

fn observation_snapshot<'k, K: Kernel>(rt: &Shared<'_, 'k, K>) -> Vec<(Vec<usize>, bool)> {
    let rt = rt.borrow();
    let mut labels: Vec<_> = rt.raw.iter().map(|(w, &v)| (w.clone(), v)).collect();
    labels.sort_by(|(a, _), (b, _)| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    labels
}

fn challenge<'k, K: Kernel>(
    rt: &Shared<'_, 'k, K>,
    h: &Hyp<'k, K>,
    seeds: &[Vec<usize>],
    pool: &[Vec<usize>],
) -> Result<Option<Vec<usize>>> {
    let mut seen = BTreeSet::new();
    let mut sources = Vec::new();

    for w in seeds
        .iter()
        .chain(pool.iter().filter(|w| w.len() <= CHALLENGE_WORD_LIMIT))
    {
        if sources.len() == CHALLENGE_SOURCE_LIMIT {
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
            for a in 0..h.model.roles().len() {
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

    for _ in 0..CHALLENGE_STEPS {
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

fn bootstrap_candidate<'k, K: Kernel>(
    rt: &Shared<'_, 'k, K>,
    alphabet: usize,
    seeds: &[Vec<usize>],
    report: &mut SeedReport,
) -> Result<Option<Hyp<'k, K>>> {
    let backend = rt.borrow().kernel;
    let d = search::context_search::discover(seeds, |w| ask(rt, w).map_err(search::Error::from))?;
    let pre = observation_snapshot(rt);
    let local = inference::local_model::search_with_kernel(
        alphabet,
        &pre,
        |w| ask(rt, w).map_err(inference::Error::from),
        backend,
    )?;
    let roles = inference::role_candidates::propose_with_kernel(
        alphabet,
        &d.positives,
        &local.bracket_hints,
        backend,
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

        for _ in 0..TABLE_FIT_ATTEMPTS {
            let evidence = observation_snapshot(rt);

            let result = inference::context_table::fit_with_kernel(
                &role,
                &evidence,
                |w| ask(rt, w).map_err(inference::Error::from),
                inference::context_table::RowCache::Disabled,
                backend,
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
                "access_words": result.access_words,
                "refinements": result.refinements,
                "rank": result.states,
            });

            tracing::debug!(
                event = "table_fit", roles = ?role, reason = %label,
                queries = result.queries, accesses = result.access_words,
                refinements = result.refinements, rank = result.states,
                "Structural table fitted"
            );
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

        tracing::debug!(
            event = "publication", method = "checkpoint", rank = h.model.rank(),
            roles = ?h.model.roles(), mq = r.mq,
            "Structural model published"
        );
    }

    report.context_search = Some(serde_json::json!({
        "queries": d.queries,
        "generated_positives": d.generated_positives,
        "contexts": d.contexts,
        "rejected_seeds": d.rejected_seeds,
        "inferred_types": d.inferred_types,
        "local_constructors": d.local_constructors,
        "local_queries": local.queries,
        "rejected_local_models": local.rejected_models,
        "table_attempts": attempts,
    }));
    Ok(accepted)
}

fn ledger_disagreements<'k, K: Kernel>(
    rt: &Shared<'_, 'k, K>,
    h: &Hyp<'k, K>,
    limit: usize,
) -> Result<Vec<(Vec<usize>, bool)>> {
    let r = rt.borrow();
    let mut counterexamples = Vec::new();

    for (i, (w, &actual)) in r.raw.iter().enumerate() {
        if i % AUDIT_CHECK_INTERVAL == 0 {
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

fn refit_factor<'k, K: Kernel>(
    rt: &Shared<'_, 'k, K>,
    previous: &Hyp<'k, K>,
    seeds: &[Vec<usize>],
    base_labels: &[(Vec<usize>, bool)],
) -> Result<Option<Hyp<'k, K>>> {
    let backend = rt.borrow().kernel;

    let positives: Vec<_> = rt
        .borrow()
        .positives
        .iter()
        .map(|(_, w)| w.clone())
        .collect();

    let mut assignments = vec![previous.model.roles().to_vec()];

    for roles in inference::role_candidates::propose_with_kernel(
        previous.model.roles().len(),
        &positives,
        &[],
        backend,
    ) {
        if roles != previous.model.roles() {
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

            let fit = inference::context_table::fit_with_kernel(
                &roles,
                &paid,
                |w| ask(rt, w).map_err(inference::Error::from),
                inference::context_table::RowCache::Enabled,
                backend,
            )?;

            tracing::debug!(
                event = "refit", ?roles, queries = fit.queries, accesses = fit.access_words,
                refinements = fit.refinements, rank = fit.states, stopped = ?fit.stopped,
                "Structural model refitted"
            );

            let Some(h) = fit.hypothesis else {
                break;
            };
            let missed = ledger_disagreements(rt, &h, REFIT_COUNTEREXAMPLE_LIMIT)?;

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
    (1..=SHINGLE_WIDTH)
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

    while selected.len() < FRONTIER_LIMIT && !pool.is_empty() {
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
fn discovery_anchors<'k, K: Kernel>(
    rt: &Shared<'_, 'k, K>,
    existing: &[Vec<usize>],
) -> Vec<Vec<usize>> {
    let r = rt.borrow();
    let stride = r.positives.len().div_ceil(ANCHOR_SAMPLE_LIMIT).max(1);
    let mut candidates = Vec::new();

    for (_, word) in r
        .positives
        .iter()
        .step_by(stride)
        .chain(r.positives.iter().rev().take(RECENT_ANCHOR_LIMIT))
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

fn find_anchors<'k, K: Kernel>(rt: &Shared<'_, 'k, K>, alphabet: usize) -> Result<Vec<Vec<usize>>> {
    let limits = rt.borrow().limits.clone();
    let mut word = Vec::new();

    // Before the first positive, shortlex needs no model or external examples.
    // After that, also cover short words with different atoms before fitting.
    let mut first = None;
    let extra = (2 * alphabet * alphabet).min(limits.mq / DISCOVERY_MQ_DIVISOR);

    while rt.borrow().mq < limits.mq {
        let positive = ask(rt, &word)?;
        let mq = rt.borrow().mq;

        if positive {
            first.get_or_insert(mq);
        }

        if first.is_some_and(|start| mq - start >= extra) {
            break;
        }

        if !advance_word(&mut word, alphabet, limits.word) {
            break;
        }
    }

    let mut anchors = discovery_anchors(rt, &[]);

    if anchors.is_empty() {
        return Err(RunError::Stopped(StopReason::NoPositiveWithinBudget));
    }

    // Insert arbitrary alphabet atoms and test all one-pair enclosures, so
    // punctuation absent from a first positive can still enter an anchor.
    let allowance =
        (limits.mq.saturating_sub(rt.borrow().mq) / DISCOVERY_MQ_DIVISOR).min(ANCHOR_MQ_CAP);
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

fn search_structure<'k, K: Kernel>(
    rt: &Shared<'_, 'k, K>,
    alphabet: usize,
    supplied: &[Vec<usize>],
    report: &mut SeedReport,
) -> Result<Option<Hyp<'k, K>>> {
    let backend = rt.borrow().kernel;
    let mut basis = search::substitution_grammar::ContextBasis::default();

    let mut anchors = if supplied.is_empty() {
        find_anchors(rt, alphabet)?
    } else {
        supplied.to_vec()
    };

    let discovered_mq = if supplied.is_empty() {
        rt.borrow().mq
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
        let before = rt.borrow().mq;
        let budget = (rt.borrow().limits.mq.saturating_sub(before) / GRAMMAR_MQ_DIVISOR)
            .min(GRAMMAR_WAVE_MQ_CAP);

        let evidence = search::substitution_grammar::search_adaptive_with_kernel(
            alphabet,
            &anchors,
            None,
            budget,
            &mut basis,
            |w| ask(rt, w).map_err(search::Error::from),
            backend,
        )?;

        if let Some(error) = evidence.failure {
            return Err(error.into());
        }

        let positive_count = evidence.evidence.iter().filter(|(_, label)| *label).count();
        let initial_count = anchors.len();

        anchors = discovery_anchors(rt, &anchors);
        premodel = serde_json::json!({
            "initial_anchors": initial_count,
            "expanded_anchors": anchors.len(),
            "fresh_mq": rt.borrow().mq - before,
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

        working.truncate(WORKING_WORD_LIMIT);

        for _ in 0..2 {
            let Some(h) = current.take() else {
                break;
            };

            let (before, budget) = {
                let r = rt.borrow();
                (r.mq, (r.limits.mq - r.mq) / 2)
            };

            // Leave room for refitting when the shared global budget is small.
            let evidence = search::substitution_grammar::search_adaptive_with_kernel(
                alphabet,
                &anchors,
                Some(h.model.as_ref()),
                budget.min(search::substitution_grammar::MAX_QUERIES),
                &mut basis,
                |w| ask(rt, w).map_err(search::Error::from),
                backend,
            )?;

            if let Some(error) = evidence.failure {
                return Err(error.into());
            }

            let physical = rt.borrow().mq - before;

            let info = serde_json::json!({
                "anchors": anchors.len(),
                "fresh_mq": physical,
                "callback_attempts": evidence.callback_attempts,
                "queries": evidence.queries,
                "seed_queries": evidence.seed_queries,
                "matrix_queries": evidence.matrix_queries,
                "matrix_cells_total": evidence.matrix_cells_total,
                "retained_contexts": evidence.seed_contexts.len(),
                "positive_ce_samples": evidence.positive_counterexamples.len(),
                "composition_ce": evidence.counterexamples.iter().filter(|ce| {
                    ce.phase == search::substitution_grammar::QueryPhase::Composition
                }).count(),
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

            tracing::debug!(
                event = "grammar",
                anchors = anchors.len(),
                fresh_mq = physical,
                matrix_factors = evidence.matrix_factor_count,
                matrix_contexts = evidence.matrix_context_count,
                matrix_cells = evidence.matrix_cells_observed,
                matrix_complete = evidence.matrix_complete,
                classes = evidence.classes.len(),
                rules = evidence.productions.len(),
                composition_queries = evidence.composition_queries,
                positive_ce = evidence.false_negative_counterexamples,
                negative_ce = evidence.false_positive_counterexamples,
                "Substitution grammar explored"
            );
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

        tracing::debug!(
            event = "publication", method = "grammar", rank = h.model.rank(),
            roles = ?h.model.roles(), mq = r.mq,
            "Structural model published"
        );
    }

    Ok(current)
}

pub(crate) fn recover<'k, K: Kernel>(
    global: &crate::session::Shared<'_, 'k, K>,
    alphabet: usize,
    seeds: &[Vec<usize>],
) -> Result<(Option<Hyp<'k, K>>, String)> {
    let r = global.borrow();
    let mut limits = r.limits.clone();
    let free_time = limits.wall.saturating_sub(r.start.elapsed());
    let expires = limits.wall - free_time / TERMINAL_RESERVE_DIVISOR;
    let remaining = limits.mq.saturating_sub(r.stats.mq);

    limits.mq = remaining - remaining / TERMINAL_RESERVE_DIVISOR as usize;

    let kernel = r.kernel;

    drop(r);

    let rt = Rc::new(RefCell::new(View {
        kernel,
        parent: global.clone(),
        limits,
        mq: 0,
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
