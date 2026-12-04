//! Independent, bounded strict-local VPA proposal search.
//!
//! The caller supplies already-paid membership evidence. New labels come only
//! from `probe`; the caller journals each answer before returning it. Models combine a
//! minimized token-bigram DFA with optional actively tested visible bracket
//! roles. The existing Hyp evaluator is used for every admission comparison.
//! This finite hypothesis family is not complete for VPL and finite admission
//! is not equivalence. In particular, long-range finite-state correlations and
//! balanced syntax not exposed by symbol-pair pumping can escape this family.

use crate::error::{Error, Failure, Limit};
use crate::local_automaton::LocalAutomaton;
use crate::local_policy::{
    LocalProbe, LocalSearchPolicy, MAX_PAIR_ANCHORS, PROBES_PER_ROUND, SEPARATOR_CANDIDATE_LIMIT,
    insert_pair,
};
use crate::role_candidates::BracketHint;
use crate::{hypothesis::Hyp, membership::MembershipCache};
use kernel::{Kernel, Role};

/// Maximum membership callback allowance of one local-family search.
pub const MAX_QUERIES: usize = 8_000;
const MAX_WORD: usize = 512;
const MAX_ALPHABET: usize = 128;
const MAX_MODELS: usize = 12;
const VALIDATION_ROUNDS: usize = 256;

/// Bounded local-family candidates admitted against actual observed labels.
#[derive(Debug)]
pub struct SearchResult<'k, K: Kernel> {
    /// Models admitted against all supplied and freshly queried labels.
    pub hypotheses: Vec<Hyp<'k, K>>,
    /// Distinct calls made by this module; supplied evidence costs no new call.
    pub queries: usize,
    /// Empirical nesting proposals; these are not proved visibility roles.
    pub bracket_hints: Vec<BracketHint>,
    /// Exported candidates rejected by observed evidence.
    pub rejected_models: usize,
}

/// Infer audited candidate Hyp<'k, K> values from opaque, contiguous symbol IDs.
///
/// The alphabet size is public interface information, not a role assignment.
/// Evidence must be previously paid, pure/stable Boolean membership answers;
/// the caller retains their provenance. Conflicting labels/out-of-alphabet
/// IDs are errors. No target grammar, old model, tokenizer, or corpus is read.
pub fn search_with_kernel<'k, K: Kernel>(
    alphabet_size: usize,
    evidence: &[(Vec<usize>, bool)],
    probe: impl FnMut(&[usize]) -> Result<bool, Error>,
    kernel: &'k K,
    policy: &mut dyn LocalSearchPolicy,
) -> Result<SearchResult<'k, K>, Error> {
    if alphabet_size > MAX_ALPHABET {
        return Err(Failure::LocalAlphabetLimit {
            maximum: MAX_ALPHABET,
        }
        .into());
    }

    let mut oracle = MembershipCache::new(probe, MAX_WORD, MAX_QUERIES);

    for (word, label) in evidence {
        if word.iter().any(|&a| a >= alphabet_size) {
            return Err(Failure::LocalModelEvidenceSymbolOutsideAlphabet.into());
        }

        oracle
            .seed(word, *label)
            .map_err(|_| Failure::LocalModelConflictingSuppliedMembershipLabels)?;
    }

    let positives = oracle.positives();

    if positives.is_empty() {
        return Ok(SearchResult {
            hypotheses: Vec::new(),
            queries: 0,
            bracket_hints: Vec::new(),
            rejected_models: 0,
        });
    }

    let anchors = policy.anchors(&positives, MAX_WORD)?;
    let mut hints = Vec::new();

    for anchor in anchors.into_iter().take(MAX_PAIR_ANCHORS) {
        let (word, lo, hi) = (anchor.word, anchor.call_position, anchor.return_position);

        if lo >= hi
            || hi >= word.len()
            || word.len() > MAX_WORD
            || word.iter().any(|&symbol| symbol >= alphabet_size)
            || oracle.cached(&word) != Some(true)
        {
            continue;
        }
        let call = word[lo];
        let return_ = word[hi];

        if hints
            .iter()
            .any(|h: &BracketHint| h.call == call && h.return_ == return_)
        {
            continue;
        }

        let Some(twice) = insert_pair(&word, lo, hi, 1, 1, MAX_WORD) else {
            continue;
        };

        if oracle.ask(twice)? != Some(true) {
            continue;
        }

        let Some(left_only) = insert_pair(&word, lo, hi, 1, 0, MAX_WORD) else {
            continue;
        };
        let Some(right_only) = insert_pair(&word, lo, hi, 0, 1, MAX_WORD) else {
            continue;
        };

        if oracle.ask(left_only)? != Some(false) || oracle.ask(right_only)? != Some(false) {
            continue;
        }

        let Some(thrice) = insert_pair(&word, lo, hi, 2, 2, MAX_WORD) else {
            continue;
        };

        if oracle.ask(thrice)? == Some(true) {
            hints.push(BracketHint {
                call,
                return_,
                confirmed_controls: true,
            });
        }
    }

    let positives = oracle.positives();

    let separators = policy.separators(alphabet_size, &positives)?;
    let mut locals = vec![LocalAutomaton::from_positives(
        alphabet_size,
        &positives,
        None,
    )];

    for separator in separators.into_iter().take(SEPARATOR_CANDIDATE_LIMIT) {
        if separator >= alphabet_size {
            continue;
        }
        locals.push(LocalAutomaton::from_positives(
            alphabet_size,
            &positives,
            Some(separator),
        ));
    }

    let role_proposals = policy.roles(alphabet_size, &positives, &hints, &|word, roles| {
        kernel.balanced(word, roles)
    })?;
    let mut models = Vec::new();
    let mut rejected = 0;

    for roles in role_proposals.into_iter().take(MAX_MODELS) {
        if roles.len() != alphabet_size {
            continue;
        }
        for (local_id, local) in locals.iter().enumerate() {
            if models.len() >= MAX_MODELS {
                break;
            }

            if local
                .separator()
                .is_some_and(|a| roles[a] != Role::Internal)
            {
                continue;
            }

            match local
                .export(roles.clone(), &positives, kernel)
                .map_err(Error::into_kind)
            {
                Ok(model) => {
                    if oracle.agrees_since(0, |word| model.accepts(word)) {
                        models.push((model, local_id));
                    } else {
                        rejected += 1;
                    }
                }
                Err(reason)
                    if matches!(
                        reason,
                        Failure::PositiveHasBottomReturnForProposedRoles
                            | Failure::PositiveHasPendingCallForProposedRoles
                            | Failure::Stopped(Limit::LocalReachabilityWorkCap)
                            | Failure::Stopped(Limit::LocalHypTensorCellCap)
                    ) || matches!(reason, Failure::LocalDimensionLimit { .. }) =>
                {
                    continue;
                }
                Err(reason) => {
                    return Err(Failure::InvariantContext {
                        operation: "local model export",
                        source: Error::from(reason).into(),
                    }
                    .into());
                }
            }
        }
    }

    for round in 0..VALIDATION_ROUNDS {
        if models.is_empty() || oracle.queries() >= MAX_QUERIES {
            break;
        }

        let admitted_through = oracle.checkpoint();
        let mut probes = Vec::new();

        for (index, (model, local_id)) in models.iter().enumerate() {
            for attempt in 0..PROBES_PER_ROUND {
                let proposal = policy.propose(&LocalProbe {
                    round,
                    model_index: index,
                    attempt,
                    word_limit: MAX_WORD,
                    positives: &positives,
                    roles: model.model().roles(),
                    graph: &locals[*local_id],
                    predict: &|word| model.accepts(word),
                })?;

                if let Some(word) = proposal
                    && word.len() <= MAX_WORD
                    && word.iter().all(|&symbol| symbol < alphabet_size)
                    && model.accepts(&word)
                    && oracle.cached(&word).is_none()
                {
                    probes.push(word);
                    break;
                }
            }
        }

        for word in probes {
            oracle.ask(word)?;
        }

        let before = models.len();

        models
            .retain(|(model, _)| oracle.agrees_since(admitted_through, |word| model.accepts(word)));
        rejected += before - models.len();
    }

    models.retain(|(model, _)| oracle.agrees_since(0, |word| model.accepts(word)));
    let queries = oracle.queries();

    Ok(SearchResult {
        hypotheses: models.into_iter().map(|(h, _)| h).collect(),
        queries,
        bracket_hints: hints,
        rejected_models: rejected,
    })
}

#[cfg(test)]
#[path = "local_learning_test.rs"]
mod tests;
