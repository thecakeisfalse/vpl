//! Bounded practical R01 learning from a membership function.
//!
//! Returned models agree with the paid membership transcript. Neither budget
//! exhaustion nor a returned model establishes language equivalence.

use crate::engine::{algebra::Hyp, learner, tree};
use crate::{Alphabet, Error, Result, Role, Word};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

/// R01's optional hybrid-arm telemetry schema.
pub use crate::engine::learner::HybridStats;
/// R01's seed validation, paid-label and bootstrap diagnostics.
pub use crate::engine::learner::SeedReport;
/// R01's complete work counters, including branch, guard and optional-arm data.
pub use crate::engine::learner::Stats as LearningStats;
/// R01's retained rank certificate, not an equivalence certificate.
pub use crate::engine::solver::Clause as RankCertificate;
/// R01's solver-call and solver-time counters.
pub use crate::engine::solver::Metrics as SolverMetrics;
/// A canonical typed algebra operation used in R01 model/certificate diagnostics.
pub use crate::engine::tree::Op as ModelOperation;

/// Work caps and scheduling policy for the stable recovery learner.
///
/// Defaults follow R01's recovery binding, with a 100,000 membership-query
/// budget. `None` for workers chooses `2 * min(3^alphabet_size, 729)`; `None`
/// for symbols chooses `mq * word`. Explicit numeric caps are independent.
#[derive(Clone, Debug)]
pub struct LearningConfig {
    /// Maximum fresh physical membership calls, including seed validation.
    pub mq: usize,
    /// Maximum total queried symbols; `None` derives this from `mq * word`.
    pub symbols: Option<usize>,
    /// Maximum charged controller polls.
    pub polls: usize,
    /// Maximum retained arena nodes (at least two).
    pub nodes: usize,
    /// Maximum membership-query length in atomic symbols.
    pub word: usize,
    /// Maximum arena term height.
    pub height: usize,
    /// Maximum total GF(2) rank, between one and 63.
    pub rank: usize,
    /// Maximum admitted workers; `None` uses R01's alphabet-dependent policy.
    pub workers: Option<usize>,
    /// Maximum simultaneously running workers.
    pub live_workers: usize,
    /// Prefer retained workers according to the existing R01 scheduler.
    pub prefer_retained: bool,
    /// Existing R01 conditional policy: zero, one or two.
    pub conditional: u8,
    /// Enable the existing experimental transplant arm (default false).
    pub transplant: bool,
    /// Enable the existing experimental hybrid arm (default false).
    pub hybrid: bool,
    /// Emit the original R01 trace on stderr (default false for library use).
    pub trace: bool,
    /// Enable the existing experimental acquisition arm (default false).
    pub adaptive_acquisition: bool,
    /// Maximum elapsed learning time. The oracle itself must return promptly.
    pub wall: Duration,
    /// Executable path or command name for the external Z3 process.
    pub solver: String,
    /// Use the original sequential admission mode instead of the default mode.
    pub sequential: bool,
}

impl Default for LearningConfig {
    fn default() -> Self {
        Self {
            mq: 100_000,
            symbols: None,
            polls: 100_000_000,
            nodes: 10_000_000,
            word: 1024,
            height: 1024,
            rank: 63,
            workers: None,
            live_workers: 9,
            prefer_retained: true,
            conditional: 2,
            transplant: false,
            hybrid: false,
            trace: false,
            adaptive_acquisition: false,
            wall: Duration::from_secs(540),
            solver: "z3".into(),
            sequential: false,
        }
    }
}

impl LearningConfig {
    /// Validate public inputs and resolve derived caps without running an oracle.
    pub fn validate(&self, alphabet_size: usize) -> Result<()> {
        self.limits(alphabet_size).map(|_| ())
    }

    fn limits(&self, alphabet_size: usize) -> Result<learner::Limits> {
        if alphabet_size > 64 {
            return Err(Error::AlphabetLimit {
                actual: alphabet_size,
            });
        }
        let invalid = |field, reason| Error::InvalidLearningConfig { field, reason };
        if alphabet_size == 0 {
            return Err(invalid(
                "alphabet_size",
                "R01 learning requires at least one symbol",
            ));
        }
        for (field, value) in [
            ("mq", self.mq),
            ("polls", self.polls),
            ("word", self.word),
            ("height", self.height),
            ("live_workers", self.live_workers),
        ] {
            if value == 0 {
                return Err(invalid(field, "must be positive"));
            }
        }
        if self.nodes < 2 {
            return Err(invalid("nodes", "must be at least two"));
        }
        if !(1..=63).contains(&self.rank) {
            return Err(invalid("rank", "must be between one and 63"));
        }
        if self.conditional > 2 {
            return Err(invalid("conditional", "must be zero, one or two"));
        }
        if self.hybrid && self.adaptive_acquisition {
            return Err(invalid(
                "adaptive_acquisition",
                "cannot be combined with hybrid",
            ));
        }
        if self.wall.is_zero() {
            return Err(invalid("wall", "must be positive"));
        }
        if self.solver.is_empty() || self.solver.contains('\0') {
            return Err(invalid(
                "solver",
                "must be a nonempty executable path without NUL",
            ));
        }
        let workers = self.workers.unwrap_or_else(|| {
            2 * (0..alphabet_size)
                .fold(1usize, |n, _| n.saturating_mul(3))
                .min(729)
        });
        if workers == 0 {
            return Err(invalid("workers", "must be positive"));
        }
        let symbols = match self.symbols {
            Some(value) => value,
            None => self
                .mq
                .checked_mul(self.word)
                .ok_or_else(|| invalid("symbols", "mq * word overflows usize"))?,
        };
        if symbols == 0 {
            return Err(invalid("symbols", "must be positive"));
        }
        Ok(learner::Limits {
            mq: self.mq,
            symbols,
            polls: self.polls,
            nodes: self.nodes,
            word: self.word,
            height: self.height,
            rank: self.rank,
            workers,
            live_workers: self.live_workers,
            prefer_retained: self.prefer_retained,
            conditional: self.conditional,
            transplant: self.transplant,
            hybrid: self.hybrid,
            hybrid_trace: self.trace,
            adaptive_acquisition: self.adaptive_acquisition,
            wall: self.wall,
        })
    }
}

/// Learn from an ordered character, string or enum alphabet and membership call.
///
/// Seeds are optional proposals. R01 checks their shape before any membership
/// call, queries epsilon first, and validates positive seed labels in order.
/// All fresh labels use the same query budget. An invalid/rejected seed is
/// reported in the returned seed diagnostics rather than treated as evidence.
/// The function must be pure, stable and total; no equivalence oracle is assumed.
/// The supplied alphabet order must also be used for seeds and predictions.
///
/// ```no_run
/// use vpl::{learn, Alphabet, LearningConfig};
/// let alphabet = Alphabet::new(['a', 'b'])?;
/// let mut membership = |word: &[char]| word.iter().all(|&c| c == 'a');
/// let result = learn(&alphabet, &mut membership, &[], &LearningConfig::default())?;
/// if let Some(model) = result.model() {
///     let prediction = model.accepts(&alphabet.encode(&['a'])?)?;
///     // A prediction of the transcript-checked approximation, not an exactness claim.
///     println!("{prediction}");
/// }
/// # Ok::<(), vpl::Error>(())
/// ```
pub fn learn<S: Clone>(
    alphabet: &Alphabet<S>,
    oracle: &mut impl FnMut(&[S]) -> bool,
    seeds: &[Word],
    config: &LearningConfig,
) -> Result<LearningResult> {
    config.validate(alphabet.len())?;
    for seed in seeds {
        seed.check_alphabet(alphabet.len())?;
    }
    let seeds = seeds
        .iter()
        .map(|seed| seed.as_indices().to_vec())
        .collect::<Vec<_>>();
    let mut decoded = Vec::new();
    learn_indices(
        alphabet.len(),
        |indices| {
            decoded.clear();
            decoded.extend(
                indices
                    .iter()
                    .map(|&index| alphabet.symbols()[index].clone()),
            );
            oracle(&decoded)
        },
        &seeds,
        config,
    )
}

/// Learn directly from compact indices without cloning or decoding symbols.
///
/// Each oracle input uses indices smaller than `alphabet_size`. Initial words
/// retain the original R01 validation order, charging and failure diagnostics.
/// No oracle call is made when a seed contains an invalid symbol.
pub fn learn_indices(
    alphabet_size: usize,
    oracle: impl FnMut(&[usize]) -> bool,
    seeds: &[Vec<usize>],
    config: &LearningConfig,
) -> Result<LearningResult> {
    let limits = config.limits(alphabet_size)?;
    let seeded = learner::learn_recovery(
        alphabet_size,
        oracle,
        limits,
        &config.solver,
        config.sequential,
        seeds,
    );
    Ok(LearningResult::from_engine(alphabet_size, seeded))
}

/// A checked R01 GF(2) model for the caller's ordered alphabet.
///
/// Its roles are inferred candidate roles. Its acceptance predictions are an
/// approximation; neither the roles nor predictions carry an exactness claim.
#[derive(Clone, Debug)]
pub struct Model {
    hypothesis: Hyp,
    roles: Vec<Role>,
}

impl Model {
    fn checked(hypothesis: Hyp, alphabet_size: usize) -> Result<Self> {
        let bad = |reason| Error::InvalidModel { reason };
        if hypothesis.roles.len() != alphabet_size {
            return Err(bad("role count does not match alphabet"));
        }
        let roles = hypothesis
            .roles
            .iter()
            .map(|role| match role {
                0 => Ok(Role::Internal),
                1 => Ok(Role::Call),
                2 => Ok(Role::Return),
                _ => Err(bad("invalid role code")),
            })
            .collect::<Result<Vec<_>>>()?;
        if hypothesis.dims.len() != 2 * (alphabet_size + 1) {
            return Err(bad("invalid component dimension count"));
        }
        let rank = hypothesis.dims.iter().try_fold(0usize, |sum, &dim| {
            if dim > 63 {
                return Err(bad("component dimension exceeds 63"));
            }
            sum.checked_add(dim)
                .ok_or_else(|| bad("dimension sum overflows"))
        })?;
        if rank != hypothesis.n || rank > 63 {
            return Err(bad("invalid total rank"));
        }
        for (symbol, role) in roles.iter().enumerate() {
            if *role != Role::Call && hypothesis.dims[2 * (symbol + 1)..2 * (symbol + 2)] != [0, 0]
            {
                return Err(bad("non-call symbol has an active module"));
            }
        }
        let signature = tree::signature(&hypothesis.roles);
        if signature.len() != hypothesis.rows.len() {
            return Err(bad("operation table count does not match signature"));
        }
        for op in signature {
            let table = hypothesis
                .rows
                .get(&op)
                .ok_or_else(|| bad("missing operation table"))?;
            let size = op.input_sorts().iter().try_fold(1usize, |size, &sort| {
                size.checked_mul(hypothesis.dims[sort])
                    .ok_or_else(|| bad("operation table size overflows"))
            })?;
            if table.len() != size {
                return Err(bad("operation table has wrong shape"));
            }
            let sort = op
                .output_sort()
                .ok_or_else(|| bad("hole in model signature"))?;
            let mask = mask(hypothesis.dims[sort]);
            if table.iter().any(|&value| value & !mask != 0) {
                return Err(bad("operation table has bits above output dimension"));
            }
        }
        if hypothesis.final_ & !mask(hypothesis.dims[1]) != 0 {
            return Err(bad("final vector has bits above root output dimension"));
        }
        Ok(Self { hypothesis, roles })
    }

    /// Predict membership after checking the word's alphabet size.
    pub fn accepts(&self, word: &Word) -> Result<bool> {
        word.check_alphabet(self.alphabet_size())?;
        self.accepts_indices(word.as_indices())
    }

    /// Predict membership after validating every compact symbol index.
    pub fn accepts_indices(&self, indices: &[usize]) -> Result<bool> {
        if let Some(position) = indices.iter().position(|&i| i >= self.alphabet_size()) {
            return Err(Error::UnknownSymbol { position });
        }
        Ok(self.hypothesis.accepts(indices))
    }

    /// Size of the ordered alphabet used for this model.
    pub fn alphabet_size(&self) -> usize {
        self.roles.len()
    }
    /// Inferred roles in the caller's original alphabet order.
    pub fn roles(&self) -> &[Role] {
        &self.roles
    }
    /// Total GF(2) rank (not a claim about a minimal VPA state count).
    pub fn rank(&self) -> usize {
        self.hypothesis.n
    }
    /// Dimensions in canonical flat sort order, B_s then F_s for each module.
    pub fn dimensions(&self) -> &[usize] {
        &self.hypothesis.dims
    }
    /// The final packed GF(2) root-output vector.
    pub fn final_vector(&self) -> u64 {
        self.hypothesis.final_
    }
    /// Immutable canonical algebra tables; coefficients lie in GF(2).
    pub fn tables(&self) -> &BTreeMap<ModelOperation, Vec<u64>> {
        &self.hypothesis.rows
    }
    /// Export the original canonical-prefix-typed-v1 numeric JSON codec.
    pub fn to_json(&self) -> String {
        self.hypothesis.json()
    }
}

fn mask(dimension: usize) -> u64 {
    (1u64 << dimension) - 1
}

/// A practical bounded outcome, preserving the complete original R01 telemetry.
///
/// The paid transcript is the actual raw membership cache, including epsilon,
/// seed labels, and labels obtained just before a late deadline. It is not a
/// held-out evaluation corpus. Budget stops and models never mean Equivalent.
/// A model validation error yields no model and preserves the original outcome;
/// this is a NoModel result, never an equivalence conclusion.
#[must_use = "inspect the stop reason, model validation error, transcript and optional acquisition cleanup debt"]
pub struct LearningResult {
    model: Option<Model>,
    model_validation_error: Option<Error>,
    validation_us: u128,
    outcome: learner::Outcome,
    seeds: SeedReport,
    acquisition_debt: bool,
    acquisition_caller_lease: usize,
}

impl LearningResult {
    fn from_engine(alphabet_size: usize, mut seeded: learner::SeededOutcome) -> Self {
        let validation_started = Instant::now();
        let validated = (|| {
            let model = seeded
                .outcome
                .hyp
                .take()
                .map(|hyp| Model::checked(hyp, alphabet_size))
                .transpose()?;
            if let Some(model) = &model {
                for (word, &label) in &seeded.outcome.raw {
                    if model.accepts_indices(word)? != label {
                        return Err(Error::InvalidModel {
                            reason: "model disagrees with paid transcript",
                        });
                    }
                }
            }
            Ok(model)
        })();
        let validation_us = validation_started.elapsed().as_micros();
        let (model, model_validation_error) = match validated {
            Ok(model) => (model, None),
            Err(error) => (None, Some(error)),
        };
        let acquisition_debt = seeded.outcome.acquisition.is_some();
        Self {
            model,
            model_validation_error,
            validation_us,
            outcome: seeded.outcome,
            seeds: seeded.seeds,
            acquisition_debt,
            acquisition_caller_lease: 0,
        }
    }
    /// A model checked against every paid transcript entry, if one survived.
    pub fn model(&self) -> Option<&Model> {
        self.model.as_ref()
    }
    /// Why an internal model was withheld, preserving diagnostics and transcript.
    /// An error means NoModel; it does not mean Equivalent or reject the language.
    pub fn model_validation_error(&self) -> Option<&Error> {
        self.model_validation_error.as_ref()
    }
    /// Original R01 stop code, including budget, solver and bootstrap failures.
    pub fn stop_reason(&self) -> &str {
        &self.outcome.stop
    }
    /// Complete original R01 work counters.
    pub fn stats(&self) -> &LearningStats {
        &self.outcome.stats
    }
    /// Original Z3 call/time diagnostics.
    pub fn solver_metrics(&self) -> &SolverMetrics {
        &self.outcome.solver
    }
    /// Original optional-seed report, including empty-list fallback.
    pub fn seed_report(&self) -> &SeedReport {
        &self.seeds
    }
    /// JSON for the complete original seed/recovery/context diagnostic report.
    pub fn seed_report_json(&self) -> String {
        self.seeds.json()
    }
    /// Actual paid labels, ordered lexicographically by compact word indices.
    pub fn transcript(&self) -> &BTreeMap<Vec<usize>, bool> {
        &self.outcome.raw
    }
    /// Positive observations in physical MQ order, paired with the MQ number.
    pub fn positive_observations(&self) -> &[(usize, Vec<usize>)] {
        &self.outcome.positives
    }
    /// Learning elapsed microseconds reported by R01, before public validation.
    pub fn elapsed_micros(&self) -> u128 {
        self.outcome.elapsed_us
    }
    /// Additional public validation time in microseconds, including model shape
    /// checks and replay of the full paid transcript. This performs no new MQ
    /// and is separate from R01's historical `elapsed_micros` measurement.
    pub fn validation_micros(&self) -> u128 {
        self.validation_us
    }
    /// Number of retained arena nodes at stop.
    pub fn nodes(&self) -> usize {
        self.outcome.nodes
    }
    /// Completed search level reported by R01; not an equivalence certificate.
    pub fn level(&self) -> usize {
        self.outcome.level
    }
    /// Original retained rank clauses/certificates.
    pub fn rank_certificates(&self) -> &[RankCertificate] {
        &self.outcome.clauses
    }
    /// Original certificate arena node identifiers, operations and children.
    pub fn certificate_nodes(&self) -> &[(usize, ModelOperation, Vec<usize>)] {
        &self.outcome.certificate_nodes
    }
    /// Each worker's role codes, rank and optional stop reason.
    pub fn slot_summary(&self) -> &[(Vec<u8>, usize, Option<String>)] {
        &self.outcome.slot_summary
    }
    /// Each worker's component dimensions, in slot order.
    pub fn slot_dimensions(&self) -> &[Vec<usize>] {
        &self.outcome.slot_dimensions
    }
    /// Each worker's branch identifier, in slot order.
    pub fn slot_branches(&self) -> &[usize] {
        &self.outcome.slot_branches
    }
    /// Each worker's conditional well-matched mode, in slot order.
    pub fn slot_well_matched(&self) -> &[bool] {
        &self.outcome.slot_wm
    }
    /// Each branch's current rank ceiling (`Branch.d`) and optional stop reason.
    pub fn branch_summary(&self) -> &[(usize, Option<String>)] {
        &self.outcome.branch_summary
    }
    /// Original well-matched certificate flags, in retained certificate order.
    pub fn well_matched_certificates(&self) -> &[bool] {
        &self.outcome.wm_certificates
    }

    /// Whether the explicitly enabled experimental acquisition arm still has
    /// cleanup/report debt. Always false under the default recovery policy.
    /// No implicit cleanup runs in `Drop`; call `finish_acquisition` explicitly.
    pub fn acquisition_cleanup_pending(&self) -> bool {
        self.acquisition_debt
    }

    /// Perform bounded optional-arm cleanup and preserve before/after reports.
    ///
    /// Uses only already-paid positives, never another oracle call. One call
    /// offers `cleanup_work` cleanup units plus at most four report-retirement
    /// units and one caller-lease-release unit. Check `cleanup_pending` on the
    /// returned report; a partial result may require another explicit call.
    /// Returned JSON strings become caller-owned and are outside R01's private
    /// memory envelope. Errors remain diagnostics and do not erase the source.
    pub fn finish_acquisition(&mut self, cleanup_work: u64) -> Option<AcquisitionReport> {
        use crate::engine::common::Fuel;
        let source = self.outcome.acquisition.as_mut()?;
        let mut report = AcquisitionReport {
            cleanup_granted: cleanup_work,
            cleanup_used: 0,
            report_retirement_granted: 0,
            report_retirement_used: 0,
            before_retirement_json: None,
            after_retirement_json: None,
            errors: Vec::new(),
            cleanup_pending: true,
        };
        // A failed previous release keeps its actual lease, never a fresh one.
        if self.acquisition_caller_lease != 0 {
            let mut fuel = Fuel::new(1);
            match source.release_caller(self.acquisition_caller_lease, &mut fuel) {
                Ok(true) => self.acquisition_caller_lease = 0,
                Ok(false) => report.errors.push("caller_release_incomplete".into()),
                Err(error) => report.errors.push(error),
            }
            if self.acquisition_caller_lease != 0 {
                return Some(report);
            }
        }
        let mut fuel = Fuel::new(cleanup_work);
        if let Err(error) = source.continue_cleanup(&self.outcome.positives, &mut fuel) {
            report.errors.push(error);
        }
        report.cleanup_used = fuel.used();
        let reservation = source
            .json_bound()
            .and_then(|bound| {
                bound
                    .checked_mul(6)
                    .and_then(|bytes| bytes.checked_add(8192))
                    .ok_or_else(|| "caller_report_overflow".to_string())
            })
            .and_then(|bytes| source.reserve_caller(bytes).map(|_| bytes));
        let bytes = match reservation {
            Ok(bytes) => bytes,
            Err(error) => {
                report.errors.push(error);
                return Some(report);
            }
        };
        self.acquisition_caller_lease = bytes;
        match source.json() {
            Ok(json) => report.before_retirement_json = Some(json),
            Err(error) => report.errors.push(error),
        }
        // Preserve unresolved evidence if its paid report could not be obtained.
        if report.before_retirement_json.is_some() {
            for _ in 0..4 {
                let mut one = Fuel::new(1);
                report.report_retirement_granted += 1;
                let result = source.retire_report(&mut one);
                report.report_retirement_used += one.used();
                match result {
                    Ok(true) => break,
                    Ok(false) if one.used() != 0 => (),
                    Ok(false) => break,
                    Err(error) => {
                        report.errors.push(error);
                        break;
                    }
                }
            }
        }
        match source.json() {
            Ok(json) => report.after_retirement_json = Some(json),
            Err(error) => report.errors.push(error),
        }
        // The serialized reports transfer to the public caller at this boundary.
        match source.release_caller(bytes, &mut Fuel::new(1)) {
            Ok(true) => self.acquisition_caller_lease = 0,
            Ok(false) => report.errors.push("caller_release_incomplete".into()),
            Err(error) => report.errors.push(error),
        }
        match source.snapshot() {
            Ok(snapshot) => self.acquisition_debt = snapshot.cleanup_debt,
            Err(error) => {
                self.acquisition_debt = true;
                report.errors.push(error);
            }
        }
        self.acquisition_debt |= self.acquisition_caller_lease != 0;
        report.cleanup_pending = self.acquisition_debt;
        Some(report)
    }
}

/// Explicit optional acquisition cleanup result. JSON preserves the original
/// full R01 snapshot, unresolved evidence, memory ledger and transaction fields.
#[derive(Clone, Debug)]
#[must_use = "check cleanup_pending; incomplete cleanup requires an explicit further call"]
pub struct AcquisitionReport {
    /// Semantic cleanup units offered in this call.
    pub cleanup_granted: u64,
    /// Semantic cleanup units actually consumed.
    pub cleanup_used: u64,
    /// Individual report-retirement units offered (at most four).
    pub report_retirement_granted: u64,
    /// Individual report-retirement units consumed.
    pub report_retirement_used: u64,
    /// Original snapshot and unresolved evidence before releasing report storage.
    pub before_retirement_json: Option<String>,
    /// Original snapshot after the report-retirement attempt.
    pub after_retirement_json: Option<String>,
    /// Original cleanup/serialization/ledger error codes, without hiding partial data.
    pub errors: Vec<String>,
    /// Whether source or caller-lease cleanup debt remains after this call.
    pub cleanup_pending: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> LearningConfig {
        LearningConfig {
            mq: 1,
            nodes: 100,
            polls: 1000,
            word: 4,
            height: 8,
            workers: Some(1),
            live_workers: 1,
            ..LearningConfig::default()
        }
    }

    #[test]
    fn recovery_defaults_and_derived_caps() {
        let config = LearningConfig::default();
        let limits = config.limits(2).unwrap();
        assert_eq!(
            (limits.mq, limits.symbols, limits.workers),
            (100_000, 102_400_000, 18)
        );
        assert_eq!(config.limits(64).unwrap().workers, 1458);
        assert_eq!(
            (limits.rank, limits.live_workers, limits.conditional),
            (63, 9, 2)
        );
        assert!(limits.prefer_retained);
        assert!(!limits.transplant && !limits.hybrid && !limits.adaptive_acquisition);
    }

    #[test]
    fn invalid_config_never_calls_oracle() {
        let mut calls = 0;
        let config = LearningConfig {
            rank: 64,
            ..tiny_config()
        };
        assert!(matches!(
            learn_indices(
                2,
                |_| {
                    calls += 1;
                    false
                },
                &[],
                &config
            ),
            Err(Error::InvalidLearningConfig { field: "rank", .. })
        ));
        assert_eq!(calls, 0);
        let overflow = LearningConfig {
            mq: usize::MAX,
            word: 2,
            ..tiny_config()
        };
        assert!(overflow.validate(2).is_err());
    }

    #[test]
    fn invalid_seed_symbols_preserve_pre_oracle_diagnostics() {
        let mut calls = 0;
        let result = learn_indices(
            2,
            |_| {
                calls += 1;
                false
            },
            &[vec![2]],
            &tiny_config(),
        )
        .unwrap();
        assert_eq!(calls, 0);
        assert!(result.transcript().is_empty());
        assert_eq!(
            result.seed_report().failure.as_deref(),
            Some("seed_symbol_out_of_alphabet")
        );
        assert_eq!(result.seed_report().failure_index, Some(0));
    }

    #[test]
    fn physical_mq_budget_and_epsilon_seed_order_are_preserved() {
        let mut seen = Vec::new();
        let result = learn_indices(
            2,
            |word| {
                seen.push(word.to_vec());
                false
            },
            &[vec![0]],
            &tiny_config(),
        )
        .unwrap();
        assert_eq!(seen, vec![Vec::<usize>::new()]);
        assert_eq!(result.stats().mq, 1);
        assert_eq!(result.transcript().get(&Vec::new()), Some(&false));
        assert_eq!(result.seed_report().shape_checked_words, 1);
        assert_eq!(result.seed_report().failure.as_deref(), Some("mq_limit"));
    }

    #[test]
    fn generic_symbols_use_the_same_physical_transcript() {
        let alphabet = Alphabet::new([String::from("left"), String::from("right")]).unwrap();
        let mut seen = Vec::new();
        let result = learn(
            &alphabet,
            &mut |word: &[String]| {
                seen.push(word.to_vec());
                false
            },
            &[],
            &tiny_config(),
        )
        .unwrap();
        assert_eq!(seen, vec![Vec::<String>::new()]);
        assert_eq!(result.stats().mq, 1);
        assert!(result.seed_report().empty_list_fallback);
        assert!(!result.acquisition_cleanup_pending());
    }

    #[test]
    fn optional_acquisition_retains_explicit_cleanup_and_reports() {
        let config = LearningConfig {
            adaptive_acquisition: true,
            ..tiny_config()
        };
        let mut calls = 0;
        let mut result = learn_indices(
            2,
            |_| {
                calls += 1;
                false
            },
            &[],
            &config,
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert!(result.acquisition_cleanup_pending());
        let report = result
            .finish_acquisition(4096)
            .expect("explicitly enabled source");
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert!(
            report
                .before_retirement_json
                .as_ref()
                .unwrap()
                .contains("\"cleanup_debt\":true")
        );
        assert!(
            report
                .after_retirement_json
                .as_ref()
                .unwrap()
                .contains("\"report_retired\":true")
        );
        assert!(!report.cleanup_pending);
        assert!(!result.acquisition_cleanup_pending());
        assert_eq!(result.stats().mq, 1);
    }

    #[test]
    fn model_validation_rejects_bad_codes_shapes_and_high_bits() {
        let mut hyp = Hyp::zero(2);
        hyp.roles[0] = 3;
        assert!(Model::checked(hyp, 2).is_err());
        let mut hyp = Hyp::zero(2);
        hyp.rows.get_mut(&tree::Op::E(0)).unwrap().clear();
        assert!(Model::checked(hyp, 2).is_err());
        let mut hyp = Hyp::zero(2);
        hyp.rows.get_mut(&tree::Op::E(0)).unwrap()[0] = 1;
        assert!(Model::checked(hyp, 2).is_err());
        let mut hyp = Hyp::zero(2);
        hyp.final_ = 1;
        assert!(Model::checked(hyp, 2).is_err());
        let mut hyp = Hyp::zero(2);
        hyp.n = 1;
        assert!(Model::checked(hyp, 2).is_err());
    }

    #[test]
    fn invalid_model_preserves_paid_ledger_diagnostics_and_acquisition_debt() {
        let config = LearningConfig {
            adaptive_acquisition: true,
            ..tiny_config()
        };
        // Exercise both an invalid shape and a well-shaped model that disagrees
        // with an actual paid label. Neither may erase the original outcome.
        for label in [false, true] {
            let mut calls = 0;
            let mut seeded = learner::learn_recovery(
                2,
                |_| {
                    calls += 1;
                    label
                },
                config.limits(2).unwrap(),
                &config.solver,
                false,
                &[],
            );
            assert_eq!(calls, 1);
            let stop = seeded.outcome.stop.clone();
            let elapsed = seeded.outcome.elapsed_us;
            let mut bad = Hyp::zero(2);
            if !label {
                bad.final_ = 1;
            }
            seeded.outcome.hyp = Some(bad);
            let mut result = LearningResult::from_engine(2, seeded);
            assert!(result.model().is_none());
            assert!(matches!(
                result.model_validation_error(),
                Some(Error::InvalidModel { .. })
            ));
            assert_eq!(result.transcript().get(&Vec::new()), Some(&label));
            assert_eq!(result.stats().mq, 1);
            assert_eq!(result.stop_reason(), stop);
            assert_eq!(result.elapsed_micros(), elapsed);
            assert!(result.seed_report().empty_list_fallback);
            assert!(result.acquisition_cleanup_pending());
            let report = result.finish_acquisition(4096).unwrap();
            assert!(!report.cleanup_pending, "{:?}", report.errors);
            assert_eq!(result.stats().mq, 1);
        }
    }

    #[test]
    fn checked_model_prediction_validates_alphabet_and_indices() {
        let mut hyp = Hyp::zero(1);
        hyp.n = 2;
        hyp.dims[0] = 1;
        hyp.dims[1] = 1;
        for table in hyp.rows.values_mut() {
            *table = vec![1];
        }
        hyp.final_ = 1;
        let model = Model::checked(hyp, 1).unwrap();
        let alphabet = Alphabet::new(['a']).unwrap();
        assert!(
            model
                .accepts(&alphabet.encode(&['a', 'a']).unwrap())
                .unwrap()
        );
        assert!(matches!(
            model.accepts_indices(&[1]),
            Err(Error::UnknownSymbol { position: 0 })
        ));
        assert!(matches!(
            model.accepts(&Alphabet::new(['a', 'b']).unwrap().word([]).unwrap()),
            Err(Error::AlphabetMismatch { .. })
        ));
    }
}
