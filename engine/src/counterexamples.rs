//! Replaceable, proposal-only conformance search. The engine owns every MQ.

use crate::search;

/// Stable identity of an audited publication during one learning run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Publication {
    pub slot: usize,
    pub revision: usize,
}

/// Read-only access to the selected prediction and actually paid labels.
pub struct SearchView<'a> {
    /// Evaluation through the mathematical implementation retained by the model.
    /// Arguments must contain only indices below `SearchStart::alphabet_size`.
    pub predict: &'a dyn Fn(&[usize]) -> bool,
    /// Only actual recorded membership labels; no query is performed.
    pub cached: &'a dyn Fn(&[usize]) -> Option<bool>,
}

/// Bounded planning input. None of its callbacks invokes membership.
pub struct SearchStart<'a> {
    pub publication: Publication,
    pub alphabet_size: usize,
    pub word_limit: usize,
    pub seeds: &'a [Vec<usize>],
    pub positives: &'a [Vec<usize>],
    pub view: SearchView<'a>,
}

/// Proposal provenance, used only for diagnostics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProbeKind {
    Short,
    Recursive,
    Custom,
}

/// A word to test, never a membership label or a verified counterexample.
#[derive(Clone, Debug)]
pub struct Proposal {
    pub word: Vec<usize>,
    pub kind: ProbeKind,
}

/// One cooperative planning transition; exhaustion never means equivalence.
#[derive(Debug)]
pub enum SearchStep {
    Propose(Proposal),
    Pending,
    Exhausted,
}

/// Failure of the optional search adapter; paid evidence remains owned by engine.
#[derive(Clone, Debug, thiserror::Error, serde::Serialize)]
pub enum SearchError {
    /// A custom producer failed.
    #[error("{0}")]
    Message(String),
    /// The built-in planner failed, preserving its cause.
    #[error("{0}")]
    Planner(#[from] crate::RunError),
}

/// Revision-scoped candidate generation. Calls must perform bounded work and return.
pub trait SearchSession {
    fn step(&mut self, view: &SearchView<'_>) -> Result<SearchStep, SearchError>;
}

/// Construct independent search state for a selected audited publication.
///
/// The engine chooses when/which model receives planning time, validates each
/// proposal, obtains its paid label and checks actual disagreement itself.
/// Implementations must not block or retain borrowed views. Search errors disable
/// this optional adapter; they do not erase observations or stop ordinary learning.
pub trait CounterexampleSearch {
    fn start(&mut self, input: &SearchStart<'_>) -> Result<Box<dyn SearchSession>, SearchError>;

    fn name(&self) -> &'static str {
        "custom"
    }
}

/// Existing short-edit planner with lazy recursive fallback.
#[derive(Default)]
pub struct DirectedSearch;

impl CounterexampleSearch for DirectedSearch {
    fn start(&mut self, input: &SearchStart<'_>) -> Result<Box<dyn SearchSession>, SearchError> {
        let plan = search::short_plan(
            input.alphabet_size,
            input.seeds,
            input.positives,
            input.word_limit,
            |w| (input.view.predict)(w),
            |w| (input.view.cached)(w),
        )
        .map_err(SearchError::Planner)?;

        Ok(Box::new(DirectedSession {
            plan,
            position: 0,
            recursive: false,
        }))
    }

    fn name(&self) -> &'static str {
        "directed"
    }
}

struct DirectedSession {
    plan: search::Plan,
    position: usize,
    recursive: bool,
}

impl SearchSession for DirectedSession {
    fn step(&mut self, view: &SearchView<'_>) -> Result<SearchStep, SearchError> {
        if !self.recursive && self.position == self.plan.short.len() {
            search::fallback_plan(&mut self.plan, |w| (view.predict)(w), |w| (view.cached)(w));
            self.recursive = true;
            self.position = 0;
        }

        let probes = if self.recursive {
            &self.plan.fallback
        } else {
            &self.plan.short
        };

        let Some(probe) = probes.get(self.position) else {
            return Ok(SearchStep::Exhausted);
        };

        self.position += 1;
        Ok(SearchStep::Propose(Proposal {
            word: probe.word.clone(),
            kind: if self.recursive {
                ProbeKind::Recursive
            } else {
                ProbeKind::Short
            },
        }))
    }
}

/// Adapter for a caller-provided function returning a finite batch of words.
pub struct FunctionSearch<F> {
    function: F,
}

impl<F> FunctionSearch<F> {
    pub fn new(function: F) -> Self {
        Self { function }
    }
}

impl<F> CounterexampleSearch for FunctionSearch<F>
where
    F: for<'a> FnMut(&SearchStart<'a>) -> Result<Vec<Vec<usize>>, SearchError>,
{
    fn start(&mut self, input: &SearchStart<'_>) -> Result<Box<dyn SearchSession>, SearchError> {
        Ok(Box::new(WordSession {
            words: (self.function)(input)?.into_iter(),
        }))
    }

    fn name(&self) -> &'static str {
        "function"
    }
}

struct WordSession {
    words: std::vec::IntoIter<Vec<usize>>,
}

impl SearchSession for WordSession {
    fn step(&mut self, _: &SearchView<'_>) -> Result<SearchStep, SearchError> {
        Ok(match self.words.next() {
            Some(word) => SearchStep::Propose(Proposal {
                word,
                kind: ProbeKind::Custom,
            }),
            None => SearchStep::Exhausted,
        })
    }
}
