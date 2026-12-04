#![forbid(unsafe_code)]
//! Word proposals over paid observations, with no learner state or solver dependency.
//!
//! Proposal-only sessions cannot query membership. Callback-based discovery queries
//! only its supplied callable and preserves the caller's original failure as a source.
//! Exhaustion and finite consistency never certify language equivalence.

pub mod acq;
pub mod anchor_search;
mod context_config;
pub mod context_search;
mod counterexamples;
mod directed;
mod error;
mod exploration;
mod hybrid;
mod hybrid_producer;
pub mod substitution_grammar;
mod word_enumeration;
mod words;

pub use counterexamples::{
    CounterexampleSearch, ProbeKind, Proposal, Publication, SearchSession, SearchStart, SearchStep,
    SearchView,
};
pub use directed::{DirectedSearch, FunctionSearch};
pub use error::Error;
pub use exploration::{
    ExplorationCorpus, ExplorationEvent, ExplorationFeedback, ExplorationSession, ExplorationStart,
    ExplorationStats, Explorer, ModelSnapshot,
};
pub use hybrid::HybridExplorer;
pub use word_enumeration::{EnumeratingExplorer, advance_word};
