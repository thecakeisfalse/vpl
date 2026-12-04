//! Heuristic defaults for empirical context discovery.
//!
//! These values bound callback calls, retained evidence and proposal work. They
//! are engineering choices, not consequences of a learning or completeness theorem.
//! Query quotas count calls to the supplied callback; physical MQ accounting
//! belongs to its caller. Changing defaults can change which words are found.

pub(super) struct Config {
    pub budget: Budget,
    pub retention: Retention,
    pub sampling: Sampling,
    pub recursion: Recursion,
}

/// Global work limits and callback quotas for each stage of a round.
pub(super) struct Budget {
    pub queries: usize,
    pub rounds: usize,
    pub proposals_per_stage: usize,
    pub minimization_queries: usize,
    pub substitution_queries: usize,
    pub recursion_queries: usize,
}

/// Maximum retained collection sizes and generated word length.
pub(super) struct Retention {
    pub word_length: usize,
    pub contexts: usize,
    pub fragments: usize,
    pub sources: usize,
    pub fillers_per_context: usize,
}

/// Context window growth across rounds and sampled spans per source word.
pub(super) struct Sampling {
    pub initial_contexts: usize,
    pub context_growth: usize,
    pub spans_per_source: usize,
}

/// Width and depth of speculative recursive constructions within each context.
pub(super) struct Recursion {
    pub fillers_per_context: usize,
    pub occurrences_per_pair: usize,
    pub constructors_per_context: usize,
    pub repetition_seeds: usize,
    pub repetition_depths: usize,
    pub mixed_constructors: usize,
    pub mixed_seeds: usize,
}

pub(super) const DEFAULT: Config = Config {
    budget: Budget {
        queries: 10_000,
        rounds: 6,
        proposals_per_stage: 24_000,
        minimization_queries: 240,
        substitution_queries: 900,
        recursion_queries: 500,
    },
    retention: Retention {
        word_length: 1_024,
        contexts: 512,
        fragments: 512,
        sources: 256,
        fillers_per_context: 20,
    },
    sampling: Sampling {
        initial_contexts: 272,
        context_growth: 48,
        spans_per_source: 96,
    },
    recursion: Recursion {
        fillers_per_context: 12,
        occurrences_per_pair: 3,
        constructors_per_context: 12,
        repetition_seeds: 3,
        repetition_depths: 4,
        mixed_constructors: 6,
        mixed_seeds: 2,
    },
};
