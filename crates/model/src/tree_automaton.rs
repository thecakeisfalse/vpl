//! Execution contract independent of a tree automaton's state representation.

use crate::ModelOperation;

/// Bottom-up interpretation of the canonical typed constructor signature.
/// Children are ordered and must belong to the operation's input sorts.
/// Acceptance is queried only for a complete root-output state.
/// Each sort must have only finitely many reachable states.
pub trait TreeAutomaton {
    /// A subtree summary; its representation belongs to the implementation.
    type State;

    /// A failed transition, distinct from an ordinary rejecting state.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Finite constructor alphabet supported by this automaton.
    fn operations(&self) -> impl Iterator<Item = ModelOperation>;

    /// Compute one parent state from its constructor and child states.
    fn transition(
        &self,
        operation: ModelOperation,
        children: &[Self::State],
    ) -> Result<Self::State, Self::Error>;

    /// Decide acceptance of a root-output state without querying membership.
    fn is_accepting(&self, state: &Self::State) -> bool;
}

#[cfg(test)]
#[path = "tree_automaton_test.rs"]
mod tests;
