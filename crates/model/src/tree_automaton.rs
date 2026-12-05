//! Execution contract independent of a tree automaton's state representation.

use crate::ModelOperation;
use crate::Result as ModelResult;

/// Bottom-up interpretation of the canonical typed constructor signature.
/// Children are ordered and must belong to the operation's input sorts.
/// Acceptance is queried only for a complete root-output state.
/// Each sort must have only finitely many reachable states. Transitions are total
/// on declared constructors and well-sorted reachable child states; errors report invalid inputs.
pub trait TreeAutomaton {
    /// A subtree summary; its representation belongs to the implementation.
    type State;

    /// Finite constructor alphabet supported by this automaton.
    fn operations(&self) -> impl Iterator<Item = ModelOperation>;

    /// Compute one parent state from its constructor and child states.
    ///
    /// # Errors
    /// Rejects undeclared constructors, invalid arities or invalid child states.
    fn transition(
        &self,
        operation: ModelOperation,
        children: &[Self::State],
    ) -> ModelResult<Self::State>;

    /// Decide acceptance of a root-output state without querying membership.
    fn is_accepting(&self, state: &Self::State) -> bool;
}

#[cfg(test)]
#[path = "tree_automaton_test.rs"]
mod tests;
