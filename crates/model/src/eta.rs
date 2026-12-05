//! Canonical word-to-tree interpretation for one visibility partition.

use crate::{ModelOperation as Op, TreeAutomaton};
use kernel::Role;

/// Encoding failure preserving the automaton's own transition error.
#[derive(Debug, thiserror::Error)]
pub enum EncodingError<E: std::error::Error + 'static> {
    /// A word contains an out-of-alphabet symbol.
    #[error(transparent)]
    Symbol(#[from] kernel::Error),
    /// The chosen tree automaton could not evaluate a constructor.
    #[error("{0}")]
    Transition(#[source] E),
}

/// A borrowed visibility map defining the canonical typed tree for each word.
/// Interpretation evaluates that tree directly, without allocating its nodes.
#[derive(Clone, Copy, Debug)]
pub struct Eta<'a> {
    roles: &'a [Role],
}

impl<'a> Eta<'a> {
    /// Use the caller's ordered visibility partition; no membership is queried.
    pub fn new(roles: &'a [Role]) -> Self {
        Self { roles }
    }

    /// Evaluate the encoded tree with the chosen automaton.
    /// Both unmatched calls and bottom returns use their canonical constructors.
    ///
    /// # Errors
    /// Rejects unknown symbols before invoking any transition, and preserves transition errors.
    pub fn accepts<A: TreeAutomaton>(
        &self,
        automaton: &A,
        word: &[usize],
    ) -> Result<bool, EncodingError<crate::Error>> {
        let output = self.fold(word, |operation, children| {
            automaton.transition(operation, children)
        })?;

        Ok(automaton.is_accepting(&output))
    }

    /// Fold the canonical tree into any fallible constructor interpretation.
    /// The same operation order can build a tree arena or evaluate an automaton.
    ///
    /// # Errors
    /// Rejects unknown symbols before constructor evaluation and preserves callback failures.
    pub fn fold<T, E: std::error::Error + 'static>(
        &self,
        word: &[usize],
        mut apply: impl FnMut(Op, &[T]) -> Result<T, E>,
    ) -> Result<T, EncodingError<E>> {
        if let Some(position) = word.iter().position(|&symbol| symbol >= self.roles.len()) {
            return Err(kernel::Error::UnknownSymbol { position }.into());
        }

        let mut module = 0;
        let mut state = apply(Op::Empty { module }, &[]).map_err(EncodingError::Transition)?;
        let mut stack = Vec::new();

        for &symbol in word {
            match self.roles[symbol] {
                Role::Internal => {
                    state = apply(Op::Internal { module, symbol }, &[state])
                        .map_err(EncodingError::Transition)?;
                }
                Role::Call => {
                    stack.push((module, state, symbol));
                    module = symbol + 1;
                    state = apply(Op::Empty { module }, &[]).map_err(EncodingError::Transition)?;
                }
                Role::Return => {
                    if let Some((parent, prefix, call)) = stack.pop() {
                        state = apply(
                            Op::MatchedCall {
                                module: parent,
                                call,
                                return_symbol: symbol,
                            },
                            &[prefix, state],
                        )
                        .map_err(EncodingError::Transition)?;
                        module = parent;
                    } else {
                        state = apply(Op::BottomReturn { symbol }, &[state])
                            .map_err(EncodingError::Transition)?;
                    }
                }
            }
        }

        let mut output =
            apply(Op::Finish { module }, &[state]).map_err(EncodingError::Transition)?;

        for (parent, prefix, call) in stack.into_iter().rev() {
            output = apply(
                Op::PendingCall {
                    module: parent,
                    call,
                },
                &[prefix, output],
            )
            .map_err(EncodingError::Transition)?;
        }

        Ok(output)
    }
}

#[cfg(test)]
#[path = "eta_test.rs"]
mod tests;
