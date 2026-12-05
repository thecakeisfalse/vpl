use super::*;
use crate::{
    Error, LinearTreeAutomaton, LinearTreeData, ModelOperation as Op, Result as ModelResult,
};
use kernel::Role;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Parity {
    Even,
    Odd,
}

struct Tabular;

impl TreeAutomaton for Tabular {
    type State = Parity;

    fn operations(&self) -> impl Iterator<Item = Op> {
        [
            Op::Empty { module: 0 },
            Op::Internal {
                module: 0,
                symbol: 0,
            },
            Op::Finish { module: 0 },
        ]
        .into_iter()
    }

    fn transition(&self, op: Op, children: &[Parity]) -> Result<Parity, Error> {
        match (op, children) {
            (Op::Empty { module: 0 }, []) => Ok(Parity::Even),
            (
                Op::Internal {
                    module: 0,
                    symbol: 0,
                },
                [Parity::Even],
            ) => Ok(Parity::Odd),
            (
                Op::Internal {
                    module: 0,
                    symbol: 0,
                },
                [Parity::Odd],
            ) => Ok(Parity::Even),
            (Op::Finish { module: 0 }, [state]) => Ok(*state),
            _ => Err(Error::UnknownOperation { operation: op }),
        }
    }

    fn is_accepting(&self, state: &Parity) -> bool {
        *state == Parity::Even
    }
}

fn accepts_length<A: TreeAutomaton>(automaton: &A, length: usize) -> ModelResult<bool> {
    let mut state = automaton.transition(Op::Empty { module: 0 }, &[])?;

    for _ in 0..length {
        state = automaton.transition(
            Op::Internal {
                module: 0,
                symbol: 0,
            },
            &[state],
        )?;
    }

    let output = automaton.transition(Op::Finish { module: 0 }, &[state])?;

    Ok(automaton.is_accepting(&output))
}

#[test]
fn one_tree_evaluator_supports_linear_and_tabular_states() {
    let linear = LinearTreeAutomaton::new(
        &kernel::ExactKernel,
        &[Role::Internal],
        LinearTreeData {
            dimensions: vec![2, 1, 0, 0],
            tables: BTreeMap::from([
                (Op::Empty { module: 0 }, vec![1]),
                (
                    Op::Internal {
                        module: 0,
                        symbol: 0,
                    },
                    vec![2, 1],
                ),
                (Op::Finish { module: 0 }, vec![1, 0]),
            ]),
            final_vector: 1,
        },
    )
    .unwrap();

    for length in 0usize..=64 {
        let expected = length.is_multiple_of(2);

        assert_eq!(accepts_length(&linear, length).unwrap(), expected);
        assert_eq!(accepts_length(&Tabular, length).unwrap(), expected);

        let word_model =
            crate::VpaHypothesis::from_automaton(vec![Role::Internal], Tabular).unwrap();
        assert_eq!(
            word_model.accepts_indices(&vec![0; length]).unwrap(),
            expected
        );
    }

    assert!(crate::VpaHypothesis::from_automaton(vec![Role::Call], Tabular).is_err());

    assert!(matches!(
        linear.transition(Op::Empty { module: 0 }, &[0]),
        Err(Error::InvalidArity { .. })
    ));
    assert!(matches!(
        linear.transition(
            Op::Internal {
                module: 0,
                symbol: 0
            },
            &[4]
        ),
        Err(Error::InvalidOperand { .. })
    ));
    assert!(matches!(
        linear.transition(Op::BottomReturn { symbol: 0 }, &[0]),
        Err(Error::UnknownOperation { .. })
    ));
}
