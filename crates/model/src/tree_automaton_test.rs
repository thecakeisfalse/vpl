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
        [Op::E(0), Op::I(0, 0), Op::U(0)].into_iter()
    }

    fn transition(&self, op: Op, children: &[Parity]) -> Result<Parity, Error> {
        match (op, children) {
            (Op::E(0), []) => Ok(Parity::Even),
            (Op::I(0, 0), [Parity::Even]) => Ok(Parity::Odd),
            (Op::I(0, 0), [Parity::Odd]) => Ok(Parity::Even),
            (Op::U(0), [state]) => Ok(*state),
            _ => Err(Error::UnknownOperation { operation: op }),
        }
    }

    fn is_accepting(&self, state: &Parity) -> bool {
        *state == Parity::Even
    }
}

fn accepts_length<A: TreeAutomaton>(automaton: &A, length: usize) -> ModelResult<bool> {
    let mut state = automaton.transition(Op::E(0), &[])?;

    for _ in 0..length {
        state = automaton.transition(Op::I(0, 0), &[state])?;
    }

    let output = automaton.transition(Op::U(0), &[state])?;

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
                (Op::E(0), vec![1]),
                (Op::I(0, 0), vec![2, 1]),
                (Op::U(0), vec![1, 0]),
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
        linear.transition(Op::E(0), &[0]),
        Err(Error::InvalidArity { .. })
    ));
    assert!(matches!(
        linear.transition(Op::I(0, 0), &[4]),
        Err(Error::InvalidOperand { .. })
    ));
    assert!(matches!(
        linear.transition(Op::D(0), &[0]),
        Err(Error::UnknownOperation { .. })
    ));
}
