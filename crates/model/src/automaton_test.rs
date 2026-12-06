use crate::{
    DotPrinter, Error, ExportError, ExportLimits, Model, ModelData, ModelOperation as Op,
    ModelPrinter, Result as ModelResult, Vpa, signature,
};
use kernel::{Alphabet, Role};
use std::result::Result;
use std::{collections::BTreeMap, convert::Infallible};

fn hypothesis(roles: Vec<Role>, width: usize, mut seed: u64) -> ModelData {
    let mut dims = vec![0; 2 * (roles.len() + 1)];

    dims[0] = width;
    dims[1] = width;

    for (symbol, role) in roles.iter().enumerate() {
        if *role == Role::Call {
            dims[2 * (symbol + 1)] = width;
            dims[2 * (symbol + 1) + 1] = width;
        }
    }

    let mut rows = BTreeMap::new();

    for op in signature(&roles) {
        let size = op.input_sorts().iter().map(|&sort| dims[sort]).product();
        let sort = op.output_sort().expect("signature has no holes");
        let mask = (1 << dims[sort]) - 1;
        let mut table = Vec::new();

        for _ in 0..size {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            table.push((seed >> 32) & mask);
        }

        if matches!(op, Op::Empty { .. }) {
            table[0] = 1;
        }

        rows.insert(op, table);
    }

    ModelData {
        roles,
        dimensions: dims,
        tables: rows,
        final_vector: 1,
    }
}

fn model_with_tables(
    roles: Vec<Role>,
    width: usize,
    seed: u64,
) -> ModelResult<Model<'static, kernel::ExactKernel>> {
    Model::new(&kernel::ExactKernel, hypothesis(roles, width, seed))
}

fn compare_words(
    model: &Model<'_, kernel::ExactKernel>,
    vpa: &Vpa,
    word: &mut Vec<usize>,
    remaining: usize,
) -> ModelResult<()> {
    assert_eq!(
        vpa.accepts_indices(word)?,
        model.accepts_indices(word)?,
        "word {word:?}"
    );

    if remaining == 0 {
        return Ok(());
    }

    for symbol in 0..model.alphabet_size() {
        word.push(symbol);
        compare_words(model, vpa, word, remaining - 1)?;
        word.pop();
    }

    Ok(())
}

#[test]
fn concrete_states_match_linear_predictions_on_mixed_alphabets() -> ModelResult<()> {
    let partitions = [
        vec![Role::Call, Role::Return, Role::Internal],
        vec![
            Role::Call,
            Role::Call,
            Role::Return,
            Role::Return,
            Role::Internal,
        ],
        vec![Role::Internal, Role::Internal],
        vec![Role::Call, Role::Internal],
        vec![Role::Return, Role::Internal],
        vec![Role::Call, Role::Return],
    ];

    for roles in partitions {
        for seed in 1..=4 {
            let model = model_with_tables(roles.clone(), 2, seed)?;
            let vpa = Vpa::from_model(&model, ExportLimits::default())?;

            compare_words(&model, &vpa, &mut Vec::new(), 6)?;
        }
    }

    Ok(())
}

#[test]
fn pending_calls_and_bottom_returns_preserve_final_state_acceptance() -> ModelResult<()> {
    let mut hyp = hypothesis(vec![Role::Call, Role::Return, Role::Internal], 1, 0);

    for table in hyp.tables.values_mut() {
        table.fill(1);
    }

    let model = Model::new(&kernel::ExactKernel, hyp)?;
    let vpa = Vpa::from_model(&model, ExportLimits::default())?;

    assert!(vpa.accepts_indices(&[0, 0])?);
    assert!(vpa.accepts_indices(&[1, 1])?);
    assert!(vpa.accepts_indices(&[1, 0, 2, 0, 1])?);
    compare_words(&model, &vpa, &mut Vec::new(), 6)?;
    Ok(())
}

#[test]
fn matched_return_restores_caller_when_child_functional_is_zero() -> ModelResult<()> {
    let mut hyp = hypothesis(vec![Role::Call, Role::Return, Role::Internal], 1, 0);

    for table in hyp.tables.values_mut() {
        table.fill(1);
    }

    hyp.tables
        .insert(Op::PendingCall { module: 0, call: 0 }, vec![0]);
    hyp.tables
        .insert(Op::PendingCall { module: 1, call: 0 }, vec![0]);
    hyp.tables.insert(Op::BottomReturn { symbol: 1 }, vec![0]);

    let model = Model::new(&kernel::ExactKernel, hyp)?;
    let vpa = Vpa::from_model(&model, ExportLimits::default())?;

    assert!(!vpa.accepts_indices(&[0])?);
    assert!(vpa.accepts_indices(&[0, 1])?);
    assert!(vpa.accepts_indices(&[0, 0, 2, 1, 1])?);
    compare_words(&model, &vpa, &mut Vec::new(), 6)?;
    Ok(())
}

#[test]
fn complete_export_obeys_state_and_transition_limits() -> ModelResult<()> {
    let model = model_with_tables(vec![Role::Call, Role::Return, Role::Internal], 2, 3)?;
    let vpa = Vpa::from_model(&model, ExportLimits::default())?;
    let states = vpa.state_count();
    let transitions = vpa.transitions().count();

    assert!(states > 1);
    assert!(transitions > 0);
    assert_eq!(
        Vpa::from_model(
            &model,
            ExportLimits {
                states,
                transitions
            }
        )?
        .state_count(),
        states
    );
    assert!(matches!(
        Vpa::from_model(
            &model,
            ExportLimits {
                states: states - 1,
                transitions
            }
        ),
        Err(Error::Export(ExportError::StateLimit { .. }))
    ));
    assert!(matches!(
        Vpa::from_model(
            &model,
            ExportLimits {
                states,
                transitions: transitions - 1
            }
        ),
        Err(Error::Export(ExportError::TransitionLimit { .. }))
    ));

    let zero = crate::LinearTreeAutomaton::rejecting(&kernel::ExactKernel, 2)
        .and_then(|automaton| Model::from_automaton(vec![kernel::Role::Internal; 2], automaton))?;
    let empty = Vpa::from_model(
        &zero,
        ExportLimits {
            states: 1,
            transitions: 0,
        },
    )?;

    assert_eq!(empty.state_count(), 1);
    assert_eq!(empty.transitions().count(), 0);
    assert!(!empty.accepts_indices(&[])?);
    assert!(matches!(
        Vpa::from_model(
            &zero,
            ExportLimits {
                states: 0,
                transitions: 0
            }
        ),
        Err(Error::Export(ExportError::StateLimit { limit: 0 }))
    ));
    Ok(())
}

#[test]
fn exported_simulator_checks_indices_even_after_a_rejecting_prefix() -> ModelResult<()> {
    let model = crate::LinearTreeAutomaton::rejecting(&kernel::ExactKernel, 2)
        .and_then(|automaton| Model::from_automaton(vec![kernel::Role::Internal; 2], automaton))?;
    let vpa = Vpa::from_model(&model, ExportLimits::default())?;

    assert!(matches!(
        vpa.accepts_indices(&[0, 2]),
        Err(Error::Kernel(kernel::Error::UnknownSymbol { position: 1 }))
    ));
    Ok(())
}

#[test]
fn custom_printer_receives_original_symbols_and_preserves_its_error_type() -> ModelResult<()> {
    struct Summary;

    impl<A: crate::TreeAutomaton> ModelPrinter<char, A> for Summary {
        type Error = Infallible;

        fn print(
            &self,
            model: &crate::VpaHypothesis<A>,
            alphabet: &Alphabet<char>,
        ) -> Result<String, Self::Error> {
            Ok(format!(
                "{} symbols: {:?}",
                model.alphabet_size(),
                alphabet.symbols()
            ))
        }
    }

    let model = model_with_tables(vec![Role::Internal], 1, 1)?;
    let alphabet = Alphabet::new(['x'])?;
    let printer: &dyn ModelPrinter<char, crate::LinearTreeAutomaton<'_, kernel::ExactKernel>, Error = Infallible> =
        &Summary;
    let output = printer
        .print(&model, &alphabet)
        .expect("infallible printer");

    assert_eq!(output, "1 symbols: ['x']");
    Ok(())
}

#[test]
fn default_dot_contains_initial_final_and_stack_labels() -> ModelResult<()> {
    let mut hyp = hypothesis(vec![Role::Call, Role::Return, Role::Internal], 1, 0);

    for table in hyp.tables.values_mut() {
        table.fill(1);
    }

    let model = Model::new(&kernel::ExactKernel, hyp)?;
    let alphabet = Alphabet::new(['(', ')', 'x'])?;
    let dot = DotPrinter::default().print(&model, &alphabet)?;
    let automaton = Vpa::from_model(&model, ExportLimits::default())?;

    assert_eq!(DotPrinter::default().print_vpa(&automaton, &alphabet)?, dot);
    assert!(dot.starts_with("digraph VPA {"));
    assert!(dot.contains("start -> q0;"));
    assert!(dot.contains("q0 [shape=doublecircle]"));
    assert!(dot.contains("'('; ε/γ0"));
    assert!(dot.contains("')'; γ0/ε"));
    assert!(dot.contains("')'; ⊥/⊥"));
    assert!(dot.contains("'x'; ε/ε"));

    let other = Alphabet::new(['x'])?;
    let printer = DotPrinter {
        limits: ExportLimits {
            states: 0,
            transitions: 0,
        },
    };

    assert!(matches!(
        printer.print(&model, &other),
        Err(Error::Kernel(kernel::Error::AlphabetMismatch {
            expected: 3,
            actual: 1
        }))
    ));
    Ok(())
}

#[test]
fn dot_escapes_quoted_and_multiline_symbol_names() -> ModelResult<()> {
    let mut hyp = hypothesis(vec![Role::Internal], 1, 0);

    for table in hyp.tables.values_mut() {
        table.fill(1);
    }

    let model = Model::new(&kernel::ExactKernel, hyp)?;
    let alphabet = Alphabet::new([String::from("line\n\"quoted\"\\end")])?;
    let dot = DotPrinter::default().print(&model, &alphabet)?;

    assert!(dot.contains(r#"\"line\\n\\\"quoted\\\"\\\\end\"; ε/ε"#));
    Ok(())
}
