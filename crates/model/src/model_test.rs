use crate::{Error, Model, ModelData, ModelOperation as Op, Result as ModelResult, signature};
use kernel::{Alphabet, Role};

fn rejecting_data(alphabet_size: usize) -> ModelData {
    let roles = vec![Role::Internal; alphabet_size];

    ModelData {
        tables: signature(&roles)
            .into_iter()
            .map(|op| (op, if op.arity() == 0 { vec![0] } else { vec![] }))
            .collect(),
        roles,
        dimensions: vec![0; 2 * (alphabet_size + 1)],
        final_vector: 0,
    }
}

#[test]
fn constructor_rejects_bad_counts_shapes_and_high_bits() {
    let mut data = rejecting_data(2);

    data.roles.pop();
    assert!(Model::new(&kernel::ExactKernel, data).is_err());

    let mut data = rejecting_data(2);

    data.tables
        .get_mut(&Op::Empty { module: 0 })
        .expect("root constant exists")
        .clear();
    assert!(Model::new(&kernel::ExactKernel, data).is_err());

    let mut data = rejecting_data(2);

    data.tables
        .get_mut(&Op::Empty { module: 0 })
        .expect("root constant exists")[0] = 1;
    assert!(Model::new(&kernel::ExactKernel, data).is_err());

    let mut data = rejecting_data(2);

    data.final_vector = 1;
    assert!(Model::new(&kernel::ExactKernel, data).is_err());

    let mut data = rejecting_data(2);

    data.dimensions[0] = 63;
    data.dimensions[1] = 1;
    assert!(Model::new(&kernel::ExactKernel, data).is_err());
    assert!(
        crate::LinearTreeAutomaton::rejecting(&kernel::ExactKernel, usize::MAX)
            .and_then(|automaton| Model::from_automaton(
                vec![kernel::Role::Internal; usize::MAX],
                automaton
            ))
            .is_err()
    );
}

fn universal(alphabet_size: usize) -> ModelResult<Model<'static, kernel::ExactKernel>> {
    let mut data = rejecting_data(alphabet_size);

    data.dimensions[0] = 1;
    data.dimensions[1] = 1;
    data.final_vector = 1;

    for table in data.tables.values_mut() {
        *table = vec![1];
    }

    Model::new(&kernel::ExactKernel, data)
}

#[test]
fn prediction_validates_alphabet_and_indices() -> ModelResult<()> {
    let model = universal(1)?;
    let alphabet = Alphabet::new(['a'])?;

    assert_eq!(model.rank(), 2);
    assert!(model.accepts(&alphabet.encode(&['a', 'a'])?)?);
    assert!(matches!(
        model.accepts_indices(&[1]),
        Err(Error::Kernel(kernel::Error::UnknownSymbol { position: 0 }))
    ));
    assert!(matches!(
        model.accepts(&Alphabet::new(['a', 'b'])?.word([])?),
        Err(Error::Kernel(kernel::Error::AlphabetMismatch { .. }))
    ));
    Ok(())
}

#[test]
fn operation_evaluation_rejects_unknown_operations_and_invalid_operands() -> ModelResult<()> {
    let model = universal(1)?;

    assert_eq!(
        model.evaluate(
            Op::Internal {
                module: 0,
                symbol: 0
            },
            1,
            0
        )?,
        1
    );
    assert!(matches!(
        model.evaluate(
            Op::Internal {
                module: 0,
                symbol: 1
            },
            1,
            0
        ),
        Err(Error::UnknownOperation { .. })
    ));
    assert!(matches!(
        model.evaluate(Op::Hole, 0, 0),
        Err(Error::UnknownOperation { .. })
    ));
    assert!(matches!(
        model.evaluate(
            Op::Internal {
                module: 0,
                symbol: 0
            },
            2,
            0
        ),
        Err(Error::InvalidOperand { input: 0, .. })
    ));
    Ok(())
}

#[test]
fn model_operations_serialize_as_data() -> ModelResult<()> {
    let model = crate::LinearTreeAutomaton::rejecting(&kernel::ExactKernel, 2)
        .and_then(|automaton| Model::from_automaton(vec![kernel::Role::Internal; 2], automaton))?;
    let parsed: serde_json::Value =
        serde_json::to_value(&model).expect("model data is serializable");

    assert_eq!(parsed["rank"], 0);
    assert_eq!(parsed["roles"], serde_json::json!(["Internal", "Internal"]));

    let tables = parsed["tables"].as_array().expect("tables are sequences");

    assert_eq!(tables.len(), model.tables().len());
    assert!(
        tables
            .iter()
            .all(|entry| entry[0].is_object() && entry[1].is_array())
    );
    Ok(())
}

#[test]
fn empty_alphabet_can_accept_epsilon_without_any_transitions() -> ModelResult<()> {
    let data = ModelData {
        roles: vec![],
        dimensions: vec![1, 1],
        tables: [
            (Op::Empty { module: 0 }, vec![1]),
            (Op::Finish { module: 0 }, vec![1]),
        ]
        .into_iter()
        .collect(),
        final_vector: 1,
    };
    let model = Model::new(&kernel::ExactKernel, data)?;
    let automaton = crate::Vpa::from_model(&model, crate::ExportLimits::default())?;

    assert!(model.accepts_indices(&[])?);
    assert!(automaton.accepts_indices(&[])?);
    assert_eq!(automaton.transitions().count(), 0);
    Ok(())
}

#[test]
fn large_alphabet_models_preserve_internal_and_nested_high_index_symbols() -> ModelResult<()> {
    let mut roles = vec![Role::Internal; 96];
    let mut dimensions = vec![0; 194];

    roles[70] = Role::Call;
    roles[95] = Role::Return;
    dimensions[0] = 1;
    dimensions[1] = 1;
    dimensions[142] = 1;
    dimensions[143] = 1;

    let tables = signature(&roles)
        .into_iter()
        .map(|op| {
            let rows = op
                .table_rows(&dimensions)
                .expect("fixture sort indices and dimensions are valid");
            let value = u64::from(!matches!(
                op,
                Op::BottomReturn { .. } | Op::PendingCall { .. }
            ));

            (op, vec![value; rows])
        })
        .collect();
    let model = Model::new(
        &kernel::ExactKernel,
        ModelData {
            roles,
            dimensions,
            tables,
            final_vector: 1,
        },
    )?;
    let vpa = crate::Vpa::from_model(&model, crate::ExportLimits::default())?;

    for (word, expected) in [
        (vec![], true),
        (vec![64, 94], true),
        (vec![70, 64, 70, 94, 95, 95], true),
        (vec![70, 64], false),
        (vec![95], false),
        (vec![70, 95, 95], false),
    ] {
        assert_eq!(model.accepts_indices(&word)?, expected, "word {word:?}");
        assert_eq!(vpa.accepts_indices(&word)?, expected, "word {word:?}");
    }

    let universal = universal(96)?;

    assert!(universal.accepts_indices(&[95, 64, 70])?);
    assert!(
        !crate::LinearTreeAutomaton::rejecting(&kernel::ExactKernel, 96)
            .and_then(|automaton| Model::from_automaton(
                vec![kernel::Role::Internal; 96],
                automaton
            ))?
            .accepts_indices(&[95])?
    );
    Ok(())
}
