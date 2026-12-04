use crate::{Error, Model, ModelData, ModelOperation as Op, signature};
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
        .get_mut(&Op::E(0))
        .expect("root constant exists")
        .clear();
    assert!(Model::new(&kernel::ExactKernel, data).is_err());

    let mut data = rejecting_data(2);

    data.tables
        .get_mut(&Op::E(0))
        .expect("root constant exists")[0] = 1;
    assert!(Model::new(&kernel::ExactKernel, data).is_err());

    let mut data = rejecting_data(2);

    data.final_vector = 1;
    assert!(Model::new(&kernel::ExactKernel, data).is_err());

    let mut data = rejecting_data(2);

    data.dimensions[0] = 63;
    data.dimensions[1] = 1;
    assert!(Model::new(&kernel::ExactKernel, data).is_err());
    assert!(Model::rejecting(&kernel::ExactKernel, 65).is_err());
}

fn universal() -> crate::Result<Model<'static, kernel::ExactKernel>> {
    let mut data = rejecting_data(1);

    data.dimensions[0] = 1;
    data.dimensions[1] = 1;
    data.final_vector = 1;

    for table in data.tables.values_mut() {
        *table = vec![1];
    }

    Model::new(&kernel::ExactKernel, data)
}

#[test]
fn prediction_validates_alphabet_and_indices() -> crate::Result<()> {
    let model = universal()?;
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
fn operation_evaluation_rejects_unknown_operations_and_invalid_operands() -> crate::Result<()> {
    let model = universal()?;

    assert_eq!(model.evaluate(Op::I(0, 0), 1, 0)?, 1);
    assert!(matches!(
        model.evaluate(Op::I(0, 1), 1, 0),
        Err(Error::UnknownOperation { .. })
    ));
    assert!(matches!(
        model.evaluate(Op::Hole, 0, 0),
        Err(Error::UnknownOperation { .. })
    ));
    assert!(matches!(
        model.evaluate(Op::I(0, 0), 2, 0),
        Err(Error::InvalidOperand { input: 0, .. })
    ));
    Ok(())
}

#[test]
fn model_operations_serialize_as_data() -> crate::Result<()> {
    let model = Model::rejecting(&kernel::ExactKernel, 2)?;
    let parsed: serde_json::Value =
        serde_json::from_str(&model.to_json()).expect("model JSON is valid");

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
fn empty_alphabet_can_accept_epsilon_without_any_transitions() -> crate::Result<()> {
    let data = ModelData {
        roles: vec![],
        dimensions: vec![1, 1],
        tables: [(Op::E(0), vec![1]), (Op::U(0), vec![1])]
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
