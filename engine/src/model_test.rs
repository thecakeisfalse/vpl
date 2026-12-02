use super::*;
use kernel::Alphabet;

#[test]
fn model_validation_rejects_bad_counts_shapes_and_high_bits() {
    let mut hyp = Hyp::zero(2);

    hyp.roles.pop();
    assert!(Model::checked(hyp, 2).is_err());

    let mut hyp = Hyp::zero(2);

    hyp.rows.get_mut(&tree::Op::E(0)).unwrap().clear();
    assert!(Model::checked(hyp, 2).is_err());

    let mut hyp = Hyp::zero(2);

    hyp.rows.get_mut(&tree::Op::E(0)).unwrap()[0] = 1;
    assert!(Model::checked(hyp, 2).is_err());

    let mut hyp = Hyp::zero(2);

    hyp.final_ = 1;
    assert!(Model::checked(hyp, 2).is_err());

    let mut hyp = Hyp::zero(2);

    hyp.n = 1;
    assert!(Model::checked(hyp, 2).is_err());
}

#[test]
fn checked_model_prediction_validates_alphabet_and_indices() {
    let mut hyp = Hyp::zero(1);

    hyp.n = 2;
    hyp.dims[0] = 1;
    hyp.dims[1] = 1;

    for table in hyp.rows.values_mut() {
        *table = vec![1];
    }

    hyp.final_ = 1;

    let model = Model::checked(hyp, 1).unwrap();
    let alphabet = Alphabet::new(['a']).unwrap();

    assert!(
        model
            .accepts(&alphabet.encode(&['a', 'a']).unwrap())
            .unwrap()
    );
    assert!(matches!(
        model.accepts_indices(&[1]),
        Err(Error::Kernel(kernel::Error::UnknownSymbol { position: 0 }))
    ));
    assert!(matches!(
        model.accepts(&Alphabet::new(['a', 'b']).unwrap().word([]).unwrap()),
        Err(Error::Kernel(kernel::Error::AlphabetMismatch { .. }))
    ));
}
