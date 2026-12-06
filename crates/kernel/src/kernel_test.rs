use super::*;
use crate::{Role, RoleStep};

#[test]
fn independent_scans_follow_new_count_equations() -> Result<()> {
    let mut counts = ExactKernel.role_constraints(1)?;
    let mut admission = counts.scan();
    let mut full = counts.scan();

    assert_eq!(
        counts.step(&mut admission)?,
        RoleStep::Candidate(vec![Role::Internal])
    );
    assert!(!counts.add(&[])?);
    assert_eq!(
        counts.step(&mut admission)?,
        RoleStep::Candidate(vec![Role::Call])
    );
    assert_eq!(
        counts.step(&mut admission)?,
        RoleStep::Candidate(vec![Role::Return])
    );
    assert_eq!(counts.step(&mut admission)?, RoleStep::Exhausted);
    assert_eq!(
        counts.step(&mut full)?,
        RoleStep::Candidate(vec![Role::Internal])
    );

    assert!(counts.add(&[0])?);
    assert_eq!(counts.rank(), 1);

    assert_eq!(
        counts.step(&mut admission)?,
        RoleStep::Candidate(vec![Role::Internal])
    );
    assert_eq!(
        counts.step(&mut full)?,
        RoleStep::Candidate(vec![Role::Internal])
    );
    assert_eq!(counts.step(&mut admission)?, RoleStep::Exhausted);
    assert_eq!(counts.step(&mut full)?, RoleStep::Exhausted);
    Ok(())
}

#[test]
fn typed_algebra_preserves_shapes_native_limits_and_error_causes() -> Result<()> {
    let matrix = gf2::Matrix::from_packed_rows(2, [0b01, 0b11])?;
    let vector = gf2::Vector::from_bits(2, 0b10)?;
    let image = ExactKernel.combine(vector, matrix.as_view())?;
    let inverse = ExactKernel.invert(matrix.as_view())?;

    assert_eq!(ExactKernel.combine(image, inverse.as_view())?, vector);
    assert!(ExactKernel.dot(vector, vector)?);
    assert_eq!(
        ExactKernel.invert(gf2::Matrix::zeros(2, 2)?.as_view()),
        Err(Error::SingularMatrix)
    );
    assert_eq!(
        ExactKernel.invert(gf2::Matrix::identity(64)?.as_view()),
        Err(Error::DimensionLimit { actual: 64 })
    );

    let error = ExactKernel
        .combine(gf2::Vector::zeros(1)?, matrix.as_view())
        .unwrap_err();
    let cause =
        std::error::Error::source(&error).expect("a wrapped GF(2) shape error preserves its cause");

    assert_eq!(
        cause.downcast_ref::<gf2::Error>(),
        Some(&gf2::Error::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    );
    Ok(())
}

#[test]
fn count_equations_and_scans_keep_symbols_above_bit_width_distinct() -> Result<()> {
    let mut counts = ExactKernel.role_constraints(96)?;

    assert!(counts.add(&[70, 95])?);
    assert_eq!(counts.rank(), 1);

    let mut scan = counts.scan();

    assert_eq!(
        counts.step(&mut scan)?,
        RoleStep::Candidate(vec![Role::Internal; 96])
    );
    assert!(matches!(counts.step(&mut scan)?, RoleStep::Candidate(_)));

    let RoleStep::Candidate(roles) = counts.step(&mut scan)? else {
        panic!("the third assignment balances the final free symbol with its pivot");
    };

    assert_eq!(roles[70], Role::Call);
    assert_eq!(roles[95], Role::Return);
    assert_eq!(roles[6], Role::Internal);
    assert_eq!(roles[31], Role::Internal);
    assert!(ExactKernel.balanced(&[70, 64, 95], &roles));
    Ok(())
}
