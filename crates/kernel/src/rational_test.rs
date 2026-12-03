use super::*;

#[test]
fn fractions_remain_exact_and_overflow_is_reported() {
    assert_eq!(
        Rational::new(3, 7)
            .unwrap()
            .add(Rational::new(2, 7).unwrap())
            .unwrap(),
        Rational::new(5, 7).unwrap()
    );
    assert_eq!(
        Rational::new(-2, 3)
            .unwrap()
            .mul(Rational::new(-9, 4).unwrap())
            .unwrap(),
        Rational::new(3, 2).unwrap()
    );
    assert_eq!(
        Rational::integer(i128::MAX).mul(Rational::integer(2)),
        Err(Error::ArithmeticLimit)
    );
    assert_eq!(Rational::new(0, i128::MIN), Err(Error::ArithmeticLimit));
    assert_eq!(
        Rational::integer(i128::MIN).neg(),
        Err(Error::ArithmeticLimit)
    );
}
