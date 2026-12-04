use super::*;
use std::collections::BTreeSet;

fn candidates(
    constraints: &CountConstraints,
    words: &[Vec<usize>],
) -> Result<(usize, BTreeSet<Vec<Role>>)> {
    let mut cursor = Cursor::new(constraints);
    let mut accepted = BTreeSet::new();
    let mut examined = 0;

    loop {
        match cursor.step(constraints)? {
            RoleStep::Candidate(roles) => {
                examined += 1;

                if words.iter().all(|word| balanced(word, &roles)) {
                    accepted.insert(roles);
                }
            }
            RoleStep::Pending => examined += 1,
            RoleStep::Exhausted => break,
        }
    }

    Ok((examined, accepted))
}

#[test]
fn exact_free_coordinates_match_independent_ternary_enumeration() -> Result<()> {
    let mut random = 70_913u64;

    for alphabet_size in 0usize..=5 {
        for _ in 0..16 {
            let mut words = vec![vec![]];

            if alphabet_size > 0 {
                for _ in 0..7 {
                    random = random
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);

                    let length = (random % 9) as usize;
                    let mut word = vec![];

                    for _ in 0..length {
                        random = random
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        word.push((random % alphabet_size as u64) as usize);
                    }

                    words.push(word);
                }
            }

            let mut constraints = CountConstraints::new(alphabet_size)?;

            for word in &words {
                constraints.add(word)?;
            }

            let (examined, actual) = candidates(&constraints, &words)?;

            assert_eq!(
                examined,
                3usize.pow((alphabet_size - constraints.rank()) as u32)
            );

            let expected = (0..3usize.pow(alphabet_size as u32))
                .filter_map(|mut code| {
                    let roles = (0..alphabet_size)
                        .map(|_| {
                            let role = Role::ALL[code % 3];

                            code /= 3;
                            role
                        })
                        .collect::<Vec<_>>();

                    words
                        .iter()
                        .all(|word| balanced(word, &roles))
                        .then_some(roles)
                })
                .collect::<BTreeSet<_>>();

            assert_eq!(actual, expected);
        }
    }

    Ok(())
}

#[test]
fn dependent_prefix_constraints_matter_and_rank_changes_reset() -> Result<()> {
    let mut constraints = CountConstraints::new(2)?;

    constraints.add(&[0, 1])?;

    assert_eq!(candidates(&constraints, &[vec![0, 1]])?.1.len(), 2);
    assert!(!constraints.add(&[1, 0])?);
    assert_eq!(
        candidates(&constraints, &[vec![0, 1], vec![1, 0]])?.1.len(),
        1
    );

    let mut cursor = Cursor::new(&constraints);

    while !matches!(cursor.step(&constraints)?, RoleStep::Exhausted) {}

    assert!(constraints.add(&[0])?);
    assert_eq!(
        cursor.step(&constraints)?,
        RoleStep::Candidate(vec![Role::Internal, Role::Internal])
    );
    assert_eq!(cursor.step(&constraints)?, RoleStep::Exhausted);
    Ok(())
}

#[test]
fn overflow_is_error_and_arithmetic_is_exact() -> Result<()> {
    assert_eq!(
        Rational::integer(i128::MAX).mul(Rational::integer(2)),
        Err(Error::ArithmeticLimit)
    );
    assert_eq!(
        Rational::new(3, 7)?.add(Rational::new(2, 7)?)?,
        Rational::new(5, 7)?
    );
    assert_eq!(
        Rational::new(-2, 3)?.mul(Rational::new(-9, 4)?)?,
        Rational::new(3, 2)?
    );
    assert!(CountConstraints::new(64).is_ok());
    assert!(CountConstraints::new(65).is_err());
    Ok(())
}

#[test]
fn invalid_index_preserves_count_constraints_and_candidate_order() -> Result<()> {
    let mut constraints = CountConstraints::new(2)?;

    constraints.add(&[0, 1])?;

    let before = candidates(&constraints, &[vec![0, 1]])?;

    assert_eq!(
        constraints.add(&[0, 2]),
        Err(Error::UnknownSymbol { position: 1 })
    );
    assert_eq!(candidates(&constraints, &[vec![0, 1]])?, before);
    Ok(())
}

#[test]
fn arithmetic_failure_preserves_equations() {
    let mut constraints = CountConstraints {
        alphabet_size: 3,
        rows: vec![(
            0,
            vec![
                Rational::integer(1),
                Rational::integer(i128::MAX),
                Rational::integer(-i128::MAX),
            ],
        )],
    };
    let before = constraints.rows.clone();

    assert_eq!(constraints.add(&[1, 2]), Err(Error::ArithmeticLimit));
    assert_eq!(constraints.rows, before);
}

#[test]
fn unconstrained_roles_follow_ternary_order_and_finish_once() -> Result<()> {
    let constraints = CountConstraints::new(3)?;
    let mut cursor = Cursor::new(&constraints);

    for first in Role::ALL {
        for second in Role::ALL {
            for third in Role::ALL {
                assert_eq!(
                    cursor.step(&constraints)?,
                    RoleStep::Candidate(vec![first, second, third])
                );
            }
        }
    }

    assert_eq!(cursor.step(&constraints)?, RoleStep::Exhausted);
    assert_eq!(cursor.step(&constraints)?, RoleStep::Exhausted);
    Ok(())
}
