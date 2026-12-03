use super::*;
use crate::Role;
use std::collections::BTreeSet;

fn candidates(k: &CountConstraints, ws: &[Vec<usize>]) -> (usize, BTreeSet<Vec<Role>>) {
    let mut c = Cursor::new(k);
    let mut out = BTreeSet::new();
    let mut n = 0;

    while let Some(t) = c.step(k).unwrap() {
        n += 1;

        if let Some(t) = t
            && ws.iter().all(|w| balanced(w, &t))
        {
            out.insert(t);
        }
    }

    (n, out)
}

#[test]
fn exact_free_coordinates_match_independent_ternary_enumeration() {
    let mut rng = 70913u64;

    for a in 0usize..=5 {
        for _ in 0..16 {
            let mut ws = vec![vec![]];

            if a > 0 {
                for _ in 0..7 {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);

                    let len = (rng % 9) as usize;
                    let mut w = vec![];

                    for _ in 0..len {
                        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                        w.push((rng % a as u64) as usize);
                    }

                    ws.push(w);
                }
            }

            let mut k = CountConstraints::new(a).unwrap();

            for w in &ws {
                k.add(w).unwrap();
            }

            let (n, got) = candidates(&k, &ws);

            assert_eq!(n, 3usize.pow((a - k.rank()) as u32));

            let expected = (0..3usize.pow(a as u32))
                .filter_map(|mut code| {
                    let t = (0..a)
                        .map(|_| {
                            let r = Role::ALL[code % 3];
                            code /= 3;
                            r
                        })
                        .collect::<Vec<_>>();

                    if ws.iter().all(|w| balanced(w, &t)) {
                        Some(t)
                    } else {
                        None
                    }
                })
                .collect::<BTreeSet<_>>();

            assert_eq!(got, expected);
        }
    }
}

#[test]
fn dependent_prefix_constraints_matter_and_rank_changes_reset() {
    let mut k = CountConstraints::new(2).unwrap();

    k.add(&[0, 1]).unwrap();

    assert_eq!(candidates(&k, &[vec![0, 1]]).1.len(), 2);
    assert!(!k.add(&[1, 0]).unwrap());
    assert_eq!(candidates(&k, &[vec![0, 1], vec![1, 0]]).1.len(), 1);

    let mut c = Cursor::new(&k);

    while c.step(&k).unwrap().is_some() {}
    assert!(k.add(&[0]).unwrap());
    assert_eq!(
        c.step(&k).unwrap(),
        Some(Some(vec![Role::Internal, Role::Internal]))
    );
    assert_eq!(c.step(&k).unwrap(), None);
}

#[test]
fn overflow_is_error_and_arithmetic_is_exact() {
    assert_eq!(
        Q::integer(i128::MAX).mul(Q::integer(2)).unwrap_err(),
        Error::ArithmeticLimit
    );
    assert_eq!(
        Q::new(3, 7).unwrap().add(Q::new(2, 7).unwrap()).unwrap(),
        Q::new(5, 7).unwrap()
    );
    assert_eq!(
        Q::new(-2, 3).unwrap().mul(Q::new(-9, 4).unwrap()).unwrap(),
        Q::new(3, 2).unwrap()
    );
    assert!(CountConstraints::new(64).is_ok());
    assert!(CountConstraints::new(65).is_err());
}

#[test]
fn invalid_index_preserves_count_constraints_and_candidate_order() {
    let mut kernel = CountConstraints::new(2).unwrap();

    kernel.add(&[0, 1]).unwrap();

    let before = candidates(&kernel, &[vec![0, 1]]);

    assert_eq!(
        kernel.add(&[0, 2]),
        Err(Error::UnknownSymbol { position: 1 })
    );
    assert_eq!(candidates(&kernel, &[vec![0, 1]]), before);
}

#[test]
fn arithmetic_failure_preserves_equations() {
    let mut kernel = CountConstraints {
        a: 3,
        rows: vec![(
            0,
            vec![Q::integer(1), Q::integer(i128::MAX), Q::integer(-i128::MAX)],
        )],
    };

    let before = kernel.rows.clone();

    assert_eq!(kernel.add(&[1, 2]), Err(Error::ArithmeticLimit));
    assert_eq!(kernel.rows, before);
}

#[test]
fn unconstrained_roles_follow_ternary_order_and_finish_once() -> Result<()> {
    let kernel = CountConstraints::new(3)?;
    let mut cursor = Cursor::new(&kernel);

    for first in Role::ALL {
        for second in Role::ALL {
            for third in Role::ALL {
                assert_eq!(
                    cursor.step(&kernel)?,
                    Some(Some(vec![first, second, third]))
                );
            }
        }
    }

    assert_eq!(cursor.step(&kernel)?, None);
    assert_eq!(cursor.step(&kernel)?, None);
    Ok(())
}
