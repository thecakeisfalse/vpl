use super::*;

#[test]
fn unary_search_preserves_steps_and_uses_every_instruction() -> Result<()> {
    let mut arena = Arena::new(100, 10);
    let epsilon = arena.add(Op::E(0), &[])?;
    let atom = arena.add(Op::I(0, 0), &[epsilon])?;
    let two = arena.add(Op::I(0, 0), &[atom])?;
    let three = arena.add(Op::I(0, 0), &[two])?;
    let basis = vec![vec![epsilon, atom]];
    let ops = [Op::E(0), Op::I(0, 0)];
    let mut cursor = Cursor::new(&ops, 1, &basis)?;

    for expected in [None, Some(epsilon), None, Some(atom), Some(two)] {
        assert_eq!(cursor.step(&mut arena)?, Some(expected));
    }

    assert_eq!(cursor.step(&mut arena)?, None);
    assert_eq!(cursor.step(&mut arena)?, None);

    let mut cursor = Cursor::new(&ops, 2, &basis)?;
    let mut roots = vec![];

    while let Some(step) = cursor.step(&mut arena)? {
        roots.extend(step);
    }

    assert_eq!(roots, [atom, two, three]);
    Ok(())
}

#[test]
fn binary_assignments_keep_sort_and_last_argument_changes_first() -> Result<()> {
    let mut arena = Arena::new(100, 10);
    let empty_root = arena.add(Op::E(0), &[])?;
    let root_atom = arena.add(Op::I(0, 2), &[empty_root])?;
    let empty_body = arena.add(Op::E(1), &[])?;
    let body_atom = arena.add(Op::I(1, 2), &[empty_body])?;
    let basis = vec![
        vec![empty_root, root_atom],
        vec![],
        vec![empty_body, body_atom],
    ];
    let pair = Op::P(0, 0, 1);
    let mut expected = vec![];

    for left in [empty_root, root_atom] {
        for right in [empty_body, body_atom] {
            expected.push(arena.add(pair, &[left, right])?);
        }
    }

    expected.extend([empty_root, empty_body]);

    let mut cursor = Cursor::new(&[pair, Op::E(0), Op::E(1)], 1, &basis)?;
    let mut roots = vec![];

    while let Some(step) = cursor.step(&mut arena)? {
        roots.extend(step);
    }

    assert_eq!(roots, expected);
    Ok(())
}
