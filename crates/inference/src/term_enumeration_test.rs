use super::*;

#[test]
fn unary_search_preserves_steps_and_uses_every_instruction() -> Result<()> {
    let mut arena = Arena::new(100, 10);
    let epsilon = arena.add(Op::Empty { module: 0 }, &[])?;
    let atom = arena.add(
        Op::Internal {
            module: 0,
            symbol: 0,
        },
        &[epsilon],
    )?;
    let two = arena.add(
        Op::Internal {
            module: 0,
            symbol: 0,
        },
        &[atom],
    )?;
    let three = arena.add(
        Op::Internal {
            module: 0,
            symbol: 0,
        },
        &[two],
    )?;
    let basis = vec![vec![epsilon, atom]];
    let ops = [
        Op::Empty { module: 0 },
        Op::Internal {
            module: 0,
            symbol: 0,
        },
    ];
    let mut cursor = Cursor::new(&ops, 1, &basis)?;

    for expected in [
        EnumerationStep::Pending,
        EnumerationStep::Term(epsilon),
        EnumerationStep::Pending,
        EnumerationStep::Term(atom),
        EnumerationStep::Term(two),
    ] {
        assert_eq!(cursor.step(&mut arena)?, expected);
    }

    assert_eq!(cursor.step(&mut arena)?, EnumerationStep::Exhausted);
    assert_eq!(cursor.step(&mut arena)?, EnumerationStep::Exhausted);

    let mut cursor = Cursor::new(&ops, 2, &basis)?;
    let mut roots = vec![];

    loop {
        match cursor.step(&mut arena)? {
            EnumerationStep::Term(term) => roots.push(term),
            EnumerationStep::Pending => (),
            EnumerationStep::Exhausted => break,
        }
    }

    assert_eq!(roots, [atom, two, three]);
    Ok(())
}

#[test]
fn binary_assignments_keep_sort_and_last_argument_changes_first() -> Result<()> {
    let mut arena = Arena::new(100, 10);
    let empty_root = arena.add(Op::Empty { module: 0 }, &[])?;
    let root_atom = arena.add(
        Op::Internal {
            module: 0,
            symbol: 2,
        },
        &[empty_root],
    )?;
    let empty_body = arena.add(Op::Empty { module: 1 }, &[])?;
    let body_atom = arena.add(
        Op::Internal {
            module: 1,
            symbol: 2,
        },
        &[empty_body],
    )?;
    let basis = vec![
        vec![empty_root, root_atom],
        vec![],
        vec![empty_body, body_atom],
    ];
    let pair = Op::MatchedCall {
        module: 0,
        call: 0,
        return_symbol: 1,
    };
    let mut expected = vec![];

    for left in [empty_root, root_atom] {
        for right in [empty_body, body_atom] {
            expected.push(arena.add(pair, &[left, right])?);
        }
    }

    expected.extend([empty_root, empty_body]);

    let mut cursor = Cursor::new(
        &[pair, Op::Empty { module: 0 }, Op::Empty { module: 1 }],
        1,
        &basis,
    )?;
    let mut roots = vec![];

    loop {
        match cursor.step(&mut arena)? {
            EnumerationStep::Term(term) => roots.push(term),
            EnumerationStep::Pending => (),
            EnumerationStep::Exhausted => break,
        }
    }

    assert_eq!(roots, expected);
    Ok(())
}
