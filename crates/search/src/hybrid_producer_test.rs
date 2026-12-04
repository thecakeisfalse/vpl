use super::*;

fn source_index(source: Source) -> usize {
    match source {
        Source::Mutation(Kind::Edit) => 0,
        Source::Mutation(Kind::Replace) => 1,
        Source::Mutation(Kind::Literal) => 2,
        Source::Mutation(Kind::Splice) => 3,
        Source::Shortlex => panic!("expected a mutation"),
    }
}

fn settle(p: &mut Producer, w: &[usize]) {
    assert!(p.begin_positive(w));

    for _ in 0..10000 {
        p.step();

        if !p.ingesting() {
            return;
        }
    }

    panic!("ingestion did not finish");
}

#[test]
fn literal_escapes_positive_support_and_does_not_filter() {
    let mut p = Producer::new(4, 8, &[]);

    settle(&mut p, &[0, 1]);
    settle(&mut p, &[2]);

    let wanted = vec![0, 2, 3, 2, 1];
    let mut found = false;

    for _ in 0..300000 {
        if let Some(q) = p.step()
            && matches!(q.source, Source::Mutation(Kind::Literal))
            && q.word == wanted
        {
            found = true;
            break;
        }
    }

    assert!(found, "new literal in a composed context must be proposed");
}

#[test]
fn new_fragments_reach_old_contexts_with_persistent_ranges() {
    let mut p = Producer::new(3, 6, &[]);

    settle(&mut p, &[0, 1]);

    for _ in 0..300 {
        p.step();
    }

    settle(&mut p, &[2, 2]);

    let mut found = false;

    for _ in 0..300000 {
        if let Some(q) = p.step()
            && matches!(q.source, Source::Mutation(Kind::Replace))
            && q.word == [0, 2, 2, 1]
        {
            found = true;
            break;
        }
    }

    assert!(found);
}

#[test]
fn word_length_skips_are_local_and_bounded() {
    let mut p = Producer::new(2, 1, &[]);

    settle(&mut p, &[0]);

    let mut short = false;

    for _ in 0..2000 {
        if let Some(q) = p.step() {
            assert!(q.word.len() <= 1);
            short |= q.word == [1];
        }
    }

    assert!(short && p.length_skips > 0);
}

#[test]
fn shortlex_continues_after_seed_with_no_positive_input() {
    let mut p = Producer::new(2, 2, &[0]);
    let mut v = vec![];

    for _ in 0..100 {
        if let Some(q) = p.step() {
            v.push(q.word);
        }
    }

    assert_eq!(
        v,
        vec![vec![1], vec![0, 0], vec![0, 1], vec![1, 0], vec![1, 1]]
    );
}

#[test]
fn lazy_delta_rectangles_match_independent_final_bank_enumeration() {
    use std::collections::BTreeSet;

    let bank = vec![vec![0], vec![1, 2]];
    let mut p = Producer::new(3, 4, &[]);
    let mut got: Vec<BTreeSet<Vec<usize>>> = vec![BTreeSet::new(); 4];

    for w in &bank {
        assert!(p.begin_positive(w));

        while p.ingesting() {
            if let Some(q) = p.step()
                && matches!(q.source, Source::Mutation(_))
            {
                got[source_index(q.source)].insert(q.word);
            }
        }
    }

    for _ in 0..100000 {
        if let Some(q) = p.step()
            && matches!(q.source, Source::Mutation(_))
        {
            got[source_index(q.source)].insert(q.word);
        }

        if p.jobs.is_empty() {
            break;
        }
    }

    assert!(p.jobs.is_empty());

    let mut f = BTreeSet::from([vec![]]);

    for w in &bank {
        for i in 0..=w.len() {
            for j in i..=w.len() {
                f.insert(w[i..j].to_vec());
            }
        }
    }

    let mut want: Vec<BTreeSet<Vec<usize>>> = vec![BTreeSet::new(); 4];

    let put = |s: &mut BTreeSet<Vec<usize>>, parts: &[&[usize]]| {
        let w = parts.concat();
        if w.len() <= 4 {
            s.insert(w);
        }
    };

    for w in &bank {
        for i in 0..=w.len() {
            for j in i..=w.len() {
                put(&mut want[0], &[&w[..i], &w[j..]]);
                put(&mut want[0], &[&w[..j], &w[i..j], &w[j..]]);

                for x in &f {
                    put(&mut want[1], &[&w[..i], x, &w[j..]]);

                    for y in &f {
                        for a in 0..3 {
                            put(&mut want[2], &[&w[..i], x, &[a], y, &w[j..]]);
                        }
                    }
                }
            }
        }
    }

    for a in &bank {
        for b in &bank {
            for i in 0..=a.len() {
                for j in 0..=b.len() {
                    for x in &f {
                        put(&mut want[3], &[&a[..i], x, &b[j..]]);
                    }
                }
            }
        }
    }

    assert_eq!(got, want);
}
