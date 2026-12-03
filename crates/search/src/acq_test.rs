use super::*;
use std::collections::BTreeSet;

fn all_words(n: usize, max: usize) -> Vec<Vec<usize>> {
    let mut out = vec![vec![]];
    let mut level = vec![vec![]];

    for _ in 0..max {
        let mut next = vec![];

        for w in level {
            for s in 0..n {
                let mut v = w.clone();
                v.push(s);
                next.push(v);
            }
        }

        out.extend(next.clone());
        level = next;
    }

    out
}

// Independent reference enumerates ALL functions on the alphabet, then bounds
// the changed input symbols actually present. It does not use source tuples.
fn reference(n: usize, w: &[usize]) -> BTreeSet<Vec<usize>> {
    fn maps(n: usize, w: &[usize], f: &mut Vec<usize>, out: &mut BTreeSet<Vec<usize>>) {
        if f.len() == n {
            let used: BTreeSet<_> = w.iter().copied().collect();
            if used.iter().filter(|&&a| f[a] != a).count() <= 2 {
                out.insert(w.iter().map(|&a| f[a]).collect());
            }
            return;
        }

        for a in 0..n {
            f.push(a);
            maps(n, w, f, out);
            f.pop();
        }
    }

    let mut out = BTreeSet::new();

    maps(n, w, &mut vec![], &mut out);
    out
}

#[test]
fn simultaneous_maps_match_independent_functions_including_zero_one_epsilon() {
    for alphabet in 0..=4 {
        for word in all_words(alphabet, if alphabet < 4 { 3 } else { 2 }) {
            let mut source = Acquisition::new(alphabet, 8);
            let mut actual = BTreeSet::new();

            assert_eq!(source.ingest(&word, 1).unwrap(), Disposition::Admitted);

            while let Some((id, proposal)) = source.propose().unwrap() {
                assert!(actual.insert(proposal.to_vec()));
                source.commit(id).unwrap();
            }

            assert_eq!(actual, reference(alphabet, &word));
            assert_eq!(source.stats().generated, source.stats().committed);
        }
    }
}

#[test]
fn pending_proposals_cannot_advance_without_their_receipt() {
    let mut source = Acquisition::new(3, 10);

    source.ingest(&[0, 1, 0], 1).unwrap();

    let (id, word) = source.propose().unwrap().unwrap();
    let word = word.to_vec();

    assert_eq!(source.ingest(&[1], 2), Err(Error::Busy));
    assert_eq!(source.commit(ProposalId(id.0 + 1)), Err(Error::Token));
    assert_eq!(source.propose().unwrap().unwrap(), (id, word.as_slice()));

    source.commit(id).unwrap();

    assert_eq!(source.commit(id), Err(Error::Token));
    assert_ne!(source.propose().unwrap().unwrap().0, id);
}

#[test]
fn canonical_patterns_deduplicate_and_shorter_anchors_replace_the_worst() {
    let mut source = Acquisition::new(2, 20);

    assert_eq!(source.ingest(&[0, 1, 0], 1).unwrap(), Disposition::Admitted);
    assert_eq!(
        source.ingest(&[1, 0, 1], 2).unwrap(),
        Disposition::Duplicate
    );
    assert_eq!(source.ingest(&[0], 2), Err(Error::Input));
    assert_eq!(source.ingest(&[2], 3), Err(Error::Symbol));

    for length in 4..=BANK_LIMIT + 2 {
        source.ingest(&vec![0; length], length + 1).unwrap();
    }

    assert_eq!(source.anchors.len(), BANK_LIMIT);
    assert_eq!(source.ingest(&[], 100).unwrap(), Disposition::Admitted);
    assert!(source.anchors.iter().any(|anchor| anchor.word.is_empty()));
    assert_eq!(source.stats().replacements, 1);
}

#[test]
fn retained_anchors_are_polled_round_robin() {
    let mut source = Acquisition::new(2, 20);

    source.ingest(&[0], 1).unwrap();
    source.ingest(&[0, 0], 2).unwrap();

    let mut words = Vec::new();

    for _ in 0..4 {
        let (id, word) = source.propose().unwrap().unwrap();
        words.push(word.to_vec());
        source.commit(id).unwrap();
    }

    assert_eq!(words, vec![vec![0], vec![0, 0], vec![1], vec![1, 1]]);
}

#[test]
fn retention_has_a_word_limit_and_no_byte_reservation_protocol() {
    const LARGE_WORD: usize = 1_100_000;

    let mut source = Acquisition::new(1, LARGE_WORD);

    assert_eq!(
        source.ingest(&vec![0; LARGE_WORD], 1).unwrap(),
        Disposition::Admitted
    );
    assert_eq!(
        source.ingest(&vec![0; LARGE_WORD + 1], 2).unwrap(),
        Disposition::LengthTruncated
    );
    assert_eq!(source.anchors[0].word.len(), LARGE_WORD);
}
