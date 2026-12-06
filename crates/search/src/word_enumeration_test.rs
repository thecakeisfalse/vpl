use super::*;

#[test]
fn shortlex_covers_the_bounded_domain_and_rejects_invalid_counters() {
    let expected = [
        vec![],
        vec![0],
        vec![1],
        vec![0, 0],
        vec![0, 1],
        vec![1, 0],
        vec![1, 1],
    ];
    let mut word = Vec::new();
    let mut actual = vec![word.clone()];

    while advance_word(&mut word, 2, 2) {
        actual.push(word.clone());
    }

    assert_eq!(actual, expected);

    for mut invalid in [vec![2], vec![usize::MAX], vec![0, 0, 0]] {
        let original = invalid.clone();

        assert!(!advance_word(&mut invalid, 2, 2));
        assert_eq!(invalid, original);
    }
}
