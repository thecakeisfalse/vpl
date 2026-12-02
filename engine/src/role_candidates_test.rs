use super::*;
use kernel::Role;

#[test]
fn jointly_nested_pairs_and_drop_variants_survive_without_mq_hints() {
    let positives = vec![
        vec![0, 1, 2, 3, 4],
        vec![0, 2, 4],
        vec![1, 2, 3],
        vec![0, 0, 2, 4, 4],
        vec![2],
    ];

    let proposals = propose(5, &positives, &[]);

    assert!(proposals.contains(&vec![
        Role::Call,
        Role::Call,
        Role::Internal,
        Role::Return,
        Role::Return
    ]));
    assert!(proposals.contains(&vec![
        Role::Call,
        Role::Internal,
        Role::Internal,
        Role::Internal,
        Role::Return
    ]));
    assert!(proposals.contains(&vec![Role::Internal; 5]));
    assert!(proposals.len() <= MAX_CANDIDATES);
    assert!(proposals.iter().all(
        |roles| positives.iter().all(|word| ::kernel::Kernel::balanced(
            &::kernel::ExactKernel,
            word,
            roles
        ))
    ));
}

#[test]
fn aggregate_counts_support_multiple_calls_with_one_return() {
    let positives = vec![vec![0, 2], vec![1, 2], vec![0, 1, 2, 2]];
    let proposals = propose(3, &positives, &[]);
    assert!(proposals.contains(&vec![Role::Call, Role::Call, Role::Return]));
}

#[test]
fn equal_counts_keep_conflicting_alternatives() {
    let proposals = propose(3, &[vec![0, 1, 2]], &[]);
    assert!(proposals.contains(&vec![Role::Call, Role::Return, Role::Internal]));
    assert!(proposals.contains(&vec![Role::Internal, Role::Call, Role::Return]));
    assert!(proposals.contains(&vec![Role::Call, Role::Internal, Role::Return]));
}

#[test]
fn failed_or_missing_controls_do_not_disqualify_count_evidence() {
    let positives = vec![vec![0, 2, 1], vec![0, 0, 2, 1, 1]];

    let hints = [BracketHint {
        call: 0,
        return_: 1,
        confirmed_controls: false,
    }];

    assert!(propose(3, &positives, &hints).contains(&vec![
        Role::Call,
        Role::Return,
        Role::Internal
    ]));
}

#[test]
fn empty_and_malformed_inputs_are_safe() {
    assert_eq!(
        propose(2, &[], &[]),
        vec![vec![Role::Internal, Role::Internal]]
    );
    assert_eq!(
        propose(2, &[vec![7]], &[]),
        vec![vec![Role::Internal, Role::Internal]]
    );
}

fn propose(alphabet: usize, positives: &[Vec<usize>], hints: &[BracketHint]) -> Vec<Vec<Role>> {
    propose_with_kernel(alphabet, positives, hints, &kernel::ExactKernel)
}
