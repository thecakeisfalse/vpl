use super::*;
use crate::Role;

#[test]
fn independent_scans_follow_new_count_equations() {
    let mut counts = ExactKernel.counts(1).unwrap();
    let mut admission = counts.scan();
    let mut full = counts.scan();

    assert_eq!(
        admission.step().unwrap(),
        RoleStep::Candidate(vec![Role::Internal])
    );
    assert_eq!(
        admission.step().unwrap(),
        RoleStep::Candidate(vec![Role::Call])
    );

    assert!(counts.add(&[0]).unwrap());
    assert_eq!(counts.rank(), 1);

    assert_eq!(
        admission.step().unwrap(),
        RoleStep::Candidate(vec![Role::Internal])
    );
    assert_eq!(
        full.step().unwrap(),
        RoleStep::Candidate(vec![Role::Internal])
    );
    assert_eq!(admission.step().unwrap(), RoleStep::Exhausted);
    assert_eq!(full.step().unwrap(), RoleStep::Exhausted);
}
