use super::*;
use crate::error::Error;

fn database() -> Database<'static, kernel::ExactKernel> {
    Database::new(1, &kernel::ExactKernel)
}

#[test]
fn seed_creation_commits_its_guard_and_both_certificate_counters() -> Result<()> {
    let mut arena = Arena::new(100, 8);
    let mut database = database();
    let raw = [(vec![0], true)].into_iter().collect();

    let certificate = database.add_seed(&mut arena, &[0], &raw, 4)?;

    assert_eq!(certificate.order, 2);
    assert_eq!(database.seed_certificates(), 1);
    assert_eq!(database.source_certificates, 1);
    assert!(!database.role_bounds().is_empty());
    Ok(())
}

#[test]
fn missing_or_negative_labels_never_commit_a_seed_guard() {
    for raw in [BTreeMap::new(), [(vec![0], false)].into_iter().collect()] {
        let mut arena = Arena::new(100, 8);
        let mut database = database();
        let positive = [(vec![0], true)].into_iter().collect();

        database.add_seed(&mut arena, &[0], &positive, 4).unwrap();

        let verdicts = |database: &Database<'_, kernel::ExactKernel>| {
            Role::ALL.map(|role| [0, 1, 2, 3].map(|rank| database.excludes(&[role], rank, false)))
        };
        let before = verdicts(&database);

        assert!(database.add_seed(&mut arena, &[0], &raw, 4).is_err());
        assert_eq!(database.seed_certificates(), 1);
        assert_eq!(database.source_certificates, 1);
        assert_eq!(verdicts(&database), before);
    }
}

#[test]
fn a_seed_encoding_limit_does_not_change_the_guard_database() {
    let mut arena = Arena::new(100, 1);
    let mut database = database();
    let raw = [(vec![0], true)].into_iter().collect();

    assert!(matches!(
        database
            .add_seed(&mut arena, &[0], &raw, 4)
            .map_err(Error::into_kind),
        Err(Failure::Stopped(Limit::HeightLimit))
    ));
    assert_eq!(database.seed_certificates(), 0);
    assert_eq!(database.source_certificates, 0);
    assert!(database.role_bounds().is_empty());
}
