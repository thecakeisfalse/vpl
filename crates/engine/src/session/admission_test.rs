use super::*;
use inference::tree::Arena;
use kernel::Role;
use std::result::Result;

mod recovery_tests {
    use super::*;

    #[test]
    fn fallback_role_cursor_yields_and_preserves_every_unvisited_assignment() {
        let mut bank = inference::rank_certificates::Database::new(4, &kernel::ExactKernel);
        let mut visited = BTreeSet::new();
        let deliberately_visited = vec![Role::Internal; 4];

        visited.insert(deliberately_visited.clone());

        let mut cursor = Admission {
            key: Some((1, true)),
            cursor: Some(vec![Role::Internal; 4]),
            ..Default::default()
        };

        let mut found = BTreeSet::new();

        loop {
            match cursor
                .step(
                    4,
                    &mut bank,
                    1,
                    Some(&visited),
                    &mut crate::fixtures::role_solver(),
                    &mut Metrics::default(),
                )
                .unwrap()
            {
                Step::Found(t) => {
                    assert!(found.insert(t));
                }
                Step::Pending => (),
                Step::Exhausted => break,
            }
        }

        assert_eq!(found.len(), 80);
        assert!(!found.contains(&deliberately_visited));
        assert_eq!(cursor.examined, 81);
    }
}

mod solver_interface_tests {
    use super::*;
    struct ScriptedSolver(crate::SolveOutcome);

    impl crate::RoleSolver for ScriptedSolver {
        fn solve(
            &mut self,
            _: &crate::RoleProblem<'_>,
        ) -> Result<crate::SolveOutcome, crate::SolverError> {
            Ok(self.0.clone())
        }
    }

    #[test]
    fn unknown_starts_concrete_fallback_instead_of_asserting_exhaustion() {
        let mut bank = inference::rank_certificates::Database::new(1, &kernel::ExactKernel);
        let visited = BTreeSet::new();
        let mut admission = Admission::default();
        let mut metrics = Metrics::default();
        let mut solver = ScriptedSolver(crate::SolveOutcome::Unknown("fixture timeout".into()));

        assert!(
            matches!(admission.step(1, &mut bank, 1, Some(&visited), &mut solver, &mut metrics).unwrap(), Step::Found(t) if t == [Role::Internal])
        );
        assert_eq!(admission.switches, 1);
        assert_eq!(admission.last_unknown.as_deref(), Some("fixture timeout"));
        assert_eq!(metrics.calls, 1);
        assert!(
            matches!(admission.step(1, &mut bank, 1, Some(&visited), &mut solver, &mut metrics).unwrap(), Step::Found(t) if t == [Role::Call])
        );
        assert_eq!(metrics.calls, 1);
    }

    #[test]
    fn malformed_or_guard_violating_sat_is_rejected_by_engine() {
        let mut arena = Arena::new(1000, 64);
        let mut bank = inference::rank_certificates::Database::new(1, &kernel::ExactKernel);

        bank.add_seed(&mut arena, &[], &[(vec![], true)].into_iter().collect(), 64)
            .unwrap();

        let visited = BTreeSet::new();

        for roles in [
            vec![Role::Internal],
            vec![],
            vec![Role::Internal, Role::Internal],
        ] {
            let mut admission = Admission::default();
            let mut solver = ScriptedSolver(crate::SolveOutcome::Sat(roles));

            assert!(matches!(
                admission.step(
                    1,
                    &mut bank,
                    1,
                    Some(&visited),
                    &mut solver,
                    &mut Metrics::default()
                ),
                Err(RunError::SolverInvalidCandidate)
            ));
        }
    }

    #[test]
    fn adapter_error_stays_an_error_without_enabling_fallback() {
        struct Failed;

        impl crate::RoleSolver for Failed {
            fn solve(
                &mut self,
                _: &crate::RoleProblem<'_>,
            ) -> Result<crate::SolveOutcome, crate::SolverError> {
                Err(crate::SolverError::Backend {
                    source: Box::new(std::io::Error::other("fixture transport failure")),
                })
            }
        }

        let mut bank = inference::rank_certificates::Database::new(1, &kernel::ExactKernel);
        let visited = BTreeSet::new();
        let mut admission = Admission::default();

        assert!(
            matches!(admission.step(1, &mut bank, 1, Some(&visited), &mut Failed, &mut Metrics::default()), Err(RunError::Solver(error)) if error.to_string() == "fixture transport failure")
        );
        assert_eq!(admission.switches, 0);
    }
}
