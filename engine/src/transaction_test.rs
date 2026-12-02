use super::*;

fn token() -> PositionToken {
    PositionToken {
        component: 3,
        scope: 4,
        epoch: 5,
        serial: 6,
    }
}

fn dispatch() -> FrozenDispatch {
    FrozenDispatch {
        token: token(),
        word_lease: 7,
    }
}

fn receipt(actual: bool) -> LabelAuditReceipt {
    LabelAuditReceipt {
        token: token(),
        word_lease: 7,
        actual,
        audit_success: true,
    }
}

#[test]
fn audited_label_requires_ack_and_commit_before_changes() {
    for actual in [false, true] {
        let mut transaction = Transaction::new();

        transaction.begin(dispatch()).unwrap();
        transaction.raw_success(receipt(actual)).unwrap();

        assert_eq!(transaction.phase(), Phase::CommitQueued);
        assert_eq!(transaction.stored_label, Some(actual));
        assert_eq!(transaction.component_commit_done(token()), Err(Error::Busy));
        assert_eq!(transaction.changes_done(), Err(Error::Busy));

        transaction.component_ack_queued(token()).unwrap();
        transaction.component_ack_queued(token()).unwrap();

        assert_eq!(transaction.phase(), Phase::CommitFinalizing);

        transaction.component_commit_done(token()).unwrap();
        transaction.component_commit_done(token()).unwrap();

        assert_eq!(transaction.phase(), Phase::ApplyingChanges);
        assert_eq!(transaction.stats().completed, 1);

        transaction.changes_done().unwrap();

        assert_eq!(transaction.phase(), Phase::Idle);
        assert_eq!(transaction.pinned, None);
    }
}

#[test]
fn late_labels_are_exported_without_resuming_or_autocommitting() {
    for label in [None, Some(false), Some(true)] {
        let mut transaction = Transaction::new();

        transaction.begin(dispatch()).unwrap();
        transaction.raw_error(10, label).unwrap();

        assert_eq!(transaction.phase(), Phase::Unresolved);
        assert_eq!(transaction.stats().completed, 0);
        assert_eq!(transaction.raw_success(receipt(false)), Err(Error::Busy));
        assert_eq!(transaction.component_ack_queued(token()), Err(Error::Busy));

        let record = transaction.terminal_unresolved_export().unwrap();

        assert_eq!(record.stored_label, label);
        assert_eq!(record.dispatch, dispatch());
        assert_eq!(record.fault, 10);
        assert_eq!(transaction.phase(), Phase::TerminalUnresolved);
        assert_eq!(transaction.stats().faults, 1);
        assert_eq!(transaction.begin(dispatch()), Err(Error::Busy));
        assert_eq!(transaction.terminal_unresolved_export(), Err(Error::Busy));
    }
}

#[test]
fn wrong_word_token_or_missing_audit_never_releases_the_barrier() {
    let mut transaction = Transaction::new();

    transaction.begin(dispatch()).unwrap();

    let mut wrong_word = receipt(true);

    wrong_word.word_lease += 1;

    assert_eq!(transaction.raw_success(wrong_word), Err(Error::Token));

    let mut wrong_token = receipt(true);

    wrong_token.token.serial += 1;

    assert_eq!(transaction.raw_success(wrong_token), Err(Error::Token));

    let unaudited = LabelAuditReceipt {
        audit_success: false,
        ..receipt(true)
    };

    assert_eq!(transaction.raw_success(unaudited), Err(Error::Input));
    assert_eq!(transaction.phase(), Phase::Dispatching);
    assert_eq!(transaction.pinned, Some(dispatch()));
    assert_eq!(transaction.stored_label, None);
}

#[test]
fn another_dispatch_cannot_replace_the_pending_word() {
    let mut transaction = Transaction::new();

    assert_eq!(transaction.component_ack_queued(token()), Err(Error::Token));

    transaction.begin(dispatch()).unwrap();

    let another = FrozenDispatch {
        token: PositionToken {
            serial: 20,
            ..token()
        },
        word_lease: 21,
    };

    assert_eq!(transaction.begin(another), Err(Error::Busy));
    assert_eq!(transaction.pinned, Some(dispatch()));
    assert_eq!(transaction.component_ack_queued(token()), Err(Error::Busy));

    transaction.raw_success(receipt(true)).unwrap();

    assert_eq!(
        transaction.component_ack_queued(another.token),
        Err(Error::Token)
    );
    assert_eq!(transaction.phase(), Phase::CommitQueued);
}
