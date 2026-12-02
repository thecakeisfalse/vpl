use super::*;
use crate::acq_protocol::Fuel;

#[test]
fn capacity_never_grows_implicitly() {
    let mut m = SharedMemoryLedger::new(BYTE_CAP).unwrap();
    let base = m.stats().used;
    let mut p = PodBuffer::try_with_capacity(2, &mut m).unwrap();
    let cap = p.capacity();

    for x in 0..cap {
        p.try_push(x, &mut m).unwrap();
    }

    let before = m.stats();

    assert_eq!(p.try_push(99, &mut m), Err(Error::Capacity));
    assert_eq!(m.stats(), before);
    assert_eq!(p.capacity(), cap);
    assert_eq!(p.try_reserve_empty(20, &mut m), Err(Error::Busy));

    p.retire(&mut m).unwrap();
    assert_eq!(m.stats().used, base);
}

#[test]
fn shared_ledger_and_inline_h_reservation_compose() {
    let mut m = SharedMemoryLedger::new(BYTE_CAP).unwrap();
    let base = m.stats().used;

    m.charge(160).unwrap();
    m.charge(1024).unwrap();

    let mut a = PodBuffer::<u64>::try_with_capacity(3, &mut m).unwrap();
    let mut b = PodBuffer::<u8>::try_with_capacity(5, &mut m).unwrap();

    assert_eq!(
        m.stats().used,
        base + 1184 + a.charged_bytes() + b.charged_bytes()
    );

    let rest = m.stats.cap - m.stats.used;

    m.charge(rest).unwrap();
    assert_eq!((m.stats.cap - m.stats.used), 0);
    assert!(matches!(
        PodBuffer::<u64>::try_with_capacity(1, &mut m),
        Err(Error::Storage)
    ));
    assert_eq!(m.stats().used, BYTE_CAP);

    m.release(rest).unwrap();
    a.retire(&mut m).unwrap();
    b.retire(&mut m).unwrap();
    m.release(1184).unwrap();

    assert_eq!(m.stats().used, base);
    assert_eq!(m.stats().peak, BYTE_CAP);
}

#[test]
fn wrong_ledger_cannot_release_or_write_someone_elses_payload() {
    let mut a = SharedMemoryLedger::new(BYTE_CAP).unwrap();
    let mut b = SharedMemoryLedger::new(BYTE_CAP).unwrap();
    let mut p = PodBuffer::<u64>::try_with_capacity(1, &mut a).unwrap();

    b.charge(p.charged_bytes()).unwrap();

    let before = b.stats();

    assert_eq!(p.try_push(5, &mut b), Err(Error::Scope));
    assert_eq!(p.retire(&mut b), Err(Error::Scope));
    assert_eq!(b.stats(), before);

    p.try_push(5, &mut a).unwrap();
    p.retire(&mut a).unwrap();
}

#[test]
fn overflow_and_unsupported_element_fail_before_payload() {
    let mut m = SharedMemoryLedger::new(BYTE_CAP).unwrap();
    let before = m.stats();

    assert!(matches!(
        PodBuffer::<u64>::try_with_capacity(usize::MAX, &mut m),
        Err(Error::Arithmetic)
    ));
    assert!(matches!(
        PodBuffer::<()>::try_with_capacity(0, &mut m),
        Err(Error::ElementSize)
    ));
    assert!(matches!(
        PodBuffer::<[u8; 1025]>::try_with_capacity(1, &mut m),
        Err(Error::ElementSize)
    ));
    assert_eq!(m.stats(), before);
}

#[test]
fn controls_are_paid_separately_from_payload_fuel() {
    let mut m = SharedMemoryLedger::new(BYTE_CAP).unwrap();
    let fuel = Fuel::new(0);

    m.record_control_call().unwrap();
    m.record_control_call().unwrap();

    assert_eq!(m.stats().control_calls, 2);
    assert_eq!(m.stats().caller_control_work, 1024);
    assert_eq!(fuel.used(), 0);
}

#[test]
fn empty_payload_and_pod_clear_have_no_element_destructors() {
    let mut m = SharedMemoryLedger::new(BYTE_CAP).unwrap();
    let base = m.stats().used;
    let mut empty = PodBuffer::<usize>::try_with_capacity(0, &mut m).unwrap();

    assert_eq!(empty.try_push(0, &mut m), Err(Error::Capacity));

    empty.retire(&mut m).unwrap();

    let mut p = PodBuffer::<u64>::try_with_capacity(3, &mut m).unwrap();

    p.try_push(2, &mut m).unwrap();
    p.try_push(4, &mut m).unwrap();
    p.clear_pod();

    assert_eq!(p.len(), 0);
    assert!(p.charged_bytes() > 0);

    p.retire(&mut m).unwrap();
    assert_eq!(m.stats().used, base);
}

impl<T: Copy> PodBuffer<T> {
    fn try_with_capacity(capacity: usize, ledger: &mut SharedMemoryLedger) -> Result<Self, Error> {
        let mut result = Self::new();
        result.try_reserve_empty(capacity, ledger)?;
        Ok(result)
    }
}
