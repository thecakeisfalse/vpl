//! Generic pipe binding for the existing guarded learner. No target code, names,
//! examples, visibility partition or evaluation corpus is linked into this binary.

use super::{algebra, common, learner, seed_file, tree};
use std::{
    collections::BTreeMap,
    io::{self, BufRead, Write},
    time::Duration,
};

fn quote(s: &str) -> String {
    let mut v = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => v.push_str("\\\""),
            '\\' => v.push_str("\\\\"),
            '\n' => v.push_str("\\n"),
            '\r' => v.push_str("\\r"),
            '\t' => v.push_str("\\t"),
            c if c < ' ' => v.push_str(&format!("\\u{:04x}", c as u32)),
            c => v.push(c),
        }
    }
    v.push('"');
    v
}

pub(crate) fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    if args.get(1).map(String::as_str) == Some("predict") {
        predict();
        return;
    }
    assert!(
        args.len() == 5 || (args.len() == 7 && args[5] == "--seeds"),
        "learn ALPHABET ARM-BUDGET Z3 [--seeds FILE]"
    );
    assert_eq!(args[1], "learn");
    let a: usize = args[2].parse().unwrap();
    assert!(a > 0 && a <= 64);
    // Exactly the existing guarded main's admission/scheduling policy.
    let mut l = learner::Limits {
        workers: 2 * (0..a).fold(1usize, |n, _| n.saturating_mul(3)).min(729),
        rank: 63,
        live_workers: 9,
        prefer_retained: true,
        conditional: 2,
        transplant: false,
        ..Default::default()
    };
    let (arm, profile) = args[3].split_once('-').unwrap_or(("recovery", &args[3]));
    assert_eq!(arm, "recovery");
    l.hybrid = false;
    l.adaptive_acquisition = false;
    l.hybrid_trace = true;
    l.mq = profile.parse().expect("numeric MQ budget");
    assert!(
        (1..=1_000_000).contains(&l.mq),
        "MQ budget must be 1..=1000000"
    );
    l.word = 1024;
    l.height = 1024;
    l.symbols = l.mq.checked_mul(1024).unwrap();
    // The remaining minute of the 600-second case envelope covers process I/O.
    l.polls = 100_000_000;
    l.nodes = 10_000_000;
    l.wall = Duration::from_secs(540);
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let stdout = io::stdout();
    let mut output = stdout.lock();
    let initial_words = if args.len() == 7 {
        match seed_file::read(std::path::Path::new(&args[6]), l.polls, l.word) {
            Ok(words) => Some(words),
            Err(error) => {
                eprintln!("seed input error: {error}");
                std::process::exit(2)
            }
        }
    } else {
        None
    };
    let oracle = |w: &[usize]| {
        writeln!(output, "Q\t{w:?}").unwrap();
        output.flush().unwrap();
        let mut line = String::new();
        assert!(
            input.read_line(&mut line).unwrap() > 0,
            "oracle disconnected"
        );
        match line.as_str() {
            "0\n" => false,
            "1\n" => true,
            _ => panic!("invalid oracle Boolean"),
        }
    };
    let result = learner::learn_recovery(
        a,
        oracle,
        l,
        &args[4],
        false,
        initial_words.as_deref().unwrap_or(&[]),
    );
    let (mut o, seed_report) = (result.outcome, result.seeds.json());
    // Caller-owned cleanup uses only the already-paid actual-positive ledger.
    // No new raw query, H scoring, teacher example or implicit retry is here.
    let (acquisition, caller_bytes, report_ready) = if let Some(source) = o.acquisition.as_mut() {
        let mut cleanup = common::Fuel::new(4096);
        let error = source.continue_cleanup(&o.positives, &mut cleanup).err();
        // Two bounded reports, their combined string and transport scratch.
        // The lease remains charged until that combined string is flushed/dropped.
        let reservation = source
            .json_bound()
            .and_then(|bound| {
                bound
                    .checked_mul(6)
                    .and_then(|b| b.checked_add(8192))
                    .ok_or("caller_report_overflow".into())
            })
            .and_then(|bytes| source.reserve_caller(bytes).map(|_| bytes));
        match reservation {
            Err(e) => (
                format!(
                    r#"{{"caller_reservation_error":{},"cleanup_error":{},"cleanup_used":{}}}"#,
                    quote(&e),
                    error.as_ref().map(|e| quote(e)).unwrap_or("null".into()),
                    cleanup.used()
                ),
                0,
                false,
            ),
            Ok(bytes) => {
                let before = source
                    .json()
                    .unwrap_or_else(|e| format!(r#"{{"report_error":{}}}"#, quote(&e)));
                // The API performs at most one transition per invocation.
                // Separate grant1 calls avoid reissuing a residual grant as new work.
                let mut release_granted = 0u64;
                let mut release_used = 0u64;
                let mut released = Ok(false);
                for _ in 0..4 {
                    let mut one = common::Fuel::new(1);
                    release_granted += 1;
                    released = source.retire_report(&mut one);
                    release_used += one.used();
                    if !matches!(&released, Ok(false)) || one.used() == 0 {
                        break;
                    }
                }
                let ready = matches!(&released, Ok(true));
                let after = source
                    .json()
                    .unwrap_or_else(|e| format!(r#"{{"report_error":{}}}"#, quote(&e)));
                let value = format!(
                    r#"{{"before_release":{},"after_release":{},"cleanup_error":{},"release_result":{},"cleanup_grant":4096,"cleanup_used":{},"release_budget":4,"release_grant":{},"release_used":{},"caller_reserved":{}}}"#,
                    before,
                    after,
                    error.as_ref().map(|e| quote(e)).unwrap_or("null".into()),
                    match released {
                        Ok(x) => x.to_string(),
                        Err(e) => format!(r#"{{"error":{}}}"#, quote(&e)),
                    },
                    cleanup.used(),
                    release_granted,
                    release_used,
                    bytes
                );
                assert!(
                    before
                        .capacity()
                        .checked_add(after.capacity())
                        .and_then(|x| x.checked_add(value.capacity()))
                        .and_then(|x| x.checked_add(8192))
                        .is_some_and(|used| used <= bytes),
                    "caller report capacity bound"
                );
                (value, bytes, ready)
            }
        }
    } else {
        ("null".into(), 0, true)
    };
    let h = o.hyp.as_ref().map(|h| h.json()).unwrap_or("null".into());
    let slots=o.slot_summary.iter().enumerate().map(|(i,(roles,rank,stop))|
        format!(r#"{{"roles":{roles:?},"rank":{rank},"stop":{},"branch":{},"wm":{},"dimensions":{:?}}}"#,
            stop.as_ref().map(|s|quote(s)).unwrap_or("null".into()),o.slot_branches[i],o.slot_wm[i],o.slot_dimensions[i]))
        .collect::<Vec<_>>().join(",");
    let branches = o
        .branch_summary
        .iter()
        .map(|(d, s)| {
            format!(
                "[{d},{}]",
                s.as_ref().map(|s| quote(s)).unwrap_or("null".into())
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let hybrid = o.stats.hybrid.json();
    let s = o.stats;
    let ceilings = s
        .ceiling_events
        .iter()
        .map(|(q, b, d)| format!("[{q},{b},{d}]"))
        .collect::<Vec<_>>()
        .join(",");
    write!(output, "O\t").unwrap();
    writeln!(output,r#"{{"seed_report":{},"acquisition":{},"adaptive_init_error":{},"adaptive_cleanup_error":{},"hybrid":{},"hypothesis":{},"stop":{},"elapsed_us":{},"level":{},"mq":{},"symbols":{},"polls":{},"nodes":{},"solver_calls":{},"solver_us":{},"observations":{},"cache_hits":{},"generator":{},"fits":{},"refinements":{},"audits":{},"withdrawals":{},"phases":{},"peak_running":{},"kernel_examined":{},"kernel_rows":{},"guard_blocks":{},"guard_rows":{},"guard_checks":{},"guard_cache_hits":{},"guard_payload_bytes":{},"guard_preparation_us":{},"branch_mq":{:?},"branch_polls":{:?},"ceiling_events":[{}],"clauses":{},"slots":[{}],"branches":[{}],"sample_count":{},"positive_count":{}}}"#,
        seed_report,acquisition,s.adaptive_init_error.as_ref().map(|e|quote(e)).unwrap_or("null".into()),s.adaptive_cleanup_error.as_ref().map(|e|quote(e)).unwrap_or("null".into()),hybrid,h,quote(&o.stop),o.elapsed_us,o.level,s.mq,s.symbols,s.polls,o.nodes,o.solver.calls,o.solver.micros,
        s.observations,s.hits,s.generator,s.fits,s.refinements,s.audits,s.withdrawals,s.phases,s.peak_running,
        s.kernel_examined,s.kernel_rows,s.guard_blocks,s.guard_rows,s.guard_checks,s.guard_cache_hits,s.guard_payload_bytes,s.guard_preparation_us,
        s.branch_mq,s.branch_polls,ceilings,o.clauses.len(),slots,branches,o.raw.len(),o.positives.len()).unwrap();
    output.flush().unwrap();
    drop(acquisition);
    if caller_bytes > 0 {
        let source = o.acquisition.as_mut().unwrap();
        assert!(
            source
                .release_caller(caller_bytes, &mut common::Fuel::new(1))
                .expect("caller lease release")
        );
    }
    // Partial diagnostics have already been flushed. Exceptional abandonment
    // is explicit and cannot masquerade as ordinary completed retirement.
    assert!(
        report_ready,
        "acquisition report retirement incomplete; diagnostic output preserved"
    );
}

// A separate process mode, called only after all learning outputs are sealed.
// The simple integer wire format is generated from an already validated codec.
fn predict() {
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut line = String::new();
    input.read_line(&mut line).unwrap();
    let ints = line
        .split_whitespace()
        .map(|s| s.parse::<u64>().unwrap())
        .collect::<Vec<_>>();
    let mut it = ints.into_iter();
    let a = it.next().unwrap() as usize;
    let n = it.next().unwrap() as usize;
    let final_ = it.next().unwrap();
    let roles = (0..a).map(|_| it.next().unwrap() as u8).collect();
    let dims = (0..2 * (a + 1))
        .map(|_| it.next().unwrap() as usize)
        .collect();
    let mut rows = BTreeMap::new();
    for _ in 0..it.next().unwrap() {
        let k = it.next().unwrap();
        let s = it.next().unwrap() as usize;
        let a = it.next().unwrap() as usize;
        let b = it.next().unwrap() as usize;
        let op = match k {
            0 => tree::Op::E(s),
            1 => tree::Op::I(s, a),
            2 => tree::Op::D(a),
            3 => tree::Op::P(s, a, b),
            4 => tree::Op::K(s, a),
            5 => tree::Op::U(s),
            _ => panic!("bad op"),
        };
        let count = it.next().unwrap();
        assert!(
            rows.insert(op, (0..count).map(|_| it.next().unwrap()).collect())
                .is_none()
        );
    }
    assert!(it.next().is_none());
    let h = algebra::Hyp {
        n,
        roles,
        dims,
        rows,
        final_,
    };
    let stdout = io::stdout();
    let mut output = stdout.lock();
    loop {
        line.clear();
        if input.read_line(&mut line).unwrap() == 0 {
            break;
        }
        let word = line
            .split_whitespace()
            .map(|s| s.parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        writeln!(output, "{}", usize::from(h.accepts(&word))).unwrap();
    }
}
