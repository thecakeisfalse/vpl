use super::*;
use std::{path::PathBuf, sync::OnceLock};

fn helper(mode: &str) -> Command {
    static BINARY: OnceLock<PathBuf> = OnceLock::new();
    let binary = BINARY.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let base = root.join(".test-tmp");
        std::fs::create_dir_all(&base).unwrap();
        // create_dir is atomic; parallel cargo test processes cannot share a binary.
        let mut attempt = 0;
        let dir = loop {
            let dir = base.join(format!("solver-process-{}-{attempt}", std::process::id()));
            match std::fs::create_dir(&dir) {
                Ok(()) => break dir,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => attempt += 1,
                Err(e) => panic!("helper directory: {e}"),
            }
        };
        let out = dir.join("solver-process");
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let result = Command::new(rustc)
            .arg("--edition=2021")
            .arg("-O")
            .arg(root.join("tests/support/solver_process.rs"))
            .arg("-o")
            .arg(&out)
            .output()
            .expect("rustc from the required Rust toolchain");
        assert!(
            result.status.success(),
            "helper compilation: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        out
    });
    let mut command = Command::new(binary);
    command.arg(mode);
    command
}

#[test]
fn watchdog_covers_blocked_input() {
    let command = helper("blocked-input"); // compile before timing the watchdog
    let mut m = Metrics::default();
    let start = Instant::now();
    let e = communicate(
        command,
        &"x".repeat(2_000_000),
        Duration::from_millis(100),
        &mut m,
    )
    .unwrap_err();
    assert_eq!(e, "solver_watchdog");
    assert!(start.elapsed() < Duration::from_secs(2));
    assert_eq!(m.calls, 1);
}

#[test]
fn both_output_pipes_are_drained_while_child_runs() {
    let out = communicate(
        helper("both-pipes"),
        "input",
        Duration::from_secs(1),
        &mut Metrics::default(),
    )
    .unwrap();
    assert_eq!(out.as_bytes(), vec![b'x'; 200_000]);
}

#[test]
fn descendants_cannot_keep_pipe_readers_alive() {
    let command = helper("descendants");
    let start = Instant::now();
    let e = communicate(
        command,
        "",
        Duration::from_millis(100),
        &mut Metrics::default(),
    )
    .unwrap_err();
    assert_eq!(e, "solver_watchdog");
    assert!(start.elapsed() < Duration::from_secs(2));
}

#[test]
fn normal_leader_exit_also_closes_descendant_pipes() {
    let command = helper("leader-exits");
    let start = Instant::now();
    assert_eq!(
        communicate(command, "", Duration::from_secs(1), &mut Metrics::default()).unwrap(),
        ""
    );
    assert!(start.elapsed() < Duration::from_secs(2));
}

#[test]
fn unsuccessful_solver_exit_stays_an_error() {
    let e = communicate(
        helper("error-exit"),
        "",
        Duration::from_secs(1),
        &mut Metrics::default(),
    )
    .unwrap_err();
    assert!(e.starts_with("solver_exit:"), "{e}");
    assert!(e.contains("fixture solver failure"), "{e}");
}
