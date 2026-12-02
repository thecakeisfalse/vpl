//! Unix process-group cleanup for the owned external solver child only.

/// Terminate the dedicated group created with CommandExt::process_group(0).
#[allow(unsafe_code)]
pub(super) fn terminate_owned_group(pid: i32) {
    assert!(
        pid > 0,
        "an owned solver child must have a positive POSIX PID"
    );
    unsafe extern "C" {
        fn kill(pid: std::ffi::c_int, signal: std::ffi::c_int) -> std::ffi::c_int;
    }
    // SAFETY: this PID came from the Child we spawned in a new process group;
    // negation addresses that group, not our caller's group. SIGKILL is 9 on
    // the Unix targets supported by R01. No pointer crosses this FFI boundary.
    // ESRCH after a normally exited solver is intentionally harmless.
    unsafe {
        let _ = kill(-pid, 9);
    }
}
