//! Query/answer transport for the library's R01 learner.
#[cfg(unix)]
fn main() {
    vpl::run_pipe();
}
#[cfg(not(unix))]
fn main() {
    eprintln!("the external-solver learner currently requires a Unix host");
    std::process::exit(2);
}
