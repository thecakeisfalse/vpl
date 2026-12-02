//! Standalone std-only child for solver transport regression tests.
use std::{io::{self, Read, Write}, process::{Command, Stdio}, thread, time::Duration};

fn main() {
    match std::env::args().nth(1).as_deref().expect("helper mode") {
        "blocked-input" | "sleep" => thread::sleep(Duration::from_secs(5)),
        "both-pipes" => {
            let err = thread::spawn(|| {
                let mut out = io::stderr().lock();
                out.write_all(&vec![b'y'; 200_000]).unwrap();
                out.flush().unwrap();
            });
            {
                let mut out = io::stdout().lock();
                out.write_all(&vec![b'x'; 200_000]).unwrap();
                out.flush().unwrap();
            }
            err.join().unwrap();
            io::stdin().read_to_end(&mut Vec::new()).unwrap();
        }
        mode @ ("descendants" | "leader-exits") => {
            // Inherit the parent's process group and all three pipe handles.
            let mut child = Command::new(std::env::current_exe().unwrap())
                .arg("sleep").stdin(Stdio::inherit()).stdout(Stdio::inherit())
                .stderr(Stdio::inherit()).spawn().unwrap();
            if mode == "descendants" { let _ = child.wait(); }
        }
        "error-exit" => { eprintln!("fixture solver failure"); std::process::exit(7); }
        mode => panic!("unknown helper mode: {mode}"),
    }
}
