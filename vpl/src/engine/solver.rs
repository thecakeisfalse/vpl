use crate::engine::tree::Result;
use std::{
    io::{Read, Write},
    os::unix::process::CommandExt,
    process::{Command, Stdio},
    time::{Duration, Instant},
};
#[derive(Clone, Debug)]
pub struct Clause {
    pub order: usize,
    pub support: Vec<(usize, u8)>,
    pub basis: Vec<u64>,
    pub roots: Vec<usize>,
    pub components: Vec<(usize, usize)>,
}
impl Clause {
    pub fn excludes(&self, t: &[u8], d: usize) -> bool {
        self.order > d && self.support.iter().all(|&(a, r)| t[a] == r)
    }
}
#[derive(Default, Debug)]
pub struct Metrics {
    pub calls: usize,
    pub micros: u128,
}
fn invoke(z3: &str, script: &str, m: &mut Metrics) -> Result<String> {
    let mut command = Command::new(z3);
    command.args(["-in", "-smt2"]);
    communicate(command, script, Duration::from_secs(2), m)
}
fn communicate(
    mut command: Command,
    script: &str,
    timeout: Duration,
    m: &mut Metrics,
) -> Result<String> {
    let start = Instant::now();
    m.calls += 1;
    let result = (|| {
        let mut p = command
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("solver_spawn:{e}"))?;
        let pid = p.id() as i32;
        // A dedicated process group is created for this child. On both timeout
        // and normal leader exit, remove any descendants holding pipe handles.
        let kill_group = || super::process_group::terminate_owned_group(pid);
        let mut stdin = p.stdin.take().unwrap();
        let payload = script.as_bytes().to_vec();
        let writer = std::thread::spawn(move || stdin.write_all(&payload));
        let read_pipe = |pipe: Box<dyn Read + Send>| {
            std::thread::spawn(move || {
                let mut buf = vec![];
                pipe.take(1_048_577).read_to_end(&mut buf)?;
                if buf.len() > 1_048_576 {
                    return Err(std::io::Error::other("solver_output_limit"));
                }
                Ok::<_, std::io::Error>(buf)
            })
        };
        let stdout = read_pipe(Box::new(p.stdout.take().unwrap()));
        let stderr = read_pipe(Box::new(p.stderr.take().unwrap()));
        let status = loop {
            match p.try_wait() {
                Ok(Some(s)) => break Ok(s),
                Ok(None) => (),
                Err(e) => break Err(format!("solver_wait:{e}")),
            }
            if start.elapsed() >= timeout {
                break Err("solver_watchdog".into());
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        kill_group();
        let _ = p.wait();
        // Joining happens after process-group termination, so no surviving
        // solver descendant can keep these pipe operations blocked.
        let wrote = writer.join().map_err(|_| "solver_write_thread");
        let out = stdout.join().map_err(|_| "solver_output_thread");
        let err = stderr.join().map_err(|_| "solver_output_thread");
        let status = status?;
        let out = out?.map_err(|e| format!("solver_output:{e}"))?;
        let err = err?.map_err(|e| format!("solver_output:{e}"))?;
        if !status.success() {
            if status.code() == Some(1)
                && script.contains("(get-value")
                && out.split(|b| *b == b'\n').next() == Some(&b"unknown"[..])
            {
                return Err("solver_unknown".into());
            }
            return Err(format!("solver_exit:{}", String::from_utf8_lossy(&err)));
        }
        wrote?.map_err(|e| format!("solver_write:{e}"))?;
        String::from_utf8(out).map_err(|_| "solver_utf8".into())
    })();
    m.micros += start.elapsed().as_micros();
    result
}

fn clause_text(s: &[(usize, u8)]) -> String {
    if s.is_empty() {
        "false".into()
    } else {
        format!(
            "(or {})",
            s.iter()
                .map(|(a, r)| format!("(not (= r{a} {r}))"))
                .collect::<Vec<_>>()
                .join(" ")
        )
    }
}
pub fn solve(
    a: usize,
    bank: &crate::engine::guards::Database,
    d: usize,
    visited: &[Vec<u8>],
    z3: &str,
    m: &mut Metrics,
) -> Result<Option<Vec<u8>>> {
    if a == 0 {
        return Ok(if bank.excludes(&[], d, false) || !visited.is_empty() {
            None
        } else {
            Some(vec![])
        });
    }
    let mut s = bank.prefix();
    s += &bank.cap_text(d);
    for t in visited {
        s += &format!(
            "(assert {})\n",
            clause_text(
                &t.iter()
                    .enumerate()
                    .map(|(i, &r)| (i, r))
                    .collect::<Vec<_>>()
            )
        );
    }
    let status = invoke(z3, &format!("{s}(check-sat)\n"), m)?;
    match status.trim() {
        "unsat" => return Ok(None),
        "sat" => (),
        "unknown" => return Err("solver_unknown".into()),
        _ => return Err("solver_malformed_status".into()),
    }
    // A separate SAT invocation pays its full cost; no model request after UNSAT.
    let text = invoke(
        z3,
        &format!(
            "{s}(check-sat)\n(get-value ({}))\n",
            (0..a)
                .map(|i| format!("r{i}"))
                .collect::<Vec<_>>()
                .join(" ")
        ),
        m,
    )?;
    if text.lines().next() == Some("unknown") {
        return Err("solver_unknown".into());
    }
    parse_model(&text, a).map(Some)
}
pub fn parse_model(s: &str, a: usize) -> Result<Vec<u8>> {
    let flat = s.replace(['(', ')'], " ");
    let tok = flat.split_whitespace().collect::<Vec<_>>();
    if tok.len() != 1 + 2 * a || tok[0] != "sat" {
        return Err("solver_malformed_model".into());
    }
    let mut out = vec![None; a];
    for p in tok[1..].chunks(2) {
        let i = p[0]
            .strip_prefix('r')
            .ok_or("solver_bad_var")?
            .parse::<usize>()
            .map_err(|_| "solver_bad_var")?;
        let r = p[1].parse::<u8>().map_err(|_| "solver_bad_value")?;
        if i >= a || r > 2 || out[i].is_some() {
            return Err("solver_bad_model".into());
        }
        out[i] = Some(r);
    }
    out.into_iter()
        .map(|r| r.ok_or("solver_missing_value".into()))
        .collect()
}

#[cfg(test)]
mod tests;
