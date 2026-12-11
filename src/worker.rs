use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;
use serde_json::Value;

use crate::protocol::{WorkerCommand, WorkerEvent};

#[derive(Serialize)]
struct WireRequest<'a> {
    id: u64,
    #[serde(flatten)]
    cmd: WorkerCommand<'a>,
}

pub struct WorkerClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    next_id: u64,
}

fn find_python_executable() -> PathBuf {
    if let Ok(custom) = std::env::var("ANYVISION_PYTHON") {
        let p = PathBuf::from(custom);
        if p.exists() {
            return p;
        }
    }

    // 1. Local .venv in current working directory
    let cwd_venv = PathBuf::from(".venv/bin/python");
    if cwd_venv.exists() {
        return cwd_venv;
    }

    // 2. .venv next to the Cargo workspace (e.g. target/debug/anyvision -> ../../.venv/bin/python)
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let candidate = ancestor.join(".venv/bin/python");
            if candidate.exists() {
                return candidate;
            }
        }
    }

    // 3. Dedicated ~/.anyvision/venv
    if let Some(home) = dirs::home_dir() {
        let home_venv = home.join(".anyvision/venv/bin/python");
        if home_venv.exists() {
            return home_venv;
        }
    }

    PathBuf::from("python3")
}

impl WorkerClient {
    pub fn spawn() -> Result<Self> {
        let python = find_python_executable();
        let mut cmd = Command::new(&python);
        cmd.args(["-u", "-m", "anyvision_core.worker"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "Failed to spawn Python ML worker using '{}'. Make sure anyvision-core is installed.",
                python.display()
            )
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("Failed to open worker stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow!("Failed to open worker stdout"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| anyhow!("Failed to open worker stderr"))?;

        // Drain worker stderr continuously so the 64KB OS pipe buffer never deadlocks.
        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(30)));
        let tail_ref = Arc::clone(&stderr_tail);
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                if let Ok(mut q) = tail_ref.lock() {
                    if q.len() >= 30 {
                        q.pop_front();
                    }
                    q.push_back(line);
                }
            }
        });

        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            stderr_tail,
            next_id: 1,
        })
    }

    pub fn call<F>(&mut self, cmd: WorkerCommand<'_>, mut on_progress: F) -> Result<Value>
    where
        F: FnMut(&str, &str),
    {
        let id = self.next_id;
        self.next_id += 1;

        let wire = WireRequest { id, cmd };
        let line = serde_json::to_string(&wire)?;
        writeln!(self.stdin, "{line}")?;
        self.stdin.flush()?;

        let mut buf = String::new();
        loop {
            buf.clear();
            let n = self.stdout.read_line(&mut buf)?;
            if n == 0 {
                let tail = self
                    .stderr_tail
                    .lock()
                    .map(|q| q.iter().cloned().collect::<Vec<_>>().join("\n"))
                    .unwrap_or_default();
                if tail.is_empty() {
                    bail!("Python ML worker exited unexpectedly.");
                } else {
                    bail!("Python ML worker exited unexpectedly:\n{tail}");
                }
            }
            let trimmed = buf.trim();
            if trimmed.is_empty() {
                continue;
            }

            let event: WorkerEvent = serde_json::from_str(trimmed).with_context(|| {
                format!("Invalid JSON event from worker: {trimmed}")
            })?;

            match event {
                WorkerEvent::Progress {
                    id: ev_id,
                    stage,
                    message,
                } if ev_id == id => {
                    on_progress(&stage, &message);
                }
                WorkerEvent::Ok { id: ev_id, data } if ev_id == id => {
                    return Ok(data);
                }
                WorkerEvent::Error { id: ev_id, error } if ev_id == id => {
                    bail!("{error}");
                }
                _ => {}
            }
        }
    }

    pub fn shutdown(&mut self) {
        let _ = self.call(WorkerCommand::Shutdown, |_, _| {});
        let _ = self.child.wait();
    }
}

impl Drop for WorkerClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
