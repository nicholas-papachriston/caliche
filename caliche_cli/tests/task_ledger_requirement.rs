//! `caliche --server` under `CALICHE_ENV=production` refuses to start when
//! its task ledger cannot open; the opt-out, other profiles and other modes
//! run without it.
//!
//! The binary runs in a temp HOME with a cleared environment, where
//! `~/.caliche/tasks.db` is a directory, so the ledger cannot open.

#![cfg(unix)]

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;
use tempfile::TempDir;
use tokio::process::{Child, Command};

const WAIT: Duration = Duration::from_secs(60);

struct Home {
    dir: TempDir,
}

impl Home {
    /// A home whose ledger cannot open: `tasks.db` is a directory.
    fn with_broken_ledger() -> anyhow::Result<Self> {
        let dir = tempfile::tempdir()?;
        std::fs::create_dir(dir.path().join("workspace"))?;
        std::fs::create_dir_all(dir.path().join(".caliche").join("tasks.db"))?;
        Ok(Self { dir })
    }

    fn ledger_dir(&self) -> PathBuf {
        self.dir.path().join(".caliche")
    }

    fn log(&self) -> String {
        std::fs::read_to_string(self.dir.path().join("cli.log")).unwrap_or_default()
    }

    /// The CLI binary with only this home and `envs` in its environment.
    fn cli(&self, envs: &[(&str, &str)]) -> anyhow::Result<Command> {
        let mut command = Command::from(caliche::policy::program_command(env!(
            "CARGO_BIN_EXE_caliche"
        )));
        command
            .current_dir(self.dir.path().join("workspace"))
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", self.dir.path())
            .env("AGENT_PROVIDER", "ollama")
            .env("OLLAMA_MODEL", "fake-model")
            .env("OLLAMA_BASE_URL", "http://127.0.0.1:9/v1")
            .envs(envs.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(self.dir.path().join("cli.log"))?)
            .kill_on_drop(true);
        Ok(command)
    }

    fn spawn_server(&self, port: u16, envs: &[(&str, &str)]) -> anyhow::Result<Child> {
        Ok(self
            .cli(envs)?
            .args(["--server", "--port"])
            .arg(port.to_string())
            .spawn()?)
    }
}

/// The production profile without the JWT settings, which these tests do
/// not exercise.
const PRODUCTION: [(&str, &str); 2] = [
    ("CALICHE_ENV", "production"),
    ("CALICHE_ALLOW_INSECURE_PRODUCTION", "1"),
];

fn free_port() -> anyhow::Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?
        .local_addr()?
        .port())
}

async fn wait_until_listening(port: u16, server: &mut Child, home: &Home) -> anyhow::Result<()> {
    let deadline = tokio::time::Instant::now() + WAIT;
    while tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .is_err()
    {
        if let Some(status) = server.try_wait()? {
            anyhow::bail!("server exited with {status}\n{}", home.log());
        }
        anyhow::ensure!(
            tokio::time::Instant::now() < deadline,
            "port {port} not listening\n{}",
            home.log()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    Ok(())
}

/// SIGTERM the server and return its exit code.
async fn stop(mut server: Child) -> anyhow::Result<Option<i32>> {
    let pid = server
        .id()
        .ok_or_else(|| anyhow::anyhow!("server already exited"))?;
    let status = Command::from(caliche::policy::program_command("kill"))
        .arg("-TERM")
        .arg(pid.to_string())
        .status()
        .await?;
    anyhow::ensure!(status.success(), "kill -TERM {pid} failed");
    Ok(tokio::time::timeout(WAIT, server.wait()).await??.code())
}

#[tokio::test(flavor = "multi_thread")]
async fn production_server_refuses_to_start_without_a_ledger() -> anyhow::Result<()> {
    let home = Home::with_broken_ledger()?;
    let mut server = home.spawn_server(free_port()?, &PRODUCTION)?;
    let status = tokio::time::timeout(WAIT, server.wait()).await??;
    assert_eq!(status.code(), Some(1), "{}", home.log());

    let log = home.log();
    let prefix = format!(
        "Error: CALICHE_ENV=production requires a task ledger, and it cannot open in {}: ",
        home.ledger_dir().display()
    );
    let suffix = "; make the directory writable, set HOME, or set \
                  CALICHE_ALLOW_NO_TASK_LEDGER=1 to run without one";
    let line = log
        .lines()
        .find(|line| line.starts_with(&prefix))
        .unwrap_or_else(|| panic!("no refusal in the log\n{log}"));
    assert!(line.ends_with(suffix), "{line}");
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn production_server_opt_out_starts_without_a_ledger() -> anyhow::Result<()> {
    let home = Home::with_broken_ledger()?;
    let port = free_port()?;
    let mut envs = PRODUCTION.to_vec();
    envs.push(("CALICHE_ALLOW_NO_TASK_LEDGER", "1"));
    let mut server = home.spawn_server(port, &envs)?;
    wait_until_listening(port, &mut server, &home).await?;
    assert_eq!(stop(server).await?, Some(0), "{}", home.log());
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn development_server_starts_without_a_ledger() -> anyhow::Result<()> {
    let home = Home::with_broken_ledger()?;
    let port = free_port()?;
    let mut server = home.spawn_server(port, &[])?;
    wait_until_listening(port, &mut server, &home).await?;
    assert_eq!(stop(server).await?, Some(0), "{}", home.log());
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn production_one_shot_command_runs_without_a_ledger() -> anyhow::Result<()> {
    let home = Home::with_broken_ledger()?;
    let status = home
        .cli(&PRODUCTION)?
        .args(["session", "list"])
        .status()
        .await?;
    assert_eq!(status.code(), Some(0), "{}", home.log());
    Ok(())
}
