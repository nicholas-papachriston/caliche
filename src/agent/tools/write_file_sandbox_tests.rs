//! A write in the sandbox runs no command, also when directories are missing,
//! and makes a directory only where the write itself is allowed. The instance
//! here refuses every command, as the one for an old Linux kernel does, so the
//! tests need no such kernel.

use super::WriteFileTool;
use crate::agent::tools::{Tool, ToolPermit, ToolResult};
use async_trait::async_trait;
use caliche_sandbox::{
    ExecResult, NamedPolicy, SandboxBackend, SandboxBackendType, SandboxHandle, SandboxInstance,
    ToolPolicy, policy_to_config,
};
use serde_json::json;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tempfile::TempDir;

/// The checked file calls of a real instance, without commands.
#[derive(Debug)]
struct NoCommands(Box<dyn SandboxInstance>);

#[async_trait]
impl SandboxInstance for NoCommands {
    fn id(&self) -> &str {
        self.0.id()
    }

    async fn exec(
        &self,
        command: &[&str],
        _working_dir: Option<&str>,
        _env: Option<&HashMap<String, String>>,
        _timeout: Duration,
    ) -> anyhow::Result<ExecResult> {
        anyhow::bail!("no command runs here: {command:?}")
    }

    async fn read_file(&self, path: &str) -> anyhow::Result<Vec<u8>> {
        self.0.read_file(path).await
    }

    async fn write_file(&self, path: &str, content: &[u8]) -> anyhow::Result<()> {
        self.0.write_file(path, content).await
    }

    async fn is_alive(&self) -> bool {
        self.0.is_alive().await
    }

    async fn destroy(&self) -> anyhow::Result<()> {
        self.0.destroy().await
    }
}

/// `ws` is the workspace, with a repository and a link to its sibling
/// `outside`.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn layout() -> (TempDir, PathBuf) {
    let top = TempDir::new().expect("top");
    let base = top.path().canonicalize().expect("canonical");
    std::fs::create_dir_all(base.join("ws/.git")).expect("workspace");
    std::fs::create_dir(base.join("outside")).expect("outside");
    std::os::unix::fs::symlink(base.join("outside"), base.join("ws/link")).expect("link");
    (top, base)
}

#[expect(clippy::expect_used, reason = "test helper panics with context")]
async fn write(workspace: &Path, path: &str) -> ToolResult {
    let config = policy_to_config(
        NamedPolicy::WorkspaceWrite,
        workspace,
        None,
        SandboxBackendType::Noop,
    );
    let instance = caliche_sandbox::backends::noop::NoopBackend
        .create(&config, workspace)
        .await
        .expect("instance");
    let handle = SandboxHandle::new(Box::new(NoCommands(instance)), ToolPolicy::default());
    WriteFileTool
        .execute_sandboxed(
            json!({ "path": path, "content": "new" }),
            Some(&handle),
            &ToolPermit::for_tests(),
        )
        .await
}

/// Every path below `dir`, relative to it and sorted. No link is followed.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn tree(dir: &Path) -> Vec<String> {
    let mut found = Vec::new();
    let mut open = vec![dir.to_path_buf()];
    while let Some(next) = open.pop() {
        for entry in std::fs::read_dir(next).expect("read_dir") {
            let entry = entry.expect("entry");
            let path = entry.path();
            let name = path.strip_prefix(dir).expect("below dir");
            found.push(name.display().to_string());
            if entry.file_type().expect("file type").is_dir() {
                open.push(path);
            }
        }
    }
    found.sort();
    found
}

#[tokio::test]
async fn a_write_makes_missing_directories_without_a_command() {
    let (_top, base) = layout();
    let result = write(&base.join("ws"), "a/b/new.txt").await;
    assert_eq!((result.success, result.error), (true, None));
    assert_eq!(
        std::fs::read_to_string(base.join("ws/a/b/new.txt")).expect("new.txt"),
        "new"
    );
}

#[tokio::test]
async fn a_refused_write_makes_no_directory() {
    let (_top, base) = layout();
    let absolute = base.join("outside/a/new.txt").display().to_string();
    for (path, reason) in [
        (
            "../outside/a/new.txt",
            "outside sandbox writable directories",
        ),
        (&*absolute, "outside sandbox writable directories"),
        ("link/a/new.txt", "outside sandbox writable directories"),
        (".git/a/new.txt", "in the repository's .git directory"),
        ("b/.git/a/new.txt", "in the repository's .git directory"),
    ] {
        let result = write(&base.join("ws"), path).await;
        let error = result.error.unwrap_or_default();
        assert!(!result.success && error.contains(reason), "{path}: {error}");
    }
    assert_eq!(tree(&base), ["outside", "ws", "ws/.git", "ws/link"]);
}
