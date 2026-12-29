//! Runs the `wasmtime` program inside the native OS sandbox.
//!
//! The OS sandbox keeps the file limits, not the options of `wasmtime`: a
//! module reads the workspace and never writes to it. It writes to the
//! instance's private temp directory and to the configured roots that
//! [`Folders`] leaves writable. Without a native sandbox that confines files,
//! no module runs.

use crate::config::{
    NamedPolicy, SandboxBackendType, SandboxConfig, native_backend_for_platform, policy_to_config,
};
use crate::traits::{SandboxBackend, SandboxInstance};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Returned when no native sandbox can confine a module's file access.
pub(super) const NO_MODULE_SANDBOX: &str = "a WASM module needs a native OS sandbox that confines \
     file access (macOS Seatbelt, or Linux Landlock on kernel 6.10 or newer); \
     none is available here, so the module did not run";

/// The sandbox of one instance's modules.
pub(super) struct Guest {
    pub(super) program: PathBuf,
    pub(super) sandbox: Box<dyn SandboxInstance>,
}

/// The native backend of this system.
pub(super) async fn native_backend() -> Result<(SandboxBackendType, Arc<dyn SandboxBackend>)> {
    let kind = native_backend_for_platform(NamedPolicy::ReadOnly)
        .map_err(|_| anyhow::anyhow!(NO_MODULE_SANDBOX))?;
    let backend = confining_backend(&kind).await?;
    Ok((kind, backend))
}

/// The backend for `kind`, refused when it does not confine files.
async fn confining_backend(kind: &SandboxBackendType) -> Result<Arc<dyn SandboxBackend>> {
    let config = policy_to_config(NamedPolicy::ReadOnly, Path::new("/"), None, kind.clone());
    let backend = crate::create_backend(&config)
        .await
        .map_err(|err| anyhow::anyhow!("{NO_MODULE_SANDBOX}: {err}"))?;
    anyhow::ensure!(
        backend.capabilities().filesystem_isolation,
        NO_MODULE_SANDBOX
    );
    Ok(backend)
}

/// The native sandbox's config for a module: no writes but to
/// `folders.writable`, no network.
pub(super) fn config(
    kind: SandboxBackendType,
    workspace: &Path,
    program: &Path,
    folders: Folders,
) -> SandboxConfig {
    let mut config = policy_to_config(NamedPolicy::ReadOnly, workspace, None, kind);
    config.writable_roots = folders.writable;
    config.read_only_paths = folders.read_only;
    config.read_only_paths.push(program.to_path_buf());
    config
}

/// The directories a module gets beside the workspace, as real paths.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Folders {
    pub(super) writable: Vec<PathBuf>,
    pub(super) read_only: Vec<PathBuf>,
}

impl Folders {
    /// Sort the configured `roots`. One that overlaps the workspace in
    /// either direction, or holds git metadata, is read-only.
    pub(super) fn sort(workspace: &Path, roots: &[PathBuf], temp: Option<&Path>) -> Result<Self> {
        let workspace = real(workspace)?;
        let mut folders = Self::default();
        for root in roots {
            let root = real(root)?;
            if root.starts_with(&workspace)
                || workspace.starts_with(&root)
                || holds_git_metadata(&workspace, &root)
            {
                folders.read_only.push(root);
            } else {
                folders.writable.push(root);
            }
        }
        if let Some(temp) = temp {
            folders.writable.push(real(temp)?);
        }
        Ok(folders)
    }
}

fn real(path: &Path) -> Result<PathBuf> {
    path.canonicalize()
        .with_context(|| format!("canonicalize {}", path.display()))
}

/// Whether `root` lies in a git dir, holds one at any depth, or holds the
/// git dir of the workspace under another name. A root that cannot be
/// searched counts as one that does.
#[cfg(any(
    all(feature = "sandbox-linux", target_os = "linux"),
    all(feature = "sandbox-macos", target_os = "macos")
))]
fn holds_git_metadata(workspace: &Path, root: &Path) -> bool {
    let roots = [root.to_path_buf()];
    root.components().any(|part| {
        part.as_os_str()
            .to_str()
            .is_some_and(caliche_policy::is_git_dir_name)
    }) || crate::nested_git::refuse_git_outside(workspace, &roots).is_err()
        || crate::git_targets::index_targets(workspace)
            .and_then(|targets| {
                crate::git_targets::refuse_exposed_git_dirs(workspace, &targets, &roots)
            })
            .is_err()
}

/// No module runs here, so no root is ever writable.
#[cfg(not(any(
    all(feature = "sandbox-linux", target_os = "linux"),
    all(feature = "sandbox-macos", target_os = "macos")
)))]
fn holds_git_metadata(_workspace: &Path, _root: &Path) -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The job backend of Windows and a kernel without the needed Landlock
    /// report no file isolation, as this backend does.
    #[tokio::test]
    async fn a_backend_that_does_not_confine_files_runs_no_module() {
        let error = confining_backend(&SandboxBackendType::Noop)
            .await
            .err()
            .expect("the backend is refused");
        assert_eq!(
            error.to_string(),
            "a WASM module needs a native OS sandbox that confines file access \
             (macOS Seatbelt, or Linux Landlock on kernel 6.10 or newer); \
             none is available here, so the module did not run"
        );
    }

    /// The sandbox of Windows does not confine files.
    #[cfg(windows)]
    #[tokio::test]
    async fn no_module_runs_on_windows() {
        let dir = tempfile::tempdir().expect("dir");
        std::fs::write(dir.path().join("guest.wasm"), b"\0asm\x01\0\0\0").expect("module");
        let policy = NamedPolicy::WorkspaceWrite;
        let kind = SandboxBackendType::WasmWasmtime {
            policy,
            modules: std::collections::HashMap::new(),
        };
        let config = policy_to_config(policy, dir.path(), None, kind);
        let backend = crate::create_backend(&config).await.expect("backend");
        let sandbox = backend.create(&config, dir.path()).await.expect("instance");
        let error = sandbox
            .exec(
                &["guest.wasm"],
                None,
                None,
                std::time::Duration::from_secs(20),
            )
            .await
            .expect_err("no module runs");
        assert!(error.to_string().starts_with(NO_MODULE_SANDBOX), "{error}");
    }
}
