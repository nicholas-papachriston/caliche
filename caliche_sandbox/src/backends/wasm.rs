//! Wasmtime/WASI sandbox backend.
//!
//! This backend executes `.wasm` binaries via the `wasmtime` program, inside the
//! native OS sandbox (see [`guest`]), and applies filesystem policy checks from
//! `SandboxConfig` for read/write tool operations.

mod guest;

use crate::config::{SandboxBackendType, SandboxConfig};
use crate::traits::{
    ExecResult, ExecTimeout, SandboxBackend, SandboxCapabilities, SandboxInstance,
};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use std::collections::{BTreeSet, HashMap};
use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::OnceCell;

const WASMTIME_FILE: &str = if cfg!(windows) {
    "wasmtime.exe"
} else {
    "wasmtime"
};

/// The `wasmtime` CLI from the agent's own `PATH`, never from a `PATH` passed
/// to `exec`. Relative entries and binaries inside the workspace are skipped,
/// so code in the workspace cannot replace the runtime.
fn resolve_wasmtime(path_var: &OsStr, workspace: &Path) -> Result<PathBuf> {
    let workspace = workspace
        .canonicalize()
        .unwrap_or_else(|_| workspace.to_path_buf());
    std::env::split_paths(path_var)
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join(WASMTIME_FILE))
        .filter(|candidate| candidate.is_file())
        .map(|candidate| candidate.canonicalize().unwrap_or(candidate))
        .find(|resolved| !resolved.starts_with(&workspace))
        .context("wasmtime is not installed outside the workspace")
}

/// Refuse a binary that is not a valid core module. Every proposal is
/// allowed here: `wasmtime` itself decides which ones it runs, and it also
/// checks the text format. Only a regular file is read: a pipe could block.
fn validate_module(path: &Path) -> Result<()> {
    anyhow::ensure!(
        path.is_file(),
        "WASM module is not a regular file: {}",
        path.display()
    );
    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    if !bytes.starts_with(b"\0asm") {
        return Ok(());
    }
    anyhow::ensure!(
        wasmparser::Parser::is_core_wasm(&bytes),
        "Invalid WASM module '{}': not a core module",
        path.display()
    );
    wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
        .validate_all(&bytes)
        .map_err(|err| anyhow::anyhow!("Invalid WASM module '{}': {err}", path.display()))?;
    Ok(())
}

/// [`validate_module`] within `timeout`; returns the time that is left.
async fn check_module(path: &Path, timeout: Duration) -> Result<Duration> {
    let started = Instant::now();
    let path = path.to_path_buf();
    let check = tokio::task::spawn_blocking(move || validate_module(&path));
    match tokio::time::timeout(timeout, check).await {
        Ok(checked) => checked.context("spawn_blocking join")??,
        Err(_) => return Err(ended_in_check(timeout)),
    }
    time_left(timeout, started.elapsed())
}

/// The time that is left after `elapsed`. A check that is done can still have
/// used up all of it.
fn time_left(timeout: Duration, elapsed: Duration) -> Result<Duration> {
    match timeout.saturating_sub(elapsed) {
        Duration::ZERO => Err(ended_in_check(timeout)),
        left => Ok(left),
    }
}

fn ended_in_check(timeout: Duration) -> anyhow::Error {
    ExecTimeout {
        timeout,
        stdout: String::new(),
        stderr: String::new(),
        stdout_truncated: false,
        stderr_truncated: false,
    }
    .into()
}

/// Name the caller's `timeout` in a timeout of the time that was left.
fn with_full_timeout(error: anyhow::Error, timeout: Duration) -> anyhow::Error {
    match error.downcast::<ExecTimeout>() {
        Ok(ended) => ExecTimeout { timeout, ..ended }.into(),
        Err(error) => error,
    }
}

pub struct WasmtimeBackend {
    /// Where `wasmtime` is looked up; the agent's own `PATH` when `None`.
    search_path: Option<OsString>,
}

impl std::fmt::Debug for WasmtimeBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmtimeBackend").finish_non_exhaustive()
    }
}

impl WasmtimeBackend {
    pub fn new() -> Result<Self> {
        Ok(Self { search_path: None })
    }
}

#[async_trait]
impl SandboxBackend for WasmtimeBackend {
    fn capabilities(&self) -> SandboxCapabilities {
        SandboxCapabilities {
            exec: true,
            filesystem_isolation: true,
            tcp_isolation: false,
            resource_limits: false,
            host_mounts: false,
            pooling: false,
            backend_name: "wasm_wasmtime",
        }
    }

    async fn create(
        &self,
        config: &SandboxConfig,
        workspace: &Path,
    ) -> Result<Box<dyn SandboxInstance>> {
        crate::config::validate_sandbox_config(config)?;
        let modules = match &config.backend {
            SandboxBackendType::WasmWasmtime { modules, .. } => modules.clone(),
            _ => HashMap::new(),
        };
        let wants_temp = config.tmp_write
            || config
                .writable_roots
                .iter()
                .any(|root| crate::config::covers_shared_temp(root));
        let private_temp = if wants_temp {
            Some(
                tempfile::TempDir::with_prefix("caliche-")
                    .context("create a private temp directory")?,
            )
        } else {
            None
        };
        Ok(Box::new(WasmtimeSandboxInstance {
            id: uuid::Uuid::now_v7().to_string(),
            config: config.clone(),
            guest: OnceCell::new(),
            search_path: self.search_path.clone(),
            private_temp,
            workspace: normalize_path(workspace),
            modules,
            alive: AtomicBool::new(true),
        }))
    }
}

struct WasmtimeSandboxInstance {
    id: String,
    config: SandboxConfig,
    /// The sandbox of the modules, made for the first one. Declared before
    /// `private_temp` so that it drops first.
    guest: OnceCell<guest::Guest>,
    search_path: Option<OsString>,
    /// The instance's own temp dir, in place of the shared `/tmp` that
    /// other programs and sessions use; removed when the instance drops.
    private_temp: Option<tempfile::TempDir>,
    workspace: PathBuf,
    modules: HashMap<String, PathBuf>,
    alive: AtomicBool,
}

impl std::fmt::Debug for WasmtimeSandboxInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmtimeSandboxInstance")
            .field("id", &self.id)
            .field("workspace", &self.workspace)
            .finish_non_exhaustive()
    }
}

impl WasmtimeSandboxInstance {
    fn is_full_access(&self) -> bool {
        self.config.policy_name.as_deref() == Some("danger-full-access")
    }

    fn writable_roots(&self) -> Vec<PathBuf> {
        let mut roots: Vec<PathBuf> = self
            .config
            .writable_roots
            .iter()
            .filter(|root| !crate::config::covers_shared_temp(root))
            .map(|root| normalize_path(root))
            .collect();
        if let Some(temp) = &self.private_temp {
            roots.push(normalize_path(temp.path()));
        }
        roots
    }

    fn readable_roots(&self) -> Vec<PathBuf> {
        let mut roots = vec![self.workspace.clone()];
        roots.extend(self.writable_roots());
        roots
    }

    fn validate_readable(&self, path: &Path) -> Result<()> {
        if self.is_full_access() {
            return Ok(());
        }

        if self
            .readable_roots()
            .iter()
            .any(|root| path_is_within(path, root))
        {
            return Ok(());
        }

        bail!(
            "WASM sandbox denies read access outside allowed roots: {}",
            path.display()
        );
    }

    fn resolve_user_path(&self, raw_path: &str) -> PathBuf {
        let path = Path::new(raw_path);
        if path.is_absolute() {
            normalize_path(path)
        } else {
            normalize_path(self.workspace.join(path))
        }
    }

    fn resolve_module_from_command(&self, command: &[&str]) -> Result<(PathBuf, Vec<String>)> {
        let Some(module_key) = command.first() else {
            bail!("WASM sandbox exec requires module key or .wasm path as command[0]");
        };

        let module_path = if Self::looks_like_module_path(module_key) {
            self.resolve_user_path(module_key)
        } else if let Some(mapped) = self.modules.get(*module_key) {
            self.resolve_user_path(mapped.to_string_lossy().as_ref())
        } else {
            bail!(
                "WASM sandbox requires a .wasm module path or a configured module alias; got '{}'",
                module_key
            );
        };

        self.validate_readable(&module_path)?;
        if !module_path.exists() {
            bail!("WASM module not found: {}", module_path.display());
        }

        let module_args = command
            .get(1..)
            .unwrap_or(&[])
            .iter()
            .map(|arg| (*arg).to_string())
            .collect::<Vec<_>>();
        Ok((module_path, module_args))
    }

    fn looks_like_module_path(raw: &str) -> bool {
        raw.ends_with(".wasm")
            || raw.contains('/')
            || raw.starts_with('.')
            || Path::new(raw).is_absolute()
    }

    fn wasmtime_program(&self) -> Result<PathBuf> {
        let path_var = self
            .search_path
            .clone()
            .or_else(|| std::env::var_os("PATH"))
            .unwrap_or_default();
        resolve_wasmtime(&path_var, &self.workspace)
    }

    /// The native sandbox for this instance's modules. What a module may
    /// write is fixed here, when the first one starts.
    async fn confine(&self) -> Result<guest::Guest> {
        let (kind, backend) = guest::native_backend().await?;
        let program = self.wasmtime_program()?;
        let workspace = self.workspace.clone();
        let roots: Vec<PathBuf> = self
            .config
            .writable_roots
            .iter()
            .filter(|root| !crate::config::covers_shared_temp(root))
            .cloned()
            .collect();
        let temp = self
            .private_temp
            .as_ref()
            .map(|dir| dir.path().to_path_buf());
        let folders = tokio::task::spawn_blocking(move || {
            guest::Folders::sort(&workspace, &roots, temp.as_deref())
        })
        .await
        .context("spawn_blocking join")??;
        let config = guest::config(kind, &self.workspace, &program, folders);
        let sandbox = backend.create(&config, &self.workspace).await?;
        Ok(guest::Guest { program, sandbox })
    }

    /// Run a module without the native sandbox, for `danger-full-access`.
    async fn run_unconfined(
        &self,
        module: PathBuf,
        args: Vec<String>,
        cwd: PathBuf,
        env: HashMap<String, String>,
        timeout: Duration,
    ) -> Result<ExecResult> {
        let mut cmd = caliche_policy::program_command(self.wasmtime_program()?);
        cmd.arg("run");
        for preopen in self.preopened_dirs() {
            cmd.arg("--dir").arg(preopen);
        }
        cmd.arg(module);
        cmd.args(args);
        cmd.current_dir(cwd);
        cmd.env_clear();
        cmd.envs(env);
        cmd.stdin(std::process::Stdio::null());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());

        tokio::task::spawn_blocking(move || {
            let started = Instant::now();
            let child = cmd.spawn().context("failed to execute wasmtime process")?;
            // A WASI guest cannot spawn processes, so killing wasmtime is enough.
            super::child_output::collect(child, started, timeout, |_| {})
        })
        .await
        .context("spawn_blocking join")?
    }

    fn preopened_dirs(&self) -> Vec<PathBuf> {
        let mut seen = BTreeSet::new();
        seen.insert(self.workspace.clone());
        for root in self.readable_roots() {
            seen.insert(root);
        }
        seen.into_iter().collect::<Vec<_>>()
    }
}

#[async_trait]
impl SandboxInstance for WasmtimeSandboxInstance {
    fn id(&self) -> &str {
        &self.id
    }

    async fn exec(
        &self,
        command: &[&str],
        working_dir: Option<&str>,
        env: Option<&HashMap<String, String>>,
        timeout: Duration,
    ) -> Result<ExecResult> {
        if !self.alive.load(Ordering::Relaxed) {
            bail!("WASM sandbox instance '{}' is destroyed", self.id);
        }

        let (module_path, module_args) = self.resolve_module_from_command(command)?;
        let left = check_module(&module_path, timeout).await?;

        let cwd = working_dir
            .map(|wd| self.resolve_user_path(wd))
            .unwrap_or_else(|| self.workspace.clone());
        self.validate_readable(&cwd)?;

        let mut merged_env = self.config.env_vars.clone();
        if let Some(runtime_env) = env {
            merged_env.extend(runtime_env.clone());
        }
        if let Some(temp) = &self.private_temp {
            merged_env.insert("TMPDIR".to_string(), temp.path().display().to_string());
        }

        if self.is_full_access() {
            return self
                .run_unconfined(module_path, module_args, cwd, merged_env, left)
                .await
                .map_err(|error| with_full_timeout(error, timeout));
        }
        // Made once per instance and, as for a command, outside the time limit.
        let guest = self.guest.get_or_try_init(|| self.confine()).await?;
        let program = guest.program.to_string_lossy().into_owned();
        // The compile cache lies in the home directory, which no module gets.
        let mut argv = vec![program, "run".into(), "-C".into(), "cache=n".into()];
        for dir in self.preopened_dirs() {
            argv.extend(["--dir".into(), dir.to_string_lossy().into_owned()]);
        }
        argv.push(module_path.to_string_lossy().into_owned());
        argv.extend(module_args);
        let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
        guest
            .sandbox
            .exec(&argv, Some(&cwd.to_string_lossy()), Some(&merged_env), left)
            .await
            .map_err(|error| with_full_timeout(error, timeout))
    }

    async fn read_file(&self, path: &str) -> Result<Vec<u8>> {
        if !self.alive.load(Ordering::Relaxed) {
            bail!("WASM sandbox instance '{}' is destroyed", self.id);
        }
        let resolved = self.resolve_user_path(path);
        self.validate_readable(&resolved)?;
        let canonical = std::fs::canonicalize(&resolved)
            .with_context(|| format!("failed to read {}", resolved.display()))?;
        self.validate_readable(&canonical)?;
        read_canonical_no_link(&canonical)
            .with_context(|| format!("failed to read {}", resolved.display()))
    }

    async fn write_file(&self, path: &str, content: &[u8]) -> Result<()> {
        if !self.alive.load(Ordering::Relaxed) {
            bail!("WASM sandbox instance '{}' is destroyed", self.id);
        }
        if !self.is_full_access() {
            let mut config = self.config.clone();
            config.writable_roots = self.writable_roots();
            let (workspace, path) = (self.workspace.clone(), path.to_string());
            let content = content.to_vec();
            return tokio::task::spawn_blocking(move || {
                crate::paths::write_validated_file(&workspace, &config, &path, &content)
            })
            .await
            .context("spawn_blocking join")?;
        }
        let resolved = self.resolve_user_path(path);
        let (Some(parent), Some(name)) = (resolved.parent(), resolved.file_name()) else {
            bail!("failed to write {}: no file name", resolved.display());
        };
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create parent {}", parent.display()))?;
        let canonical = std::fs::canonicalize(parent)
            .with_context(|| format!("failed to write {}", resolved.display()))?
            .join(name);
        write_canonical_no_link(&canonical, content)
            .with_context(|| format!("failed to write {}", resolved.display()))?;
        Ok(())
    }

    async fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }

    async fn destroy(&self) -> Result<()> {
        self.alive.store(false, Ordering::Relaxed);
        Ok(())
    }
}

/// Read the canonical file `path`, opening every component from the file
/// system root without following a link, so a link swapped in after the
/// path was validated is refused.
fn read_canonical_no_link(path: &Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let root = path.ancestors().last().unwrap_or(path);
    let mut bytes = Vec::new();
    crate::paths::open_file_beneath(root, path)?.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Write `content` to `path`, whose parent is canonical, opening every
/// component from the file system root without following a link, so a link
/// swapped in after the path was validated is refused.
fn write_canonical_no_link(path: &Path, content: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let root = path.ancestors().last().unwrap_or(path);
    crate::paths::create_file_beneath(root, path)?.write_all(content)
}

fn path_is_within(path: &Path, root: &Path) -> bool {
    if let Ok(real_root) = std::fs::canonicalize(root) {
        let real_path = if path.exists() {
            std::fs::canonicalize(path).ok()
        } else {
            path.parent()
                .and_then(|parent| std::fs::canonicalize(parent).ok())
                .and_then(|real_parent| path.file_name().map(|name| real_parent.join(name)))
        };
        if let Some(real_path) = real_path {
            return real_path == real_root || real_path.strip_prefix(&real_root).is_ok();
        }
    }

    let normalized_path = normalize_path(path);
    let normalized_root = normalize_path(root);
    normalized_path == normalized_root || normalized_path.strip_prefix(&normalized_root).is_ok()
}

fn normalize_path<P: AsRef<Path>>(path: P) -> PathBuf {
    let p = path.as_ref();
    let is_absolute = p.is_absolute();
    let mut normalized = if is_absolute {
        PathBuf::from("/")
    } else {
        PathBuf::new()
    };
    for component in p.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if normalized == Path::new("/") {
                    continue;
                }
                let _ = normalized.pop();
            }
            Component::RootDir => {
                normalized = PathBuf::from("/");
            }
            Component::Normal(part) => normalized.push(part),
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
        }
    }
    normalized
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod guest_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn touch(path: &Path) {
        std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        std::fs::write(path, "").expect("write");
    }

    #[test]
    fn resolve_wasmtime_skips_the_workspace_and_relative_entries() {
        let workspace = tempfile::tempdir().expect("workspace");
        let system = tempfile::tempdir().expect("system");
        let inside = workspace.path().join("bin");
        touch(&inside.join(WASMTIME_FILE));
        touch(&system.path().join(WASMTIME_FILE));
        let path_var =
            std::env::join_paths([PathBuf::from("bin"), inside, system.path().to_path_buf()])
                .expect("join");
        let resolved = resolve_wasmtime(&path_var, workspace.path()).expect("wasmtime");
        assert_eq!(
            resolved,
            system
                .path()
                .join(WASMTIME_FILE)
                .canonicalize()
                .expect("canonical")
        );
    }

    #[test]
    fn resolve_wasmtime_refuses_when_only_the_workspace_has_one() {
        let workspace = tempfile::tempdir().expect("workspace");
        let inside = workspace.path().join("bin");
        touch(&inside.join(WASMTIME_FILE));
        let error = resolve_wasmtime(inside.as_os_str(), workspace.path())
            .expect_err("workspace wasmtime must be refused");
        assert_eq!(
            error.to_string(),
            "wasmtime is not installed outside the workspace"
        );
    }

    /// A sandbox instance on `workspace` that may write there.
    async fn instance(workspace: &Path) -> Box<dyn SandboxInstance> {
        let config = crate::config::policy_to_config(
            crate::config::NamedPolicy::WorkspaceWrite,
            workspace,
            None,
            SandboxBackendType::WasmWasmtime {
                policy: crate::config::NamedPolicy::WorkspaceWrite,
                modules: HashMap::new(),
            },
        );
        WasmtimeBackend::new()
            .expect("backend")
            .create(&config, workspace)
            .await
            .expect("instance")
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_write_makes_directories_only_where_it_may_write() {
        let top = tempfile::tempdir().expect("top");
        let base = top.path().canonicalize().expect("canonical");
        std::fs::create_dir_all(base.join("ws/.git")).expect("workspace");
        std::fs::create_dir(base.join("outside")).expect("outside");
        std::fs::write(base.join("outside/one.txt"), "old").expect("one.txt");
        std::os::unix::fs::symlink(base.join("outside"), base.join("ws/link")).expect("link");
        let sandbox = instance(&base.join("ws")).await;

        let outside = "outside sandbox writable directories";
        let git = "in the repository's .git directory";
        let mut wrong = Vec::new();
        for (path, reason) in [
            ("../outside/a/b/new.txt", outside),
            ("link/a/b/new.txt", outside),
            ("link/one.txt", outside),
            (".git/a/new.txt", git),
            (".git/config", git),
            ("b/.git/a/new.txt", git),
        ] {
            match sandbox.write_file(path, b"new").await {
                Err(error) if error.to_string().contains(reason) => {}
                result => wrong.push(format!("{path}: {result:?}")),
            }
        }
        for made in ["outside/a", "ws/.git/a", "ws/.git/config", "ws/b"] {
            if base.join(made).exists() {
                wrong.push(format!("{made} was made"));
            }
        }
        assert_eq!(wrong, Vec::<String>::new());
        assert_eq!(
            std::fs::read(base.join("outside/one.txt")).expect("one.txt"),
            b"old"
        );

        sandbox
            .write_file("a/b/new.txt", b"new")
            .await
            .expect("write");
        assert_eq!(
            std::fs::read(base.join("ws/a/b/new.txt")).expect("new.txt"),
            b"new"
        );
    }

    #[test]
    fn a_binary_must_be_a_valid_core_module() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("guest.wasm");
        let check = |bytes: &[u8]| {
            std::fs::write(&path, bytes).expect("module");
            validate_module(&path).map_err(|error| error.to_string())
        };
        let shown = path.display();

        assert_eq!(check(b"\0asm\x01\0\0\0"), Ok(()));
        // A 64-bit memory, which not every WebAssembly runtime has.
        assert_eq!(check(b"\0asm\x01\0\0\0\x05\x03\x01\x04\x01"), Ok(()));
        // The text format is left to `wasmtime`.
        assert_eq!(check(b"(module)"), Ok(()));
        // A function without a body.
        assert_eq!(
            check(b"\0asm\x01\0\0\0\x01\x04\x01\x60\0\0\x03\x02\x01\0"),
            Err(format!(
                "Invalid WASM module '{shown}': function section has non-zero count but code section is absent (at offset 0x12)"
            ))
        );
        // An empty component.
        assert_eq!(
            check(b"\0asm\x0d\0\x01\0"),
            Err(format!("Invalid WASM module '{shown}': not a core module"))
        );
    }

    /// The call runs on a thread of its own, so a blocked read fails the test
    /// and does not hang it.
    #[cfg(unix)]
    #[test]
    fn a_module_that_is_no_regular_file_is_refused_at_once() {
        let dir = tempfile::tempdir().expect("workspace");
        let workspace = dir.path().canonicalize().expect("canonical");
        let made = caliche_policy::program_command("/usr/bin/mkfifo")
            .arg(workspace.join("pipe.wasm"))
            .status()
            .expect("mkfifo");
        assert!(made.success());
        std::fs::create_dir(workspace.join("dir.wasm")).expect("mkdir");
        for name in ["pipe.wasm", "dir.wasm"] {
            let (done, answer) = std::sync::mpsc::channel();
            let root = workspace.clone();
            std::thread::spawn(move || {
                let runtime = tokio::runtime::Runtime::new().expect("runtime");
                let error = runtime.block_on(async {
                    let sandbox = instance(&root).await;
                    let limit = Duration::from_secs(60);
                    sandbox.exec(&[name], None, None, limit).await
                });
                done.send(error.map(|_| ()).map_err(|error| error.to_string()))
                    .expect("send");
            });
            assert_eq!(
                answer.recv_timeout(Duration::from_secs(20)),
                Ok(Err(format!(
                    "WASM module is not a regular file: {}",
                    workspace.join(name).display()
                )))
            );
        }
    }

    /// No `wasmtime` is installed here, so only the check of the module can
    /// use up the time.
    #[tokio::test]
    async fn the_check_of_a_module_counts_against_the_time_limit() {
        let dir = tempfile::tempdir().expect("workspace");
        std::fs::write(dir.path().join("large.wasm"), vec![b' '; 32 << 20]).expect("module");
        let policy = crate::config::NamedPolicy::WorkspaceWrite;
        let config = crate::config::policy_to_config(
            policy,
            dir.path(),
            None,
            SandboxBackendType::WasmWasmtime {
                policy,
                modules: HashMap::new(),
            },
        );
        let backend = WasmtimeBackend {
            search_path: Some(OsString::new()),
        };
        let sandbox = backend.create(&config, dir.path()).await.expect("instance");
        let error = sandbox
            .exec(&["large.wasm"], None, None, Duration::ZERO)
            .await
            .expect_err("the time is over");
        let ended = error.downcast_ref::<ExecTimeout>().expect("a timeout");
        assert_eq!(ended.timeout, Duration::ZERO);
    }

    #[test]
    fn no_time_is_left_after_a_check_that_took_all_of_it() {
        let second = Duration::from_secs(1);
        let left = |elapsed| {
            time_left(second, elapsed)
                .map_err(|error| error.downcast_ref::<ExecTimeout>().map(|e| e.timeout))
        };
        assert_eq!(
            left(Duration::from_millis(999)),
            Ok(Duration::from_millis(1))
        );
        assert_eq!(left(second), Err(Some(second)));
        assert_eq!(left(second * 2), Err(Some(second)));
    }

    /// The check of this module is mostly done before the time limit is looked
    /// at.
    #[tokio::test]
    async fn a_check_that_ends_at_once_still_needs_time() {
        let dir = tempfile::tempdir().expect("workspace");
        let module = dir.path().join("empty.wasm");
        std::fs::write(&module, b"\0asm\x01\0\0\0").expect("module");
        for _ in 0..100 {
            let error = check_module(&module, Duration::ZERO)
                .await
                .expect_err("no time is left");
            assert!(error.is::<ExecTimeout>(), "{error}");
        }
    }

    #[tokio::test]
    async fn a_module_gets_the_time_that_its_check_left() {
        let dir = tempfile::tempdir().expect("workspace");
        let module = dir.path().join("empty.wasm");
        std::fs::write(&module, b"\0asm\x01\0\0\0").expect("module");
        let hour = Duration::from_secs(3600);
        let left = check_module(&module, hour).await.expect("a valid module");
        assert!(left < hour && left > Duration::ZERO, "{left:?}");
    }

    #[tokio::test]
    async fn a_write_makes_directories_in_the_private_temp_directory() {
        let workspace = tempfile::tempdir().expect("workspace");
        let private_temp = tempfile::tempdir().expect("private temp");
        let file = private_temp.path().join("a/b/new.txt");
        let policy = crate::config::NamedPolicy::WorkspaceWrite;
        let sandbox = WasmtimeSandboxInstance {
            id: "test".to_string(),
            config: crate::config::policy_to_config(
                policy,
                workspace.path(),
                None,
                SandboxBackendType::WasmWasmtime {
                    policy,
                    modules: HashMap::new(),
                },
            ),
            guest: OnceCell::new(),
            search_path: None,
            private_temp: Some(private_temp),
            workspace: workspace.path().to_path_buf(),
            modules: HashMap::new(),
            alive: AtomicBool::new(true),
        };
        sandbox
            .write_file(&file.to_string_lossy(), b"new")
            .await
            .expect("write");
        assert_eq!(std::fs::read(&file).expect("new.txt"), b"new");
    }

    /// `a.txt` in the workspace flips between a plain file and a link to a
    /// file outside it while the instance reads and writes it. Every read
    /// and write that a check let through must stay on the plain file, so
    /// a link swapped in after the check is never followed.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_link_swapped_in_after_the_check_is_never_followed() {
        let workspace = tempfile::tempdir().expect("workspace");
        let root = workspace
            .path()
            .canonicalize()
            .expect("canonical workspace");
        // The policy also allows the temporary directories, so the file
        // outside the workspace lives in this crate's directory instead.
        let outside = tempfile::Builder::new()
            .prefix(".wasm-race-outside")
            .tempdir_in(env!("CARGO_MANIFEST_DIR"))
            .expect("outside");
        let secret = outside.path().join("secret.txt");
        std::fs::write(&secret, "OUTSIDE-SECRET").expect("secret");
        let target = root.join("a.txt");
        std::fs::write(&target, "inside").expect("inside");
        let sandbox = instance(&root).await;

        let stop = Arc::new(AtomicBool::new(false));
        let flipper = {
            let (stop, target, secret) = (Arc::clone(&stop), target.clone(), secret.clone());
            std::thread::spawn(move || {
                let staged = target.with_file_name("staged");
                while !stop.load(Ordering::Relaxed) {
                    let _ = std::os::unix::fs::symlink(&secret, &staged);
                    let _ = std::fs::rename(&staged, &target);
                    let _ = std::fs::write(&staged, "inside");
                    let _ = std::fs::rename(&staged, &target);
                }
            })
        };
        let path = target.to_string_lossy().into_owned();
        let deadline = Instant::now() + std::time::Duration::from_secs(3);
        let mut leaked = None;
        let (mut reads, mut writes) = (0_u32, 0_u32);
        while Instant::now() < deadline && leaked.is_none() {
            match sandbox.read_file(&path).await {
                Ok(bytes) if bytes == b"inside" => reads += 1,
                Ok(bytes) => leaked = Some(String::from_utf8_lossy(&bytes).into_owned()),
                Err(_) => {}
            }
            if sandbox.write_file(&path, b"inside").await.is_ok() {
                writes += 1;
            }
            if std::fs::read(&secret).expect("secret") != b"OUTSIDE-SECRET" {
                leaked = Some("the outside file was written".to_string());
            }
        }
        stop.store(true, Ordering::Relaxed);
        flipper.join().expect("flipper");

        assert_eq!(leaked, None);
        assert!(
            reads > 0 && writes > 0,
            "the plain file must be read and written: {reads} reads, {writes} writes"
        );
    }
}
