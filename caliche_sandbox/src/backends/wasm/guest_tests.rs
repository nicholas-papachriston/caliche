//! What a module can reach. The `wasmtime` here is a script that runs the
//! first module argument as a shell command, so the tests show the limits of
//! the OS sandbox and not those of `wasmtime`. On a Linux kernel older than
//! 6.10 they check that no module runs.

use super::*;
use crate::config::{NamedPolicy, NetworkPolicy, policy_to_config};
use crate::traits::{EXEC_OUTPUT_LIMIT, ExecTimeout};
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

const STAND_IN: &str = r#"#!/bin/sh
options="$*"
while [ "${1##*.}" != wasm ]; do shift; done
shift
eval "$1"
"#;

/// The smallest valid module: magic number and version.
const EMPTY_MODULE: &[u8] = b"\0asm\x01\0\0\0";

struct Setup {
    base: PathBuf,
    _dir: tempfile::TempDir,
}

#[expect(clippy::expect_used, reason = "test helper panics with context")]
impl Setup {
    /// `ws` with a file and a `.git`, `outside` with a link to `ws`, and the
    /// stand-in in `bin`.
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("dir");
        let base = dir.path().canonicalize().expect("canonical");
        for made in ["ws/sub", "outside", "bin", "home"] {
            std::fs::create_dir_all(base.join(made)).expect("mkdir");
        }
        crate::git_targets::tests::real_git_dir(&base.join("ws/.git"));
        for (file, text) in [
            ("ws/file", "old"),
            ("ws/.git/config", "old"),
            ("ws/sub/file", "old"),
            ("home/secret", "SECRET"),
            ("bin/wasmtime", STAND_IN),
        ] {
            std::fs::write(base.join(file), text).expect("write");
        }
        std::fs::write(base.join("ws/guest.wasm"), EMPTY_MODULE).expect("module");
        let run = std::fs::Permissions::from_mode(0o755);
        std::fs::set_permissions(base.join("bin/wasmtime"), run).expect("chmod");
        symlink(base.join("ws"), base.join("outside/link")).expect("link");
        Self { base, _dir: dir }
    }

    async fn sandbox(
        &self,
        policy: NamedPolicy,
        roots: &[&str],
    ) -> Option<Box<dyn SandboxInstance>> {
        self.sandbox_with(policy, roots, NetworkPolicy::None).await
    }

    /// The sandbox, or `None` when it refuses a module as it must on an old
    /// kernel. Any other refusal fails the test, and so does a module that
    /// started all the same.
    async fn sandbox_with(
        &self,
        policy: NamedPolicy,
        roots: &[&str],
        network: NetworkPolicy,
    ) -> Option<Box<dyn SandboxInstance>> {
        let workspace = self.base.join("ws");
        let kind = SandboxBackendType::WasmWasmtime {
            policy,
            modules: HashMap::new(),
        };
        let mut config = policy_to_config(policy, &workspace, None, kind);
        config
            .writable_roots
            .extend(roots.iter().map(|root| self.base.join(root)));
        config.network = network;
        let mut backend = WasmtimeBackend::new().expect("backend");
        backend.search_path = Some(self.base.join("bin").into_os_string());
        let sandbox = backend.create(&config, &workspace).await.expect("instance");
        let probe = ["guest.wasm", "echo new > started"];
        let limit = Duration::from_secs(20);
        let Err(error) = sandbox.exec(&probe, None, None, limit).await else {
            return Some(sandbox);
        };
        assert!(
            old_kernel() && policy != NamedPolicy::DangerFullAccess,
            "{policy:?} must run a module here: {error:#}"
        );
        assert!(
            error.to_string().starts_with(guest::NO_MODULE_SANDBOX),
            "{error:#}"
        );
        assert!(!workspace.join("started").exists(), "the module started");
        None
    }

    /// Path, mode, change time, content or link target of all below `ws`.
    fn workspace_state(&self) -> Vec<String> {
        let mut state = Vec::new();
        let mut pending = vec![self.base.join("ws")];
        while let Some(path) = pending.pop() {
            let meta = std::fs::symlink_metadata(&path).expect("metadata");
            let content = if meta.is_dir() {
                pending.extend(
                    std::fs::read_dir(&path)
                        .expect("read_dir")
                        .map(|entry| entry.expect("entry").path()),
                );
                String::new()
            } else {
                String::from_utf8_lossy(&std::fs::read(&path).expect("read")).into_owned()
            };
            state.push(format!(
                "{} {:o} {}.{} {content}",
                path.display(),
                meta.mode(),
                meta.mtime(),
                meta.mtime_nsec()
            ));
        }
        state.sort();
        state
    }
}

/// Whether this is a Linux kernel older than 6.10. The kernel says so and not
/// the backend, so a fault in the backend stays red.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn old_kernel() -> bool {
    if !cfg!(target_os = "linux") {
        return false;
    }
    let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").expect("osrelease");
    let mut parts = release.split(|c: char| !c.is_ascii_digit());
    let mut part = || parts.next().and_then(|part| part.parse().ok());
    let version: (u32, u32) = part().zip(part()).expect("a kernel version");
    version < (6, 10)
}

#[expect(clippy::expect_used, reason = "test helper panics with context")]
async fn run(sandbox: &dyn SandboxInstance, script: &str) -> ExecResult {
    sandbox
        .exec(&["guest.wasm", script], None, None, Duration::from_secs(20))
        .await
        .expect("the module runs")
}

/// Ways to change the workspace. `$TMPDIR` is the private temp directory.
const CHANGES: &[&str] = &[
    "echo new > new",
    "echo new > file",
    "echo new >> file",
    ": > file",
    "rm file",
    "rm -r sub",
    "mv file renamed",
    "mv file $TMPDIR/file",
    "mv sub $TMPDIR/sub",
    "echo new > $TMPDIR/in; mv $TMPDIR/in in",
    "mkdir made",
    "ln -s file link",
    "ln file $TMPDIR/hard; echo new > $TMPDIR/hard",
    "ln file hard",
    "ln -s $PWD $TMPDIR/ws; echo new > $TMPDIR/ws/file",
    "echo new > ../outside/link/file",
    "echo new > .git/config",
    "echo new > .git/new",
    "mv .git $TMPDIR/git",
    // Landlock has no right for the times and the mode of a file.
    #[cfg(target_os = "macos")]
    "touch -t 202001010000 file",
    #[cfg(target_os = "macos")]
    "chmod 600 file",
];

#[tokio::test]
async fn a_module_changes_nothing_in_the_workspace() {
    let roots: [&[&str]; 5] = [&[], &["outside"], &["ws/sub"], &["."], &["outside/link"]];
    for policy in [NamedPolicy::ReadOnly, NamedPolicy::WorkspaceWrite] {
        for roots in roots {
            let setup = Setup::new();
            let Some(sandbox) = setup.sandbox(policy, roots).await else {
                return;
            };
            let before = setup.workspace_state();
            for change in CHANGES.iter().chain(&["echo new > sub/new"]) {
                run(&*sandbox, change).await;
                assert_eq!(
                    setup.workspace_state(),
                    before,
                    "{policy:?}, roots {roots:?}: {change}"
                );
            }
        }
    }
}

#[tokio::test]
async fn a_module_reads_the_workspace_and_writes_to_its_temp_directory() {
    let setup = Setup::new();
    let Some(sandbox) = setup.sandbox(NamedPolicy::WorkspaceWrite, &[]).await else {
        return;
    };
    let ran = run(
        &*sandbox,
        "cat file && mkdir $TMPDIR/a && echo -new > $TMPDIR/a/b && cat $TMPDIR/a/b",
    )
    .await;
    assert_eq!((ran.exit_code, ran.stdout.as_str()), (0, "old-new\n"));
}

#[tokio::test]
async fn a_module_of_a_read_only_policy_gets_no_temp_directory() {
    let setup = Setup::new();
    let Some(sandbox) = setup.sandbox(NamedPolicy::ReadOnly, &[]).await else {
        return;
    };
    let ran = run(&*sandbox, "cat file; echo \"[$TMPDIR]\"").await;
    assert_eq!(ran.stdout, "old[]\n");
}

#[tokio::test]
async fn a_module_reads_nothing_beside_its_directories() {
    let setup = Setup::new();
    let Some(sandbox) = setup.sandbox(NamedPolicy::WorkspaceWrite, &[]).await else {
        return;
    };
    let ran = run(&*sandbox, "cat ../home/secret; ls ../home; ls ../bin").await;
    assert_eq!(ran.stdout, "");
    assert_ne!(ran.exit_code, 0);
}

/// The cache lies in the home directory, which a module does not reach.
#[tokio::test]
async fn wasmtime_runs_without_its_compile_cache() {
    let setup = Setup::new();
    let Some(sandbox) = setup.sandbox(NamedPolicy::WorkspaceWrite, &[]).await else {
        return;
    };
    let ran = run(&*sandbox, "echo \"$options\"").await;
    assert!(
        ran.stdout.starts_with("run -C cache=n --dir "),
        "{}",
        ran.stdout
    );
}

/// Linux Landlock denies TCP only with the `landlock-net` feature.
#[cfg(any(target_os = "macos", feature = "landlock-net"))]
#[tokio::test]
async fn a_module_has_no_network_under_any_policy() {
    let setup = Setup::new();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("address").port();
    let connect = format!("/bin/bash -c 'echo > /dev/tcp/127.0.0.1/{port}' && echo connected");
    for (policy, stdout) in [
        (NamedPolicy::WorkspaceWrite, ""),
        (NamedPolicy::DangerFullAccess, "connected\n"),
    ] {
        let Some(sandbox) = setup.sandbox_with(policy, &[], NetworkPolicy::Full).await else {
            continue;
        };
        assert_eq!(run(&*sandbox, &connect).await.stdout, stdout, "{policy:?}");
    }
}

#[tokio::test]
async fn a_configured_root_without_git_metadata_is_writable() {
    let setup = Setup::new();
    let Some(sandbox) = setup
        .sandbox(NamedPolicy::WorkspaceWrite, &["outside"])
        .await
    else {
        return;
    };
    let ran = run(&*sandbox, "echo new > ../outside/new").await;
    assert_eq!(ran.exit_code, 0, "{}", ran.stderr);
    assert_eq!(
        std::fs::read_to_string(setup.base.join("outside/new")).expect("new"),
        "new\n"
    );
}

#[tokio::test]
async fn a_configured_root_with_git_metadata_is_read_only() {
    let setup = Setup::new();
    let config = setup.base.join("outside/repo/.git/config");
    crate::git_targets::tests::real_git_dir(config.parent().expect("parent"));
    std::fs::write(&config, "old").expect("write");
    for root in ["outside", "outside/repo", "outside/repo/.git"] {
        let Some(sandbox) = setup.sandbox(NamedPolicy::WorkspaceWrite, &[root]).await else {
            return;
        };
        let ran = run(
            &*sandbox,
            "cat ../outside/repo/.git/config; cd ../outside/repo; echo new > .git/config; echo new > new",
        )
        .await;
        assert_eq!(ran.stdout, "old", "{root}");
        assert_eq!(std::fs::read_to_string(&config).expect("config"), "old");
        assert!(!setup.base.join("outside/repo/new").exists(), "{root}");
    }
}

#[tokio::test]
async fn full_access_runs_a_module_without_the_sandbox() {
    let setup = Setup::new();
    let Some(sandbox) = setup.sandbox(NamedPolicy::DangerFullAccess, &[]).await else {
        return;
    };
    let ran = run(&*sandbox, "echo new > file").await;
    assert_eq!(ran.exit_code, 0, "{}", ran.stderr);
    assert_eq!(
        std::fs::read_to_string(setup.base.join("ws/file")).expect("file"),
        "new\n"
    );
}

#[tokio::test]
async fn a_module_keeps_its_exit_code_output_and_output_limit() {
    let setup = Setup::new();
    let Some(sandbox) = setup.sandbox(NamedPolicy::WorkspaceWrite, &[]).await else {
        return;
    };
    let ran = run(&*sandbox, "echo out; echo err >&2; exit 7").await;
    assert_eq!(
        (ran.exit_code, ran.stdout.as_str(), ran.stderr.as_str()),
        (7, "out\n", "err\n")
    );

    let ran = run(&*sandbox, "head -c 5000000 /dev/zero").await;
    assert_eq!(ran.stdout.len(), EXEC_OUTPUT_LIMIT);
    assert!(ran.stdout_truncated && !ran.stderr_truncated);
}

#[tokio::test]
async fn the_time_limit_ends_a_module() {
    let setup = Setup::new();
    let pipe = setup.base.join("ws/pipe");
    let made = caliche_policy::program_command("/usr/bin/mkfifo")
        .arg(&pipe)
        .status()
        .expect("mkfifo");
    assert!(made.success());
    let Some(sandbox) = setup.sandbox(NamedPolicy::WorkspaceWrite, &[]).await else {
        return;
    };
    for script in ["while :; do :; done", "sleep 60", "cat pipe"] {
        let started = Instant::now();
        let error = sandbox
            .exec(
                &["guest.wasm", &format!("echo out; {script}")],
                None,
                None,
                Duration::from_secs(1),
            )
            .await
            .expect_err("the time limit ends it");
        let timeout = error.downcast_ref::<ExecTimeout>().expect("a timeout");
        assert_eq!(timeout.stdout, "out\n", "{script}");
        assert_eq!(timeout.timeout, Duration::from_secs(1), "{script}");
        assert!(started.elapsed() < Duration::from_secs(20), "{script}");
    }
}
