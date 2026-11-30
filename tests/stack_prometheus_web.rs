//! The Prometheus web config of the local compose stack: the committed
//! example holds no hash, and `./caliche stack prometheus-web` writes one
//! that verifies its password.

use std::path::Path;

use caliche::policy::program_command;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");

#[test]
fn the_committed_example_holds_only_comments() {
    let example =
        std::fs::read_to_string(Path::new(ROOT).join("deploy/prometheus-web.example.yml"))
            .expect("example");
    let settings: Vec<&str> = example
        .lines()
        .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
        .collect();
    assert_eq!(settings, Vec::<&str>::new());
    assert!(!example.contains("$2"), "the example holds a bcrypt hash");
}

/// Whether `htpasswd` accepts `password` for `user` in `file`.
fn verifies(file: &Path, user: &str, password: &str) -> bool {
    program_command("htpasswd")
        .args(["-vb"])
        .arg(file)
        .args([user, password])
        .output()
        .is_ok_and(|output| output.status.success())
}

#[test]
fn the_written_config_verifies_its_password() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("web.yml");
    let run = program_command(Path::new(ROOT).join("scripts/caliche/stack"))
        .args(["prometheus-web", "--out"])
        .arg(&out)
        .env("STACK_PROMETHEUS_USER", "stack")
        .env("STACK_PROMETHEUS_PASSWORD", "a test password")
        .output()
        .expect("stack runs");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );

    let written = std::fs::read_to_string(&out).expect("written");
    let settings: Vec<&str> = written
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .collect();
    assert_eq!(settings.len(), 2, "{written}");
    assert_eq!(settings[0], "basic_auth_users:");
    let (user, hash) = settings[1]
        .trim_start()
        .split_once(": ")
        .expect("user: hash");
    assert_eq!(user, "stack");
    assert!(hash.starts_with("$2y$10$"), "{hash}");

    let entries = dir.path().join("htpasswd");
    std::fs::write(&entries, format!("{user}:{hash}\n")).expect("entries");
    assert_eq!(
        (
            verifies(&entries, "stack", "a test password"),
            verifies(&entries, "stack", "another password"),
        ),
        (true, false)
    );
}
