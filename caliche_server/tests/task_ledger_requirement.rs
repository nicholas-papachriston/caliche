//! A production server refuses to start when its task ledger cannot open,
//! unless the opt-out is set. Other profiles run without the ledger.
//!
//! The ledger tests pass the requirement in, so only the profile tests
//! change the environment, and those start no threads.

use caliche_server::shutdown::{ALLOW_NO_TASK_LEDGER_ENV, LedgerRequirement, run_with_task_ledger};
use serial_test::serial;
use std::sync::atomic::{AtomicBool, Ordering};

#[tokio::test]
#[serial]
async fn required_ledger_with_no_data_dir_refuses_to_start() {
    let ran = AtomicBool::new(false);
    let error = run_with_task_ledger(
        Err(anyhow::anyhow!("no data directory for the task ledger")),
        LedgerRequirement::Required,
        async {
            ran.store(true, Ordering::SeqCst);
            Ok(())
        },
    )
    .await
    .expect_err("a required ledger that cannot open refuses to start");

    assert!(!ran.load(Ordering::SeqCst), "the server body must not run");
    assert_eq!(
        error.to_string(),
        "CALICHE_ENV=production requires a task ledger, and it cannot open in no data \
         directory: no data directory for the task ledger; make the directory writable, \
         set CALICHE_CONFIG_DIR, or set CALICHE_ALLOW_NO_TASK_LEDGER=1 to run without one"
    );
}

#[tokio::test]
#[serial]
async fn required_ledger_in_an_unwritable_dir_names_the_dir() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let blocker = root.path().join("blocker");
    std::fs::write(&blocker, b"a file, not a directory")?;
    let data_dir = blocker.join("caliche");

    let ran = AtomicBool::new(false);
    let error = run_with_task_ledger(Ok(data_dir.clone()), LedgerRequirement::Required, async {
        ran.store(true, Ordering::SeqCst);
        Ok(())
    })
    .await
    .expect_err("a ledger directory under a file cannot be created");

    assert!(!ran.load(Ordering::SeqCst), "the server body must not run");
    let message = format!("{error:#}");
    let prefix = format!(
        "CALICHE_ENV=production requires a task ledger, and it cannot open in {}: \
         Failed to create task ledger directory: ",
        data_dir.display()
    );
    assert!(message.starts_with(&prefix), "{message}");
    assert!(
        message.ends_with(
            "; make the directory writable, set CALICHE_CONFIG_DIR, or set \
             CALICHE_ALLOW_NO_TASK_LEDGER=1 to run without one"
        ),
        "{message}"
    );
    Ok(())
}

#[tokio::test]
#[serial]
async fn optional_ledger_runs_the_server_without_it() -> anyhow::Result<()> {
    let served = run_with_task_ledger(
        Err(anyhow::anyhow!("no data directory for the task ledger")),
        LedgerRequirement::Optional,
        async { Ok("served") },
    )
    .await?;
    assert_eq!(served, "served");
    Ok(())
}

/// Sets `CALICHE_ENV` and the opt-out, then reads the requirement.
fn requirement_with(env_profile: Option<&str>, opt_out: Option<&str>) -> LedgerRequirement {
    #[expect(unsafe_code, reason = "takes the process env guard; see SAFETY")]
    // SAFETY: this test is serial and starts no thread that reads the environment while the guard lives.
    let mut env = unsafe { caliche_test_env::EnvGuard::acquire() };
    match env_profile {
        Some(value) => env.set("CALICHE_ENV", value),
        None => env.remove("CALICHE_ENV"),
    }
    match opt_out {
        Some(value) => env.set(ALLOW_NO_TASK_LEDGER_ENV, value),
        None => env.remove(ALLOW_NO_TASK_LEDGER_ENV),
    }
    LedgerRequirement::from_env()
}

#[test]
#[serial]
fn production_requires_the_ledger() {
    assert_eq!(
        requirement_with(Some("production"), None),
        LedgerRequirement::Required
    );
    assert_eq!(
        requirement_with(Some("prod"), None),
        LedgerRequirement::Required
    );
    assert_eq!(
        requirement_with(Some("production"), Some("0")),
        LedgerRequirement::Required
    );
}

#[test]
#[serial]
fn production_opt_out_makes_the_ledger_optional() {
    assert_eq!(
        requirement_with(Some("production"), Some("1")),
        LedgerRequirement::Optional
    );
    assert_eq!(
        requirement_with(Some("production"), Some("true")),
        LedgerRequirement::Optional
    );
}

#[test]
#[serial]
fn other_profiles_keep_the_ledger_optional() {
    assert_eq!(requirement_with(None, None), LedgerRequirement::Optional);
    assert_eq!(
        requirement_with(Some("development"), None),
        LedgerRequirement::Optional
    );
}
