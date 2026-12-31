use super::types::{ForwardSessionRecord, GatewayRuntimeEntry, GatewayRuntimeRegistry};
use anyhow::{Context, Result};
use chrono::Utc;
use sqlx::sqlite::{SqliteConnectOptions, SqlitePoolOptions, SqliteRow};
use sqlx::{Row, SqlitePool};
use std::path::{Path, PathBuf};
use std::str::FromStr;

pub(super) fn normalize_cwd(cwd: Option<&Path>) -> Result<String> {
    let dir = match cwd {
        Some(p) => p.to_path_buf(),
        None => std::env::current_dir().context("failed to read current directory")?,
    };
    let canonical = dir.canonicalize().unwrap_or(dir);
    Ok(canonical.display().to_string())
}

/// The directory that holds `.caliche`.
#[cfg(not(test))]
fn runtime_home() -> Result<PathBuf> {
    dirs::home_dir().context("failed to resolve home directory")
}

#[cfg(test)]
thread_local! {
    /// The temporary home this test thread's gateway files live in.
    static TEST_HOME: std::cell::RefCell<Option<tempfile::TempDir>> =
        const { std::cell::RefCell::new(None) };
}

/// This test thread's temporary home. A unit test without one panics here,
/// before anything is opened. `HOME` is not used, since `dirs::home_dir`
/// does not read it on Windows.
#[cfg(test)]
fn runtime_home() -> Result<PathBuf> {
    TEST_HOME.with(|home| {
        let home = home.borrow();
        let home = home
            .as_ref()
            .expect("a test must hold a TestHome before it opens gateway files");
        Ok(home.path().to_path_buf())
    })
}

/// Gives this test thread a new temporary home until it drops. It takes no
/// path, so a test cannot point the gateway files at another directory.
#[cfg(test)]
#[must_use = "the temporary home is removed when the guard drops"]
pub(super) struct TestHome(());

#[cfg(test)]
impl TestHome {
    pub(super) fn new() -> Self {
        let dir = tempfile::tempdir().expect("gateway home");
        TEST_HOME.with(|home| *home.borrow_mut() = Some(dir));
        Self(())
    }
}

#[cfg(test)]
impl Drop for TestHome {
    fn drop(&mut self) {
        TEST_HOME.with(|home| *home.borrow_mut() = None);
    }
}

fn runtime_db_path() -> Result<PathBuf> {
    let home = runtime_home()?;
    Ok(home.join(".caliche").join("gateway-cluster.db"))
}

pub(super) fn logs_dir() -> Result<PathBuf> {
    let home = runtime_home()?;
    Ok(home.join(".caliche").join("logs").join("gateway"))
}

pub(super) fn next_log_path() -> Result<PathBuf> {
    let dir = logs_dir()?;
    std::fs::create_dir_all(&dir).context("failed to create gateway log directory")?;
    Ok(dir.join(format!(
        "gateway-{}.log",
        Utc::now().format("%Y%m%d-%H%M%S")
    )))
}

pub(super) async fn runtime_db_pool() -> Result<SqlitePool> {
    let db_path = runtime_db_path()?;
    if let Some(parent) = db_path.parent() {
        std::fs::create_dir_all(parent).context("failed to create gateway db directory")?;
    }
    let dsn = format!("sqlite://{}", db_path.display());
    let options = SqliteConnectOptions::from_str(&dsn)
        .context("failed to build gateway sqlite connect options")?
        .create_if_missing(true);
    let pool = SqlitePoolOptions::new()
        .max_connections(1)
        .connect_with(options)
        .await
        .context("failed to open gateway sqlite database")?;
    ensure_runtime_tables(&pool).await?;
    Ok(pool)
}

async fn ensure_runtime_tables(pool: &SqlitePool) -> Result<()> {
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS gateway_runtime_entries (
            cwd TEXT PRIMARY KEY,
            agent_id TEXT NOT NULL,
            pid INTEGER NOT NULL,
            port INTEGER NOT NULL,
            role TEXT NOT NULL,
            main_gateway_url TEXT,
            started_at TEXT NOT NULL,
            log_path TEXT NOT NULL,
            forward_provider TEXT,
            forward_tunnel_pid INTEGER,
            forward_started_at TEXT,
            forward_local_port INTEGER,
            forward_log_path TEXT,
            forward_public_url TEXT
        )
        "#,
    )
    .execute(pool)
    .await
    .context("failed to ensure gateway runtime table")?;
    sqlx::query(
        r#"
        CREATE TABLE IF NOT EXISTS gateway_runtime_settings (
            cwd TEXT PRIMARY KEY,
            provider TEXT,
            model TEXT,
            updated_at TEXT NOT NULL
        )
        "#,
    )
    .execute(pool)
    .await
    .context("failed to ensure gateway runtime settings table")?;
    Ok(())
}

pub(super) async fn load_registry() -> Result<GatewayRuntimeRegistry> {
    let pool = runtime_db_pool().await?;
    let rows = sqlx::query(
        r#"
        SELECT
            cwd, agent_id, pid, port, role, main_gateway_url, started_at, log_path,
            forward_provider, forward_tunnel_pid, forward_started_at, forward_local_port,
            forward_log_path, forward_public_url
        FROM gateway_runtime_entries
        ORDER BY started_at ASC
        "#,
    )
    .fetch_all(&pool)
    .await
    .context("failed to query gateway runtime registry")?;
    let mut entries = Vec::new();
    for row in rows {
        let forwarding = forwarding_from_row(&row)?;
        let pid_i64 = row.try_get::<i64, _>("pid")?;
        let port_i64 = row.try_get::<i64, _>("port")?;
        let pid = u32::try_from(pid_i64).context("invalid stored pid in gateway runtime db")?;
        let port = u16::try_from(port_i64).context("invalid stored port in gateway runtime db")?;
        entries.push(GatewayRuntimeEntry {
            agent_id: row.try_get::<String, _>("agent_id")?,
            cwd: row.try_get::<String, _>("cwd")?,
            pid,
            port,
            role: row.try_get::<String, _>("role")?,
            main_gateway_url: row.try_get::<Option<String>, _>("main_gateway_url")?,
            started_at: row.try_get::<String, _>("started_at")?,
            log_path: row.try_get::<String, _>("log_path")?,
            forwarding,
        });
    }
    Ok(GatewayRuntimeRegistry { entries })
}

/// The forwarding session stored in `row`, if every forwarding column is set.
fn forwarding_from_row(row: &SqliteRow) -> Result<Option<ForwardSessionRecord>> {
    let (Some(provider), Some(tunnel_pid), Some(started_at), Some(local_port), Some(log_path)) = (
        row.try_get::<Option<String>, _>("forward_provider")?,
        row.try_get::<Option<i64>, _>("forward_tunnel_pid")?,
        row.try_get::<Option<String>, _>("forward_started_at")?,
        row.try_get::<Option<i64>, _>("forward_local_port")?,
        row.try_get::<Option<String>, _>("forward_log_path")?,
    ) else {
        return Ok(None);
    };
    Ok(Some(ForwardSessionRecord {
        provider,
        tunnel_pid: u32::try_from(tunnel_pid)
            .context("invalid stored forwarding pid in gateway runtime db")?,
        started_at,
        local_port: u16::try_from(local_port)
            .context("invalid stored forwarding port in gateway runtime db")?,
        log_path,
        public_url: row.try_get::<Option<String>, _>("forward_public_url")?,
    }))
}

pub(super) async fn save_registry(registry: &GatewayRuntimeRegistry) -> Result<()> {
    let pool = runtime_db_pool().await?;
    sqlx::query("DELETE FROM gateway_runtime_entries")
        .execute(&pool)
        .await
        .context("failed to clear gateway runtime registry table")?;
    for entry in &registry.entries {
        upsert_runtime_entry(&pool, entry).await?;
    }
    Ok(())
}

async fn upsert_runtime_entry(pool: &SqlitePool, entry: &GatewayRuntimeEntry) -> Result<()> {
    let (
        forward_provider,
        forward_tunnel_pid,
        forward_started_at,
        forward_local_port,
        forward_log_path,
        forward_public_url,
    ) = if let Some(forward) = &entry.forwarding {
        (
            Some(forward.provider.clone()),
            Some(i64::from(forward.tunnel_pid)),
            Some(forward.started_at.clone()),
            Some(i64::from(forward.local_port)),
            Some(forward.log_path.clone()),
            forward.public_url.clone(),
        )
    } else {
        (None, None, None, None, None, None)
    };
    sqlx::query(
        r#"
        INSERT INTO gateway_runtime_entries (
            cwd, agent_id, pid, port, role, main_gateway_url, started_at, log_path,
            forward_provider, forward_tunnel_pid, forward_started_at, forward_local_port,
            forward_log_path, forward_public_url
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(cwd) DO UPDATE SET
            agent_id = excluded.agent_id,
            pid = excluded.pid,
            port = excluded.port,
            role = excluded.role,
            main_gateway_url = excluded.main_gateway_url,
            started_at = excluded.started_at,
            log_path = excluded.log_path,
            forward_provider = excluded.forward_provider,
            forward_tunnel_pid = excluded.forward_tunnel_pid,
            forward_started_at = excluded.forward_started_at,
            forward_local_port = excluded.forward_local_port,
            forward_log_path = excluded.forward_log_path,
            forward_public_url = excluded.forward_public_url
        "#,
    )
    .bind(&entry.cwd)
    .bind(&entry.agent_id)
    .bind(i64::from(entry.pid))
    .bind(i64::from(entry.port))
    .bind(&entry.role)
    .bind(&entry.main_gateway_url)
    .bind(&entry.started_at)
    .bind(&entry.log_path)
    .bind(forward_provider)
    .bind(forward_tunnel_pid)
    .bind(forward_started_at)
    .bind(forward_local_port)
    .bind(forward_log_path)
    .bind(forward_public_url)
    .execute(pool)
    .await
    .context("failed to upsert gateway runtime entry")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without a [`TestHome`] a unit test cannot open the database: the
    /// call panics, and does not fall back to the user's home.
    #[tokio::test]
    #[should_panic(expected = "a test must hold a TestHome before it opens gateway files")]
    async fn a_test_without_a_temporary_home_opens_no_database() {
        let _ = runtime_db_pool().await;
    }

    #[tokio::test]
    async fn a_mistyped_column_fails_the_load_naming_it() {
        let _home = TestHome::new();
        let pool = runtime_db_pool().await.expect("runtime db");
        sqlx::query(
            "INSERT INTO gateway_runtime_entries (cwd, agent_id, pid, port, role, started_at, log_path)
             VALUES ('/w', X'00', 1, 3000, 'worker', '2026-11-11', '/w/log')",
        )
        .execute(&pool)
        .await
        .expect("plant row");

        let err = load_registry()
            .await
            .expect_err("a blob agent_id must fail");

        assert_eq!(
            format!("{err:#}"),
            "error occurred while decoding column \"agent_id\": mismatched types; Rust type `alloc::string::String` (as SQL type `TEXT`) is not compatible with SQL type `BLOB`: mismatched types; Rust type `alloc::string::String` (as SQL type `TEXT`) is not compatible with SQL type `BLOB`"
        );
    }
}
