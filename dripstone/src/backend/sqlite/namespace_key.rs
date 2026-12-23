//! Changes a table whose key is the chunk ID alone to the key (namespace, ID).
//!
//! With the ID alone, a chunk replaced the chunk with the same ID in another
//! namespace. The change is one transaction: a stop, an error or a full disk
//! leaves the table as it was, and the next open starts again.

use std::time::Duration;

use sqlx::sqlite::SqliteConnectOptions;
use sqlx::{ConnectOptions, Connection, SqliteConnection};

use crate::errors::DripstoneError;

/// How long a second process waits while another one changes the same file.
const LOCK_WAIT: Duration = Duration::from_secs(120);
/// `SQLITE_FULL`: the disk has no room for the copy.
const DISK_FULL: &str = "13";

/// Points inside the transaction where the tests stop the process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    BeforeCopy,
    Copied,
    Swapped,
}

fn failed(table: &str, error: &sqlx::Error) -> DripstoneError {
    let full = error
        .as_database_error()
        .and_then(sqlx::error::DatabaseError::code)
        .is_some_and(|code| code == DISK_FULL);
    let reason = if full {
        "there is not enough free disk space for a second copy of the table. Free some space \
         and open the store again"
            .to_string()
    } else {
        error.to_string()
    };
    unchanged(table, &reason)
}

fn unchanged(table: &str, reason: &str) -> DripstoneError {
    DripstoneError::storage(format!(
        "SQLite table {table} still has one key per chunk ID for all namespaces, and was not \
         changed: {reason}"
    ))
}

fn quoted(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// Whether the key of `table` is the chunk ID alone. False when there is no
/// such table.
pub(super) async fn is_id_alone(
    connection: &mut SqliteConnection,
    table: &str,
) -> Result<bool, DripstoneError> {
    let key: Vec<String> =
        sqlx::query_scalar("SELECT name FROM pragma_table_info(?) WHERE pk > 0 ORDER BY pk")
            .bind(table)
            .fetch_all(connection)
            .await
            .map_err(|e| DripstoneError::storage(format!("Failed to read the table key: {e}")))?;
    Ok(key == ["id"])
}

/// The error for a table that may not be changed (`ensure_schema` is off).
pub(super) fn not_allowed(table: &str) -> DripstoneError {
    unchanged(
        table,
        "`ensure_schema` is off. Open the store once with `ensure_schema: true`",
    )
}

/// Give `table` the key (namespace, ID). Does nothing when it has that key.
pub(super) async fn change(
    options: &SqliteConnectOptions,
    table: &str,
) -> Result<(), DripstoneError> {
    let mut connection = connect(options, table).await?;
    let result = change_on(&mut connection, table, &mut |_| {}).await;
    // Closing also rolls back a transaction that is still open.
    let closed = connection.close().await;
    result?;
    closed.map_err(|e| DripstoneError::storage(format!("Failed to close SQLite: {e}")))
}

/// A connection for the change alone. Without `foreign_keys(false)`, dropping
/// the old table would delete the rows that refer to it. With the legacy
/// rename, views and triggers of other tables keep the name of the table.
pub(super) async fn connect(
    options: &SqliteConnectOptions,
    table: &str,
) -> Result<SqliteConnection, DripstoneError> {
    options
        .clone()
        .foreign_keys(false)
        .pragma("legacy_alter_table", "ON")
        .busy_timeout(LOCK_WAIT)
        .connect()
        .await
        .map_err(|e| failed(table, &e))
}

pub(super) async fn change_on(
    connection: &mut SqliteConnection,
    table: &str,
    on_step: &mut (dyn FnMut(Step) + Send),
) -> Result<(), DripstoneError> {
    run(connection, table, "BEGIN IMMEDIATE").await?;
    let result = match change_locked(connection, table, on_step).await {
        Ok(()) => run(connection, table, "COMMIT").await,
        Err(error) => Err(error),
    };
    if result.is_err() {
        // SQLite may have rolled back already, and then this fails.
        let _ = run(connection, table, "ROLLBACK").await;
    }
    result
}

async fn change_locked(
    connection: &mut SqliteConnection,
    table: &str,
    on_step: &mut (dyn FnMut(Step) + Send),
) -> Result<(), DripstoneError> {
    // Another process may have changed it while this one waited for the lock.
    if !is_id_alone(connection, table).await? {
        return Ok(());
    }
    let copy = format!("{table}__namespace_key");
    let old_sql: String = sqlx::query_scalar(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ? COLLATE NOCASE",
    )
    .bind(table)
    .fetch_one(&mut *connection)
    .await
    .map_err(|e| failed(table, &e))?;
    let new_sql = with_namespace_key(&old_sql, &copy)
        .ok_or_else(|| unchanged(table, "its definition is not the one this backend writes"))?;
    // Indexes and triggers go with the old table. Their definitions stay valid.
    let attached: Vec<String> = sqlx::query_scalar(
        "SELECT sql FROM sqlite_master WHERE type IN ('index', 'trigger') \
         AND tbl_name = ? COLLATE NOCASE AND sql IS NOT NULL ORDER BY rowid",
    )
    .bind(table)
    .fetch_all(&mut *connection)
    .await
    .map_err(|e| failed(table, &e))?;
    let columns: Vec<String> =
        sqlx::query_scalar("SELECT name FROM pragma_table_info(?) ORDER BY cid")
            .bind(table)
            .fetch_all(&mut *connection)
            .await
            .map_err(|e| failed(table, &e))?;
    let columns: Vec<String> = columns.iter().map(|name| quoted(name)).collect();
    on_step(Step::BeforeCopy);

    run(connection, table, &new_sql).await?;
    // Full-text tables can refer to the rowid.
    let list = columns.join(", ");
    let fill = format!("INSERT INTO {copy} (rowid, {list}) SELECT rowid, {list} FROM {table}");
    run(connection, table, &fill).await?;
    if !same_rows(connection, table, &copy, &columns).await? {
        return Err(unchanged(table, "the copy is not equal to the original"));
    }
    on_step(Step::Copied);

    run(connection, table, &format!("DROP TABLE {table}")).await?;
    let rename = format!("ALTER TABLE {copy} RENAME TO {table}");
    run(connection, table, &rename).await?;
    for sql in &attached {
        run(connection, table, sql).await?;
    }
    check_references(connection, table).await?;
    on_step(Step::Swapped);
    Ok(())
}

/// `sql` for a table named `name` with the key (namespace, ID). Columns that
/// were added later stay. `None` when the ID is not declared as expected.
fn with_namespace_key(sql: &str, name: &str) -> Option<String> {
    const OLD_ID: &str = "id TEXT PRIMARY KEY";
    let body = &sql[sql.find('(')?..];
    if body.matches(OLD_ID).count() != 1 {
        return None;
    }
    let body = body.replacen(OLD_ID, "id TEXT NOT NULL", 1);
    let end = body.rfind(')')?;
    let columns = &body[..end];
    let rest = &body[end..];
    Some(format!(
        "CREATE TABLE {name} {columns}, PRIMARY KEY (namespace, id){rest}"
    ))
}

/// Whether both tables hold the same rows: every column, under the same rowid.
async fn same_rows(
    connection: &mut SqliteConnection,
    old: &str,
    new: &str,
    columns: &[String],
) -> Result<bool, DripstoneError> {
    let differs: String = columns
        .iter()
        .map(|column| format!(" OR n.{column} IS NOT o.{column}"))
        .collect();
    let query = format!(
        "SELECT (SELECT count(*) FROM {old}) = (SELECT count(*) FROM {new}) \
         AND NOT EXISTS (SELECT 1 FROM {old} o LEFT JOIN {new} n ON n.rowid = o.rowid \
         WHERE n.rowid IS NULL{differs})"
    );
    sqlx::query_scalar(&query)
        .fetch_one(connection)
        .await
        .map_err(|e| failed(old, &e))
}

/// Refuse the change when another table refers to the chunk ID alone. The ID
/// is no longer unique, so SQLite would refuse every write to that table.
async fn check_references(
    connection: &mut SqliteConnection,
    table: &str,
) -> Result<(), DripstoneError> {
    let referring: Vec<String> = sqlx::query_scalar(
        "SELECT DISTINCT m.name FROM sqlite_master m, pragma_foreign_key_list(m.name) f \
         WHERE m.type = 'table' AND f.\"table\" = ? COLLATE NOCASE",
    )
    .bind(table)
    .fetch_all(&mut *connection)
    .await
    .map_err(|e| failed(table, &e))?;
    for name in referring {
        let check = format!("PRAGMA foreign_key_check({})", quoted(&name));
        if let Err(error) = sqlx::query(&check).fetch_all(&mut *connection).await {
            let reason = format!("a foreign key of table {name} needs the old key ({error})");
            return Err(unchanged(table, &reason));
        }
    }
    Ok(())
}

async fn run(
    connection: &mut SqliteConnection,
    table: &str,
    sql: &str,
) -> Result<(), DripstoneError> {
    sqlx::query(sql)
        .execute(connection)
        .await
        .map_err(|e| failed(table, &e))?;
    Ok(())
}

#[cfg(test)]
mod tests;
