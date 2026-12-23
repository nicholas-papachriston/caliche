use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::str::FromStr;

use serde_json::json;
use sqlx::Executor;

use super::*;
use crate::backend::sqlite::{MemoryStrategy, SqliteBackend, SqliteBackendConfig};
use crate::core::Chunk;
use crate::traits::Backend;

const OLD_TABLE: &str = "CREATE TABLE vectors (
                id TEXT PRIMARY KEY,
                chunk_data BLOB NOT NULL,
                created_at INTEGER NOT NULL,
                namespace TEXT NOT NULL DEFAULT 'default'
            )";
const CHILD: &str = "backend::sqlite::namespace_key::tests::child_process";
const CHILD_FILE: &str = "DRIPSTONE_TEST_FILE";
const CHILD_STEP: &str = "DRIPSTONE_TEST_STEP";

struct Store {
    _folder: tempfile::TempDir,
    path: PathBuf,
}

/// More than SQLite keeps in memory, so that a part of the copy is on disk
/// before the commit.
fn many_chunks() -> Vec<Chunk> {
    (0..1500)
        .map(|i| {
            let namespace = ["a", "b", "default"][i % 3];
            Chunk::new(
                format!("doc{i}.md"),
                0,
                format!("text {i} {}", "x".repeat(3000)),
                vec![i as f32, 0.5, -1.0],
                0,
                9,
                1,
                json!({ "number": i }),
                Some(namespace.to_string()),
            )
        })
        .collect()
}

fn options(path: &Path) -> SqliteConnectOptions {
    SqliteConnectOptions::from_str(&format!("sqlite://{}", path.display())).expect("path")
}

/// A file as an earlier version wrote it.
async fn old_store(chunks: &[Chunk]) -> Store {
    let folder = tempfile::tempdir().expect("temp folder");
    let path = folder.path().join("chunks.db");
    let mut connection = options(&path)
        .create_if_missing(true)
        .journal_mode(sqlx::sqlite::SqliteJournalMode::Wal)
        .connect()
        .await
        .expect("create");
    connection.execute(OLD_TABLE).await.expect("table");
    connection
        .execute("CREATE INDEX idx_vectors_namespace ON vectors(namespace)")
        .await
        .expect("index");
    connection.execute("BEGIN").await.expect("begin");
    for (created_at, chunk) in chunks.iter().enumerate() {
        sqlx::query("INSERT INTO vectors VALUES (?, ?, ?, ?)")
            .bind(&chunk.id)
            .bind(chunk.encode_for_sqlite_blob().expect("encode"))
            .bind(i64::try_from(created_at).expect("small"))
            .bind(chunk.namespace.as_deref())
            .execute(&mut connection)
            .await
            .expect("insert");
    }
    connection.execute("COMMIT").await.expect("commit");
    connection.close().await.expect("close");
    Store {
        _folder: folder,
        path,
    }
}

async fn open(path: &Path) -> Result<SqliteBackend, DripstoneError> {
    SqliteBackend::new(SqliteBackendConfig {
        db_path: path.to_path_buf(),
        memory_strategy: MemoryStrategy::QueryOnly,
        ..SqliteBackendConfig::default()
    })
    .await
}

type Row = (i64, String, Vec<u8>, i64, String);

/// Every row, read without the backend.
async fn rows(path: &Path) -> Vec<Row> {
    let mut connection = options(path).connect().await.expect("connect");
    let rows = sqlx::query_as(
        "SELECT rowid, id, chunk_data, created_at, namespace FROM vectors ORDER BY rowid",
    )
    .fetch_all(&mut connection)
    .await
    .expect("rows");
    connection.close().await.expect("close");
    rows
}

async fn has_old_key(path: &Path) -> bool {
    let mut connection = options(path).connect().await.expect("connect");
    let old = is_id_alone(&mut connection, "vectors").await.expect("key");
    connection.close().await.expect("close");
    old
}

async fn execute(path: &Path, sql: &str) {
    let mut connection = options(path).connect().await.expect("connect");
    connection.execute(sql).await.expect(sql);
    connection.close().await.expect("close");
}

async fn names(path: &Path, sql: &str) -> Vec<String> {
    let mut connection = options(path).connect().await.expect("connect");
    let names = sqlx::query_scalar(sql)
        .fetch_all(&mut connection)
        .await
        .expect(sql);
    connection.close().await.expect("close");
    names
}

#[tokio::test]
async fn an_old_file_keeps_every_chunk_and_then_holds_one_id_twice() {
    let chunks = many_chunks();
    let store = old_store(&chunks).await;
    let before = rows(&store.path).await;
    for _ in 0..2 {
        let backend = open(&store.path).await.expect("open");
        assert_eq!(rows(&store.path).await, before);
        assert!(!has_old_key(&store.path).await);
        let chunk = backend.get("doc4.md#0", Some("b")).await.expect("get");
        let chunk = chunk.expect("stored");
        assert_eq!(chunk.content, chunks[4].content);
        assert_eq!(chunk.vector.as_ref(), [4.0, 0.5, -1.0]);
        assert_eq!(chunk.metadata, json!({ "number": 4 }));
    }
    let backend = open(&store.path).await.expect("open");
    let mut twin = chunks[4].clone();
    twin.namespace = Some("a".to_string());
    twin.content = "twin".to_string();
    backend.upsert(&[twin]).await.expect("upsert");
    let mut contents = Vec::new();
    for namespace in ["a", "b"] {
        let chunk = backend
            .get("doc4.md#0", Some(namespace))
            .await
            .expect("get");
        contents.push(chunk.expect("stored").content);
    }
    assert_eq!(contents, ["twin", chunks[4].content.as_str()]);
}

#[tokio::test]
async fn what_hangs_on_the_table_still_works() {
    let store = old_store(&many_chunks()[..6]).await;
    for sql in [
        "ALTER TABLE vectors ADD COLUMN note TEXT DEFAULT 'none'",
        "UPDATE vectors SET note = 'mine' WHERE id = 'doc1.md#0'",
        "DELETE FROM vectors WHERE id = 'doc0.md#0'",
        "CREATE UNIQUE INDEX by_time ON vectors(created_at, id)",
        "CREATE TABLE log(id TEXT)",
        "CREATE TRIGGER logs AFTER INSERT ON vectors BEGIN INSERT INTO log VALUES (new.id); END",
        "CREATE TRIGGER notes AFTER INSERT ON log
         BEGIN UPDATE vectors SET note = 'logged' WHERE id = new.id; END",
        "CREATE VIEW mine AS SELECT id FROM vectors WHERE note = 'mine'",
        "CREATE VIRTUAL TABLE words USING fts5(id, content='vectors', content_rowid='rowid')",
        "INSERT INTO words(words) VALUES ('rebuild')",
        "CREATE TABLE times(at INTEGER, id TEXT,
         FOREIGN KEY (at, id) REFERENCES vectors(created_at, id) ON DELETE CASCADE)",
        "INSERT INTO times VALUES (1, 'doc1.md#0')",
    ] {
        execute(&store.path, sql).await;
    }
    let before = rows(&store.path).await;
    let backend = open(&store.path).await.expect("open");
    assert_eq!(rows(&store.path).await, before);

    let path = store.path.as_path();
    let attached = "SELECT name FROM sqlite_master WHERE tbl_name = 'vectors' AND sql IS NOT NULL
                    AND type <> 'table' ORDER BY name";
    assert_eq!(
        names(path, attached).await,
        ["by_time", "idx_vectors_namespace", "logs"]
    );
    assert_eq!(names(path, "SELECT id FROM mine").await, ["doc1.md#0"]);
    let found = "SELECT vectors.id FROM words JOIN vectors ON vectors.rowid = words.rowid
                 WHERE words MATCH 'doc5'";
    assert_eq!(names(path, found).await, ["doc5.md#0"]);
    assert_eq!(names(path, "SELECT id FROM times").await, ["doc1.md#0"]);

    backend
        .upsert(&[many_chunks()[7].clone()])
        .await
        .expect("upsert");
    assert_eq!(names(path, "SELECT id FROM log").await, ["doc7.md#0"]);
    let logged = "SELECT id FROM vectors WHERE note = 'logged'";
    assert_eq!(names(path, logged).await, ["doc7.md#0"]);
    // The connection enforces foreign keys, so the row that refers goes too.
    execute(path, "DELETE FROM vectors WHERE id = 'doc1.md#0'").await;
    assert_eq!(names(path, "SELECT id FROM times").await, [""; 0]);
}

/// Opening fails with `reason`, and the file is as it was.
async fn refused(store: &Store, before: &[Row], result: Result<(), DripstoneError>, reason: &str) {
    let message = result.expect_err("refused").to_string();
    assert!(message.contains(reason), "{message}");
    assert_eq!(rows(&store.path).await, before);
    assert!(has_old_key(&store.path).await);
}

#[tokio::test]
async fn a_foreign_key_on_the_chunk_id_stops_the_change() {
    let store = old_store(&many_chunks()[..3]).await;
    execute(
        &store.path,
        "CREATE TABLE marks(id REFERENCES vectors(id) ON DELETE CASCADE)",
    )
    .await;
    execute(&store.path, "INSERT INTO marks VALUES ('doc1.md#0')").await;
    let before = rows(&store.path).await;
    let result = open(&store.path).await.map(|_| ());
    refused(&store, &before, result, "a foreign key of table marks").await;
    let marks = names(&store.path, "SELECT id FROM marks").await;
    assert_eq!(marks, ["doc1.md#0"]);
}

#[tokio::test]
async fn an_old_file_is_not_changed_without_ensure_schema() {
    let store = old_store(&many_chunks()[..3]).await;
    let before = rows(&store.path).await;
    let result = SqliteBackend::new(SqliteBackendConfig {
        db_path: store.path.clone(),
        ensure_schema: false,
        ..SqliteBackendConfig::default()
    })
    .await
    .map(|_| ());
    refused(&store, &before, result, "`ensure_schema` is off").await;
}

#[tokio::test]
async fn a_full_disk_leaves_the_file_as_it_was() {
    let store = old_store(&many_chunks()).await;
    let before = rows(&store.path).await;
    let mut connection = connect(&options(&store.path), "vectors")
        .await
        .expect("connect");
    let pages: i64 = sqlx::query_scalar("PRAGMA page_count")
        .fetch_one(&mut connection)
        .await
        .expect("pages");
    let limit = format!("PRAGMA max_page_count = {}", pages + 100);
    connection.execute(limit.as_str()).await.expect("limit");
    let result = change_on(&mut connection, "vectors", &mut |_| {}).await;
    connection.close().await.expect("close");
    refused(&store, &before, result, "not enough free disk space").await;

    open(&store.path).await.expect("open with room");
    assert_eq!(rows(&store.path).await, before);
    assert!(!has_old_key(&store.path).await);
}

#[tokio::test]
async fn the_copy_is_compared_in_every_column() {
    for (difference, equal) in [
        ("SELECT 1", true),
        ("UPDATE copy SET id = 'other' WHERE rowid = 2", false),
        ("UPDATE copy SET namespace = 'other' WHERE rowid = 2", false),
        ("UPDATE copy SET created_at = 99 WHERE rowid = 2", false),
        (
            "UPDATE copy SET chunk_data = zeroblob(length(chunk_data)) WHERE rowid = 2",
            false,
        ),
        ("UPDATE copy SET rowid = 99 WHERE rowid = 2", false),
        ("DELETE FROM copy WHERE rowid = 2", false),
        (
            "INSERT INTO copy SELECT id || 'x', chunk_data, 1, namespace FROM vectors LIMIT 1",
            false,
        ),
    ] {
        let store = old_store(&many_chunks()[..3]).await;
        execute(&store.path, "CREATE TABLE copy AS SELECT * FROM vectors").await;
        execute(&store.path, difference).await;
        let mut connection = options(&store.path).connect().await.expect("connect");
        let columns = ["id", "chunk_data", "created_at", "namespace"].map(quoted);
        let same = same_rows(&mut connection, "vectors", "copy", &columns).await;
        assert_eq!(same.expect("compare"), equal, "{difference}");
    }
}

/// Read all rows on a thread of its own, as another process would.
fn rows_now(path: &Path) -> Vec<Row> {
    let path = path.to_path_buf();
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
            .block_on(rows(&path))
    })
    .join()
    .expect("reader")
}

#[tokio::test]
async fn a_reader_never_sees_an_empty_table() {
    let store = old_store(&many_chunks()).await;
    let before = rows(&store.path).await;
    let mut early = options(&store.path).connect().await.expect("reader");
    let count = "SELECT count(*) FROM vectors";
    early.execute("BEGIN").await.expect("begin");
    let seen: i64 = sqlx::query_scalar(count)
        .fetch_one(&mut early)
        .await
        .expect("count");
    assert_eq!(seen, 1500);

    let mut steps = Vec::new();
    let mut connection = connect(&options(&store.path), "vectors")
        .await
        .expect("connect");
    change_on(&mut connection, "vectors", &mut |step| {
        assert!(rows_now(&store.path) == before, "{step:?}");
        steps.push(step);
    })
    .await
    .expect("change");
    assert_eq!(steps, [Step::BeforeCopy, Step::Copied, Step::Swapped]);
    assert_eq!(rows(&store.path).await, before);

    let seen: i64 = sqlx::query_scalar(count)
        .fetch_one(&mut early)
        .await
        .expect("count");
    assert_eq!(seen, 1500);
    early.execute("COMMIT").await.expect("commit");
    let seen: i64 = sqlx::query_scalar(count)
        .fetch_one(&mut early)
        .await
        .expect("count");
    assert_eq!(seen, 1500);
}

fn child(path: &Path, step: &str) -> Child {
    Command::new(std::env::current_exe().expect("test program"))
        .args(["--ignored", "--exact", CHILD])
        .env(CHILD_FILE, path)
        .env(CHILD_STEP, step)
        .spawn()
        .expect("start")
}

/// Opens a file, or changes it up to a step and waits there to be killed.
#[tokio::test]
#[ignore = "the other tests start it in a process of its own"]
async fn child_process() {
    let (Ok(path), Ok(stop)) = (std::env::var(CHILD_FILE), std::env::var(CHILD_STEP)) else {
        return;
    };
    let path = PathBuf::from(path);
    if stop == "open" {
        open(&path).await.expect("open");
        return;
    }
    let mut connection = connect(&options(&path), "vectors").await.expect("connect");
    change_on(&mut connection, "vectors", &mut |step| {
        if format!("{step:?}") == stop {
            std::fs::write(path.with_extension("reached"), "").expect("mark");
            std::thread::park_timeout(Duration::from_secs(600));
        }
    })
    .await
    .expect("change");
}

#[tokio::test]
async fn a_killed_process_leaves_the_old_table_and_the_next_open_changes_it() {
    for step in [Step::BeforeCopy, Step::Copied, Step::Swapped] {
        let store = old_store(&many_chunks()).await;
        let before = rows(&store.path).await;
        let mut process = child(&store.path, &format!("{step:?}"));
        let reached = store.path.with_extension("reached");
        for _ in 0..600 {
            if reached.exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let is_there = reached.exists();
        process.kill().expect("kill");
        process.wait().expect("wait");
        assert!(is_there, "the process did not reach {step:?}");

        assert!(rows(&store.path).await == before, "{step:?}");
        assert!(has_old_key(&store.path).await, "{step:?}");
        open(&store.path).await.expect("open");
        assert!(rows(&store.path).await == before, "{step:?}");
        assert!(!has_old_key(&store.path).await, "{step:?}");
    }
}

#[tokio::test]
async fn two_processes_can_open_an_old_file_at_once() {
    let store = old_store(&many_chunks()).await;
    let before = rows(&store.path).await;
    let mut processes = [child(&store.path, "open"), child(&store.path, "open")];
    for process in &mut processes {
        assert!(process.wait().expect("wait").success());
    }
    assert_eq!(rows(&store.path).await, before);
    assert!(!has_old_key(&store.path).await);
}
