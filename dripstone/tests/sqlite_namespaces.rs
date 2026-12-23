//! `SqliteBackend` compares the stored namespace of a chunk with the one that
//! is asked for. A namespace name can contain any character.

use dripstone::backend::sqlite::{MemoryStrategy, SqliteBackend, SqliteBackendConfig};
use dripstone::{Backend, Chunk, DripstoneError, SearchQuery};
use std::path::Path;

/// The same kind of name with and without a colon.
const NAMESPACES: [&str; 3] = ["team", "team:x", "team:x:y"];

/// Every strategy, with a cache that holds one chunk and one that holds all.
fn strategies() -> Vec<MemoryStrategy> {
    let mut all = vec![MemoryStrategy::LoadAll, MemoryStrategy::QueryOnly];
    for max_cache_size in [1, 10] {
        all.push(MemoryStrategy::LazyLRU {
            max_cache_size,
            ttl_secs: None,
        });
        all.push(MemoryStrategy::WriteThrough {
            max_cache_size,
            ttl_secs: None,
        });
    }
    all
}

async fn open(path: &Path, strategy: &MemoryStrategy) -> Result<SqliteBackend, DripstoneError> {
    SqliteBackend::new(SqliteBackendConfig {
        db_path: path.to_path_buf(),
        memory_strategy: strategy.clone(),
        ..SqliteBackendConfig::default()
    })
    .await
}

fn chunk(doc_id: &str, namespace: &str) -> Chunk {
    let text = format!("{doc_id} in {namespace}");
    let end = text.len();
    Chunk::new(
        doc_id,
        0,
        text,
        vec![1.0, 0.0],
        0,
        end,
        1,
        serde_json::json!({}),
        Some(namespace.to_string()),
    )
}

/// One document per namespace, named after its place in `NAMESPACES`.
fn one_document_each() -> Vec<Chunk> {
    NAMESPACES
        .iter()
        .enumerate()
        .map(|(i, namespace)| chunk(&format!("doc{i}"), namespace))
        .collect()
}

async fn found(backend: &SqliteBackend, namespace: &str) -> Result<Vec<String>, DripstoneError> {
    let query = SearchQuery::new(vec![1.0, 0.0])
        .namespace(namespace)
        .limit(10);
    let hits = backend.search(&query).await?;
    Ok(hits.into_iter().map(|hit| hit.chunk.id).collect())
}

#[tokio::test]
async fn search_returns_the_chunks_of_the_named_namespace() {
    for strategy in strategies() {
        for reversed in [false, true] {
            let folder = tempfile::tempdir().expect("folder");
            let path = folder.path().join("chunks.db");
            let backend = open(&path, &strategy).await.expect("open");
            let mut chunks = one_document_each();
            if reversed {
                chunks.reverse();
            }
            backend.upsert(&chunks).await.expect("upsert");

            for (i, namespace) in NAMESPACES.iter().enumerate() {
                assert_eq!(
                    found(&backend, namespace).await.expect("search"),
                    [format!("doc{i}#0")],
                    "{namespace}, {strategy:?}, reversed: {reversed}"
                );
            }
        }
    }
}

#[tokio::test]
async fn a_deleted_document_is_gone_and_the_others_stay() {
    for strategy in strategies() {
        for (deleted, namespace) in NAMESPACES.iter().enumerate() {
            let folder = tempfile::tempdir().expect("folder");
            let path = folder.path().join("chunks.db");
            let backend = open(&path, &strategy).await.expect("open");
            backend.upsert(&one_document_each()).await.expect("upsert");

            let count = backend
                .delete_document(&format!("doc{deleted}"), Some(namespace))
                .await
                .expect("delete");

            assert_eq!(count, 1, "{namespace}, {strategy:?}");
            for (i, other) in NAMESPACES.iter().enumerate() {
                let id = format!("doc{i}#0");
                let expected = if i == deleted {
                    vec![]
                } else {
                    vec![id.clone()]
                };
                let chunk = backend.get(&id, Some(other)).await.expect("get");
                assert_eq!(
                    chunk.map(|c| c.id).into_iter().collect::<Vec<_>>(),
                    expected,
                    "get in {other} after a delete in {namespace}, {strategy:?}"
                );
                assert_eq!(
                    found(&backend, other).await.expect("search"),
                    expected,
                    "search in {other} after a delete in {namespace}, {strategy:?}"
                );
            }
        }
    }
}

#[tokio::test]
async fn deleting_a_namespace_keeps_the_others() {
    for strategy in strategies() {
        let folder = tempfile::tempdir().expect("folder");
        let path = folder.path().join("chunks.db");
        let backend = open(&path, &strategy).await.expect("open");
        backend.upsert(&one_document_each()).await.expect("upsert");

        backend.delete_namespace("team").await.expect("delete");

        let mut left = Vec::new();
        for namespace in NAMESPACES {
            left.extend(found(&backend, namespace).await.expect("search"));
        }
        assert_eq!(left, ["doc1#0", "doc2#0"], "{strategy:?}");
    }
}

#[tokio::test]
async fn get_returns_the_chunk_of_the_named_namespace() {
    for strategy in strategies() {
        let folder = tempfile::tempdir().expect("folder");
        let path = folder.path().join("chunks.db");
        let backend = open(&path, &strategy).await.expect("open");
        // Both would be `team:x:doc#0` if the two parts were joined.
        backend
            .upsert(&[chunk("x:doc", "team"), chunk("doc", "team:x")])
            .await
            .expect("upsert");

        for (id, namespace, text) in [
            ("x:doc#0", "team", "x:doc in team"),
            ("doc#0", "team:x", "doc in team:x"),
        ] {
            let chunk = backend.get(id, Some(namespace)).await.expect("get");
            assert_eq!(
                chunk.map(|c| c.content),
                Some(text.to_string()),
                "{strategy:?}"
            );
        }
    }
}

#[tokio::test]
async fn a_store_that_is_opened_again_keeps_every_namespace() {
    for strategy in strategies() {
        let folder = tempfile::tempdir().expect("folder");
        let path = folder.path().join("chunks.db");
        let first = open(&path, &strategy).await.expect("open");
        first.upsert(&one_document_each()).await.expect("upsert");
        drop(first);

        let backend = open(&path, &strategy).await.expect("open again");

        for (i, namespace) in NAMESPACES.iter().enumerate() {
            let id = format!("doc{i}#0");
            let chunk = backend.get(&id, Some(namespace)).await.expect("get");
            assert_eq!(
                chunk.map(|c| c.vector.to_vec()),
                Some(vec![1.0, 0.0]),
                "{strategy:?}"
            );
            assert_eq!(
                found(&backend, namespace).await.expect("search"),
                [id],
                "{strategy:?}"
            );
        }
    }
}
