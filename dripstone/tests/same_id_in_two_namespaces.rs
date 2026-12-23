//! Two namespaces can hold a chunk with the same ID. Storing or deleting one
//! must not touch the other.
#![cfg(all(
    feature = "memory-backend",
    feature = "sqlite-backend",
    feature = "hnsw"
))]

use dripstone::backend::memory::MemoryBackend;
use dripstone::backend::sqlite::{MemoryStrategy, SqliteBackend, SqliteBackendConfig};
use dripstone::search::multi_vectors_from_owned;
use dripstone::{
    Backend, CentroidIndex, Chunk, DripstoneError, HnswConfig, HnswIndex, IndexedBackend,
    IndexedBackendConfig, LateInteractionIndexedBackend, SPFreshConfig, SearchQuery, VectorIndex,
};

/// The chunk `readme.md#0` of a namespace. Its text names the namespace.
fn readme(namespace: &str) -> Chunk {
    Chunk::new(
        "readme.md",
        0,
        format!("text of {namespace}"),
        vec![1.0_f32, 0.0],
        0,
        9,
        1,
        serde_json::json!({}),
        Some(namespace.to_string()),
    )
    .with_multi_vectors(multi_vectors_from_owned(vec![vec![1.0, 0.0]]))
}

/// The texts that a search in each namespace finds.
async fn found<B: Backend>(backend: &B, tokens: bool) -> Result<[Vec<String>; 2], DripstoneError> {
    let mut found = [Vec::new(), Vec::new()];
    for (texts, namespace) in found.iter_mut().zip(["a", "b"]) {
        let mut query = SearchQuery::new(vec![1.0_f32, 0.0])
            .limit(5)
            .namespace(namespace);
        if tokens {
            query = query.with_multi_vectors(multi_vectors_from_owned(vec![vec![1.0, 0.0]]));
        }
        let hits = backend.search(&query).await?;
        texts.extend(hits.into_iter().map(|hit| hit.chunk.content));
    }
    Ok(found)
}

const A: &str = "text of a";
const B: &str = "text of b";

async fn both_are_found_and_deleted_alone<B2: Backend>(
    backend: B2,
    tokens: bool,
) -> Result<(), DripstoneError> {
    backend.upsert(&[readme("a")]).await?;
    backend.upsert(&[readme("b")]).await?;
    assert_eq!(found(&backend, tokens).await?, [vec![A], vec![B]]);
    backend.delete("readme.md#0", Some("a")).await?;
    assert_eq!(found(&backend, tokens).await?, [vec![], vec![B]]);
    backend.upsert(&[readme("a")]).await?;
    backend.delete_namespace("a").await?;
    assert_eq!(found(&backend, tokens).await?, [vec![], vec![B]]);
    Ok(())
}

async fn open(path: &std::path::Path) -> Result<SqliteBackend, DripstoneError> {
    SqliteBackend::new(SqliteBackendConfig {
        db_path: path.to_path_buf(),
        memory_strategy: MemoryStrategy::QueryOnly,
        ..SqliteBackendConfig::default()
    })
    .await
}

#[tokio::test]
async fn sqlite_keeps_both() -> Result<(), DripstoneError> {
    let folder = tempfile::tempdir().expect("temp folder");
    let path = folder.path().join("chunks.db");
    let backend = open(&path).await?;
    backend.upsert(&[readme("a"), readme("b")]).await?;
    drop(backend);
    let backend = open(&path).await?;
    assert_eq!(found(&backend, false).await?, [vec![A], vec![B]]);
    assert_eq!(backend.count(None).await?, 2);
    both_are_found_and_deleted_alone(backend, false).await
}

async fn indexed(index: Box<dyn VectorIndex>) -> Result<(), DripstoneError> {
    let config = IndexedBackendConfig {
        fallback_to_brute_force: false,
        ..IndexedBackendConfig::default()
    };
    let backend = IndexedBackend::new(MemoryBackend::new(), index, config);
    backend.upsert(&[readme("a"), readme("b")]).await?;
    let records = backend.index().iter_records().await?;
    let ids: Vec<&str> = records.iter().map(|record| record.id.as_ref()).collect();
    assert_eq!(ids, ["readme.md#0", "readme.md#0"]);
    both_are_found_and_deleted_alone(backend, false).await
}

#[tokio::test]
async fn hnsw_keeps_both() -> Result<(), DripstoneError> {
    indexed(Box::new(HnswIndex::new(HnswConfig::default(), 2))).await
}

#[tokio::test]
async fn spfresh_keeps_both() -> Result<(), DripstoneError> {
    indexed(Box::new(CentroidIndex::new(SPFreshConfig::default(), 2))).await
}

#[tokio::test]
async fn late_interaction_keeps_both() -> Result<(), DripstoneError> {
    let backend = LateInteractionIndexedBackend::with_default_index(MemoryBackend::new());
    both_are_found_and_deleted_alone(backend, true).await
}
