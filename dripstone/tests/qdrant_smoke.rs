#![cfg(feature = "qdrant-backend")]

mod common;
#[path = "common/incremental.rs"]
mod incremental;

macro_rules! errorln {
    ($($arg:tt)*) => {{
        let mut output = std::io::stderr().lock();
        let _ = std::io::Write::write_fmt(&mut output, format_args!($($arg)*));
        let _ = std::io::Write::write_all(&mut output, b"\n");
    }};
}

use dripstone::backend::qdrant::{QdrantBackendOptions, QdrantHttpBackend};
use dripstone::{Chunk, DripstoneError, Metric, SearchQuery, traits::Backend};
use serde_json::json;
use std::sync::Arc;
use time::OffsetDateTime;

const DEFAULT_QDRANT_URL: &str = "http://127.0.0.1:6333";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn qdrant_backend_smoke() -> Result<(), DripstoneError> {
    let url =
        std::env::var("EMBEDDING_QDRANT_URL").unwrap_or_else(|_| DEFAULT_QDRANT_URL.to_owned());
    let namespace = format!(
        "qdrant-func-{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    );

    let api_key = common::qdrant_api_key();

    // QdrantBackendOptions still uses SimilarityMetric
    // Create options with default (SimilarityMetric::Cosine is the default)
    let mut options = QdrantBackendOptions::new(url.clone(), 6);
    options.collection_prefix = Some("test_".to_string());
    options.api_key = api_key;

    let backend: Arc<dyn Backend> = match QdrantHttpBackend::with_options(options).await {
        Ok(backend) => Arc::new(backend),
        Err(error) => {
            errorln!("skipping qdrant backend smoke test: {error}");
            return Ok(());
        }
    };

    // The constructor probed the server, so any error from here fails the test.
    backend.delete_namespace(&namespace).await?;

    let mut chunks = Vec::new();
    for index in 0..8 {
        let vector = build_vector(index);
        let chunk = Chunk::new(
            format!("item-{index}"),
            0,
            "",
            vector,
            0,
            0,
            1,
            json!({
                "segment": if index % 2 == 0 { "alpha" } else { "beta" },
                "ordinal": index
            }),
            Some(namespace.clone()),
        );
        chunks.push(chunk);
    }
    backend.upsert(&chunks).await?;

    // `Chunk::new` names a chunk `{doc_id}#{chunk_index}`, so item-3's id is `item-3#0`.
    let stored = backend
        .get("item-3#0", Some(&namespace))
        .await?
        .ok_or_else(|| DripstoneError::NotFound("item-3#0".to_string()))?;
    assert_eq!(stored.id, "item-3#0");

    let count = backend.count(Some(&namespace)).await?;
    assert_eq!(count, 8);

    let namespaces = backend.namespaces().await?;
    assert!(
        namespaces.iter().any(|value| value == namespace.as_str()),
        "expected namespace to be discoverable"
    );

    let query = SearchQuery::new(build_vector(4))
        .metric(Metric::Cosine)
        .limit(5)
        .namespace(&namespace);
    let search = backend.search(&query).await?;
    assert!(
        !search.is_empty(),
        "similarity search should return results"
    );

    use dripstone::core::SearchResult;
    use dripstone::search::Filter;
    let query_filtered = SearchQuery::new(build_vector(5))
        .metric(Metric::Cosine)
        .limit(5)
        .namespace(&namespace)
        .filter(Filter::Equal {
            field: "segment".to_string(),
            value: json!("beta"),
        });
    // Client-side filtering for min_score
    let filtered: Vec<SearchResult> = backend
        .search(&query_filtered)
        .await?
        .into_iter()
        .filter(|r| r.score >= 0.1)
        .collect();
    assert!(
        filtered.iter().all(|entry| !entry.chunk.metadata.is_null()),
        "metadata should be preserved"
    );
    assert!(
        filtered
            .iter()
            .all(|entry| entry.chunk.namespace.as_deref() == Some(namespace.as_str())),
        "unexpected namespace in filtered results"
    );

    let _ = backend.delete_namespace(&namespace).await;

    Ok(())
}

/// `delete_namespace` deletes the collection on this backend. A store with
/// incremental indexing puts back the whole document after it.
#[tokio::test]
async fn qdrant_backend_restores_a_deleted_collection() -> Result<(), DripstoneError> {
    let url =
        std::env::var("EMBEDDING_QDRANT_URL").unwrap_or_else(|_| DEFAULT_QDRANT_URL.to_owned());
    let namespace = format!(
        "qdrant-restore-{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    );
    let mut options = QdrantBackendOptions::new(url, 3);
    options.collection_prefix = Some("test_".to_string());
    options.api_key = common::qdrant_api_key();
    let backend = match QdrantHttpBackend::with_options(options).await {
        Ok(backend) => backend,
        Err(error) => {
            errorln!("skipping qdrant restore test: {error}");
            return Ok(());
        }
    };
    let (store, embedder) = incremental::incremental(backend);

    incremental::ingest(&store, &namespace, incremental::TEXTS).await?;
    embedder.take();
    incremental::ingest(&store, &namespace, incremental::TEXTS).await?;
    assert_eq!(embedder.take(), Vec::<String>::new());

    store.delete_namespace(&namespace).await?;
    incremental::ingest(&store, &namespace, incremental::TEXTS).await?;
    assert_eq!(
        incremental::stored(&store, &namespace).await?,
        incremental::all_stored()
    );
    assert_eq!(embedder.take(), incremental::TEXTS);
    store.delete_namespace(&namespace).await
}

/// In strict mode Qdrant refuses a filter on a field without an index, and
/// its answer can contain the words "not found".
#[tokio::test]
async fn qdrant_backend_reports_a_refused_filter() -> Result<(), DripstoneError> {
    let url =
        std::env::var("EMBEDDING_QDRANT_URL").unwrap_or_else(|_| DEFAULT_QDRANT_URL.to_owned());
    let namespace = format!(
        "qdrant-strict-{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    );
    let mut options = QdrantBackendOptions::new(url.clone(), 2);
    options.collection_prefix = Some("test_".to_string());
    options.api_key = common::qdrant_api_key();
    let backend = match QdrantHttpBackend::with_options(options).await {
        Ok(backend) => backend,
        Err(error) => {
            errorln!("skipping qdrant strict mode test: {error}");
            return Ok(());
        }
    };
    let chunk = Chunk::new(
        "notes.md",
        0,
        "",
        vec![1.0, 0.0],
        0,
        0,
        1,
        json!({}),
        Some(namespace.clone()),
    );
    backend.upsert(&[chunk]).await?;
    set_strict_mode(&url, &namespace, true).await?;

    let document = backend.delete_document("notes.md", Some(&namespace)).await;
    let by_id = backend.delete("notes.md#0", Some(&namespace)).await;
    let read = backend.get("notes.md#0", Some(&namespace)).await;

    assert!(document.is_err(), "{document:?}");
    assert!(by_id.is_err(), "{by_id:?}");
    assert!(read.is_err(), "{read:?}");
    errorln!("Qdrant answered: {document:?}");
    set_strict_mode(&url, &namespace, false).await?;
    assert_eq!(backend.count(Some(&namespace)).await?, 1);
    let deleted = backend
        .delete_document("notes.md", Some(&namespace))
        .await?;
    assert_eq!(deleted, 1);
    backend.delete_namespace(&namespace).await
}

async fn set_strict_mode(url: &str, namespace: &str, on: bool) -> Result<(), DripstoneError> {
    let config = json!({ "strict_mode_config": {
        "enabled": on, "unindexed_filtering_retrieve": !on
    } });
    let mut request = reqwest::Client::new()
        .patch(format!("{url}/collections/test_{namespace}"))
        .header("content-type", "application/json")
        .body(config.to_string());
    if let Some(key) = common::qdrant_api_key() {
        request = request.header("api-key", key);
    }
    request.send().await?.error_for_status()?;
    Ok(())
}

fn build_vector(seed: usize) -> Vec<f32> {
    (0..6)
        .map(|offset| ((seed + offset) as f32 * 0.01) % 1.0)
        .collect()
}
