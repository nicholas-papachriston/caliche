#![cfg(feature = "chroma-backend")]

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

use dripstone::DripstoneError;
use dripstone::backend::chroma::{ChromaBackend, ChromaBackendOptions};
use dripstone::core::{Chunk, Metric, SearchQuery};
use dripstone::traits::Backend;
use serde_json::json;
use std::sync::Arc;
use time::OffsetDateTime;

const DEFAULT_CHROMA_URL: &str = "http://127.0.0.1:8000";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chroma_backend_smoke() -> Result<(), DripstoneError> {
    let url =
        std::env::var("EMBEDDING_CHROMA_URL").unwrap_or_else(|_| DEFAULT_CHROMA_URL.to_string());
    let namespace = format!(
        "chroma-func-{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    );

    let options = ChromaBackendOptions {
        base_url: url.clone(),
        api_key: common::chroma_api_key(),
        collection_prefix: Some("test_".to_string()),
        expected_dimension: Some(6),
        timeout: None,
        batch_size: None,
        retry_config: None,
    };

    let backend: Arc<dyn Backend> = match ChromaBackend::with_options(options).await {
        Ok(backend) => Arc::new(backend),
        Err(error) => {
            errorln!("skipping chroma backend smoke test: {error}");
            return Ok(());
        }
    };

    // The constructor probed the server, so any error from here fails the test.
    backend.delete_namespace(namespace.as_str()).await?;

    let mut chunks = Vec::new();
    for index in 0..6 {
        let vector = build_vector(index);
        let chunk = Chunk::new(
            format!("item-{index}"),
            0,
            format!("Content {index}"),
            vector,
            0,
            12,
            1,
            json!({ "segment": if index % 2 == 0 { "alpha" } else { "beta" } }),
            Some(namespace.clone()),
        );
        chunks.push(chunk);
    }

    backend.upsert(&chunks).await?;

    let stored = backend
        .get("item-1#0", Some(namespace.as_str()))
        .await?
        .ok_or_else(|| DripstoneError::NotFound("item-1#0".to_string()))?;
    assert_eq!(stored.id, "item-1#0");

    assert_eq!(backend.count(Some(namespace.as_str())).await?, 6);

    let query_vector = build_vector(3);
    let query = SearchQuery {
        vector: query_vector.clone().into(),
        limit: 4,
        metric: Metric::Cosine,
        namespace: Some(namespace.clone()),
        filter: None,
        hybrid_weight: None,
        sparse_vector: None,
        include_content: true,
        include_vectors: false,
        query_multi_vectors: None,
        maxsim: None,
    };
    let search = backend.search(&query).await?;
    assert!(
        !search.is_empty(),
        "similarity search expected at least one result"
    );

    use dripstone::search::Filter;
    let filter = Filter::Equal {
        field: "segment".to_string(),
        value: json!("alpha"),
    };
    let query_filtered = SearchQuery {
        vector: build_vector(4).into(),
        limit: 3,
        metric: Metric::Cosine,
        namespace: Some(namespace.clone()),
        filter: Some(filter),
        hybrid_weight: None,
        sparse_vector: None,
        include_content: true,
        include_vectors: false,
        query_multi_vectors: None,
        maxsim: None,
    };
    let filtered = backend.search(&query_filtered).await?;
    let segments: Vec<_> = filtered
        .iter()
        .map(|entry| entry.chunk.metadata["segment"].clone())
        .collect();
    assert_eq!(segments, ["alpha", "alpha", "alpha"]);

    let _ = backend.delete_namespace(namespace.as_str()).await;
    Ok(())
}

/// An edited chunk replaces the stored one: its text, its vector and its
/// metadata. An incremental ingest stores the edit too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn chroma_backend_replaces_a_stored_chunk() -> Result<(), DripstoneError> {
    let url =
        std::env::var("EMBEDDING_CHROMA_URL").unwrap_or_else(|_| DEFAULT_CHROMA_URL.to_string());
    let namespace = format!(
        "chroma-replace-{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    );
    let mut options = ChromaBackendOptions::new(url);
    options.api_key = common::chroma_api_key();
    options.collection_prefix = Some("test_".to_string());
    let backend = match ChromaBackend::with_options(options).await {
        Ok(backend) => backend,
        Err(error) => {
            errorln!("skipping chroma replace test: {error}");
            return Ok(());
        }
    };
    let chunk = |text: &str, vector: [f32; 3], metadata| {
        Chunk::new(
            "notes",
            0,
            text,
            vector.to_vec(),
            0,
            text.len(),
            1,
            metadata,
            Some(namespace.clone()),
        )
    };
    let first = chunk("The limit is 10.", [1.0, 0.0, 0.0], json!({ "page": 1 }));
    let second = chunk("The limit is 11.", [0.0, 1.0, 0.0], json!(null));
    backend.upsert(&[first]).await?;
    backend.upsert(&[second]).await?;
    let kept = backend.get("notes#0", Some(namespace.as_str())).await?;
    let kept = kept.expect("the chunk is stored");
    assert_eq!(kept.content, "The limit is 11.");
    assert_eq!(kept.vector.as_ref(), [0.0, 1.0, 0.0]);
    assert_eq!(kept.metadata, json!(null));
    assert_eq!(backend.count(Some(namespace.as_str())).await?, 1);

    let (store, embedder) = incremental::incremental(backend);
    incremental::ingest(&store, &namespace, incremental::TEXTS).await?;
    assert_eq!(
        incremental::stored(&store, &namespace).await?,
        incremental::all_stored()
    );
    assert_eq!(embedder.take(), incremental::TEXTS);
    let edited = [
        incremental::TEXTS[0],
        "The limit is 11 requests.",
        incremental::TEXTS[2],
    ];
    incremental::ingest(&store, &namespace, edited).await?;
    assert_eq!(
        incremental::stored(&store, &namespace).await?,
        edited.map(|text| Some(text.to_string()))
    );
    assert_eq!(embedder.take(), [edited[1]]);
    store.delete_namespace(&namespace).await
}

fn build_vector(seed: usize) -> Vec<f32> {
    (0..6)
        .map(|offset| ((seed + offset) as f32 * 0.02) % 1.0)
        .collect()
}
