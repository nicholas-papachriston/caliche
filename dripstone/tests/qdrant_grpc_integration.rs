#![cfg(feature = "qdrant-grpc-backend")]

mod common;
#[path = "common/incremental.rs"]
mod incremental;

use dripstone::backend::qdrant::{QdrantBackend, QdrantGrpcBackendOptions};
use dripstone::core::{Chunk, Metric, SearchQuery};
use dripstone::embedding::SimilarityMetric;
use dripstone::traits::Backend;
use std::sync::Arc;

#[tokio::test]
async fn test_qdrant_grpc_basic_operations() {
    let grpc_url =
        std::env::var("QDRANT_GRPC_URL").unwrap_or_else(|_| "http://localhost:6334".to_string());

    let mut options = QdrantGrpcBackendOptions::new(grpc_url, 3);
    options.api_key = common::qdrant_api_key();
    let backend: Arc<dyn Backend> = Arc::new(
        QdrantBackend::with_options(options)
            .await
            .expect("failed to create qdrant grpc backend"),
    );

    // Clean up test namespace
    let _ = backend.delete_namespace("test_grpc").await;

    // Upsert a chunk
    let chunk = Chunk::new(
        "test_1",
        0,
        "",
        Arc::from(vec![1.0, 0.0, 0.0].into_boxed_slice()),
        0,
        0,
        1,
        serde_json::json!({}),
        Some("test_grpc".to_string()),
    );

    backend
        .upsert(&[chunk.clone()])
        .await
        .expect("upsert failed");

    // Get the chunk back (Chunk::new uses composite id doc_id#chunk_index)
    let retrieved = backend
        .get("test_1#0", Some("test_grpc"))
        .await
        .expect("get failed")
        .expect("chunk not found");

    assert_eq!(retrieved.id, "test_1#0");
    assert_eq!(
        retrieved.vector,
        Arc::from(vec![1.0, 0.0, 0.0].into_boxed_slice())
    );

    // Search
    let query_vec: Arc<[f32]> = Arc::from(vec![1.0, 0.0, 0.0].into_boxed_slice());
    let query = SearchQuery::new(query_vec)
        .metric(Metric::Cosine)
        .limit(5)
        .namespace("test_grpc");
    let results = backend.search(&query).await.expect("search failed");

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].chunk.id, "test_1#0");

    // Clean up
    backend
        .delete_namespace("test_grpc")
        .await
        .expect("flush failed");
}

#[tokio::test]
async fn test_qdrant_grpc_bulk_operations() {
    let grpc_url =
        std::env::var("QDRANT_GRPC_URL").unwrap_or_else(|_| "http://localhost:6334".to_string());

    let mut options = QdrantGrpcBackendOptions::new(grpc_url, 3);
    options.api_key = common::qdrant_api_key();
    let backend: Arc<dyn Backend> = Arc::new(
        QdrantBackend::with_options(options)
            .await
            .expect("failed to create qdrant grpc backend"),
    );

    // Clean up test namespace
    let _ = backend.delete_namespace("test_grpc_bulk").await;

    // Bulk upsert
    let chunk1 = Chunk::new(
        "bulk_1",
        0,
        "",
        Arc::from(vec![1.0, 0.0, 0.0].into_boxed_slice()),
        0,
        0,
        1,
        serde_json::json!({}),
        Some("test_grpc_bulk".to_string()),
    );
    let chunk2 = Chunk::new(
        "bulk_2",
        0,
        "",
        Arc::from(vec![0.0, 1.0, 0.0].into_boxed_slice()),
        0,
        0,
        1,
        serde_json::json!({}),
        Some("test_grpc_bulk".to_string()),
    );
    let chunk3 = Chunk::new(
        "bulk_3",
        0,
        "",
        Arc::from(vec![0.0, 0.0, 1.0].into_boxed_slice()),
        0,
        0,
        1,
        serde_json::json!({}),
        Some("test_grpc_bulk".to_string()),
    );
    let chunks = vec![chunk1, chunk2, chunk3];

    backend.upsert(&chunks).await.expect("bulk upsert failed");

    // Count
    let count = backend
        .count(Some("test_grpc_bulk"))
        .await
        .expect("count failed");

    assert_eq!(count, 3);

    // List
    let all_chunks = backend
        .list(Some("test_grpc_bulk"), None)
        .await
        .expect("list failed");

    assert_eq!(all_chunks.len(), 3);

    // Clean up
    backend
        .delete_namespace("test_grpc_bulk")
        .await
        .expect("flush failed");
}

/// A collection keeps the distance it was created with, also after its
/// namespace is deleted, so a backend for another distance is refused.
#[tokio::test]
async fn test_qdrant_grpc_rejects_a_stored_distance_that_differs() {
    const NAMESPACE: &str = "test_grpc_mismatch";
    const REFUSED: &str = "backend misconfiguration: qdrant collection embeddings_test_grpc_mismatch \
         uses Euclid distance, but the backend is configured for Manhattan; ";
    let grpc_url =
        std::env::var("QDRANT_GRPC_URL").unwrap_or_else(|_| "http://localhost:6334".to_string());
    let connect = async |distance| {
        let mut options = QdrantGrpcBackendOptions::new(grpc_url.clone(), 2);
        options.api_key = common::qdrant_api_key();
        options.distance = distance;
        QdrantBackend::with_options(options)
            .await
            .expect("failed to create qdrant grpc backend")
    };
    let chunk = Chunk::new(
        "kept",
        0,
        "",
        vec![1.0, 0.0],
        0,
        0,
        1,
        serde_json::json!({}),
        Some(NAMESPACE.to_string()),
    );
    let query = |metric| {
        SearchQuery::new(vec![1.0, 0.0])
            .metric(metric)
            .limit(5)
            .namespace(NAMESPACE)
    };

    let euclidean = connect(SimilarityMetric::Euclidean).await;
    euclidean
        .upsert(&[chunk.clone()])
        .await
        .expect("upsert failed");

    let manhattan = connect(SimilarityMetric::Manhattan).await;
    let search = manhattan
        .search(&query(Metric::Manhattan))
        .await
        .expect_err("the search ranks by Euclid");
    assert!(search.to_string().starts_with(REFUSED), "{search}");
    let upsert = manhattan
        .upsert(&[chunk.clone()])
        .await
        .expect_err("the upsert goes to a Euclid collection");
    assert!(upsert.to_string().starts_with(REFUSED), "{upsert}");

    let kept = euclidean
        .search(&query(Metric::Euclidean))
        .await
        .expect("search failed");
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].chunk.id, "kept#0");

    manhattan
        .delete_namespace(NAMESPACE)
        .await
        .expect("flush failed");
    let after_delete = manhattan
        .upsert(&[chunk])
        .await
        .expect_err("the collection keeps its distance");
    assert!(
        after_delete.to_string().starts_with(REFUSED),
        "{after_delete}"
    );
}

/// Another client deletes the collection. A running store with incremental
/// indexing puts back the whole document, not only the chunk that changed.
#[tokio::test]
async fn test_qdrant_grpc_restores_a_deleted_collection() -> Result<(), dripstone::DripstoneError> {
    const NAMESPACE: &str = "test_grpc_restore";
    let grpc_url =
        std::env::var("QDRANT_GRPC_URL").unwrap_or_else(|_| "http://localhost:6334".to_string());
    let mut options = QdrantGrpcBackendOptions::new(grpc_url.clone(), 3);
    options.api_key = common::qdrant_api_key();
    let (store, embedder) = incremental::incremental(QdrantBackend::with_options(options).await?);
    let _ = store.delete_namespace(NAMESPACE).await;

    incremental::ingest(&store, NAMESPACE, incremental::TEXTS).await?;
    embedder.take();
    incremental::ingest(&store, NAMESPACE, incremental::TEXTS).await?;
    assert_eq!(embedder.take(), Vec::<String>::new());

    let deleted = qdrant_client::Qdrant::from_url(&grpc_url)
        .api_key(common::qdrant_api_key())
        .build()
        .expect("failed to create the other client")
        .delete_collection("embeddings_test_grpc_restore")
        .await
        .expect("delete failed");
    assert!(deleted.result);

    incremental::ingest(&store, NAMESPACE, incremental::TEXTS).await?;
    assert_eq!(
        incremental::stored(&store, NAMESPACE).await?,
        incremental::all_stored()
    );
    assert_eq!(embedder.take(), incremental::TEXTS);
    store.delete_namespace(NAMESPACE).await
}
