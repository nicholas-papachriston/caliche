#![cfg(feature = "qdrant-grpc-backend")]

mod common;
#[path = "common/incremental.rs"]
mod incremental;

use dripstone::backend::qdrant::{QdrantBackend, QdrantGrpcBackendOptions};
use dripstone::core::{Chunk, Metric, SearchQuery};
use dripstone::embedding::SimilarityMetric;
use dripstone::traits::Backend;
use qdrant_client::Qdrant;
use qdrant_client::qdrant::{PointStruct, ScrollPointsBuilder, UpsertPointsBuilder, Value};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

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

fn grpc_url() -> String {
    std::env::var("QDRANT_GRPC_URL").unwrap_or_else(|_| "http://localhost:6334".to_string())
}

/// The first chunk of a document whose ID has a space.
fn notes(namespace: &str, text: &str, vector: [f32; 3]) -> Chunk {
    Chunk::new(
        "my notes.md",
        0,
        text,
        vector.to_vec(),
        0,
        text.len(),
        1,
        serde_json::json!({}),
        Some(namespace.to_string()),
    )
}

/// The stored texts, sorted.
async fn texts(
    backend: &QdrantBackend,
    namespace: &str,
) -> Result<Vec<String>, dripstone::DripstoneError> {
    let chunks = backend.list(Some(namespace), None).await?;
    let mut texts: Vec<String> = chunks.into_iter().map(|chunk| chunk.content).collect();
    texts.sort();
    Ok(texts)
}

#[tokio::test]
async fn test_qdrant_grpc_replaces_a_stored_chunk() -> Result<(), dripstone::DripstoneError> {
    const NAMESPACE: &str = "test_grpc_replace";
    let mut options = QdrantGrpcBackendOptions::new(grpc_url(), 3);
    options.api_key = common::qdrant_api_key();
    let backend = QdrantBackend::with_options(options).await?;
    let _ = backend.delete_namespace(NAMESPACE).await;

    backend
        .upsert(&[notes(NAMESPACE, "The limit is 10.", [1.0, 0.0, 0.0])])
        .await?;
    backend
        .upsert(&[notes(NAMESPACE, "The limit is 11.", [0.0, 1.0, 0.0])])
        .await?;

    assert_eq!(texts(&backend, NAMESPACE).await?, ["The limit is 11."]);
    let query = SearchQuery::new(vec![1.0, 1.0, 0.0])
        .limit(5)
        .namespace(NAMESPACE);
    let hits = backend.search(&query).await?;
    let found: Vec<&str> = hits.iter().map(|hit| hit.chunk.content.as_str()).collect();
    assert_eq!(found, ["The limit is 11."]);
    let kept = backend.get("my notes.md#0", Some(NAMESPACE)).await?;
    let kept = kept.expect("the chunk is stored");
    assert_eq!(kept.content, "The limit is 11.");
    assert_eq!(kept.vector.as_ref(), [0.0, 1.0, 0.0]);

    backend.delete("my notes.md#0", Some(NAMESPACE)).await?;
    assert_eq!(texts(&backend, NAMESPACE).await?, Vec::<String>::new());
    backend.delete_namespace(NAMESPACE).await
}

/// Store the point of the notes twice more, as earlier versions left it: under
/// other point IDs, with an older text and an older time.
async fn add_older_copies(
    client: &Qdrant,
    collection: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let points = client
        .scroll(ScrollPointsBuilder::new(collection).with_payload(true))
        .await?
        .result;
    let mut payload = points
        .into_iter()
        .map(|point| point.payload)
        .find(|payload| {
            payload["__dripstone_original_id"]
                .as_str()
                .is_some_and(|id| id == "my notes.md#0")
        })
        .ok_or("the notes are not stored")?;
    let metadata = payload["metadata"]
        .as_str()
        .ok_or("the metadata is not a string")?
        .replace("The limit is 10.", "The limit is 9.");
    payload.insert("metadata".to_string(), Value::from(metadata));
    payload.insert(
        "updated_at".to_string(),
        Value::from("2020-01-01T00:00:00Z"),
    );
    let copies = [1_u64, 2]
        .map(|id| PointStruct::new(id, vec![0.0, 0.0, 1.0], payload.clone()))
        .to_vec();
    client
        .upsert_points(UpsertPointsBuilder::new(collection, copies).wait(true))
        .await?;
    Ok(())
}

#[tokio::test]
async fn test_qdrant_grpc_removes_the_copies_of_earlier_versions()
-> Result<(), dripstone::DripstoneError> {
    const NAMESPACE: &str = "test_grpc_copies";
    const COLLECTION: &str = "embeddings_test_grpc_copies";
    let mut options = QdrantGrpcBackendOptions::new(grpc_url(), 3);
    options.api_key = common::qdrant_api_key();
    let backend = QdrantBackend::with_options(options).await?;
    let client = Qdrant::from_url(&grpc_url())
        .api_key(common::qdrant_api_key())
        .build()
        .expect("failed to create the other client");
    let _ = backend.delete_namespace(NAMESPACE).await;

    let mut other = notes(NAMESPACE, "Another file.", [1.0, 0.0, 0.0]);
    other.id = "my notes.md.bak#0".to_string();
    let first = notes(NAMESPACE, "The limit is 10.", [1.0, 0.0, 0.0]);
    backend.upsert(&[other, first]).await?;
    add_older_copies(&client, COLLECTION)
        .await
        .expect("add the older copies");
    let newest = backend.get("my notes.md#0", Some(NAMESPACE)).await?;
    assert_eq!(
        newest.map(|chunk| chunk.content).as_deref(),
        Some("The limit is 10.")
    );

    let second = notes(NAMESPACE, "The limit is 11.", [0.0, 1.0, 0.0]);
    backend.upsert(&[second]).await?;
    assert_eq!(
        texts(&backend, NAMESPACE).await?,
        ["Another file.", "The limit is 11."]
    );

    add_older_copies(&client, COLLECTION)
        .await
        .expect("add the older copies");
    backend.delete("my notes.md#0", Some(NAMESPACE)).await?;
    assert_eq!(texts(&backend, NAMESPACE).await?, ["Another file."]);
    backend.delete_namespace(NAMESPACE).await
}

#[tokio::test]
async fn test_qdrant_grpc_stores_every_batch() -> Result<(), dripstone::DripstoneError> {
    const NAMESPACE: &str = "test_grpc_batches";
    let mut options = QdrantGrpcBackendOptions::new(grpc_url(), 3);
    options.api_key = common::qdrant_api_key();
    options.batch_size = Some(2);
    let backend = QdrantBackend::with_options(options).await?;
    let client = Qdrant::from_url(&grpc_url())
        .api_key(common::qdrant_api_key())
        .build()
        .expect("failed to create the other client");
    let _ = backend.delete_namespace(NAMESPACE).await;
    let last = |text: &str| notes(NAMESPACE, text, [1.0, 0.0, 0.0]);
    backend.upsert(&[last("The limit is 10.")]).await?;
    add_older_copies(&client, "embeddings_test_grpc_batches")
        .await
        .expect("add the older copies");

    let mut chunks: Vec<Chunk> = (1..5).map(|n| last(&format!("File {n}."))).collect();
    for (n, chunk) in chunks.iter_mut().enumerate() {
        chunk.id = format!("file-{n}#0");
    }
    chunks.push(last("The limit is 11."));
    backend.upsert(&chunks).await?;

    assert_eq!(
        texts(&backend, NAMESPACE).await?,
        [
            "File 1.",
            "File 2.",
            "File 3.",
            "File 4.",
            "The limit is 11."
        ]
    );
    backend.delete_namespace(NAMESPACE).await
}

/// A proxy to Qdrant that breaks every connection once the server has sent
/// 4 KiB: small answers arrive, a page of 200 point IDs does not.
async fn breaking_proxy() -> std::io::Result<String> {
    const LIMIT: usize = 4 * 1024;
    let url = grpc_url();
    let server = url.split("://").last().unwrap_or_default().to_string();
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let proxy = format!("http://{}", listener.local_addr()?);
    tokio::spawn(async move {
        let sent = Arc::new(AtomicUsize::new(0));
        while let Ok((client, _)) = listener.accept().await {
            let (server, sent) = (server.clone(), Arc::clone(&sent));
            tokio::spawn(async move {
                let (mut from_client, mut to_client) = client.into_split();
                let (mut from_server, mut to_server) =
                    TcpStream::connect(server).await?.into_split();
                let requests = tokio::io::copy(&mut from_client, &mut to_server);
                let answers = async {
                    let mut buffer = [0; 4096];
                    loop {
                        let read = from_server.read(&mut buffer).await?;
                        let total = sent.fetch_add(read, Ordering::Relaxed) + read;
                        if read == 0 || total > LIMIT {
                            return std::io::Result::Ok(());
                        }
                        to_client.write_all(&buffer[..read]).await?;
                    }
                };
                tokio::select! { _ = requests => {}, _ = answers => {} }
                std::io::Result::Ok(())
            });
        }
    });
    Ok(proxy)
}

#[tokio::test]
async fn test_qdrant_grpc_reports_a_page_that_cannot_be_read()
-> Result<(), dripstone::DripstoneError> {
    const NAMESPACE: &str = "test_grpc_unread_page";
    let backend = |url: String| {
        let mut options = QdrantGrpcBackendOptions::new(url, 3);
        options.api_key = common::qdrant_api_key();
        QdrantBackend::with_options(options)
    };
    let direct = backend(grpc_url()).await?;
    let _ = direct.delete_namespace(NAMESPACE).await;
    let chunks: Vec<Chunk> = (0..200)
        .map(|n| {
            let mut chunk = notes(NAMESPACE, &"A line.", [1.0, 0.0, 0.0]);
            chunk.id = format!("my notes.md#{n}");
            chunk
        })
        .collect();
    direct.upsert(&chunks).await?;

    let broken = backend(breaking_proxy().await.expect("proxy")).await?;
    let deleted = broken.delete_document("my notes.md", Some(NAMESPACE)).await;
    assert!(deleted.is_err(), "{deleted:?}");
    let broken = backend(breaking_proxy().await.expect("proxy")).await?;
    let deleted = broken.delete_namespace(NAMESPACE).await;
    assert!(deleted.is_err(), "{deleted:?}");

    assert_eq!(direct.count(Some(NAMESPACE)).await?, 200);
    let deleted = direct
        .delete_document("my notes.md", Some(NAMESPACE))
        .await?;
    assert_eq!(deleted, 200);
    direct.delete_namespace(NAMESPACE).await?;
    direct.delete_namespace("test_grpc_never_created").await
}
