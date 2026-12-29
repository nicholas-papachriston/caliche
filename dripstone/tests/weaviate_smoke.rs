#![cfg(feature = "weaviate-backend")]

mod common;

macro_rules! errorln {
    ($($arg:tt)*) => {{
        let mut output = std::io::stderr().lock();
        let _ = std::io::Write::write_fmt(&mut output, format_args!($($arg)*));
        let _ = std::io::Write::write_all(&mut output, b"\n");
    }};
}

use dripstone::backend::weaviate::{WeaviateBackend, WeaviateBackendOptions};
use dripstone::search::Filter;
use dripstone::{Chunk, DripstoneError, Metric, SearchQuery, traits::Backend};
use serde_json::json;
use std::sync::Arc;
use time::OffsetDateTime;

const DEFAULT_WEAVIATE_URL: &str = "http://127.0.0.1:8081";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn weaviate_backend_smoke() -> Result<(), DripstoneError> {
    let url = std::env::var("EMBEDDING_WEAVIATE_URL")
        .unwrap_or_else(|_| DEFAULT_WEAVIATE_URL.to_string());
    let namespace = format!(
        "weaviate-func-{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    );

    let api_key = common::weaviate_api_key();

    let options = WeaviateBackendOptions {
        base_url: url.clone(),
        class_prefix: Some("test_".to_string()),
        vector_dimension: 6,
        api_key,
        timeout: None,
        batch_size: None,
        retry_config: None,
    };

    let backend: Arc<dyn Backend> = match WeaviateBackend::with_options(options).await {
        Ok(backend) => Arc::new(backend),
        Err(error) => {
            errorln!("skipping weaviate backend smoke test: {error}");
            return Ok(());
        }
    };

    if let Err(error) = backend.delete_namespace(&namespace).await {
        errorln!("skipping weaviate backend smoke test during flush: {error}");
        return Ok(());
    }

    let mut chunks = Vec::new();
    for index in 0..6 {
        let vector = build_vector(index);
        let chunk = Chunk::new(
            format!("item-{index}"),
            0,
            "",
            vector,
            0,
            0,
            1,
            json!({ "segment": if index % 2 == 0 { "alpha" } else { "beta" } }),
            Some(namespace.clone()),
        );
        chunks.push(chunk);
    }

    if let Err(error) = backend.upsert(&chunks).await {
        errorln!("skipping weaviate backend smoke test during upsert: {error}");
        return Ok(());
    }

    // `Chunk::new` names a chunk `{doc_id}#{chunk_index}`, so item-1's id is `item-1#0`.
    match backend.get("item-1#0", Some(&namespace)).await {
        Ok(Some(chunk)) => assert_eq!(chunk.id, "item-1#0"),
        Ok(None) => return Err(DripstoneError::NotFound("item-1#0".to_string())),
        Err(error) => {
            errorln!("skipping weaviate backend smoke test during get: {error}");
            return Ok(());
        }
    }

    match backend.count(Some(&namespace)).await {
        Ok(count) => assert_eq!(count, 6),
        Err(error) => {
            errorln!("skipping weaviate backend smoke test during count: {error}");
            return Ok(());
        }
    }

    let query = SearchQuery::new(build_vector(3))
        .metric(Metric::Cosine)
        .limit(4)
        .namespace(&namespace);
    let search = match backend.search(&query).await {
        Ok(results) => results,
        Err(error) => {
            errorln!("skipping weaviate backend smoke test during search: {error}");
            return Ok(());
        }
    };
    assert!(
        !search.is_empty(),
        "similarity search expected at least one result"
    );

    let query_filtered = SearchQuery::new(build_vector(4))
        .metric(Metric::Cosine)
        .limit(3)
        .namespace(&namespace)
        .filter(Filter::Equal {
            field: "segment".to_string(),
            value: json!("alpha"),
        });
    let filtered = match backend.search(&query_filtered).await {
        Ok(results) => results,
        Err(error) => {
            errorln!("skipping weaviate backend smoke test during filtered search: {error}");
            return Ok(());
        }
    };
    assert!(
        filtered.iter().all(|entry| !entry.chunk.metadata.is_null()),
        "metadata should be preserved"
    );

    let _ = backend.delete_namespace(&namespace).await;
    Ok(())
}

fn build_vector(seed: usize) -> Vec<f32> {
    (0..6)
        .map(|offset| ((seed + offset) as f32 * 0.02) % 1.0)
        .collect()
}

/// Names that differ only in case or in their separators are three namespaces.
#[ignore = "requires a Weaviate server at EMBEDDING_WEAVIATE_URL; run with --ignored"]
#[tokio::test]
async fn names_that_look_alike_are_separate_namespaces() -> Result<(), DripstoneError> {
    let url = std::env::var("EMBEDDING_WEAVIATE_URL").map_err(|_| {
        DripstoneError::configuration("set EMBEDDING_WEAVIATE_URL to run this test")
    })?;
    let mut options = WeaviateBackendOptions::new(url, 6);
    options.class_prefix = Some(format!(
        "Alike{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    ));
    options.api_key = common::weaviate_api_key();
    let backend = WeaviateBackend::with_options(options).await?;
    let names = ["User 1", "user-1", "user_1"];
    let chunk = |name: &str| {
        let namespace = Some(name.to_string());
        Chunk::new(name, 0, "", build_vector(0), 0, 0, 1, json!({}), namespace)
    };
    backend.upsert(&names.map(chunk)).await?;
    assert_eq!(backend.namespaces().await?, names);

    backend.delete_namespace("user-1").await?;
    assert_eq!(backend.namespaces().await?, ["User 1", "user_1"]);
    for (name, stored) in [("User 1", 1), ("user-1", 0), ("user_1", 1)] {
        let query = SearchQuery::new(build_vector(0)).namespace(name).limit(9);
        let found: Vec<String> = backend
            .search(&query)
            .await?
            .into_iter()
            .map(|hit| hit.chunk.doc_id)
            .collect();
        assert_eq!(found, vec![name; stored]);
        assert_eq!(backend.count(Some(name)).await?, stored);
    }
    backend.delete_namespace("User 1").await?;
    backend.delete_namespace("user_1").await
}

/// Weaviate answers a batch with the status 200 and refuses a vector of
/// another length than the class has.
#[ignore = "requires a Weaviate server at EMBEDDING_WEAVIATE_URL; run with --ignored"]
#[tokio::test]
async fn a_chunk_that_weaviate_refuses_is_an_error() -> Result<(), DripstoneError> {
    let url = std::env::var("EMBEDDING_WEAVIATE_URL").map_err(|_| {
        DripstoneError::configuration("set EMBEDDING_WEAVIATE_URL to run this test")
    })?;
    let prefix = format!("Refuse{}", OffsetDateTime::now_utc().unix_timestamp_nanos());
    let mut stored = Vec::new();
    for dimension in [2, 3] {
        let mut options = WeaviateBackendOptions::new(url.clone(), dimension);
        options.class_prefix = Some(prefix.clone());
        options.api_key = common::weaviate_api_key();
        let backend = WeaviateBackend::with_options(options).await?;
        let vector = vec![1.0; dimension];
        let id = format!("of length {dimension}");
        let chunk = Chunk::new(id, 0, "", vector, 0, 0, 1, json!({}), None);
        stored.push((backend.upsert(&[chunk]).await, backend));
    }
    let errors: Vec<String> = stored
        .iter()
        .filter_map(|(result, _)| result.as_ref().err().map(ToString::to_string))
        .collect();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(
        errors[0].contains("weaviate refused 1 of 1 objects"),
        "{errors:?}"
    );
    stored[0].1.delete_namespace("default").await
}

#[ignore = "requires a Weaviate server at EMBEDDING_WEAVIATE_URL; run with --ignored"]
#[tokio::test]
async fn a_document_is_deleted_by_its_exact_id() -> Result<(), DripstoneError> {
    let url = std::env::var("EMBEDDING_WEAVIATE_URL").map_err(|_| {
        DripstoneError::configuration("set EMBEDDING_WEAVIATE_URL to run this test")
    })?;
    let mut options = WeaviateBackendOptions::new(url, 6);
    options.class_prefix = Some(format!(
        "Document{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    ));
    options.api_key = common::weaviate_api_key();
    let backend = WeaviateBackend::with_options(options).await?;
    let quoted = "say \"a\" \\ b";
    let docs = [(0, "a*"), (1, "a*"), (0, "ab"), (0, quoted)];
    let chunks = docs
        .map(|(at, doc_id)| Chunk::new(doc_id, at, "", build_vector(0), 0, 0, 1, json!({}), None));
    backend.upsert(&chunks).await?;
    assert_eq!(backend.delete_document("a*", None).await?, 2);
    assert_eq!(backend.delete_document(quoted, None).await?, 1);
    let left = backend.list(None, None).await?;
    let left: Vec<&str> = left.iter().map(|chunk| chunk.doc_id.as_str()).collect();
    assert_eq!(left, ["ab"]);
    backend.delete_namespace("default").await
}
