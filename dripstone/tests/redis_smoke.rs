#![cfg(feature = "redis-backend")]

mod common;

use common::build_chunk;
use dripstone::DripstoneError;
use dripstone::backend::redis::RedisBackend;
use dripstone::core::{Metric, SearchQuery};
use dripstone::traits::Backend;
use std::sync::Arc;
use time::OffsetDateTime;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn redis_backend_smoke() -> Result<(), DripstoneError> {
    let url = std::env::var("REDIS_URL").unwrap_or_else(|_| common::redis_url_local());
    let namespace = format!(
        "redis-func-{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    );

    let backend: Arc<dyn Backend> =
        Arc::new(RedisBackend::with_prefix(&url, namespace.as_str()).await?);

    backend.delete_namespace(&namespace).await?;

    let chunk = build_chunk("doc-1".to_string(), &namespace, 1, 6);
    backend.upsert(&[chunk]).await?;

    let fetched = backend
        .get("doc-1#0", Some(&namespace))
        .await?
        .ok_or_else(|| DripstoneError::NotFound("doc-1".to_string()))?;
    assert_eq!(fetched.id, "doc-1#0");

    let listed = backend.list(Some(&namespace), None).await?;
    assert_eq!(listed.len(), 1);

    let query = SearchQuery {
        vector: Arc::from(vec![0.001, 0.002, 0.003, 0.004, 0.005, 0.006].into_boxed_slice()),
        limit: 3,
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
    let search_results = backend.search(&query).await?;
    assert!(!search_results.is_empty());

    backend.delete_namespace(namespace.as_str()).await?;

    Ok(())
}

/// `*` and `[1]` in the name of a namespace are not a pattern.
#[ignore = "requires a Redis server at REDIS_URL; run with --ignored"]
#[tokio::test]
async fn a_namespace_name_is_not_a_pattern() -> Result<(), DripstoneError> {
    let url = std::env::var("REDIS_URL")
        .map_err(|_| DripstoneError::configuration("set REDIS_URL to run this test"))?;
    let prefix = format!(
        "pattern-{}:",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    );
    let backend = RedisBackend::with_prefix(&url, &prefix).await?;
    let names = ["team*", "team1", "team[1]"];
    for name in names {
        let chunk = build_chunk(format!("doc of {name}"), name, 1, 6);
        backend.upsert(&[chunk]).await?;
    }
    for name in names {
        let query = SearchQuery::new(vec![1.0; 6]).namespace(name).limit(9);
        let found: Vec<String> = backend
            .search(&query)
            .await?
            .into_iter()
            .map(|hit| hit.chunk.doc_id)
            .collect();
        assert_eq!(found, [format!("doc of {name}")]);
        assert_eq!(backend.count(Some(name)).await?, 1);
    }
    backend.delete_namespace("team*").await?;
    backend.delete_namespace("team[1]").await?;
    assert_eq!(backend.namespaces().await?, ["team1"]);
    backend.delete_namespace("team1").await
}
