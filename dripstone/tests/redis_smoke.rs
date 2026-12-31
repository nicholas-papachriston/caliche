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

/// `*`, `?` and `[1]` in the name of a namespace are not a pattern.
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
    let names = ["team*", "team1", "team?", "team[1]"];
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
    backend.delete_namespace("team?").await?;
    backend.delete_namespace("team[1]").await?;
    assert_eq!(backend.namespaces().await?, ["team1"]);
    // The list of the chunks of a document is a key of its own.
    let document = "doc of team1";
    assert_eq!(backend.delete_document(document, Some("team1")).await?, 1);
    backend.delete_namespace("team1").await
}

/// `:vec:` and `:doc:` are also in the names of the keys.
#[ignore = "requires a Redis server at REDIS_URL; run with --ignored"]
#[tokio::test]
async fn a_namespace_name_can_hold_the_marks_of_a_key() -> Result<(), DripstoneError> {
    let url = std::env::var("REDIS_URL")
        .map_err(|_| DripstoneError::configuration("set REDIS_URL to run this test"))?;
    let prefix = format!(
        "marks-{}:",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    );
    let backend = RedisBackend::with_prefix(&url, &prefix).await?;
    let names = ["team", "team:doc:b", "team:vec", "team:vec:b"];
    for name in names {
        let docs = ["one", "two"].map(|doc| build_chunk(format!("{doc} of {name}"), name, 1, 6));
        backend.upsert(&docs).await?;
    }
    assert_eq!(backend.namespaces().await?, names);
    assert_eq!(backend.count(None).await?, 8);
    for (at, name) in names.into_iter().enumerate() {
        let query = SearchQuery::new(vec![1.0; 6]).namespace(name).limit(9);
        let mut found: Vec<String> = backend
            .search(&query)
            .await?
            .into_iter()
            .map(|hit| hit.chunk.doc_id)
            .collect();
        found.sort();
        assert_eq!(found, [format!("one of {name}"), format!("two of {name}")]);

        let document = format!("one of {name}");
        assert_eq!(backend.delete_document(&document, Some(name)).await?, 1);
        assert_eq!(backend.count(Some(name)).await?, 1);
        backend.delete_namespace(name).await?;
        assert_eq!(backend.namespaces().await?, names[at + 1..]);
        for other in &names[at + 1..] {
            assert_eq!(backend.count(Some(other)).await?, 2);
        }
    }

    // `team` with the ID `b:vec:c#0` has the key of `team:vec:b` with `c#0`.
    let stored = build_chunk("c".to_string(), "team:vec:b", 1, 6);
    backend.upsert(&[stored]).await?;
    let same_key = build_chunk("b:vec:c".to_string(), "team", 1, 6);
    let error = backend.upsert(&[same_key]).await.err();
    let error = error.map(|error| error.to_string()).unwrap_or_default();
    assert!(error.contains("in use by another namespace"), "{error}");
    assert!(backend.get("b:vec:c#0", Some("team")).await?.is_none());
    backend.delete("b:vec:c#0", Some("team")).await?;
    assert_eq!(backend.count(Some("team:vec:b")).await?, 1);
    backend.delete_namespace("team:vec:b").await
}

/// The chunks of one call are compared with each other too, and the set of a
/// document can hold an ID that leads to the key of another namespace.
#[ignore = "requires a Redis server at REDIS_URL; run with --ignored"]
#[tokio::test]
async fn a_key_of_another_namespace_is_left_alone() -> Result<(), DripstoneError> {
    let url = std::env::var("REDIS_URL")
        .map_err(|_| DripstoneError::configuration("set REDIS_URL to run this test"))?;
    let prefix = format!("keys-{}:", OffsetDateTime::now_utc().unix_timestamp_nanos());
    let backend = RedisBackend::with_prefix(&url, &prefix).await?;
    let other = build_chunk("c".to_string(), "team:vec:b", 1, 6);
    let same_key = build_chunk("b:vec:c".to_string(), "team", 1, 6);
    for both in [[other.clone(), same_key.clone()], [same_key, other.clone()]] {
        let error = backend.upsert(&both).await.err();
        let error = error.map(|error| error.to_string()).unwrap_or_default();
        assert!(error.contains("in use by another namespace"), "{error}");
        assert_eq!(backend.count(None).await?, 0);
    }

    // The same chunk twice is no conflict.
    backend.upsert(&[other.clone(), other]).await?;
    let own = build_chunk("one".to_string(), "team", 1, 6);
    backend.upsert(&[own]).await?;
    let mut redis = redis::Client::open(url)?
        .get_multiplexed_async_connection()
        .await?;
    let _: () = redis::cmd("SADD")
        .arg(format!("{prefix}team:doc:one"))
        .arg("b:vec:c#0")
        .query_async(&mut redis)
        .await?;
    assert_eq!(backend.delete_document("one", Some("team")).await?, 1);
    assert_eq!(backend.count(Some("team")).await?, 0);
    assert_eq!(backend.count(Some("team:vec:b")).await?, 1);
    backend.delete_namespace("team:vec:b").await
}
