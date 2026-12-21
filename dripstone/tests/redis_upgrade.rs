//! Records written on an old Redis read back after the image is replaced by a
//! new one on the same data volume.
//!
//! `./caliche rust test-redis-upgrade` runs `write_records` against the old
//! image and `read_records_back` against the new one. Both are ignored in a
//! plain test run, because neither means anything without the other.
#![cfg(feature = "redis-backend")]

use dripstone::backend::redis::RedisBackend;
use dripstone::search::Filter;
use dripstone::{Chunk, DripstoneError, SearchQuery, traits::Backend};
use serde_json::json;

const NAMESPACE: &str = "volume-upgrade";

async fn connect() -> Result<RedisBackend, DripstoneError> {
    let url = std::env::var("REDIS_URL")
        .map_err(|_| DripstoneError::Misconfiguration("REDIS_URL is not set".to_string()))?;
    RedisBackend::with_prefix(&url, "upgrade-test").await
}

fn record(name: &str, vector: [f32; 4], group: &str) -> Chunk {
    Chunk::new(
        name,
        0,
        format!("text of {name}"),
        vector.to_vec(),
        0,
        0,
        1,
        json!({ "group": group }),
        Some(NAMESPACE.to_string()),
    )
}

/// The ids and scores of a search for `[1, 0, 0, 0]`, best first. Scores are
/// rounded to three decimals.
async fn search(
    backend: &RedisBackend,
    filter: Option<Filter>,
) -> Result<Vec<(String, String)>, DripstoneError> {
    let mut query = SearchQuery::new(vec![1.0, 0.0, 0.0, 0.0])
        .limit(10)
        .namespace(NAMESPACE);
    if let Some(filter) = filter {
        query = query.filter(filter);
    }
    Ok(backend
        .search(&query)
        .await?
        .into_iter()
        .map(|hit| (hit.chunk.id, format!("{:.3}", hit.score)))
        .collect())
}

fn hits(expected: &[(&str, &str)]) -> Vec<(String, String)> {
    expected
        .iter()
        .map(|(id, score)| ((*id).to_string(), (*score).to_string()))
        .collect()
}

#[tokio::test]
#[ignore = "run by ./caliche rust test-redis-upgrade against the old image"]
async fn write_records() -> Result<(), DripstoneError> {
    let backend = connect().await?;
    backend
        .upsert(&[
            record("same", [1.0, 0.0, 0.0, 0.0], "left"),
            record("close", [0.8, 0.6, 0.0, 0.0], "right"),
            record("apart", [0.6, 0.8, 0.0, 0.0], "left"),
        ])
        .await?;
    assert_eq!(backend.count(Some(NAMESPACE)).await?, 3);
    Ok(())
}

#[tokio::test]
#[ignore = "run by ./caliche rust test-redis-upgrade against the new image"]
async fn read_records_back() -> Result<(), DripstoneError> {
    let backend = connect().await?;
    assert_eq!(backend.count(Some(NAMESPACE)).await?, 3);
    assert_eq!(backend.namespaces().await?, [NAMESPACE]);

    let close = backend
        .get("close#0", Some(NAMESPACE))
        .await?
        .ok_or_else(|| DripstoneError::NotFound("close#0".to_string()))?;
    assert_eq!(close.id, "close#0");
    assert_eq!(close.doc_id, "close");
    assert_eq!(close.content, "text of close");
    assert_eq!(close.metadata, json!({ "group": "right" }));
    assert_eq!(close.vector.as_ref(), [0.8, 0.6, 0.0, 0.0]);

    assert_eq!(
        search(&backend, None).await?,
        hits(&[
            ("same#0", "1.000"),
            ("close#0", "0.800"),
            ("apart#0", "0.600")
        ])
    );
    let left = Filter::Equal {
        field: "group".to_string(),
        value: json!("left"),
    };
    assert_eq!(
        search(&backend, Some(left)).await?,
        hits(&[("same#0", "1.000"), ("apart#0", "0.600")])
    );

    // The upgraded volume takes new records, and the document index written by
    // the old release still finds its records.
    backend
        .upsert(&[record("new", [0.0, 0.0, 1.0, 0.0], "right")])
        .await?;
    assert_eq!(backend.delete_document("apart", Some(NAMESPACE)).await?, 1);
    assert_eq!(
        search(&backend, None).await?,
        hits(&[
            ("same#0", "1.000"),
            ("close#0", "0.800"),
            ("new#0", "0.000")
        ])
    );
    Ok(())
}
