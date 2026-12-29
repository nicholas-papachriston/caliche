//! Records on the Weaviate of the example compose file outlive `down` and `up`.
//!
//! `./caliche rust test-weaviate-restart` runs `write_records`, then `down` and
//! `up`, then `read_records_back`. Both are ignored in a plain test run,
//! because neither means anything without the other.
#![cfg(feature = "weaviate-backend")]

use dripstone::backend::weaviate::{WeaviateBackend, WeaviateBackendOptions};
use dripstone::{Chunk, DripstoneError, SearchQuery, traits::Backend};
use serde_json::json;

const NAMESPACE: &str = "restart";

async fn connect() -> Result<WeaviateBackend, DripstoneError> {
    let base_url = std::env::var("EMBEDDING_WEAVIATE_URL").map_err(|_| {
        DripstoneError::Misconfiguration("EMBEDDING_WEAVIATE_URL is not set".to_string())
    })?;
    WeaviateBackend::with_options(WeaviateBackendOptions {
        base_url,
        class_prefix: Some("test_".to_string()),
        vector_dimension: 4,
        api_key: None,
        timeout: None,
        batch_size: None,
        retry_config: None,
    })
    .await
}

fn record(name: &str, vector: [f32; 4]) -> Chunk {
    Chunk::new(
        name,
        0,
        format!("text of {name}"),
        vector.to_vec(),
        0,
        0,
        1,
        json!({ "name": name }),
        Some(NAMESPACE.to_string()),
    )
}

#[tokio::test]
#[ignore = "run by ./caliche rust test-weaviate-restart before down"]
async fn write_records() -> Result<(), DripstoneError> {
    let backend = connect().await?;
    backend
        .upsert(&[
            record("same", [1.0, 0.0, 0.0, 0.0]),
            record("close", [0.8, 0.6, 0.0, 0.0]),
        ])
        .await?;
    assert_eq!(backend.count(Some(NAMESPACE)).await?, 2);
    Ok(())
}

#[tokio::test]
#[ignore = "run by ./caliche rust test-weaviate-restart after down and up"]
async fn read_records_back() -> Result<(), DripstoneError> {
    let backend = connect().await?;
    let query = SearchQuery::new(vec![1.0, 0.0, 0.0, 0.0])
        .limit(10)
        .namespace(NAMESPACE);
    let found: Vec<_> = backend
        .search(&query)
        .await?
        .into_iter()
        .map(|hit| {
            let score = format!("{:.3}", hit.score);
            (hit.chunk.id, hit.chunk.content, hit.chunk.metadata, score)
        })
        .collect();
    let expected = [("same", "1.000"), ("close", "0.800")].map(|(name, score)| {
        (
            format!("{name}#0"),
            format!("text of {name}"),
            json!({ "name": name }),
            score.to_string(),
        )
    });
    assert_eq!(found, expected);
    Ok(())
}
