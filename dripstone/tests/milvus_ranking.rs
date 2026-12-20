#![cfg(feature = "milvus-backend")]

macro_rules! errorln {
    ($($arg:tt)*) => {{
        let mut output = std::io::stderr().lock();
        let _ = std::io::Write::write_fmt(&mut output, format_args!($($arg)*));
        let _ = std::io::Write::write_all(&mut output, b"\n");
    }};
}

use dripstone::backend::milvus::{MilvusBackend, MilvusBackendOptions};
use dripstone::{Chunk, DripstoneError, Metric, SearchQuery, traits::Backend};
use serde_json::json;
use time::OffsetDateTime;

const DEFAULT_MILVUS_URL: &str = "http://127.0.0.1:19530";

/// The query is `[1, 0]`. Against it the three stored vectors score:
///
/// | id     | vector       | COSINE | IP  | L2 (squared) | L2 score |
/// |--------|--------------|--------|-----|--------------|----------|
/// | `a#0`  | `[2, 0]`     | 1.0    | 2.0 | 1.0          | 0.5      |
/// | `b#0`  | `[0.6, 0.8]` | 0.6    | 0.6 | 0.8          | 0.527864 |
/// | `c#0`  | `[0, 1]`     | 0.0    | 0.0 | 2.0          | 0.414214 |
///
/// Milvus reports the squared L2 distance; the L2 score is `1 / (1 + d)` on
/// its square root.
const VECTORS: [(&str, [f32; 2]); 3] = [("a", [2.0, 0.0]), ("b", [0.6, 0.8]), ("c", [0.0, 1.0])];

async fn ranked(
    metric_type: &str,
    metric: Metric,
) -> Result<Option<Vec<(String, f32)>>, DripstoneError> {
    let url =
        std::env::var("EMBEDDING_MILVUS_URL").unwrap_or_else(|_| DEFAULT_MILVUS_URL.to_string());
    let options = MilvusBackendOptions {
        endpoint: url,
        collection_prefix: Some("ranking_".to_string()),
        vector_dimension: 2,
        index_type: Some("FLAT".to_string()),
        metric_type: Some(metric_type.to_string()),
        nlist: Some(1),
        timeout: None,
        batch_size: None,
        retry_config: None,
        flush_policy: None,
    };
    let backend = match MilvusBackend::with_options(options).await {
        Ok(backend) => backend,
        Err(error) => {
            errorln!("skipping milvus ranking test: {error}");
            return Ok(None);
        }
    };

    let namespace = format!(
        "ranking-{}-{}",
        metric_type.to_lowercase(),
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    );
    let chunks: Vec<Chunk> = VECTORS
        .iter()
        .map(|(doc_id, vector)| {
            Chunk::new(
                *doc_id,
                0,
                "",
                vector.to_vec(),
                0,
                0,
                1,
                json!({}),
                Some(namespace.clone()),
            )
        })
        .collect();
    backend.upsert(&chunks).await?;

    let query = SearchQuery::new(vec![1.0, 0.0])
        .metric(metric)
        .limit(3)
        .namespace(&namespace);
    let hits = backend.search(&query).await;
    backend.delete_namespace(&namespace).await?;
    Ok(Some(
        hits?
            .into_iter()
            .map(|hit| (hit.chunk.id, hit.score))
            .collect(),
    ))
}

fn assert_ranking(metric_type: &str, actual: &[(String, f32)], expected: &[(&str, f32)]) {
    let ids: Vec<&str> = actual.iter().map(|(id, _)| id.as_str()).collect();
    let expected_ids: Vec<&str> = expected.iter().map(|(id, _)| *id).collect();
    assert_eq!(ids, expected_ids, "{metric_type}: nearest first");
    for ((id, score), (_, want)) in actual.iter().zip(expected) {
        assert!(
            (score - want).abs() < 1e-5,
            "{metric_type}: {id} scored {score}, expected {want}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cosine_ranks_the_nearest_vector_first() -> Result<(), DripstoneError> {
    if let Some(hits) = ranked("COSINE", Metric::Cosine).await? {
        assert_ranking("COSINE", &hits, &[("a#0", 1.0), ("b#0", 0.6), ("c#0", 0.0)]);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inner_product_ranks_the_nearest_vector_first() -> Result<(), DripstoneError> {
    if let Some(hits) = ranked("IP", Metric::DotProduct).await? {
        assert_ranking("IP", &hits, &[("a#0", 2.0), ("b#0", 0.6), ("c#0", 0.0)]);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn l2_ranks_the_nearest_vector_first() -> Result<(), DripstoneError> {
    if let Some(hits) = ranked("L2", Metric::Euclidean).await? {
        assert_ranking(
            "L2",
            &hits,
            &[("b#0", 0.527_864), ("a#0", 0.5), ("c#0", 0.414_213_6)],
        );
    }
    Ok(())
}
