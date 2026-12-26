//! Records written on an old Chroma read back after the image is replaced by a
//! new one on the same data volume: the same chunks, vectors and scores.
//!
//! `./caliche rust test-chroma-upgrade` runs `write_records` against the old
//! image, `read_records_back` against the new one, and `read_after_a_restart`
//! after a restart of the new one. All are ignored in a plain test run,
//! because none means anything without the others.
#![cfg(feature = "chroma-backend")]

use dripstone::backend::chroma::{ChromaBackend, ChromaBackendOptions};
use dripstone::search::Filter;
use dripstone::{Chunk, DripstoneError, Metric, SearchQuery, traits::Backend};
use serde_json::json;

const PREFIX: &str = "upgrade-test_";
/// A few records with scores that can be checked by hand.
const SMALL: &str = "small";
/// The same records in a collection with Chroma's default space, `l2`.
const L2: &str = "small-l2";
/// Chroma writes its index to disk every 1000 records, so this collection has
/// one part in the index file and one part that is not in it yet.
const LARGE: &str = "large";
const LARGE_COUNT: usize = 1200;

fn variable(name: &str) -> Result<String, DripstoneError> {
    std::env::var(name).map_err(|_| DripstoneError::Misconfiguration(format!("{name} is not set")))
}

async fn connect() -> Result<ChromaBackend, DripstoneError> {
    let mut options = ChromaBackendOptions::new(variable("CHROMA_URL")?);
    options.collection_prefix = Some(PREFIX.to_string());
    ChromaBackend::with_options(options).await
}

fn record(namespace: &str, name: &str, vector: Vec<f32>, group: &str) -> Chunk {
    Chunk::new(
        name,
        0,
        format!("text of {name}"),
        vector,
        0,
        0,
        1,
        // Chroma 1.5 refuses `#`, `$` and empty keys. It never sees these keys:
        // Dripstone stores the metadata of a chunk as one JSON text.
        json!({ "group": group, "weight": 0.25, "$schema": 7, "#tag": true, "": null }),
        Some(namespace.to_string()),
    )
}

fn small(namespace: &str) -> [Chunk; 3] {
    [
        record(namespace, "same", vec![1.0, 0.0, 0.0, 0.0], "left"),
        record(namespace, "close", vec![0.8, 0.6, 0.0, 0.0], "right"),
        record(namespace, "apart", vec![0.6, 0.8, 0.0, 0.0], "left"),
    ]
}

/// A vector that differs for each seed and is the same in every run.
fn vector(seed: usize) -> Vec<f32> {
    (0..16)
        .map(|place| {
            let step = (seed * 7919 + place * 4733 + seed * place * 31) % 10_007;
            step as f32 / 10_007.0 - 0.5
        })
        .collect()
}

fn large() -> Vec<Chunk> {
    (0..LARGE_COUNT)
        .map(|seed| record(LARGE, &format!("n{seed:04}"), vector(seed), "many"))
        .collect()
}

/// Every stored chunk as JSON, ordered by ID.
async fn stored(
    backend: &ChromaBackend,
    namespace: &str,
) -> Result<Vec<serde_json::Value>, DripstoneError> {
    as_json(&backend.list(Some(namespace), None).await?)
}

fn as_json(chunks: &[Chunk]) -> Result<Vec<serde_json::Value>, DripstoneError> {
    let mut chunks: Vec<&Chunk> = chunks.iter().collect();
    chunks.sort_by(|a, b| a.id.cmp(&b.id));
    chunks
        .into_iter()
        .map(|chunk| serde_json::to_value(chunk).map_err(DripstoneError::from))
        .collect()
}

/// The ids and scores of a search for `[1, 0, 0, 0]`, best first. Scores are
/// rounded to three decimals.
async fn search(
    backend: &ChromaBackend,
    namespace: &str,
    metric: Metric,
    filter: Option<Filter>,
) -> Result<Vec<(String, String)>, DripstoneError> {
    let mut query = SearchQuery::new(vec![1.0, 0.0, 0.0, 0.0])
        .limit(10)
        .metric(metric)
        .namespace(namespace);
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

/// The large collection as JSON: every chunk, and the ids and exact scores of
/// 20 searches. Chroma returns the vectors of a `cosine` collection at length
/// 1, so they are compared with what the old release returned.
async fn large_state(backend: &ChromaBackend) -> Result<String, DripstoneError> {
    let mut all = Vec::new();
    for seed in 0..20 {
        let query = SearchQuery::new(vector(seed * 59 + 3))
            .limit(10)
            .namespace(LARGE);
        let found = backend.search(&query).await?;
        assert_eq!(found.len(), 10, "search {seed}");
        all.push(
            found
                .into_iter()
                .map(|hit| (hit.chunk.id, hit.score.to_bits()))
                .collect::<Vec<_>>(),
        );
    }
    let chunks = stored(backend, LARGE).await?;
    assert_eq!(chunks.len(), LARGE_COUNT);
    Ok(serde_json::to_string(&(all, chunks))?)
}

fn state_before() -> Result<String, DripstoneError> {
    std::fs::read_to_string(variable("CHROMA_STATE")?).map_err(file_error)
}

fn file_error(error: std::io::Error) -> DripstoneError {
    DripstoneError::storage(format!("state file: {error}"))
}

#[tokio::test]
#[ignore = "run by ./caliche rust test-chroma-upgrade against the old image"]
async fn write_records() -> Result<(), DripstoneError> {
    // Dripstone creates collections with `cosine`. Another client can leave
    // the space out, and then it is `l2`.
    let collections = format!(
        "{}/api/v2/tenants/default_tenant/databases/default_database/collections",
        variable("CHROMA_URL")?
    );
    reqwest::Client::new()
        .post(collections)
        .json(&json!({ "name": format!("{PREFIX}{L2}") }))
        .send()
        .await?
        .error_for_status()?;

    let backend = connect().await?;
    backend.upsert(&small(SMALL)).await?;
    backend.upsert(&small(L2)).await?;
    for part in large().chunks(100) {
        backend.upsert(part).await?;
    }
    assert_eq!(backend.count(Some(LARGE)).await?, LARGE_COUNT);
    std::fs::write(variable("CHROMA_STATE")?, large_state(&backend).await?).map_err(file_error)
}

#[tokio::test]
#[ignore = "run by ./caliche rust test-chroma-upgrade against the new image"]
async fn read_records_back() -> Result<(), DripstoneError> {
    let backend = connect().await?;
    let mut namespaces = backend.namespaces().await?;
    namespaces.sort();
    assert_eq!(namespaces, [LARGE, SMALL, L2]);
    assert_eq!(stored(&backend, SMALL).await?, as_json(&small(SMALL))?);
    assert_eq!(stored(&backend, L2).await?, as_json(&small(L2))?);

    assert_eq!(
        search(&backend, SMALL, Metric::Cosine, None).await?,
        hits(&[
            ("same#0", "1.000"),
            ("close#0", "0.800"),
            ("apart#0", "0.600")
        ])
    );
    let close = Filter::Equal {
        field: "doc_id".to_string(),
        value: json!("close"),
    };
    assert_eq!(
        search(&backend, SMALL, Metric::Cosine, Some(close)).await?,
        hits(&[("close#0", "0.800")])
    );
    assert_eq!(
        search(&backend, L2, Metric::Euclidean, None).await?,
        hits(&[
            ("same#0", "1.000"),
            ("close#0", "0.613"),
            ("apart#0", "0.528")
        ])
    );
    assert!(large_state(&backend).await? == state_before()?);

    // The upgraded store takes new records and edits.
    for (namespace, metric) in [(SMALL, Metric::Cosine), (L2, Metric::Euclidean)] {
        let edited = record(namespace, "close", vec![0.0, 1.0, 0.0, 0.0], "right");
        backend.upsert(&[edited]).await?;
        assert_eq!(backend.delete_document("apart", Some(namespace)).await?, 1);
        assert_eq!(search(&backend, namespace, metric, None).await?.len(), 2);
    }
    Ok(())
}

#[tokio::test]
#[ignore = "run by ./caliche rust test-chroma-upgrade after a restart of the new image"]
async fn read_after_a_restart() -> Result<(), DripstoneError> {
    let backend = connect().await?;
    // "close" was written by the new release, with its `#`, `$` and empty keys.
    let [same, ..] = small(SMALL);
    let edited = record(SMALL, "close", vec![0.0, 1.0, 0.0, 0.0], "right");
    assert_eq!(stored(&backend, SMALL).await?, as_json(&[same, edited])?);
    assert_eq!(
        search(&backend, SMALL, Metric::Cosine, None).await?,
        hits(&[("same#0", "1.000"), ("close#0", "0.000")])
    );
    assert_eq!(
        search(&backend, L2, Metric::Euclidean, None).await?,
        hits(&[("same#0", "1.000"), ("close#0", "0.414")])
    );
    assert!(large_state(&backend).await? == state_before()?);
    Ok(())
}
