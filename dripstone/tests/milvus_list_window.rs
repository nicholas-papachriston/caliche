#![cfg(feature = "milvus-backend")]

macro_rules! errorln {
    ($($arg:tt)*) => {{
        let mut output = std::io::stderr().lock();
        let _ = std::io::Write::write_fmt(&mut output, format_args!($($arg)*));
        let _ = std::io::Write::write_all(&mut output, b"\n");
    }};
}

use dripstone::backend::milvus::{MilvusBackend, MilvusBackendOptions};
use dripstone::{Chunk, DripstoneError, traits::Backend};
use serde_json::json;
use time::OffsetDateTime;

const DEFAULT_MILVUS_URL: &str = "http://127.0.0.1:19530";

/// Milvus returns at most 16 384 rows from one query.
const WINDOW: usize = 16_384;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn list_fails_rather_than_cut_a_namespace_above_the_query_window()
-> Result<(), DripstoneError> {
    let url =
        std::env::var("EMBEDDING_MILVUS_URL").unwrap_or_else(|_| DEFAULT_MILVUS_URL.to_string());
    let options = MilvusBackendOptions {
        endpoint: url,
        collection_prefix: Some("window_".to_string()),
        vector_dimension: 2,
        index_type: Some("FLAT".to_string()),
        metric_type: Some("L2".to_string()),
        nlist: Some(1),
        timeout: None,
        batch_size: Some(5_000),
        retry_config: None,
        flush_policy: None,
    };
    let backend = match MilvusBackend::with_options(options).await {
        Ok(backend) => backend,
        Err(error) => {
            errorln!("skipping milvus list window test: {error}");
            return Ok(());
        }
    };

    let namespace = format!(
        "window-{}",
        OffsetDateTime::now_utc().unix_timestamp_nanos()
    );
    let chunks: Vec<Chunk> = (0..=WINDOW)
        .map(|index| {
            #[expect(clippy::cast_precision_loss, reason = "index is below 2^24")]
            let x = index as f32;
            Chunk::new(
                format!("item-{index}"),
                0,
                "",
                vec![x, 1.0],
                0,
                0,
                1,
                json!({}),
                Some(namespace.clone()),
            )
        })
        .collect();
    backend.upsert(&chunks).await?;
    let result = check_window(&backend, &namespace).await;
    backend.delete_namespace(&namespace).await?;
    result
}

async fn check_window(backend: &MilvusBackend, namespace: &str) -> Result<(), DripstoneError> {
    let expected_error = "milvus namespace window-";
    assert_eq!(backend.count(Some(namespace)).await?, 16_385);

    assert_eq!(
        backend.list(Some(namespace), Some(WINDOW)).await?.len(),
        16_384
    );

    for limit in [Some(16_385), Some(20_000), None] {
        let error = backend.list(Some(namespace), limit).await.map_or_else(
            |error| error.to_string(),
            |chunks| format!("returned {} chunks", chunks.len()),
        );
        assert!(
            error.contains(expected_error) && error.contains("holds 16385 records"),
            "limit {limit:?}: unexpected error {error}"
        );
    }

    backend.delete("item-0#0", Some(namespace)).await?;
    assert_eq!(backend.count(Some(namespace)).await?, 16_384);
    assert_eq!(
        backend.list(Some(namespace), Some(20_000)).await?.len(),
        16_384
    );
    assert_eq!(backend.list(Some(namespace), None).await?.len(), 16_384);
    Ok(())
}
