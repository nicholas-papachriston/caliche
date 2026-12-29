//! `SQLite` backend: metadata filters on the in-memory search path (`LoadAll`),
//! and searches while the cache holds only a part of the store.
//!
//! Full DB round-trips use rkyv for `Chunk` rows (metadata as JSON text in the archived layout);
//! filter semantics for `search_in_db` are covered by unit tests in `backend/sqlite/mod.rs`.

use dripstone::DripstoneError;
use dripstone::backend::sqlite::{MemoryStrategy, SqliteBackend, SqliteBackendConfig};
use dripstone::core::{Chunk, Metric, SearchQuery};
use dripstone::search::Filter;
use dripstone::traits::Backend;
use serde_json::json;
use tempfile::NamedTempFile;

fn sample_chunk(doc_id: &str, vec_seed: f32, category: &str) -> Chunk {
    let v: Vec<f32> = (0..8).map(|i| (i as f32 + vec_seed) / 100.0).collect();
    Chunk::new(
        doc_id,
        0,
        format!("content {doc_id}"),
        v,
        0,
        10,
        1,
        json!({ "category": category, "tier": "pro" }),
        None,
    )
}

#[tokio::test]
async fn sqlite_load_all_cache_search_respects_metadata_filter() {
    let file = NamedTempFile::new().expect("temp db");
    let path = file.path().to_path_buf();
    let config = SqliteBackendConfig {
        db_path: path,
        memory_strategy: MemoryStrategy::LoadAll,
        max_connections: 2,
        table_name: "vectors".to_string(),
        ensure_schema: true,
    };
    let backend = SqliteBackend::new(config).await.expect("backend");

    let chunks = vec![sample_chunk("x", 3.0, "A"), sample_chunk("y", 4.0, "B")];
    backend.upsert(&chunks).await.expect("upsert");

    let filter = Filter::And {
        left: Box::new(Filter::Equal {
            field: "category".to_string(),
            value: json!("A"),
        }),
        right: Box::new(Filter::Equal {
            field: "tier".to_string(),
            value: json!("pro"),
        }),
    };
    let qv: Vec<f32> = (0..8).map(|i| i as f32 / 100.0).collect();
    let query = SearchQuery {
        vector: qv.into(),
        limit: 10,
        metric: Metric::Cosine,
        namespace: None,
        filter: Some(filter),
        hybrid_weight: None,
        sparse_vector: None,
        include_content: true,
        include_vectors: false,
        query_multi_vectors: None,
        maxsim: None,
    };

    let results = backend.search(&query).await.expect("search");
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].chunk.doc_id, "x");
}

#[tokio::test]
async fn sqlite_load_all_search_without_filter_returns_all() {
    let file = NamedTempFile::new().expect("temp db");
    let config = SqliteBackendConfig {
        db_path: file.path().to_path_buf(),
        memory_strategy: MemoryStrategy::LoadAll,
        max_connections: 2,
        table_name: "vectors".to_string(),
        ensure_schema: true,
    };
    let backend = SqliteBackend::new(config).await.expect("backend");

    let chunks = vec![sample_chunk("p", 1.0, "x"), sample_chunk("q", 2.0, "y")];
    backend.upsert(&chunks).await.expect("upsert");

    let qv: Vec<f32> = (0..8).map(|i| i as f32 / 100.0).collect();
    let query = SearchQuery {
        vector: qv.into(),
        limit: 10,
        metric: Metric::Cosine,
        namespace: None,
        filter: None,
        hybrid_weight: None,
        sparse_vector: None,
        include_content: true,
        include_vectors: false,
        query_multi_vectors: None,
        maxsim: None,
    };

    let results = backend.search(&query).await.expect("search");
    assert_eq!(results.len(), 2);
}

/// A store whose cache holds two chunks.
async fn small_cache(path: &std::path::Path) -> Result<SqliteBackend, DripstoneError> {
    SqliteBackend::new(SqliteBackendConfig {
        db_path: path.to_path_buf(),
        memory_strategy: MemoryStrategy::WriteThrough {
            max_cache_size: 2,
            ttl_secs: None,
        },
        ..SqliteBackendConfig::default()
    })
    .await
}

fn chunk_at(doc_id: &str, vector: [f32; 2]) -> Chunk {
    let metadata = json!({});
    Chunk::new(doc_id, 0, doc_id, vector.to_vec(), 0, 1, 1, metadata, None)
}

async fn nearest(backend: &SqliteBackend) -> Result<Vec<String>, DripstoneError> {
    let query = SearchQuery::new(vec![1.0_f32, 0.0]).limit(1);
    let hits = backend.search(&query).await?;
    Ok(hits.into_iter().map(|hit| hit.chunk.id).collect())
}

#[tokio::test]
async fn search_finds_the_nearest_chunk_outside_the_cache() {
    let folder = tempfile::tempdir().expect("temp folder");
    let backend = small_cache(&folder.path().join("chunks.db"))
        .await
        .expect("open");
    for (doc_id, vector) in [
        ("near", [1.0, 0.0]),
        ("far", [0.0, 1.0]),
        ("further", [-1.0, 0.0]),
    ] {
        let chunk = chunk_at(doc_id, vector);
        backend.upsert(&[chunk]).await.expect("upsert");
    }
    assert_eq!(nearest(&backend).await.expect("search"), ["near#0"]);
}

#[tokio::test]
async fn search_after_a_restart_finds_chunks_stored_before() {
    let folder = tempfile::tempdir().expect("temp folder");
    let path = folder.path().join("chunks.db");
    let before = small_cache(&path).await.expect("open");
    let near = chunk_at("near", [1.0, 0.0]);
    before.upsert(&[near]).await.expect("upsert");
    drop(before);
    let after = small_cache(&path).await.expect("open");
    let far = chunk_at("far", [0.0, 1.0]);
    after.upsert(&[far]).await.expect("upsert");
    assert_eq!(nearest(&after).await.expect("search"), ["near#0"]);
}

#[tokio::test]
async fn an_update_in_a_full_lazy_cache_replaces_the_chunk() {
    let folder = tempfile::tempdir().expect("folder");
    let backend = SqliteBackend::new(SqliteBackendConfig {
        db_path: folder.path().join("chunks.db"),
        memory_strategy: MemoryStrategy::LazyLRU {
            max_cache_size: 1,
            ttl_secs: None,
        },
        ..SqliteBackendConfig::default()
    })
    .await
    .expect("backend");
    let mut chunk = sample_chunk("x", 3.0, "before");
    backend.upsert(&[chunk.clone()]).await.expect("upsert");
    chunk.content = "the new text".to_string();
    backend.upsert(&[chunk]).await.expect("update");

    let stored = backend.get("x#0", None).await.expect("get");
    let hits = backend
        .search(&SearchQuery::new(vec![1.0; 8]).limit(10))
        .await
        .expect("search");

    assert_eq!(stored.map(|c| c.content).as_deref(), Some("the new text"));
    let texts: Vec<_> = hits.iter().map(|hit| hit.chunk.content.as_str()).collect();
    assert_eq!(texts, ["the new text"]);
}

/// A chunk that another program deleted is still read as long as it is in the
/// cache, so this shows how many chunks are in it.
#[tokio::test]
async fn a_new_chunk_makes_room_in_a_full_cache() {
    let (max_cache_size, ttl_secs) = (2, None);
    for memory_strategy in [
        MemoryStrategy::LazyLRU {
            max_cache_size,
            ttl_secs,
        },
        MemoryStrategy::WriteThrough {
            max_cache_size,
            ttl_secs,
        },
    ] {
        let folder = tempfile::tempdir().expect("folder");
        let config = SqliteBackendConfig {
            db_path: folder.path().join("chunks.db"),
            memory_strategy: memory_strategy.clone(),
            ..SqliteBackendConfig::default()
        };
        let backend = SqliteBackend::new(config.clone()).await.expect("backend");
        let names = ["first", "second", "third"];
        for name in names {
            let chunk = sample_chunk(name, 1.0, "a");
            backend.upsert(&[chunk]).await.expect("upsert");
        }
        // The lazy cache takes a new chunk only when it is read.
        backend.get("third#0", None).await.expect("get");

        let elsewhere = SqliteBackend::new(config).await.expect("second backend");
        let mut cached = Vec::new();
        for name in names {
            let id = format!("{name}#0");
            elsewhere.delete(&id, None).await.expect("delete");
            if backend.get(&id, None).await.expect("get").is_some() {
                cached.push(name);
            }
        }
        assert_eq!(cached, ["second", "third"], "{memory_strategy:?}");
    }
}

/// A chunk that another program deleted is still read as long as it is in the
/// cache, so this shows which chunks are in it.
#[tokio::test]
async fn an_update_in_a_full_cache_keeps_the_other_chunks_in_it() {
    let (max_cache_size, ttl_secs) = (2, None);
    for memory_strategy in [
        MemoryStrategy::LazyLRU {
            max_cache_size,
            ttl_secs,
        },
        MemoryStrategy::WriteThrough {
            max_cache_size,
            ttl_secs,
        },
    ] {
        let folder = tempfile::tempdir().expect("folder");
        let config = SqliteBackendConfig {
            db_path: folder.path().join("chunks.db"),
            memory_strategy: memory_strategy.clone(),
            ..SqliteBackendConfig::default()
        };
        let backend = SqliteBackend::new(config.clone()).await.expect("backend");
        let mut edited = sample_chunk("edited", 1.0, "a");
        let other = sample_chunk("other", 1.0, "b");
        backend
            .upsert(&[edited.clone(), other])
            .await
            .expect("upsert");
        // The other chunk is now the one that was not used for longest.
        backend.get("edited#0", None).await.expect("get");

        edited.content = "the new text".to_string();
        backend.upsert(&[edited]).await.expect("update");

        let elsewhere = SqliteBackend::new(config).await.expect("second backend");
        elsewhere.delete("other#0", None).await.expect("delete");
        let other = backend.get("other#0", None).await.expect("get other");
        let edited = backend.get("edited#0", None).await.expect("get edited");
        assert!(other.is_some(), "{memory_strategy:?}");
        assert_eq!(
            edited.map(|chunk| chunk.content).as_deref(),
            Some("the new text"),
            "{memory_strategy:?}"
        );
    }
}
