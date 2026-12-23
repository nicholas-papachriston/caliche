//! Deleting a document from SQLite deletes that document only.

use async_trait::async_trait;
use dripstone::backend::sqlite::{MemoryStrategy, SqliteBackend, SqliteBackendConfig};
use dripstone::core::FullTextQuery;
use dripstone::{Backend, Chunk, Dripstone, DripstoneError, Embedder, FullTextIndexedBackend};

#[derive(Debug)]
struct NoEmbedder;

#[async_trait]
impl Embedder for NoEmbedder {
    async fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, DripstoneError> {
        Ok(vec![vec![1.0, 0.0]; texts.len()])
    }

    async fn embed_query(&self, _query: &str) -> Result<Vec<f32>, DripstoneError> {
        Ok(vec![1.0, 0.0])
    }

    fn dimension(&self) -> usize {
        2
    }

    fn name(&self) -> &str {
        "none"
    }
}

type Store = Dripstone<FullTextIndexedBackend<SqliteBackend>, NoEmbedder>;

async fn open(path: &std::path::Path) -> Result<Store, DripstoneError> {
    let sqlite = SqliteBackend::new(SqliteBackendConfig {
        db_path: path.to_path_buf(),
        memory_strategy: MemoryStrategy::WriteThrough {
            max_cache_size: 100,
            ttl_secs: None,
        },
        ..SqliteBackendConfig::default()
    })
    .await?;
    let backend = FullTextIndexedBackend::with_in_memory_index(sqlite);
    Ok(Dripstone::new(backend, NoEmbedder))
}

fn chunk(doc_id: &str, index: usize) -> Chunk {
    Chunk::new(
        doc_id,
        index,
        format!("word of {doc_id}"),
        vec![1.0_f32, 0.0],
        0,
        4,
        2,
        serde_json::json!({}),
        Some("docs".to_string()),
    )
}

async fn ids(store: &Store) -> Result<Vec<String>, DripstoneError> {
    let chunks = store.backend().list(Some("docs"), None).await?;
    let mut ids: Vec<String> = chunks.into_iter().map(|chunk| chunk.id).collect();
    ids.sort();
    Ok(ids)
}

#[tokio::test]
async fn deleting_a_document_keeps_similar_ids() -> Result<(), DripstoneError> {
    let folder = tempfile::tempdir().expect("temp folder");
    let path = folder.path().join("chunks.db");
    let store = open(&path).await?;
    let mut custom_id = chunk("my_notes.md", 2);
    custom_id.id = "my_notes.md#intro".to_string();
    store
        .backend()
        .upsert(&[
            chunk("my_notes.md", 0),
            chunk("my_notes.md", 1),
            custom_id,
            chunk("my-notes.md", 0),
            chunk("MY_NOTES.md", 0),
            chunk("my_notes.md#old", 0),
            chunk("100%.md", 0),
            chunk("100 days.md", 0),
        ])
        .await?;

    assert_eq!(store.delete_document("my_notes.md", Some("docs")).await?, 3);
    assert_eq!(store.delete_document("100%.md", Some("docs")).await?, 1);

    let kept = [
        "100 days.md#0",
        "MY_NOTES.md#0",
        "my-notes.md#0",
        "my_notes.md#old#0",
    ];
    assert_eq!(ids(&store).await?, kept);
    for id in kept {
        assert!(store.get(id, Some("docs")).await?.is_some(), "{id}");
    }
    let words = FullTextQuery::new("word").namespace("docs").limit(10);
    let hits = store.backend().search_full_text(&words).await?;
    let mut found: Vec<String> = hits.into_iter().map(|hit| hit.chunk.id).collect();
    found.sort();
    assert_eq!(found, kept);
    drop(store);
    assert_eq!(ids(&open(&path).await?).await?, kept);
    Ok(())
}
