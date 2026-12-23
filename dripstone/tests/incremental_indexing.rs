//! Incremental indexing skips only what the backend still holds.
#![cfg(feature = "memory-backend")]

#[path = "common/incremental.rs"]
mod incremental;

use async_trait::async_trait;
use dripstone::backend::memory::MemoryBackend;
use dripstone::{Backend, Capabilities, Chunk, DripstoneError, SearchQuery, SearchResult};
use incremental::{TEXTS, all_stored, incremental, ingest, stored};

const NAMESPACE: &str = "docs";

#[tokio::test]
async fn unchanged_chunks_that_are_still_stored_are_skipped() -> Result<(), DripstoneError> {
    let (store, embedder) = incremental(MemoryBackend::new());
    ingest(&store, NAMESPACE, TEXTS).await?;
    assert_eq!(embedder.take(), TEXTS);
    ingest(&store, NAMESPACE, TEXTS).await?;
    assert_eq!(embedder.take(), Vec::<String>::new());
    let edited = [TEXTS[0], "The limit is 11 requests.", TEXTS[2]];
    ingest(&store, NAMESPACE, edited).await?;
    assert_eq!(embedder.take(), ["The limit is 11 requests."]);
    Ok(())
}

#[tokio::test]
async fn a_deleted_namespace_is_stored_again_in_full() -> Result<(), DripstoneError> {
    let (store, embedder) = incremental(MemoryBackend::new());
    ingest(&store, NAMESPACE, TEXTS).await?;
    embedder.take();
    store.delete_namespace(NAMESPACE).await?;
    ingest(&store, NAMESPACE, TEXTS).await?;
    assert_eq!(stored(&store, NAMESPACE).await?, all_stored());
    assert_eq!(embedder.take(), TEXTS);
    Ok(())
}

#[tokio::test]
async fn a_deleted_chunk_is_stored_again_alone() -> Result<(), DripstoneError> {
    let (store, embedder) = incremental(MemoryBackend::new());
    ingest(&store, NAMESPACE, TEXTS).await?;
    embedder.take();
    store.delete("doc#2", Some(NAMESPACE)).await?;
    ingest(&store, NAMESPACE, TEXTS).await?;
    assert_eq!(stored(&store, NAMESPACE).await?, all_stored());
    assert_eq!(embedder.take(), ["A client over the limit waits."]);
    Ok(())
}

/// Both texts have the one-byte hash `c6`.
#[tokio::test]
async fn an_edit_with_the_same_hash_is_stored() -> Result<(), DripstoneError> {
    let options = dripstone::HashlineOptions::default();
    let edit = "The limit is 104 requests.";
    for text in [TEXTS[1], edit] {
        assert_eq!(dripstone::compute_content_hash(text, &options), "c6");
    }
    let (store, embedder) = incremental(MemoryBackend::new());
    ingest(&store, NAMESPACE, TEXTS).await?;
    embedder.take();
    ingest(&store, NAMESPACE, [TEXTS[0], edit, TEXTS[2]]).await?;
    assert_eq!(embedder.take(), [edit]);
    assert_eq!(
        stored(&store, NAMESPACE).await?[1].as_deref(),
        Some("The limit is 104 requests.")
    );
    Ok(())
}

/// A backend that stores chunks and cannot read one by its id.
#[derive(Debug)]
struct NoReads(MemoryBackend);

#[async_trait]
impl Backend for NoReads {
    fn capabilities(&self) -> Capabilities {
        self.0.capabilities()
    }

    async fn upsert(&self, chunks: &[Chunk]) -> Result<(), DripstoneError> {
        self.0.upsert(chunks).await
    }

    async fn get(
        &self,
        _id: &str,
        _namespace: Option<&str>,
    ) -> Result<Option<Chunk>, DripstoneError> {
        Err(DripstoneError::storage("no get by id"))
    }

    async fn delete(&self, id: &str, namespace: Option<&str>) -> Result<(), DripstoneError> {
        self.0.delete(id, namespace).await
    }

    async fn delete_document(
        &self,
        doc_id: &str,
        namespace: Option<&str>,
    ) -> Result<usize, DripstoneError> {
        self.0.delete_document(doc_id, namespace).await
    }

    async fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, DripstoneError> {
        self.0.search(query).await
    }

    async fn namespaces(&self) -> Result<Vec<String>, DripstoneError> {
        self.0.namespaces().await
    }

    async fn delete_namespace(&self, namespace: &str) -> Result<(), DripstoneError> {
        self.0.delete_namespace(namespace).await
    }

    async fn count(&self, namespace: Option<&str>) -> Result<usize, DripstoneError> {
        self.0.count(namespace).await
    }

    async fn list(
        &self,
        namespace: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<Chunk>, DripstoneError> {
        self.0.list(namespace, limit).await
    }
}

#[tokio::test]
async fn a_backend_that_cannot_read_gets_every_chunk_again() -> Result<(), DripstoneError> {
    let (store, embedder) = incremental(NoReads(MemoryBackend::new()));
    ingest(&store, NAMESPACE, TEXTS).await?;
    embedder.take();
    store.delete_namespace(NAMESPACE).await?;
    ingest(&store, NAMESPACE, TEXTS).await?;
    assert_eq!(embedder.take(), TEXTS);
    assert_eq!(store.count(Some(NAMESPACE)).await?, 3);
    Ok(())
}
