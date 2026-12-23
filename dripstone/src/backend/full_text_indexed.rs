use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;

use crate::backend::shared::belongs_to_document;
use crate::core::{Capabilities, Chunk, FullTextQuery, SearchQuery, SearchResult};
use crate::errors::DripstoneError;
use crate::fts::{FullTextIndex, InMemoryFullTextIndex};
use crate::search::SearchPostFilter;
use crate::search::fusion::{FusionConfig, fuse_search_results};
use crate::traits::Backend;

#[derive(Debug, Clone, Default)]
pub struct FullTextIndexedBackendConfig {
    /// Rebuild the full lexical index after this many writes. `0` defers rebuilds until search/flush/close.
    pub auto_rebuild_threshold: usize,
    /// Optional path for persisting the in-memory lexical snapshot.
    pub snapshot_path: Option<String>,
    /// Rebuild the lexical index on search if writes are pending.
    pub rebuild_on_search: bool,
}

/// Nothing was written or searched yet.
const UNCHECKED: u8 = 0;
/// `inner` held chunks at the start that the index does not have.
const TO_LOAD: u8 = 1;
/// The index has every chunk of `inner`.
const LOADED: u8 = 2;

pub struct FullTextIndexedBackend<B: Backend> {
    inner: B,
    index: Arc<dyn FullTextIndex>,
    config: FullTextIndexedBackendConfig,
    dirty_count: Arc<std::sync::atomic::AtomicUsize>,
    /// Whether the chunks `inner` held at the start are in the index: one of
    /// [`UNCHECKED`], [`TO_LOAD`] and [`LOADED`].
    earlier: std::sync::atomic::AtomicU8,
    /// Keeps `inner` and the index in step. Writes share it. A load that lists
    /// `inner` and then fills the index has it alone, so no write comes between.
    changes: tokio::sync::RwLock<()>,
}

impl<B: Backend> fmt::Debug for FullTextIndexedBackend<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FullTextIndexedBackend")
            .field("inner", &self.inner)
            .field("config", &self.config)
            .field(
                "dirty_count",
                &self.dirty_count.load(std::sync::atomic::Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl<B: Backend> FullTextIndexedBackend<B> {
    pub fn new(
        inner: B,
        index: Arc<dyn FullTextIndex>,
        config: FullTextIndexedBackendConfig,
    ) -> Self {
        Self {
            inner,
            index,
            config,
            dirty_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            earlier: std::sync::atomic::AtomicU8::new(UNCHECKED),
            changes: tokio::sync::RwLock::new(()),
        }
    }

    pub fn with_in_memory_index(inner: B) -> Self {
        Self::new(
            inner,
            Arc::new(InMemoryFullTextIndex::new()),
            FullTextIndexedBackendConfig::default(),
        )
    }

    pub fn index(&self) -> Arc<dyn FullTextIndex> {
        Arc::clone(&self.index)
    }

    /// Backend wrapped by the lexical index.
    #[cfg(test)]
    pub(crate) fn inner(&self) -> &B {
        &self.inner
    }

    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub async fn rebuild_index(&self) -> Result<(), DripstoneError> {
        let _alone = self.changes.write().await;
        let chunks = self.inner.list(None, None).await?;
        self.index.build(&chunks).await?;
        self.dirty_count
            .store(0, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Note before the first write whether `inner` starts empty. If it does,
    /// the writes themselves fill the index and nothing is left to load.
    async fn note_earlier_chunks(&self) {
        use std::sync::atomic::Ordering;
        if self.earlier.load(Ordering::Acquire) != UNCHECKED {
            return;
        }
        let found = match self.inner.count(None).await {
            Ok(0) => LOADED,
            _ => TO_LOAD,
        };
        // Another write may have answered first, before it stored anything.
        let _ =
            self.earlier
                .compare_exchange(UNCHECKED, found, Ordering::AcqRel, Ordering::Acquire);
    }

    /// Add the chunks `inner` held before this backend was opened.
    async fn load_earlier_chunks(&self) -> Result<(), DripstoneError> {
        use std::sync::atomic::Ordering;
        if self.earlier.load(Ordering::Acquire) == LOADED {
            return Ok(());
        }
        let _alone = self.changes.write().await;
        // Another search may have loaded them in the meantime.
        if self.earlier.load(Ordering::Acquire) == LOADED {
            return Ok(());
        }
        if !(self.index.is_empty() && self.load_snapshot_if_configured().await?) {
            for chunk in self.inner.list(None, None).await? {
                self.index.add_chunk(chunk).await?;
            }
        }
        self.earlier.store(LOADED, Ordering::Release);
        Ok(())
    }

    async fn load_snapshot_if_configured(&self) -> Result<bool, DripstoneError> {
        let Some(path) = self.config.snapshot_path.as_deref() else {
            return Ok(false);
        };
        self.index.load_snapshot(path).await
    }

    async fn maybe_rebuild(&self) -> Result<(), DripstoneError> {
        let threshold = self.config.auto_rebuild_threshold;
        if threshold == 0 {
            return Ok(());
        }
        let dirty = self.dirty_count.load(std::sync::atomic::Ordering::Relaxed);
        if dirty >= threshold {
            self.rebuild_index().await?;
        }
        Ok(())
    }

    fn materialize_chunk(mut chunk: Chunk, include_content: bool, include_vectors: bool) -> Chunk {
        if !include_content {
            chunk.content.clear();
        }
        if !include_vectors {
            chunk.vector = Arc::from([]);
        }
        chunk
    }
}

#[async_trait]
impl<B: Backend> Backend for FullTextIndexedBackend<B> {
    fn capabilities(&self) -> Capabilities {
        let mut caps = self.inner.capabilities();
        caps.native_full_text = true;
        caps.native_hybrid_full_text = true;
        caps
    }

    async fn upsert(&self, chunks: &[Chunk]) -> Result<(), DripstoneError> {
        self.note_earlier_chunks().await;
        let shared = self.changes.read().await;
        self.inner.upsert(chunks).await?;
        for chunk in chunks {
            self.index.add_chunk(chunk.clone()).await?;
        }
        drop(shared);
        self.dirty_count
            .fetch_add(chunks.len(), std::sync::atomic::Ordering::Relaxed);
        self.maybe_rebuild().await?;
        Ok(())
    }

    async fn get(
        &self,
        id: &str,
        namespace: Option<&str>,
    ) -> Result<Option<Chunk>, DripstoneError> {
        self.inner.get(id, namespace).await
    }

    async fn delete(&self, id: &str, namespace: Option<&str>) -> Result<(), DripstoneError> {
        let shared = self.changes.read().await;
        self.inner.delete(id, namespace).await?;
        self.index.remove_chunk(id, namespace).await?;
        drop(shared);
        self.dirty_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.maybe_rebuild().await?;
        Ok(())
    }

    async fn delete_document(
        &self,
        doc_id: &str,
        namespace: Option<&str>,
    ) -> Result<usize, DripstoneError> {
        let shared = self.changes.read().await;
        let chunks = self.inner.list(namespace, None).await?;
        let matching: Vec<(String, Option<String>)> = chunks
            .iter()
            .filter(|chunk| belongs_to_document(chunk, doc_id))
            .map(|chunk| (chunk.id.clone(), chunk.namespace.clone()))
            .collect();
        let deleted = self.inner.delete_document(doc_id, namespace).await?;
        for (chunk_id, chunk_namespace) in matching {
            self.index
                .remove_chunk(&chunk_id, chunk_namespace.as_deref())
                .await?;
        }
        drop(shared);
        self.dirty_count
            .fetch_add(deleted, std::sync::atomic::Ordering::Relaxed);
        self.maybe_rebuild().await?;
        Ok(deleted)
    }

    async fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, DripstoneError> {
        self.inner.search(query).await
    }

    async fn search_full_text(
        &self,
        query: &FullTextQuery,
    ) -> Result<Vec<SearchResult>, DripstoneError> {
        self.load_earlier_chunks().await?;
        // The snapshot was read by the first load. By now it can be out of date.
        if self.index.is_empty() && self.inner.count(None).await? > 0 {
            self.rebuild_index().await?;
        }
        if self.index.is_dirty() && self.config.rebuild_on_search {
            self.rebuild_index().await?;
        }
        let hits = self.index.search_maxscore(query).await?;
        // The stored chunk can be newer than the index.
        let post_filter = SearchPostFilter {
            query_namespace: query.namespace.as_deref(),
            filter: query.filter.as_ref(),
        };
        let mut results = Vec::with_capacity(hits.len());
        for hit in hits {
            if let Some(chunk) = self
                .inner
                .get(&hit.chunk_id, hit.namespace.as_deref())
                .await?
                && post_filter.passes(chunk.namespace.as_deref(), &chunk.metadata)
            {
                results.push(SearchResult::new(
                    Self::materialize_chunk(chunk, query.include_content, query.include_vectors),
                    hit.score,
                    results.len(),
                ));
            }
        }
        Ok(results)
    }

    async fn search_hybrid_full_text(
        &self,
        dense: &SearchQuery,
        lexical: &FullTextQuery,
        fusion: &FusionConfig,
    ) -> Result<Vec<SearchResult>, DripstoneError> {
        let dense_results = self.inner.search(dense).await?;
        let lexical_results = self.search_full_text(lexical).await?;
        let mut fused = fuse_search_results(dense_results, lexical_results, fusion)?;
        fused.truncate(dense.limit.min(lexical.limit));
        for (rank, result) in fused.iter_mut().enumerate() {
            result.rank = rank;
        }
        Ok(fused)
    }

    async fn namespaces(&self) -> Result<Vec<String>, DripstoneError> {
        self.inner.namespaces().await
    }

    async fn delete_namespace(&self, namespace: &str) -> Result<(), DripstoneError> {
        self.inner.delete_namespace(namespace).await?;
        self.rebuild_index().await
    }

    async fn count(&self, namespace: Option<&str>) -> Result<usize, DripstoneError> {
        self.inner.count(namespace).await
    }

    async fn list(
        &self,
        namespace: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<Chunk>, DripstoneError> {
        self.inner.list(namespace, limit).await
    }

    async fn flush(&self) -> Result<(), DripstoneError> {
        self.inner.flush().await?;
        if self.index.is_dirty() {
            self.rebuild_index().await?;
        }
        if let Some(path) = self.config.snapshot_path.as_deref() {
            self.index.flush_snapshot(path).await?;
        }
        Ok(())
    }

    async fn flush_pending_ann_index(&self) -> Result<(), DripstoneError> {
        self.inner.flush_pending_ann_index().await
    }

    fn pending_ann_index_count(&self) -> usize {
        self.inner.pending_ann_index_count()
    }

    async fn close(&self) -> Result<(), DripstoneError> {
        if self.index.is_dirty() {
            self.rebuild_index().await?;
        }
        if let Some(path) = self.config.snapshot_path.as_deref() {
            self.index.flush_snapshot(path).await?;
        }
        self.inner.close().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Metric;
    use async_trait::async_trait;
    use parking_lot::RwLock;
    use tempfile::tempdir;

    #[derive(Debug, Default)]
    struct StubBackend {
        chunks: RwLock<Vec<Chunk>>,
        /// Told after `list` has read the chunks and before it returns them.
        listed: Option<Arc<tokio::sync::Notify>>,
    }

    impl StubBackend {
        fn chunk(
            doc_id: &str,
            chunk_index: usize,
            content: &str,
            vector: Vec<f32>,
            namespace: Option<&str>,
            metadata: serde_json::Value,
        ) -> Chunk {
            Chunk::new(
                doc_id,
                chunk_index,
                content,
                vector,
                0,
                content.len(),
                1,
                metadata,
                namespace.map(ToOwned::to_owned),
            )
        }
    }

    #[async_trait]
    impl Backend for StubBackend {
        fn capabilities(&self) -> Capabilities {
            Capabilities::memory()
        }

        async fn upsert(&self, chunks: &[Chunk]) -> Result<(), DripstoneError> {
            let mut guard = self.chunks.write();
            for chunk in chunks {
                guard.retain(|existing| existing.id != chunk.id);
                guard.push(chunk.clone());
            }
            drop(guard);
            Ok(())
        }

        async fn get(
            &self,
            id: &str,
            namespace: Option<&str>,
        ) -> Result<Option<Chunk>, DripstoneError> {
            Ok(self
                .chunks
                .read()
                .iter()
                .find(|chunk| {
                    chunk.id == id
                        && namespace
                            .is_none_or(|namespace| chunk.namespace.as_deref() == Some(namespace))
                })
                .cloned())
        }

        async fn delete(&self, id: &str, _namespace: Option<&str>) -> Result<(), DripstoneError> {
            self.chunks.write().retain(|chunk| chunk.id != id);
            Ok(())
        }

        async fn delete_document(
            &self,
            doc_id: &str,
            _namespace: Option<&str>,
        ) -> Result<usize, DripstoneError> {
            let prefix = format!("{doc_id}#");
            let mut guard = self.chunks.write();
            let before = guard.len();
            guard.retain(|chunk| !(chunk.id.starts_with(&prefix) || chunk.id == doc_id));
            Ok(before.saturating_sub(guard.len()))
        }

        async fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, DripstoneError> {
            let mut results = self
                .chunks
                .read()
                .iter()
                .filter(|chunk| {
                    query
                        .namespace
                        .as_deref()
                        .is_none_or(|namespace| chunk.namespace.as_deref() == Some(namespace))
                })
                .filter(|chunk| {
                    query
                        .filter
                        .as_ref()
                        .is_none_or(|filter| filter.matches(&chunk.metadata))
                })
                .map(|chunk| {
                    let score = query
                        .metric
                        .compute(query.query(), &chunk.vector)
                        .unwrap_or(0.0);
                    SearchResult::new(chunk.clone(), score, 0)
                })
                .collect::<Vec<_>>();
            results.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            results.truncate(query.limit);
            for (rank, result) in results.iter_mut().enumerate() {
                result.rank = rank;
            }
            Ok(results)
        }

        async fn namespaces(&self) -> Result<Vec<String>, DripstoneError> {
            Ok(vec!["docs".to_string()])
        }

        async fn delete_namespace(&self, namespace: &str) -> Result<(), DripstoneError> {
            self.chunks
                .write()
                .retain(|chunk| chunk.namespace.as_deref() != Some(namespace));
            Ok(())
        }

        async fn count(&self, namespace: Option<&str>) -> Result<usize, DripstoneError> {
            Ok(self
                .chunks
                .read()
                .iter()
                .filter(|chunk| {
                    namespace.is_none_or(|namespace| chunk.namespace.as_deref() == Some(namespace))
                })
                .count())
        }

        async fn list(
            &self,
            namespace: Option<&str>,
            limit: Option<usize>,
        ) -> Result<Vec<Chunk>, DripstoneError> {
            let mut chunks = self
                .chunks
                .read()
                .iter()
                .filter(|chunk| {
                    namespace.is_none_or(|namespace| chunk.namespace.as_deref() == Some(namespace))
                })
                .cloned()
                .collect::<Vec<_>>();
            if let Some(limit) = limit {
                chunks.truncate(limit);
            }
            if let Some(listed) = &self.listed {
                listed.notify_one();
                // Time for a write that does not wait for its turn.
                for _ in 0..100 {
                    tokio::task::yield_now().await;
                }
            }
            Ok(chunks)
        }
    }

    #[tokio::test]
    async fn full_text_indexed_backend_searches_and_hydrates() {
        let backend = FullTextIndexedBackend::with_in_memory_index(StubBackend::default());
        let chunks = vec![
            StubBackend::chunk(
                "doc-a",
                0,
                "rust vector search and bm25 scoring",
                vec![1.0, 0.0],
                Some("docs"),
                serde_json::json!({"kind": "guide"}),
            ),
            StubBackend::chunk(
                "doc-b",
                0,
                "rust rust rust full text retrieval",
                vec![0.5, 0.5],
                Some("docs"),
                serde_json::json!({"kind": "guide"}),
            ),
        ];
        backend
            .upsert(&chunks)
            .await
            .expect("upsert should succeed");

        let results = backend
            .search_full_text(&FullTextQuery::new("rust retrieval").limit(2))
            .await
            .expect("search_full_text should succeed");

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].chunk.id, "doc-b#0");
        assert_eq!(
            results[0].chunk.content,
            "rust rust rust full text retrieval"
        );
    }

    #[tokio::test]
    async fn full_text_indexed_backend_fuses_dense_and_lexical_results() {
        let backend = FullTextIndexedBackend::with_in_memory_index(StubBackend::default());
        let chunks = vec![
            StubBackend::chunk(
                "doc-a",
                0,
                "rust vector search and bm25 scoring",
                vec![1.0, 0.0],
                Some("docs"),
                serde_json::json!({"kind": "guide"}),
            ),
            StubBackend::chunk(
                "doc-b",
                0,
                "rust rust rust full text retrieval",
                vec![0.2, 0.8],
                Some("docs"),
                serde_json::json!({"kind": "guide"}),
            ),
        ];
        backend
            .upsert(&chunks)
            .await
            .expect("upsert should succeed");

        let dense = SearchQuery::new(vec![1.0, 0.0])
            .limit(2)
            .metric(Metric::Cosine)
            .namespace("docs");
        let lexical = FullTextQuery::new("retrieval rust")
            .limit(2)
            .namespace("docs");

        let results = backend
            .search_hybrid_full_text(
                &dense,
                &lexical,
                &FusionConfig::weighted_sum().with_alpha(0.4),
            )
            .await
            .expect("hybrid search should succeed");

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].chunk.id, "doc-b#0");
        assert!(results[0].score >= results[1].score);
    }

    #[tokio::test]
    async fn full_text_indexed_backend_supports_rrf_fusion() {
        let backend = FullTextIndexedBackend::with_in_memory_index(StubBackend::default());
        let chunks = vec![
            StubBackend::chunk(
                "doc-a",
                0,
                "rust vector search and bm25 scoring",
                vec![1.0, 0.0],
                Some("docs"),
                serde_json::json!({"kind": "guide"}),
            ),
            StubBackend::chunk(
                "doc-b",
                0,
                "rust rust rust full text retrieval",
                vec![0.2, 0.8],
                Some("docs"),
                serde_json::json!({"kind": "guide"}),
            ),
        ];
        backend
            .upsert(&chunks)
            .await
            .expect("upsert should succeed");

        let dense = SearchQuery::new(vec![1.0, 0.0])
            .limit(2)
            .metric(Metric::Cosine)
            .namespace("docs");
        let lexical = FullTextQuery::new("retrieval rust")
            .limit(2)
            .namespace("docs");

        let results = backend
            .search_hybrid_full_text(&dense, &lexical, &FusionConfig::reciprocal_rank())
            .await
            .expect("hybrid search should succeed");

        assert_eq!(results.len(), 2);
        assert!(results[0].score >= results[1].score);
    }

    /// A write before the first search does not hide the chunks that the
    /// store held when it was opened.
    #[tokio::test]
    async fn full_text_search_finds_chunks_stored_before_the_backend_was_opened() {
        let store = StubBackend::default();
        store
            .upsert(&[StubBackend::chunk(
                "saved",
                0,
                "rust saved earlier",
                vec![1.0, 0.0],
                Some("docs"),
                serde_json::json!({}),
            )])
            .await
            .expect("saved chunk");
        let backend = FullTextIndexedBackend::with_in_memory_index(store);
        backend
            .upsert(&[StubBackend::chunk(
                "added",
                0,
                "rust added now",
                vec![0.0, 1.0],
                Some("docs"),
                serde_json::json!({}),
            )])
            .await
            .expect("added chunk");

        let mut found: Vec<String> = backend
            .search_full_text(&FullTextQuery::new("rust").limit(10).namespace("docs"))
            .await
            .expect("search")
            .into_iter()
            .map(|hit| hit.chunk.id)
            .collect();
        found.sort();

        assert_eq!(found, ["added#0", "saved#0"]);
    }

    fn note(doc_id: &str, content: &str) -> Chunk {
        StubBackend::chunk(
            doc_id,
            0,
            content,
            vec![1.0, 0.0],
            Some("docs"),
            serde_json::json!({}),
        )
    }

    /// The index entries for `word`, without a look at the stored chunks.
    async fn indexed(
        backend: &FullTextIndexedBackend<StubBackend>,
        word: &str,
    ) -> Result<Vec<String>, DripstoneError> {
        let query = FullTextQuery::new(word).limit(10);
        let hits = backend.index().search_maxscore(&query).await?;
        Ok(hits.into_iter().map(|hit| hit.chunk_id).collect())
    }

    /// Two stored chunks are edited and deleted at the moment when the index
    /// load has listed them and has not yet added them.
    async fn change_while_filling(rebuild: bool) -> Result<[Vec<String>; 3], DripstoneError> {
        let listed = Arc::new(tokio::sync::Notify::new());
        let store = StubBackend {
            listed: Some(Arc::clone(&listed)),
            ..StubBackend::default()
        };
        store
            .upsert(&[note("edited", "before"), note("deleted", "gone")])
            .await?;
        let backend = FullTextIndexedBackend::with_in_memory_index(store);
        let fill = async {
            if rebuild {
                backend.rebuild_index().await
            } else {
                let query = FullTextQuery::new("before").limit(10);
                backend.search_full_text(&query).await.map(|_| ())
            }
        };
        let change = async {
            listed.notified().await;
            backend.upsert(&[note("edited", "after")]).await?;
            backend.delete("deleted#0", Some("docs")).await
        };
        let (filled, changed) = tokio::join!(fill, change);
        filled?;
        changed?;
        Ok([
            indexed(&backend, "before").await?,
            indexed(&backend, "after").await?,
            indexed(&backend, "gone").await?,
        ])
    }

    #[tokio::test]
    async fn a_change_during_the_first_search_stays_in_the_index() {
        let [before, after, gone] = change_while_filling(false).await.expect("change");

        assert_eq!(before, Vec::<String>::new());
        assert_eq!(after, ["edited#0"]);
        assert_eq!(gone, Vec::<String>::new());
    }

    #[tokio::test]
    async fn a_change_during_a_rebuild_stays_in_the_index() {
        let [before, after, gone] = change_while_filling(true).await.expect("change");

        assert_eq!(before, Vec::<String>::new());
        assert_eq!(after, ["edited#0"]);
        assert_eq!(gone, Vec::<String>::new());
    }

    /// The store is filled by another program after this one deleted the last
    /// chunk. The snapshot still holds the deleted chunk.
    #[tokio::test]
    async fn an_empty_index_is_filled_from_the_store_and_not_from_the_snapshot() {
        let dir = tempdir().expect("tempdir");
        let snapshot = dir.path().join("snapshot.json");
        let backend = FullTextIndexedBackend::new(
            StubBackend::default(),
            Arc::new(InMemoryFullTextIndex::new()),
            FullTextIndexedBackendConfig {
                auto_rebuild_threshold: 0,
                snapshot_path: Some(snapshot.to_string_lossy().to_string()),
                rebuild_on_search: false,
            },
        );
        backend.upsert(&[note("old", "before")]).await.expect("old");
        backend.flush().await.expect("snapshot");
        backend.delete("old#0", Some("docs")).await.expect("delete");
        let from_elsewhere = [note("new", "after")];
        backend.inner().upsert(&from_elsewhere).await.expect("new");

        let query = FullTextQuery::new("after").limit(10);
        let hits = backend.search_full_text(&query).await.expect("search");

        let found: Vec<_> = hits.iter().map(|hit| hit.chunk.id.as_str()).collect();
        assert_eq!(found, ["new#0"]);
        assert_eq!(
            indexed(&backend, "before").await.expect("index"),
            Vec::<String>::new()
        );
    }

    /// Another process changed the chunk, so the index has its old metadata.
    #[tokio::test]
    async fn the_filter_is_checked_on_the_stored_chunk() {
        let backend = FullTextIndexedBackend::new(
            StubBackend::default(),
            Arc::new(InMemoryFullTextIndex::new()),
            FullTextIndexedBackendConfig::default(),
        );
        let chunk = |kind: &str| {
            let metadata = serde_json::json!({ "kind": kind });
            StubBackend::chunk("doc", 0, "rust", vec![1.0, 0.0], Some("docs"), metadata)
        };
        let guides = FullTextQuery::new("rust").filter(crate::search::Filter::Equal {
            field: "kind".to_string(),
            value: serde_json::json!("guide"),
        });
        backend.upsert(&[chunk("guide")]).await.expect("guide");
        backend.flush().await.expect("flush");
        let found = backend.search_full_text(&guides).await.expect("search");
        assert_eq!(found.len(), 1);

        let changed = backend.inner.upsert(&[chunk("draft")]).await;
        changed.expect("draft");
        let found = backend.search_full_text(&guides).await.expect("search");
        assert_eq!(found.len(), 0);
    }

    #[tokio::test]
    async fn full_text_indexed_backend_defers_rebuild_until_search() {
        let backend = FullTextIndexedBackend::with_in_memory_index(StubBackend::default());
        let chunks = vec![StubBackend::chunk(
            "doc-a",
            0,
            "rust vector search and bm25 scoring",
            vec![1.0, 0.0],
            Some("docs"),
            serde_json::json!({"kind": "guide"}),
        )];
        backend
            .upsert(&chunks)
            .await
            .expect("upsert should succeed");
        assert!(
            backend.index().is_dirty(),
            "index should remain dirty after upsert"
        );

        let results = backend
            .search_full_text(&FullTextQuery::new("rust").limit(1))
            .await
            .expect("search_full_text should succeed");

        assert_eq!(results.len(), 1);
        assert!(
            !backend.index().is_dirty(),
            "search should rebuild dirty index"
        );
    }

    #[tokio::test]
    async fn full_text_indexed_backend_flushes_and_reloads_snapshot() {
        let dir = tempdir().expect("tempdir");
        let snapshot_path = dir.path().join("fts_snapshot.json");
        let config = FullTextIndexedBackendConfig {
            auto_rebuild_threshold: 0,
            snapshot_path: Some(snapshot_path.to_string_lossy().to_string()),
            rebuild_on_search: true,
        };
        let backend = FullTextIndexedBackend::new(
            StubBackend::default(),
            Arc::new(InMemoryFullTextIndex::new()),
            config.clone(),
        );
        let chunks = vec![
            StubBackend::chunk(
                "doc-a",
                0,
                "rust vector search and bm25 scoring",
                vec![1.0, 0.0],
                Some("docs"),
                serde_json::json!({"kind": "guide"}),
            ),
            StubBackend::chunk(
                "doc-b",
                0,
                "rust rust rust full text retrieval",
                vec![0.5, 0.5],
                Some("docs"),
                serde_json::json!({"kind": "guide"}),
            ),
        ];
        backend
            .upsert(&chunks)
            .await
            .expect("upsert should succeed");
        backend.flush().await.expect("flush should succeed");
        assert!(
            snapshot_path.exists(),
            "snapshot file should exist after flush"
        );

        let reloaded_inner = StubBackend::default();
        reloaded_inner
            .upsert(&chunks)
            .await
            .expect("reload backend upsert should succeed");
        let reloaded = FullTextIndexedBackend::new(
            reloaded_inner,
            Arc::new(InMemoryFullTextIndex::new()),
            config,
        );

        let results = reloaded
            .search_full_text(&FullTextQuery::new("rust retrieval").limit(2))
            .await
            .expect("search_full_text should succeed");

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].chunk.id, "doc-b#0");
    }
}
