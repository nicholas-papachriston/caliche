//! An incremental ingest whose embedded texts can be read back.

use async_trait::async_trait;
use dripstone::{
    Backend, Dripstone, DripstoneConfig, DripstoneError, Embedder, MemoryChunkHashStore, PreChunk,
};
use std::sync::{Arc, Mutex, PoisonError};

/// A document of three chunks.
pub const TEXTS: [&str; 3] = [
    "Requests are limited per client.",
    "The limit is 10 requests.",
    "A client over the limit waits.",
];

/// Keeps every text it embeds, and gives each the same vector.
#[derive(Debug, Clone, Default)]
pub struct RecordingEmbedder {
    embedded: Arc<Mutex<Vec<String>>>,
}

impl RecordingEmbedder {
    /// The texts embedded since the last call.
    pub fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.embedded.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

#[async_trait]
impl Embedder for RecordingEmbedder {
    async fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, DripstoneError> {
        self.embedded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(texts.iter().map(ToString::to_string));
        Ok(vec![vec![1.0, 0.0, 0.0]; texts.len()])
    }

    async fn embed_query(&self, _query: &str) -> Result<Vec<f32>, DripstoneError> {
        Ok(vec![1.0, 0.0, 0.0])
    }

    fn dimension(&self) -> usize {
        3
    }

    fn name(&self) -> &str {
        "recording"
    }
}

/// A store with incremental indexing on and the default one-byte hash.
pub fn incremental<B: Backend>(backend: B) -> (Dripstone<B, RecordingEmbedder>, RecordingEmbedder) {
    let embedder = RecordingEmbedder::default();
    let mut config = DripstoneConfig::default();
    config.hashline.enabled = true;
    config.hashline.incremental_indexing = true;
    let store = Dripstone::with_config_and_hash_store(
        backend,
        embedder.clone(),
        config,
        Some(Arc::new(MemoryChunkHashStore::new())),
    );
    (store, embedder)
}

/// Ingest `texts` as the chunks of the document `doc`.
pub async fn ingest<B: Backend>(
    store: &Dripstone<B, RecordingEmbedder>,
    namespace: &str,
    texts: [&str; 3],
) -> Result<(), DripstoneError> {
    let content = texts.concat();
    let mut start = 0;
    let chunks = texts
        .iter()
        .map(|text| {
            let chunk = PreChunk::new(*text, start, start + text.len());
            start += text.len();
            chunk
        })
        .collect();
    store
        .ingest_chunks("doc", &content, chunks)
        .namespace(namespace)
        .await?;
    Ok(())
}

/// The stored text of each of the document's three chunks.
pub async fn stored<B: Backend>(
    store: &Dripstone<B, RecordingEmbedder>,
    namespace: &str,
) -> Result<Vec<Option<String>>, DripstoneError> {
    let mut texts = Vec::new();
    for id in ["doc#0", "doc#1", "doc#2"] {
        let chunk = store.get(id, Some(namespace)).await?;
        texts.push(chunk.map(|chunk| chunk.content));
    }
    Ok(texts)
}

/// `TEXTS` as [`stored`] returns them.
pub fn all_stored() -> Vec<Option<String>> {
    TEXTS.iter().map(|text| Some((*text).to_string())).collect()
}
