//! Keeps equal chunk IDs of two namespaces apart in one [`VectorIndex`].

use std::sync::Arc;

use async_trait::async_trait;

use crate::embedding::{EmbeddingRecord, SimilarityResult};
use crate::errors::DripstoneError;
use crate::index::{IndexSearchRequest, VectorIndex};

/// The key of a chunk in the index. In the default namespace it is the ID.
pub(super) fn index_key(id: &str, namespace: Option<&str>) -> String {
    match namespace {
        None | Some("default") => id.to_string(),
        Some(namespace) => format!("{}{id}", key_prefix(namespace)),
    }
}

/// The length makes the end of the namespace unambiguous.
fn key_prefix(namespace: &str) -> String {
    format!("\u{0}{}:{namespace}", namespace.len())
}

/// The chunk ID of a record that the index holds under [`index_key`].
pub(super) fn chunk_id(record: &EmbeddingRecord) -> &str {
    record
        .namespace
        .as_deref()
        .and_then(|namespace| record.id.strip_prefix(&key_prefix(namespace)))
        .unwrap_or(&record.id)
}

/// Records go in with [`index_key`] as their ID and come out with the chunk ID.
pub(super) struct NamespacedIndex(pub(super) Arc<dyn VectorIndex>);

fn with_key(mut record: EmbeddingRecord) -> EmbeddingRecord {
    record.id = index_key(&record.id, record.namespace.as_deref()).into();
    record
}

fn with_chunk_id(record: Arc<EmbeddingRecord>) -> Arc<EmbeddingRecord> {
    let id = chunk_id(&record);
    if id.len() == record.id.len() {
        return record;
    }
    let mut restored = (*record).clone();
    restored.id = id.into();
    Arc::new(restored)
}

#[async_trait]
impl VectorIndex for NamespacedIndex {
    async fn build(&self, records: &[EmbeddingRecord]) -> Result<(), DripstoneError> {
        let records: Vec<EmbeddingRecord> = records.iter().cloned().map(with_key).collect();
        self.0.build(&records).await
    }

    async fn search_request(
        &self,
        request: IndexSearchRequest<'_>,
    ) -> Result<Vec<SimilarityResult>, DripstoneError> {
        let mut results = self.0.search_request(request).await?;
        for result in &mut results {
            result.record = with_chunk_id(Arc::clone(&result.record));
        }
        Ok(results)
    }

    async fn add(&self, record: EmbeddingRecord) -> Result<(), DripstoneError> {
        self.0.add(with_key(record)).await
    }

    /// Removes the chunk with this ID from every namespace.
    async fn remove(&self, id: &str) -> Result<(), DripstoneError> {
        for record in self.0.iter_records().await? {
            if chunk_id(&record) == id {
                self.0.remove(&record.id).await?;
            }
        }
        Ok(())
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn clear(&self) {
        self.0.clear();
    }

    fn set_ef_search(&self, ef: usize) {
        self.0.set_ef_search(ef);
    }

    async fn iter_records(&self) -> Result<Vec<Arc<EmbeddingRecord>>, DripstoneError> {
        let records = self.0.iter_records().await?;
        Ok(records.into_iter().map(with_chunk_id).collect())
    }

    async fn iter_records_by_namespace(
        &self,
        namespace: Option<&str>,
    ) -> Result<Vec<Arc<EmbeddingRecord>>, DripstoneError> {
        let records = self.0.iter_records_by_namespace(namespace).await?;
        Ok(records.into_iter().map(with_chunk_id).collect())
    }
}
