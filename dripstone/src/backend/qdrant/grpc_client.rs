use async_trait::async_trait;
use qdrant_client::Qdrant;
use qdrant_client::qdrant::{
    CollectionInfo, Condition, CreateCollectionBuilder, CreateFieldIndexCollectionBuilder,
    DeletePointsBuilder, Distance, FieldType, Filter, PointId, PointStruct, ScrollPointsBuilder,
    SearchPointsBuilder, UpsertPointsBuilder, VectorParams, VectorsConfig, vectors_config,
    vectors_output::VectorsOptions as OutputVectorsOptions,
};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, PoisonError};

use crate::backend::chunk_envelope::{self, doc_id_from_envelope};
use crate::backend::filtered_search::{first_request, search_matching};
use crate::embedding::{DEFAULT_NAMESPACE, EmbeddingRecord, SimilarityMetric, SimilarityResult};
use crate::errors::DripstoneError;

use super::helpers::{
    ORIGINAL_ID_KEY, ORIGINAL_NORM_KEY, chebyshev_unsupported, check_query_metric,
    check_stored_distance, normalize_prefix, point_uuid,
};

const DEFAULT_BATCH_SIZE: usize = 500;

/// Helper to extract string from Qdrant's Value type
fn extract_string_from_value(value: &qdrant_client::qdrant::Value) -> Option<String> {
    value.kind.as_ref().and_then(|kind| match kind {
        qdrant_client::qdrant::value::Kind::StringValue(s) => Some(s.clone()),
        _ => None,
    })
}

pub struct QdrantGrpcBackend {
    client: Qdrant,
    collection_prefix: String,
    vector_dimension: usize,
    distance: SimilarityMetric,
    /// Collections whose stored distance is known to match `distance`.
    checked_collections: Mutex<HashSet<String>>,
    /// Collections that were asked to index the chunk IDs.
    indexed_collections: Mutex<HashSet<String>>,
    batch_size: usize,
}

#[derive(Clone, Debug)]
pub struct QdrantGrpcBackendOptions {
    pub grpc_url: String,
    pub collection_prefix: Option<String>,
    pub vector_dimension: usize,
    pub distance: SimilarityMetric,
    pub api_key: Option<String>,
    pub batch_size: Option<usize>,
}

impl QdrantGrpcBackendOptions {
    pub fn new(grpc_url: impl Into<String>, vector_dimension: usize) -> Self {
        Self {
            grpc_url: grpc_url.into(),
            collection_prefix: None,
            vector_dimension,
            distance: SimilarityMetric::Cosine,
            api_key: None,
            batch_size: None,
        }
    }
}

fn grpc_distance(metric: SimilarityMetric) -> Result<Distance, DripstoneError> {
    match metric {
        SimilarityMetric::Cosine => Ok(Distance::Cosine),
        SimilarityMetric::Dot => Ok(Distance::Dot),
        SimilarityMetric::Euclidean => Ok(Distance::Euclid),
        SimilarityMetric::Manhattan => Ok(Distance::Manhattan),
        SimilarityMetric::Chebyshev => Err(chebyshev_unsupported()),
    }
}

/// The distance of a collection's unnamed vector. Qdrant treats that vector
/// as the name `""`, so it can also be in the map of named vectors.
fn stored_distance(info: Option<CollectionInfo>) -> Option<Distance> {
    let params = match info?.config?.params?.vectors_config?.config? {
        vectors_config::Config::Params(params) => params,
        vectors_config::Config::ParamsMap(mut named) => named.map.remove("")?,
    };
    Distance::try_from(params.distance).ok()
}

/// Matches every point of the chunks. The IDs are passed as a list, because
/// the client turns a single string with a space into a full-text match.
fn with_chunk_ids(ids: impl IntoIterator<Item = String>) -> Filter {
    let ids: Vec<String> = ids.into_iter().collect();
    Filter::must([Condition::matches(ORIGINAL_ID_KEY, ids)])
}

/// Map a raw Qdrant score to a similarity. Qdrant reports the distance for
/// `Euclid` and `Manhattan`, and the similarity for `Cosine` and `Dot`.
fn similarity_score(metric: SimilarityMetric, raw: f32) -> f32 {
    if metric.prefers_lower_scores() {
        1.0 / (1.0 + raw)
    } else {
        raw
    }
}

impl QdrantGrpcBackend {
    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub async fn new(options: QdrantGrpcBackendOptions) -> Result<Self, DripstoneError> {
        if options.vector_dimension == 0 {
            return Err(DripstoneError::Misconfiguration(
                "vector dimension must be greater than zero".to_string(),
            ));
        }

        grpc_distance(options.distance)?;

        let mut client_builder = Qdrant::from_url(&options.grpc_url);
        if let Some(ref api_key) = options.api_key {
            client_builder = client_builder.api_key(api_key.clone());
        }

        let client = client_builder.build().map_err(|e| {
            DripstoneError::storage_with_source("failed to create qdrant grpc client", e)
        })?;

        let prefix = normalize_prefix(options.collection_prefix);
        let batch_size = options.batch_size.unwrap_or(DEFAULT_BATCH_SIZE).max(1);

        let backend = Self {
            client,
            collection_prefix: prefix,
            vector_dimension: options.vector_dimension,
            distance: options.distance,
            checked_collections: Mutex::new(HashSet::new()),
            indexed_collections: Mutex::new(HashSet::new()),
            batch_size,
        };

        backend.health_check().await?;
        Ok(backend)
    }

    fn collection_name(&self, namespace: &str) -> String {
        format!("{}{}", self.collection_prefix, namespace)
    }

    async fn health_check(&self) -> Result<(), DripstoneError> {
        self.client.health_check().await.map_err(|e| {
            DripstoneError::storage_with_source("qdrant grpc health check failed", e)
        })?;
        Ok(())
    }

    async fn ensure_collection(&self, namespace: &str) -> Result<(), DripstoneError> {
        let collection = self.collection_name(namespace);

        let exists = self
            .client
            .collection_exists(&collection)
            .await
            .map_err(|e| {
                DripstoneError::storage_with_source("failed to check collection existence", e)
            })?;

        if !exists {
            let distance = grpc_distance(self.distance)?;

            let vector_params = VectorParams {
                size: self.vector_dimension as u64,
                distance: distance.into(),
                ..Default::default()
            };
            let vectors_config = VectorsConfig {
                config: Some(vectors_config::Config::Params(vector_params)),
            };

            self.client
                .create_collection(
                    CreateCollectionBuilder::new(&collection).vectors_config(vectors_config),
                )
                .await
                .map_err(|e| {
                    DripstoneError::storage_with_source("failed to create collection", e)
                })?;
            self.indexed_collections
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&collection);
        }

        Ok(())
    }

    /// Create the namespace's collection if it is missing, and check the
    /// distance of the one that is there. A collection that passed is not
    /// read again.
    async fn ensure_matching_collection(&self, namespace: &str) -> Result<(), DripstoneError> {
        self.ensure_collection(namespace).await?;
        let collection = self.collection_name(namespace);
        let checked = self
            .checked_collections
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(&collection);
        if checked {
            return Ok(());
        }
        let info = self
            .client
            .collection_info(&collection)
            .await
            .map_err(|e| DripstoneError::storage_with_source("failed to read collection", e))?;
        let stored = stored_distance(info.result);
        check_stored_distance(
            &collection,
            stored.as_ref().map(Distance::as_str_name),
            self.distance,
        )?;
        self.checked_collections
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(collection);
        Ok(())
    }

    fn record_to_point(record: &EmbeddingRecord) -> Result<PointStruct, DripstoneError> {
        use qdrant_client::qdrant::Value as QdrantValue;

        let namespace = record.namespace.as_deref().unwrap_or(DEFAULT_NAMESPACE);
        let id = point_uuid(&record.id, namespace);
        let mut payload: HashMap<String, QdrantValue> = HashMap::new();
        payload.insert(ORIGINAL_ID_KEY.to_string(), record.id.to_string().into());
        payload.insert(
            "created_at".to_string(),
            EmbeddingRecord::format_timestamp(&record.created_at)?.into(),
        );
        payload.insert(
            "updated_at".to_string(),
            EmbeddingRecord::format_timestamp(&record.updated_at)?.into(),
        );

        if let Some(metadata) = &record.metadata {
            let qdrant_value = serde_json::to_string(metadata).map_err(|e| {
                DripstoneError::storage_with_source("failed to serialize metadata", e)
            })?;
            payload.insert("metadata".to_string(), qdrant_value.into());
        }

        let magnitude: f32 = record.vector.iter().map(|v| v * v).sum::<f32>().sqrt();
        payload.insert(ORIGINAL_NORM_KEY.to_string(), magnitude.into());

        // Convert Arc<[f32]> to Vec<f32> for Qdrant API
        Ok(PointStruct::new(id, record.vector.to_vec(), payload))
    }

    fn scored_point_to_record(
        point: qdrant_client::qdrant::ScoredPoint,
    ) -> Result<EmbeddingRecord, DripstoneError> {
        let payload = point.payload;

        let id = payload
            .get(ORIGINAL_ID_KEY)
            .and_then(extract_string_from_value)
            .ok_or_else(|| DripstoneError::storage("missing original id in point payload"))?;

        let vector = point
            .vectors
            .ok_or_else(|| DripstoneError::storage("missing vectors in point"))?
            .vectors_options
            .ok_or_else(|| DripstoneError::storage("missing vector options"))?;

        let vector = match vector {
            OutputVectorsOptions::Vector(v) => {
                use qdrant_client::qdrant::vector_output::Vector;
                match v.vector {
                    Some(Vector::Dense(dense)) => dense.data,
                    _ => {
                        return Err(DripstoneError::storage(
                            "unexpected vector format: expected dense vector",
                        ));
                    }
                }
            }
            OutputVectorsOptions::Vectors(_) => {
                return Err(DripstoneError::storage("unexpected vector format"));
            }
        };

        let created_at = payload
            .get("created_at")
            .and_then(extract_string_from_value)
            .ok_or_else(|| DripstoneError::storage("missing created_at"))?;
        let created_at = EmbeddingRecord::parse_timestamp(&created_at)?;

        let updated_at = payload
            .get("updated_at")
            .and_then(extract_string_from_value)
            .ok_or_else(|| DripstoneError::storage("missing updated_at"))?;
        let updated_at = EmbeddingRecord::parse_timestamp(&updated_at)?;

        let metadata = payload
            .get("metadata")
            .and_then(extract_string_from_value)
            .and_then(|s| serde_json::from_str(&s).ok());

        Ok(EmbeddingRecord {
            id: std::sync::Arc::from(id),
            vector: vector.into(),
            namespace: None,
            metadata,
            sparse_vector: None,
            multi_vectors: None,
            created_at,
            updated_at,
        })
    }

    fn retrieved_point_to_record(
        point: qdrant_client::qdrant::RetrievedPoint,
    ) -> Result<EmbeddingRecord, DripstoneError> {
        let payload = point.payload;

        let id = payload
            .get(ORIGINAL_ID_KEY)
            .and_then(extract_string_from_value)
            .ok_or_else(|| DripstoneError::storage("missing original id in point payload"))?;

        let vector = point
            .vectors
            .ok_or_else(|| DripstoneError::storage("missing vectors in point"))?
            .vectors_options
            .ok_or_else(|| DripstoneError::storage("missing vector options"))?;

        let vector = match vector {
            OutputVectorsOptions::Vector(v) => {
                use qdrant_client::qdrant::vector_output::Vector;
                match v.vector {
                    Some(Vector::Dense(dense)) => dense.data,
                    _ => {
                        return Err(DripstoneError::storage(
                            "unexpected vector format: expected dense vector",
                        ));
                    }
                }
            }
            OutputVectorsOptions::Vectors(_) => {
                return Err(DripstoneError::storage("unexpected vector format"));
            }
        };

        let created_at = payload
            .get("created_at")
            .and_then(extract_string_from_value)
            .ok_or_else(|| DripstoneError::storage("missing created_at"))?;
        let created_at = EmbeddingRecord::parse_timestamp(&created_at)?;

        let updated_at = payload
            .get("updated_at")
            .and_then(extract_string_from_value)
            .ok_or_else(|| DripstoneError::storage("missing updated_at"))?;
        let updated_at = EmbeddingRecord::parse_timestamp(&updated_at)?;

        let metadata = payload
            .get("metadata")
            .and_then(extract_string_from_value)
            .and_then(|s| serde_json::from_str(&s).ok());

        Ok(EmbeddingRecord {
            id: std::sync::Arc::from(id),
            vector: vector.into(),
            namespace: None,
            metadata,
            sparse_vector: None,
            multi_vectors: None,
            created_at,
            updated_at,
        })
    }

    // Helper methods used by QdrantBackend for delegation

    /// Ask Qdrant once to index the chunk IDs, because each upsert looks for
    /// other copies of its chunks. The index is built in the background.
    async fn index_chunk_ids(&self, collection: &str) -> Result<(), DripstoneError> {
        let indexed = self
            .indexed_collections
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(collection);
        if indexed {
            return Ok(());
        }
        self.client
            .create_field_index(CreateFieldIndexCollectionBuilder::new(
                collection,
                ORIGINAL_ID_KEY,
                FieldType::Keyword,
            ))
            .await
            .map_err(|e| DripstoneError::storage_with_source("failed to index chunk ids", e))?;
        self.indexed_collections
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(collection.to_string());
        Ok(())
    }

    async fn delete_matching(
        &self,
        collection: &str,
        filter: Filter,
    ) -> Result<(), DripstoneError> {
        self.client
            .delete_points(
                DeletePointsBuilder::new(collection)
                    .points(filter)
                    .wait(true),
            )
            .await
            .map_err(|e| DripstoneError::storage_with_source("failed to delete points", e))?;
        Ok(())
    }

    /// Store the records of one namespace, each as the only copy of its chunk.
    ///
    /// Earlier versions gave each upsert a random point ID, so a collection
    /// can hold older copies. They are deleted after the new points are
    /// stored, so a failure in between loses nothing and a retry finishes it.
    pub(crate) async fn upsert_embeddings(
        &self,
        namespace: &str,
        records: &[EmbeddingRecord],
    ) -> Result<(), DripstoneError> {
        self.ensure_matching_collection(namespace).await?;
        let collection = self.collection_name(namespace);
        self.index_chunk_ids(&collection).await?;

        for batch in records.chunks(self.batch_size) {
            let points = batch
                .iter()
                .map(Self::record_to_point)
                .collect::<Result<Vec<_>, _>>()?;
            let stored: Vec<PointId> = points.iter().filter_map(|point| point.id.clone()).collect();
            self.client
                .upsert_points(UpsertPointsBuilder::new(&collection, points).wait(true))
                .await
                .map_err(|e| DripstoneError::storage_with_source("failed to upsert points", e))?;

            let mut older = with_chunk_ids(batch.iter().map(|record| record.id.to_string()));
            older.must_not.push(Condition::has_id(stored));
            self.delete_matching(&collection, older).await?;
        }
        Ok(())
    }

    /// The stored record of a chunk. When earlier versions left more than one
    /// copy, it is the one stored last.
    pub(crate) async fn get_embedding(
        &self,
        id: &str,
        namespace: Option<&str>,
    ) -> Result<Option<EmbeddingRecord>, DripstoneError> {
        let collection = self.collection_name(namespace.unwrap_or(DEFAULT_NAMESPACE));
        let copies = self
            .scroll_records(&collection, Some(with_chunk_ids([id.to_string()])))
            .await?;
        Ok(copies.into_iter().max_by_key(|record| record.updated_at))
    }

    pub(crate) async fn delete_embedding(
        &self,
        id: &str,
        namespace: Option<&str>,
    ) -> Result<(), DripstoneError> {
        let collection = self.collection_name(namespace.unwrap_or(DEFAULT_NAMESPACE));
        self.delete_matching(&collection, with_chunk_ids([id.to_string()]))
            .await
    }

    pub(crate) async fn similarity_search(
        &self,
        vector: &[f32],
        limit: usize,
        metric: SimilarityMetric,
        namespace: Option<&str>,
    ) -> Result<Vec<SimilarityResult>, DripstoneError> {
        check_query_metric(metric, self.distance)?;
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        self.ensure_matching_collection(namespace).await?;

        let collection = self.collection_name(namespace);

        let search_result = self
            .client
            .search_points(
                SearchPointsBuilder::new(&collection, vector.to_vec(), limit as u64)
                    .with_payload(true)
                    .with_vectors(true),
            )
            .await
            .map_err(|e| DripstoneError::storage_with_source("failed to search points", e))?;

        let mut results = Vec::new();
        for scored_point in search_result.result {
            let record = Self::scored_point_to_record(scored_point.clone())?;
            let score = similarity_score(metric, scored_point.score);

            results.push(SimilarityResult::new(std::sync::Arc::new(record), score));
        }

        Ok(results)
    }

    pub(crate) async fn list_namespaces(&self) -> Result<Vec<String>, DripstoneError> {
        let collections =
            self.client.list_collections().await.map_err(|e| {
                DripstoneError::storage_with_source("failed to list collections", e)
            })?;

        let mut namespaces = Vec::new();
        for collection in collections.collections {
            let name = collection.name;
            // Remove collection prefix to get namespace
            if let Some(namespace) = name.strip_prefix(&self.collection_prefix) {
                namespaces.push(namespace.to_string());
            }
        }

        Ok(namespaces)
    }

    pub(crate) async fn flush_namespace(&self, namespace: &str) -> Result<(), DripstoneError> {
        let collection = self.collection_name(namespace);
        let exists = self
            .client
            .collection_exists(&collection)
            .await
            .map_err(|e| {
                DripstoneError::storage_with_source("failed to check collection existence", e)
            })?;
        if !exists {
            return Ok(());
        }

        // Delete all points in the collection by scrolling and deleting
        let mut offset = None;
        loop {
            let mut scroll_builder = ScrollPointsBuilder::new(&collection)
                .with_payload(false)
                .with_vectors(false)
                .limit(1000);

            if let Some(off) = offset {
                scroll_builder = scroll_builder.offset(off);
            }

            let scroll_result =
                self.client.scroll(scroll_builder).await.map_err(|e| {
                    DripstoneError::storage_with_source("failed to scroll points", e)
                })?;

            let points = scroll_result.result;
            let next_offset = scroll_result.next_page_offset;

            if points.is_empty() {
                break;
            }

            // Extract point IDs
            let point_ids: Vec<qdrant_client::qdrant::PointId> =
                points.into_iter().filter_map(|p| p.id).collect();

            if !point_ids.is_empty() {
                // Delete points
                use qdrant_client::qdrant::PointsIdsList;
                self.client
                    .delete_points(
                        DeletePointsBuilder::new(&collection)
                            .points(PointsIdsList { ids: point_ids })
                            .wait(true),
                    )
                    .await
                    .map_err(|e| {
                        DripstoneError::storage_with_source("failed to delete points", e)
                    })?;
            }

            offset = next_offset;
            if offset.is_none() {
                break;
            }
        }

        Ok(())
    }

    pub(crate) async fn count_embeddings(
        &self,
        namespace: Option<&str>,
    ) -> Result<usize, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let collection = self.collection_name(namespace);

        let collection_info = self
            .client
            .collection_info(&collection)
            .await
            .map_err(|e| DripstoneError::storage_with_source("failed to get collection info", e))?;

        let count = collection_info
            .result
            .and_then(|info| info.points_count)
            .unwrap_or(0);

        usize::try_from(count)
            .map_err(|_| DripstoneError::storage("qdrant count exceeds addressable size"))
    }

    pub(crate) async fn list_embeddings(
        &self,
        namespace: &str,
    ) -> Result<Vec<EmbeddingRecord>, DripstoneError> {
        self.scroll_records(&self.collection_name(namespace), None)
            .await
    }

    /// Every record of the collection that matches `filter`.
    async fn scroll_records(
        &self,
        collection: &str,
        filter: Option<Filter>,
    ) -> Result<Vec<EmbeddingRecord>, DripstoneError> {
        let mut records = Vec::new();
        let mut offset = None;

        loop {
            let mut scroll_builder = ScrollPointsBuilder::new(collection)
                .with_payload(true)
                .with_vectors(true)
                .limit(100);

            if let Some(filter) = filter.clone() {
                scroll_builder = scroll_builder.filter(filter);
            }
            if let Some(off) = offset {
                scroll_builder = scroll_builder.offset(off);
            }

            let scroll_result =
                self.client.scroll(scroll_builder).await.map_err(|e| {
                    DripstoneError::storage_with_source("failed to scroll points", e)
                })?;

            let points = scroll_result.result;
            let next_offset = scroll_result.next_page_offset;

            for point in points {
                let record = Self::retrieved_point_to_record(point)?;
                records.push(record);
            }

            offset = next_offset;
            if offset.is_none() {
                break;
            }
        }

        Ok(records)
    }
}

// =============================================================================
// NEW API (Dripstone 0.2) - Backend trait implementation
// =============================================================================

use crate::core::{Capabilities, Chunk, SearchQuery, SearchResult};
use crate::traits::Backend;
use std::fmt;

impl fmt::Debug for QdrantGrpcBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QdrantBackend")
            .field("collection_prefix", &self.collection_prefix)
            .field("vector_dimension", &self.vector_dimension)
            .finish_non_exhaustive()
    }
}

/// Qdrant backend for the new `Dripstone` API.
#[derive(Debug)]
pub struct QdrantBackend {
    inner: QdrantGrpcBackend,
}

impl QdrantBackend {
    /// Create a new Qdrant backend.
    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub async fn connect(grpc_url: &str, vector_dimension: usize) -> Result<Self, DripstoneError> {
        let options = QdrantGrpcBackendOptions::new(grpc_url, vector_dimension);
        let inner = QdrantGrpcBackend::new(options).await?;
        Ok(Self { inner })
    }

    /// Create a new Qdrant backend with options.
    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub async fn with_options(options: QdrantGrpcBackendOptions) -> Result<Self, DripstoneError> {
        let inner = QdrantGrpcBackend::new(options).await?;
        Ok(Self { inner })
    }

    /// The `limit` nearest chunks of the query's namespace, without its filter.
    async fn nearest(
        &self,
        query: &SearchQuery,
        limit: usize,
    ) -> Result<Vec<SearchResult>, DripstoneError> {
        let inner_results = self
            .inner
            .similarity_search(
                &query.vector,
                limit,
                SimilarityMetric::from(query.metric),
                query.namespace.as_deref(),
            )
            .await?;

        let mut results = Vec::with_capacity(inner_results.len());
        for (i, r) in inner_results.into_iter().enumerate() {
            let chunk = chunk_envelope::decode_chunk(&r.record, None)?;
            results.push(SearchResult::new(chunk, r.score, i));
        }
        Ok(results)
    }
}

#[async_trait]
impl Backend for QdrantBackend {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            native_hybrid: false,
            native_full_text: false,
            native_hybrid_full_text: false,
            native_filter: false,
            requires_exact_filter_pass: false,
            supports_namespaces: true,
            native_maxsim: false,
            max_dimension: None,
            max_batch: Some(500),
            supports_streaming: false,
        }
    }

    async fn upsert(&self, chunks: &[Chunk]) -> Result<(), DripstoneError> {
        let mut by_namespace: HashMap<&str, Vec<EmbeddingRecord>> = HashMap::new();
        for chunk in chunks {
            by_namespace
                .entry(chunk.namespace.as_deref().unwrap_or(DEFAULT_NAMESPACE))
                .or_default()
                .push(chunk_envelope::embedding_record_from_chunk(chunk));
        }
        for (namespace, records) in by_namespace {
            self.inner.upsert_embeddings(namespace, &records).await?;
        }
        Ok(())
    }

    async fn get(
        &self,
        id: &str,
        namespace: Option<&str>,
    ) -> Result<Option<Chunk>, DripstoneError> {
        let record = self.inner.get_embedding(id, namespace).await?;
        match record {
            Some(r) => Ok(Some(chunk_envelope::decode_chunk(&r, None)?)),
            None => Ok(None),
        }
    }

    async fn delete(&self, id: &str, namespace: Option<&str>) -> Result<(), DripstoneError> {
        self.inner.delete_embedding(id, namespace).await
    }

    async fn delete_document(
        &self,
        doc_id: &str,
        namespace: Option<&str>,
    ) -> Result<usize, DripstoneError> {
        use qdrant_client::qdrant::PointsIdsList;

        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        self.inner.ensure_collection(namespace).await?;
        let collection = self.inner.collection_name(namespace);

        let mut deleted: usize = 0;
        let mut offset = None;
        let mut to_delete: Vec<qdrant_client::qdrant::PointId> = Vec::new();

        loop {
            let mut scroll_builder = ScrollPointsBuilder::new(&collection)
                .with_payload(true)
                .with_vectors(false)
                .limit(1000);

            if let Some(off) = offset {
                scroll_builder = scroll_builder.offset(off);
            }

            let scroll_result = self
                .inner
                .client
                .scroll(scroll_builder)
                .await
                .map_err(|e| DripstoneError::storage_with_source("failed to scroll points", e))?;

            let points = scroll_result.result;
            let next_offset = scroll_result.next_page_offset;

            if points.is_empty() {
                break;
            }

            for point in points {
                let payload = point.payload;
                let metadata = payload
                    .get("metadata")
                    .and_then(extract_string_from_value)
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());

                let matches_doc = metadata
                    .as_ref()
                    .and_then(doc_id_from_envelope)
                    .is_some_and(|v| v == doc_id);

                if matches_doc && let Some(pid) = point.id {
                    to_delete.push(pid);
                }

                if to_delete.len() >= 1000 {
                    let batch = std::mem::take(&mut to_delete);
                    let batch_len = batch.len();
                    self.inner
                        .client
                        .delete_points(
                            DeletePointsBuilder::new(&collection)
                                .points(PointsIdsList { ids: batch })
                                .wait(true),
                        )
                        .await
                        .map_err(|e| {
                            DripstoneError::storage_with_source("failed to delete points", e)
                        })?;
                    deleted += batch_len;
                }
            }

            offset = next_offset;
            if offset.is_none() {
                break;
            }
        }

        if !to_delete.is_empty() {
            let batch = std::mem::take(&mut to_delete);
            let batch_len = batch.len();
            self.inner
                .client
                .delete_points(
                    DeletePointsBuilder::new(&collection)
                        .points(PointsIdsList { ids: batch })
                        .wait(true),
                )
                .await
                .map_err(|e| DripstoneError::storage_with_source("failed to delete points", e))?;
            deleted += batch_len;
        }

        Ok(deleted)
    }

    async fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, DripstoneError> {
        // The metadata of a chunk is one JSON text in its payload, so a Qdrant
        // filter cannot reach into it.
        search_matching(query, first_request(query), usize::MAX, |limit| {
            self.nearest(query, limit)
        })
        .await
    }

    async fn namespaces(&self) -> Result<Vec<String>, DripstoneError> {
        self.inner.list_namespaces().await
    }

    async fn delete_namespace(&self, namespace: &str) -> Result<(), DripstoneError> {
        self.inner.flush_namespace(namespace).await
    }

    async fn count(&self, namespace: Option<&str>) -> Result<usize, DripstoneError> {
        self.inner.count_embeddings(namespace).await
    }

    async fn list(
        &self,
        namespace: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<Chunk>, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let records = self.inner.list_embeddings(namespace).await?;

        let mut chunks = Vec::with_capacity(records.len());
        for record in records {
            chunks.push(chunk_envelope::decode_chunk(&record, Some(namespace))?);
        }

        if let Some(limit) = limit {
            chunks.truncate(limit);
        }

        Ok(chunks)
    }
}

#[cfg(test)]
mod distance_tests {
    use super::{
        CollectionInfo, Distance, HashMap, HashSet, Mutex, Qdrant, QdrantBackend,
        QdrantGrpcBackend, QdrantGrpcBackendOptions, VectorParams, VectorsConfig, grpc_distance,
        similarity_score, stored_distance, vectors_config,
    };
    use crate::core::{Metric, SearchQuery};
    use crate::embedding::SimilarityMetric;
    use crate::traits::Backend;
    use qdrant_client::qdrant::{CollectionConfig, CollectionParams, VectorParamsMap};

    #[test]
    fn each_metric_maps_to_its_own_qdrant_distance() {
        for (metric, distance) in [
            (SimilarityMetric::Cosine, Distance::Cosine),
            (SimilarityMetric::Dot, Distance::Dot),
            (SimilarityMetric::Euclidean, Distance::Euclid),
            (SimilarityMetric::Manhattan, Distance::Manhattan),
        ] {
            assert_eq!(grpc_distance(metric).ok(), Some(distance), "{metric:?}");
        }
    }

    #[tokio::test]
    async fn chebyshev_is_rejected_before_connecting() {
        let mut options = QdrantGrpcBackendOptions::new("http://127.0.0.1:1", 2);
        options.distance = SimilarityMetric::Chebyshev;
        let error = QdrantGrpcBackend::new(options)
            .await
            .err()
            .map(|error| error.to_string());
        assert_eq!(
            error.as_deref(),
            Some(
                "backend misconfiguration: qdrant does not support Chebyshev distance; a \
                 collection that an earlier version created for it uses Euclid, so set the \
                 backend distance and query metric to Euclidean to keep it"
            )
        );
    }

    fn collection_info(config: vectors_config::Config) -> CollectionInfo {
        CollectionInfo {
            config: Some(CollectionConfig {
                params: Some(CollectionParams {
                    vectors_config: Some(VectorsConfig {
                        config: Some(config),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn the_stored_distance_is_read_from_the_collection_info() {
        let params = VectorParams {
            size: 2,
            distance: 2,
            ..Default::default()
        };
        let info = collection_info(vectors_config::Config::Params(params.clone()));
        assert_eq!(stored_distance(Some(info)), Some(Distance::Euclid));
        for (name, distance) in [("", Some(Distance::Euclid)), ("title", None)] {
            let named = vectors_config::Config::ParamsMap(VectorParamsMap {
                map: HashMap::from([(name.to_string(), params.clone())]),
            });
            assert_eq!(
                stored_distance(Some(collection_info(named))),
                distance,
                "vector named {name:?}"
            );
        }
        assert_eq!(stored_distance(None), None);
    }

    #[test]
    fn distances_score_one_over_one_plus_d_and_similarities_score_raw() {
        for (metric, score) in [
            (SimilarityMetric::Manhattan, 0.25_f32),
            (SimilarityMetric::Euclidean, 0.25),
            (SimilarityMetric::Cosine, 3.0),
            (SimilarityMetric::Dot, 3.0),
        ] {
            let actual = similarity_score(metric, 3.0);
            assert!(
                (actual - score).abs() < f32::EPSILON,
                "{metric:?}: {actual}"
            );
        }
    }

    /// The backend is built without its health check, and nothing listens on
    /// the port, so only a check made before any request gives this error.
    #[tokio::test]
    async fn a_query_metric_that_differs_is_rejected() -> Result<(), String> {
        let client = Qdrant::from_url("http://127.0.0.1:1")
            .skip_compatibility_check()
            .build()
            .map_err(|error| error.to_string())?;
        let backend = QdrantBackend {
            inner: QdrantGrpcBackend {
                client,
                collection_prefix: "embeddings_".to_string(),
                vector_dimension: 2,
                distance: SimilarityMetric::Manhattan,
                checked_collections: Mutex::new(HashSet::new()),
                indexed_collections: Mutex::new(HashSet::new()),
                batch_size: 1,
            },
        };
        let query = SearchQuery::new(vec![1.0, 0.0]).metric(Metric::Euclidean);
        let error = backend
            .search(&query)
            .await
            .err()
            .map(|error| error.to_string());
        assert_eq!(
            error.as_deref(),
            Some(
                "backend misconfiguration: requested metric Euclidean differs from collection \
                 metric Manhattan"
            )
        );
        Ok(())
    }
}
