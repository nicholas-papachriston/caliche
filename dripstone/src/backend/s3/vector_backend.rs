//! S3 Vector Backend implementation using S3 Vector Buckets API
//!
//! This backend uses AWS S3 Vector Buckets (preview feature) for native vector storage
//! and server-side similarity search.

use async_trait::async_trait;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::Arc;

use super::vectors::{
    QueryResult, S3VectorClient, VectorConfig, VectorData, VectorDistanceMetric, VectorInsert,
};
use crate::backend::filtered_search::{Service, matching_hits};
use crate::core::{Capabilities, Chunk, Metric, SearchQuery, SearchResult};
use crate::errors::DripstoneError;
use crate::search::Filter;
use crate::traits::Backend;
use crate::utils::build_composite_key;

const INTERNAL_NAMESPACE_METADATA_KEY: &str = "__dripstone_namespace";

/// The document ID of a chunk whose ID does not hold it.
const INTERNAL_DOCUMENT_METADATA_KEY: &str = "__dripstone_doc_id";

/// The most vectors S3 Vectors returns for one `GetVectors`.
const MAX_GET_KEYS: usize = 100;

type Metadata = Option<HashMap<String, serde_json::Value>>;

/// The most hits S3 Vectors returns for one search.
const MAX_TOP_K: usize = 10_000;

/// The most values an index in `ENHANCED` mode takes in one filter.
const MAX_FILTER_VALUES: usize = 100;

/// What S3 Vectors can apply of `filter`. Every vector that `filter` matches
/// passes it, and others can pass too, so each hit still needs
/// [`Filter::matches`].
///
/// Negations are left out: S3 Vectors reads them differently for a list value
/// and does not document them for a missing key.
fn prefilter(filter: &Filter) -> Option<serde_json::Value> {
    // A dot is a path to Dripstone and part of the key to S3 Vectors.
    let key = |field: &str| !field.contains('.') && !field.starts_with('$');
    let scalar =
        |value: &serde_json::Value| value.is_string() || value.is_number() || value.is_boolean();
    let compare = |field: &str, operator: &str, value: &serde_json::Value| {
        (key(field) && value.is_number()).then(|| serde_json::json!({ field: { operator: value } }))
    };
    match filter {
        Filter::Equal { field, value } if key(field) && scalar(value) => {
            Some(serde_json::json!({ field: { "$eq": value } }))
        }
        Filter::In { field, values }
            if key(field) && !values.is_empty() && values.iter().all(scalar) =>
        {
            Some(serde_json::json!({ field: { "$in": values } }))
        }
        Filter::GreaterThan { field, value } => compare(field, "$gt", value),
        Filter::LessThan { field, value } => compare(field, "$lt", value),
        Filter::GreaterThanOrEqual { field, value } => compare(field, "$gte", value),
        Filter::LessThanOrEqual { field, value } => compare(field, "$lte", value),
        Filter::And { left, right } => both(prefilter(left), prefilter(right)),
        Filter::Or { left, right } => {
            Some(serde_json::json!({ "$or": [prefilter(left)?, prefilter(right)?] }))
        }
        Filter::Equal { .. }
        | Filter::NotEqual { .. }
        | Filter::In { .. }
        | Filter::NotIn { .. }
        | Filter::Not { .. } => None,
    }
}

/// The number of values in a filter for S3 Vectors.
fn value_count(filter: &serde_json::Value) -> usize {
    match filter {
        serde_json::Value::Object(object) => object.values().map(value_count).sum(),
        serde_json::Value::Array(array) => array.iter().map(value_count).sum(),
        _ => 1,
    }
}

/// Both filters, or the one that is there.
fn both(
    left: Option<serde_json::Value>,
    right: Option<serde_json::Value>,
) -> Option<serde_json::Value> {
    match (left, right) {
        (Some(left), Some(right)) => Some(serde_json::json!({ "$and": [left, right] })),
        (left, right) => left.or(right),
    }
}

/// Configuration for S3 Vector Backend
#[derive(Debug, Clone)]
pub struct S3VectorBackendConfig {
    /// Vector bucket name
    pub bucket_name: String,
    /// Vector index name
    pub index_name: String,
    /// Vector dimension (1-4096)
    pub dimension: usize,
    /// Distance metric
    pub distance_metric: Metric,
    /// AWS region
    pub region: String,
    /// Batch size for bulk operations
    pub batch_size: usize,
    /// AWS access key ID (optional, uses default credentials if not set)
    pub access_key_id: Option<String>,
    /// AWS secret access key (optional, uses default credentials if not set)
    pub secret_access_key: Option<String>,
    /// AWS session token for temporary credentials (optional)
    pub session_token: Option<String>,
    /// Standard S3 bucket for `__dripstone_indexes/.../_keys.json` (vector buckets are not object stores).
    /// Without it, the list of the keys is lost at a restart, and a delete of a
    /// document then finds nothing.
    pub sidecar_s3_bucket: Option<String>,
    /// Oversample factor for `QueryVectors` when client-side refinement is enabled.
    pub search_oversample_factor: usize,
    /// Hard upper bound on the number of S3 candidates fetched for client-side refinement.
    pub search_oversample_max_candidates: usize,
    /// Whether to fetch candidate vectors and recompute exact scores locally.
    pub search_refine_with_vectors: bool,
}

impl S3VectorBackendConfig {
    pub fn new(
        bucket_name: impl Into<String>,
        index_name: impl Into<String>,
        dimension: usize,
        access_key_id: Option<String>,
        secret_access_key: Option<String>,
        session_token: Option<String>,
    ) -> Self {
        Self {
            bucket_name: bucket_name.into(),
            index_name: index_name.into(),
            dimension,
            distance_metric: Metric::Cosine,
            region: "us-east-1".to_string(),
            batch_size: 100,
            access_key_id,
            secret_access_key,
            session_token,
            sidecar_s3_bucket: None,
            search_oversample_factor: 4,
            search_oversample_max_candidates: 64,
            search_refine_with_vectors: true,
        }
    }

    #[must_use]
    pub fn with_sidecar_s3_bucket(mut self, bucket: impl Into<String>) -> Self {
        self.sidecar_s3_bucket = Some(bucket.into());
        self
    }

    #[must_use]
    pub const fn with_distance_metric(mut self, metric: Metric) -> Self {
        self.distance_metric = metric;
        self
    }

    #[must_use]
    pub fn with_region(mut self, region: impl Into<String>) -> Self {
        self.region = region.into();
        self
    }

    #[must_use]
    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    #[must_use]
    pub fn with_search_oversample_factor(mut self, factor: usize) -> Self {
        self.search_oversample_factor = factor.max(1);
        self
    }

    #[must_use]
    pub fn with_search_oversample_max_candidates(mut self, max_candidates: usize) -> Self {
        self.search_oversample_max_candidates = max_candidates.max(1);
        self
    }

    #[must_use]
    pub const fn with_search_refine_with_vectors(mut self, enabled: bool) -> Self {
        self.search_refine_with_vectors = enabled;
        self
    }
}

/// S3 Vector Backend using native S3 Vector Buckets
#[derive(Debug)]
pub struct S3VectorBackend {
    client: Arc<S3VectorClient>,
    config: S3VectorBackendConfig,
    /// Track vector keys per namespace for listing
    namespace_index: Arc<RwLock<HashMap<String, Vec<String>>>>,
}

impl S3VectorBackend {
    fn requested_candidate_count(&self, limit: usize) -> usize {
        if limit == 0 {
            return 0;
        }

        if !self.config.search_refine_with_vectors {
            return limit;
        }

        let oversampled = limit.saturating_mul(self.config.search_oversample_factor.max(1));
        oversampled
            .max(limit)
            .min(self.config.search_oversample_max_candidates.max(limit))
    }

    /// Create a new S3 Vector Backend with optional AWS credentials
    ///
    /// Credentials can be provided via:
    /// 1. Config fields (takes precedence)
    /// 2. Environment variables (fallback)
    /// 3. Default AWS credentials chain (if neither provided)
    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub async fn new(config: S3VectorBackendConfig) -> Result<Self, DripstoneError> {
        use crate::aws::{AwsSdkConfigOpts, load_sdk_config};

        let aws_config = load_sdk_config(AwsSdkConfigOpts {
            region: Some(config.region.as_str()),
            endpoint_url: None,
            access_key_id: config.access_key_id.as_deref(),
            secret_access_key: config.secret_access_key.as_deref(),
            session_token: config.session_token.as_deref(),
            credentials_provider_name: "s3-vector-backend",
        })
        .await?;
        let aws_client = aws_sdk_s3::Client::new(&aws_config);

        Self::with_aws_client(config, aws_config, aws_client)
    }

    /// Create with an existing AWS S3 client and the `SdkConfig` used to build it.
    ///
    /// Pass the same `SdkConfig` so SigV4 signing for `s3vectors` uses the same
    /// credentials as sidecar S3 object operations.
    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub fn with_aws_client(
        config: S3VectorBackendConfig,
        aws_config: aws_config::SdkConfig,
        aws_client: aws_sdk_s3::Client,
    ) -> Result<Self, DripstoneError> {
        let vector_config = VectorConfig {
            bucket_name: config.bucket_name.clone(),
            index_name: config.index_name.clone(),
            dimension: config.dimension,
            distance_metric: VectorDistanceMetric::try_from_core_metric(config.distance_metric)?,
            region: config.region.clone(),
            sidecar_s3_bucket: config.sidecar_s3_bucket.clone(),
        };

        let client = S3VectorClient::new(vector_config, aws_config, aws_client)?;

        Ok(Self {
            client: Arc::new(client),
            config,
            namespace_index: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    /// Generate a namespaced key for S3 Vectors
    fn namespaced_key(id: &str, namespace: Option<&str>) -> String {
        build_composite_key(namespace, id).into_owned()
    }

    /// Parse namespace from a namespaced key
    fn parse_key(key: &str) -> (Option<String>, String) {
        if let Some((ns, id)) = key.split_once(':') {
            if ns == "default" {
                (None, id.to_string())
            } else {
                (Some(ns.to_string()), id.to_string())
            }
        } else {
            (None, key.to_string())
        }
    }

    /// The keys of `namespace` that a delete of the document `doc_id` deletes,
    /// and the listed keys without a record whose ID names no other document.
    ///
    /// # Errors
    ///
    /// Returns an error, before anything is deleted, when a record can be a
    /// chunk of the document and does not say so.
    async fn keys_of_document(
        &self,
        doc_id: &str,
        namespace: Option<&str>,
    ) -> Result<Vec<String>, DripstoneError> {
        // The namespace and the ID can both contain `:`.
        let prefix = Self::namespaced_key("", namespace);
        let mut candidates = self.get_namespace_keys(namespace).await?;
        candidates.retain(|key| {
            key.strip_prefix(prefix.as_str())
                .and_then(|id| id.strip_prefix(doc_id))
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('#'))
        });
        let mut keys = Vec::with_capacity(candidates.len());
        for batch in candidates.chunks(self.config.batch_size.clamp(1, MAX_GET_KEYS)) {
            let records = self.records(batch).await?;
            for key in batch {
                // Without a record, a stopped delete left the key in the list.
                let id = key.strip_prefix(prefix.as_str()).unwrap_or(key);
                let Some(metadata) = records.get(key) else {
                    if document_of(id, None).is_none_or(|owner| owner == doc_id) {
                        keys.push(key.clone());
                    }
                    continue;
                };
                match document_of(id, metadata.as_ref()) {
                    Some(owner) if owner == doc_id => keys.push(key.clone()),
                    Some(_) => {}
                    None => {
                        return Err(DripstoneError::storage(format!(
                            "the record '{key}' does not say which document it belongs to; \
                             delete it by its chunk ID or store it again with its document ID, \
                             then delete the document '{doc_id}'"
                        )));
                    }
                }
            }
        }
        Ok(keys)
    }

    /// The metadata of each of `keys` that has a record.
    async fn records(&self, keys: &[String]) -> Result<HashMap<String, Metadata>, DripstoneError> {
        let read = match self.client.get_vectors(keys.to_vec()).await {
            Err(error) if absent_vector_key(&error) => {
                let mut read = Vec::new();
                // One missing key can fail the whole request.
                for key in keys.iter().filter(|_| keys.len() > 1) {
                    match self.client.get_vectors(vec![key.clone()]).await {
                        Err(error) if absent_vector_key(&error) => {}
                        found => read.append(&mut found?),
                    }
                }
                read
            }
            read => read?,
        };
        Ok(read
            .into_iter()
            .map(|record| (record.key, record.metadata))
            .collect())
    }

    fn metadata_namespace(namespace: Option<&str>) -> &str {
        namespace.unwrap_or("default")
    }

    /// Convert Chunk to `VectorInsert`
    fn chunk_to_insert(&self, chunk: &Chunk) -> Result<VectorInsert, DripstoneError> {
        if chunk.vector.len() != self.config.dimension {
            return Err(DripstoneError::storage(format!(
                "Vector dimension mismatch: expected {}, got {}",
                self.config.dimension,
                chunk.vector.len()
            )));
        }

        let key = Self::namespaced_key(&chunk.id, chunk.namespace.as_deref());

        // Store namespace in filterable metadata so direct S3 queries stay namespace-scoped.
        let mut metadata: HashMap<String, serde_json::Value> = chunk
            .metadata
            .as_object()
            .map(|obj| obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        metadata.insert(
            INTERNAL_NAMESPACE_METADATA_KEY.to_string(),
            serde_json::json!(Self::metadata_namespace(chunk.namespace.as_deref())),
        );
        // The caller's metadata must not name another document.
        metadata.remove(INTERNAL_DOCUMENT_METADATA_KEY);
        if document_of(&chunk.id, None) != Some(chunk.doc_id.as_str()) {
            metadata.insert(
                INTERNAL_DOCUMENT_METADATA_KEY.to_string(),
                serde_json::json!(chunk.doc_id),
            );
        }

        Ok(VectorInsert {
            key,
            data: VectorData {
                // Convert Arc<[f32]> to Vec<f32> for S3 vector API
                float32: chunk.vector.to_vec(),
            },
            metadata: Some(metadata),
        })
    }

    fn metadata_from_s3(
        metadata: Option<&HashMap<String, serde_json::Value>>,
    ) -> serde_json::Value {
        let mut object: serde_json::Map<String, serde_json::Value> = metadata
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        object.remove(INTERNAL_NAMESPACE_METADATA_KEY);
        object.remove(INTERNAL_DOCUMENT_METADATA_KEY);
        serde_json::Value::Object(object)
    }

    /// The filter to send with a search: the query's namespace, and what
    /// S3 Vectors can apply of the query's filter.
    fn search_filter(query: &SearchQuery) -> Option<HashMap<String, serde_json::Value>> {
        let namespace = query
            .namespace
            .as_deref()
            .map(|namespace| serde_json::json!({ INTERNAL_NAMESPACE_METADATA_KEY: namespace }));
        // A longer filter is left to Dripstone; the namespace is one value.
        let prefilter = query
            .filter
            .as_ref()
            .and_then(prefilter)
            .filter(|prefilter| value_count(prefilter) < MAX_FILTER_VALUES);
        match both(namespace, prefilter)? {
            serde_json::Value::Object(filter) => Some(filter.into_iter().collect()),
            _ => None,
        }
    }

    fn query_result_to_chunk_with_vector(
        &self,
        result: &QueryResult,
        vector: Option<&[f32]>,
        include_vector: bool,
    ) -> Chunk {
        let (namespace, id) = Self::parse_key(&result.key);

        let doc_id = document_of(&id, result.metadata.as_ref()).unwrap_or(&id);
        let chunk_index = document_and_index(&id).map_or(0, |(_, index)| index);

        let metadata = Self::metadata_from_s3(result.metadata.as_ref());
        let vector = if include_vector {
            vector.map_or_else(
                || vec![0.0; self.config.dimension],
                std::borrow::ToOwned::to_owned,
            )
        } else {
            vec![0.0; self.config.dimension]
        };

        // We don't have content, start_offset, end_offset, total_chunks from S3 Vectors
        // Use defaults - in practice, you might want to store these in metadata
        let mut chunk = Chunk::new(
            doc_id,
            chunk_index,
            "", // Content not available from S3 Vectors
            vector,
            0, // start_offset
            0, // end_offset
            1, // total_chunks (assume 1 if not known)
            metadata,
            namespace,
        );
        chunk.id = id;
        chunk
    }

    async fn fetch_query_result_vectors(
        &self,
        results: &[QueryResult],
    ) -> Result<HashMap<String, Vec<f32>>, DripstoneError> {
        let mut vectors = HashMap::with_capacity(results.len());
        if results.is_empty() {
            return Ok(vectors);
        }

        let batch_size = self.config.batch_size.max(1);
        let keys: Vec<String> = results.iter().map(|result| result.key.clone()).collect();
        for batch in keys.chunks(batch_size) {
            let retrieved = self.client.get_vectors(batch.to_vec()).await?;
            for retrieved_vec in retrieved {
                vectors.insert(retrieved_vec.key, retrieved_vec.data.float32);
            }
        }

        Ok(vectors)
    }

    /// A search must use the index's metric: S3 Vectors ranks and reports
    /// distances by the metric the index was created with.
    fn ensure_index_metric(index: Metric, query: Metric) -> Result<(), DripstoneError> {
        if index == query {
            return Ok(());
        }
        Err(DripstoneError::Misconfiguration(format!(
            "s3 vectors index metric {index:?} differs from requested metric {query:?}"
        )))
    }

    /// The [`SearchResult::score`] of one query result.
    ///
    /// With `prefer_exact_vector` and the candidate's vector, the score is
    /// computed locally. Otherwise it comes from the distance S3 Vectors
    /// reports: `1 - cosine` for a cosine index, the distance for a
    /// Euclidean index. A result with neither a distance nor a vector is an
    /// error, because no score for it would rank it correctly.
    fn score_query_result(
        query: &SearchQuery,
        s3_metric: VectorDistanceMetric,
        query_result: &QueryResult,
        vector: Option<&[f32]>,
        prefer_exact_vector: bool,
    ) -> Result<f32, DripstoneError> {
        let exact = |vector: &[f32]| {
            query
                .metric
                .compute(&query.vector, vector)
                .map(|raw| query.metric.score(raw))
        };
        if prefer_exact_vector && let Some(vector) = vector {
            return exact(vector);
        }
        match (query_result.distance, vector) {
            (Some(distance), _) => Ok(match s3_metric {
                VectorDistanceMetric::Cosine => 1.0 - distance,
                VectorDistanceMetric::Euclidean => query.metric.score(distance),
            }),
            (None, Some(vector)) => exact(vector),
            (None, None) => Err(DripstoneError::storage(format!(
                "s3 vectors query result {} has no distance",
                query_result.key
            ))),
        }
    }

    /// Sort best first (every score is higher-is-better) and keep `limit`.
    fn sort_results(query: &SearchQuery, results: &mut Vec<SearchResult>) {
        results.sort_by(|a, b| b.score.total_cmp(&a.score));
        results.truncate(query.limit);
        for (i, result) in results.iter_mut().enumerate() {
            result.rank = i;
        }
    }

    /// Convert S3 Vector `RetrievedVector` to Chunk
    fn retrieved_vector_to_chunk(retrieved: &super::vectors::RetrievedVector) -> Chunk {
        let (namespace, id) = Self::parse_key(&retrieved.key);

        let doc_id = document_of(&id, retrieved.metadata.as_ref()).unwrap_or(&id);
        let chunk_index = document_and_index(&id).map_or(0, |(_, index)| index);

        let metadata = Self::metadata_from_s3(retrieved.metadata.as_ref());

        let mut chunk = Chunk::new(
            doc_id,
            chunk_index,
            "", // Content not available
            retrieved.data.float32.clone(),
            0,
            0,
            1,
            metadata,
            namespace,
        );
        chunk.id = id;
        chunk
    }

    /// Update namespace index after insert
    fn add_to_namespace_index(&self, key: &str, namespace: Option<&str>) {
        let ns = namespace.unwrap_or("default");
        let mut index = self.namespace_index.write();
        let entry = index.entry(ns.to_string()).or_default();

        if !entry.contains(&key.to_string()) {
            entry.push(key.to_string());
        }
        drop(index);
    }

    /// Remove from namespace index
    fn remove_from_namespace_index(&self, key: &str, namespace: Option<&str>) {
        let ns = namespace.unwrap_or("default");
        let mut index = self.namespace_index.write();

        if let Some(entry) = index.get_mut(ns) {
            entry.retain(|item| item != key);
        }
    }

    /// Get all keys in a namespace
    async fn get_namespace_keys(
        &self,
        namespace: Option<&str>,
    ) -> Result<Vec<String>, DripstoneError> {
        let ns = namespace.unwrap_or("default");
        let keys = self.client.list_vectors_in_namespace(ns).await?;

        // Cache locally (best-effort)
        {
            let mut index = self.namespace_index.write();
            index.insert(ns.to_string(), keys.clone());
        }

        Ok(keys)
    }
}

#[async_trait]
impl Backend for S3VectorBackend {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            native_hybrid: false, // S3 Vectors doesn't support sparse vectors natively
            native_full_text: false,
            native_hybrid_full_text: false,
            native_filter: true, // S3 Vectors supports metadata filtering
            requires_exact_filter_pass: true,
            supports_namespaces: true,
            native_maxsim: false,
            max_dimension: Some(4096), // S3 Vectors limit
            max_batch: Some(self.config.batch_size),
            supports_streaming: false,
        }
    }

    async fn upsert(&self, chunks: &[Chunk]) -> Result<(), DripstoneError> {
        if chunks.is_empty() {
            return Ok(());
        }

        // Convert chunks to VectorInsert format
        let mut inserts = Vec::with_capacity(chunks.len());
        let mut keys_by_namespace: HashMap<String, Vec<String>> = HashMap::new();
        for chunk in chunks {
            let insert = self.chunk_to_insert(chunk)?;
            keys_by_namespace
                .entry(chunk.namespace.as_deref().unwrap_or("default").to_string())
                .or_default()
                .push(insert.key.clone());
            inserts.push(insert);
        }

        // Batch inserts
        for batch in inserts.chunks(self.config.batch_size) {
            self.client.put_vectors(batch.to_vec()).await?;
        }

        // Update durable + in-memory indexes after successful write
        for (ns, keys) in keys_by_namespace {
            self.client.index_add_keys(&ns, keys.clone()).await?;
            for key in keys {
                // For default namespace, the key is still "default:<id>"
                self.add_to_namespace_index(&key, Some(&ns));
            }
        }

        Ok(())
    }

    async fn get(
        &self,
        id: &str,
        namespace: Option<&str>,
    ) -> Result<Option<Chunk>, DripstoneError> {
        let key = Self::namespaced_key(id, namespace);
        let retrieved = match self.client.get_vectors(vec![key]).await {
            Ok(retrieved) => retrieved,
            Err(err) if absent_vector_key(&err) => return Ok(None),
            Err(err) => return Err(err),
        };

        Ok(retrieved.first().map(Self::retrieved_vector_to_chunk))
    }

    async fn delete(&self, id: &str, namespace: Option<&str>) -> Result<(), DripstoneError> {
        let key = Self::namespaced_key(id, namespace);
        self.client.delete_vectors(vec![key]).await?;
        let ns = namespace.unwrap_or("default");
        self.client
            .index_remove_keys(ns, vec![Self::namespaced_key(id, namespace)])
            .await?;
        self.remove_from_namespace_index(&Self::namespaced_key(id, namespace), Some(ns));
        Ok(())
    }

    async fn delete_document(
        &self,
        doc_id: &str,
        namespace: Option<&str>,
    ) -> Result<usize, DripstoneError> {
        let doc_keys = self.keys_of_document(doc_id, namespace).await?;

        if !doc_keys.is_empty() {
            // Delete in batches
            for batch in doc_keys.chunks(self.config.batch_size) {
                self.client.delete_vectors(batch.to_vec()).await?;
            }

            // Remove from durable + in-memory index
            let ns = namespace.unwrap_or("default");
            self.client.index_remove_keys(ns, doc_keys.clone()).await?;
            for key in &doc_keys {
                self.remove_from_namespace_index(key, Some(ns));
            }
        }

        Ok(doc_keys.len())
    }

    async fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, DripstoneError> {
        if query.limit == 0 {
            return Ok(Vec::new());
        }

        Self::ensure_index_metric(self.config.distance_metric, query.metric)?;
        // Validate metric - S3 Vectors only supports Cosine and Euclidean
        let s3_metric = VectorDistanceMetric::try_from_core_metric(query.metric)?;

        let s3_filter = Self::search_filter(query);
        let requested_candidates = self.requested_candidate_count(query.limit);

        // Query S3 Vectors - convert Arc<[f32]> to Vec<f32> for S3 API
        let fetch = |top_k| {
            self.client
                .query_vectors(query.vector.to_vec(), top_k, s3_filter.clone())
        };
        let query_results = match &query.filter {
            None => fetch(requested_candidates).await?,
            Some(filter) => {
                let mut hits = matching_hits(
                    query.limit,
                    requested_candidates,
                    // A filtered query can return fewer hits than there are.
                    Service {
                        max_request: MAX_TOP_K,
                        short_answer_is_all: false,
                    },
                    fetch,
                    |hit: &QueryResult| {
                        filter.matches(&Self::metadata_from_s3(hit.metadata.as_ref()))
                    },
                )
                .await?;
                hits.truncate(requested_candidates);
                hits
            }
        };

        let should_refine =
            self.config.search_refine_with_vectors && query_results.len() > query.limit;
        let prefetched_vectors = if should_refine || query.include_vectors {
            self.fetch_query_result_vectors(&query_results).await?
        } else {
            HashMap::new()
        };

        // Convert to SearchResults
        let mut results: Vec<SearchResult> = Vec::with_capacity(query_results.len());
        for (rank, query_result) in query_results.iter().enumerate() {
            let vector = prefetched_vectors.get(&query_result.key).map(Vec::as_slice);
            let chunk =
                self.query_result_to_chunk_with_vector(query_result, vector, query.include_vectors);
            let score =
                Self::score_query_result(query, s3_metric, query_result, vector, should_refine)?;

            results.push(SearchResult::new(chunk, score, rank));
        }

        Self::sort_results(query, &mut results);

        Ok(results)
    }

    async fn namespaces(&self) -> Result<Vec<String>, DripstoneError> {
        self.client.list_namespaces().await
    }

    async fn delete_namespace(&self, namespace: &str) -> Result<(), DripstoneError> {
        // Get all keys in namespace
        let keys = self.get_namespace_keys(Some(namespace)).await?;

        if !keys.is_empty() {
            // Delete in batches
            for batch in keys.chunks(self.config.batch_size) {
                self.client.delete_vectors(batch.to_vec()).await?;
            }
        }

        // Delete durable index file and clear local cache
        self.client.delete_namespace_index(namespace).await?;
        let mut index = self.namespace_index.write();
        index.remove(namespace);
        drop(index);

        Ok(())
    }

    async fn count(&self, namespace: Option<&str>) -> Result<usize, DripstoneError> {
        let keys = self.get_namespace_keys(namespace).await?;
        Ok(keys.len())
    }

    async fn list(
        &self,
        namespace: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<Chunk>, DripstoneError> {
        let keys = self.get_namespace_keys(namespace).await?;

        let keys_to_fetch = if let Some(limit) = limit {
            keys.into_iter().take(limit).collect()
        } else {
            keys
        };

        if keys_to_fetch.is_empty() {
            return Ok(Vec::new());
        }

        // Fetch chunks in batches
        let mut all_chunks = Vec::new();
        for batch in keys_to_fetch.chunks(self.config.batch_size) {
            let retrieved = self.client.get_vectors(batch.to_vec()).await?;
            for retrieved_vec in retrieved {
                let chunk = Self::retrieved_vector_to_chunk(&retrieved_vec);
                all_chunks.push(chunk);
            }
        }

        Ok(all_chunks)
    }

    async fn flush(&self) -> Result<(), DripstoneError> {
        // S3 Vectors API operations are synchronous, so flush is a no-op
        Ok(())
    }

    async fn close(&self) -> Result<(), DripstoneError> {
        // No resources to close
        Ok(())
    }
}

/// The document ID and the index in a chunk ID of the form `<doc_id>#<index>`.
/// The document ID can contain `#`.
fn document_and_index(id: &str) -> Option<(&str, usize)> {
    let (doc_id, index) = id.rsplit_once('#')?;
    Some((doc_id, index.parse().ok()?))
}

/// The document of the chunk `id`: the stored one, or else the one in the ID.
/// `None` when the record says neither.
fn document_of<'a>(
    id: &'a str,
    metadata: Option<&'a HashMap<String, serde_json::Value>>,
) -> Option<&'a str> {
    metadata
        .and_then(|metadata| metadata.get(INTERNAL_DOCUMENT_METADATA_KEY)?.as_str())
        .or_else(|| Some(document_and_index(id)?.0))
}

/// A missing vector key is `Ok(None)`. A missing index or bucket stays an error.
fn absent_vector_key(err: &DripstoneError) -> bool {
    if !err.is_not_found() {
        return false;
    }
    let text = err.to_string().to_ascii_lowercase();
    if text.contains("index") || text.contains("bucket") || text.contains("nosuchbucket") {
        return false;
    }
    text.contains("vector") || text.contains("nosuchkey") || text.contains("specified key")
}

#[cfg(test)]
mod absent_key_tests {
    use super::{absent_vector_key, document_and_index};
    use crate::errors::DripstoneError;

    #[test]
    fn a_document_id_can_contain_a_hash_sign() {
        assert_eq!(document_and_index("a#3"), Some(("a", 3)));
        assert_eq!(document_and_index("a#b#3"), Some(("a#b", 3)));
        assert_eq!(document_and_index("a"), None);
        assert_eq!(document_and_index("a#intro"), None);
    }

    #[test]
    fn missing_vector_key_is_absent_and_missing_index_is_not() {
        let key =
            DripstoneError::storage("GetVectors: NoSuchKey: The specified key does not exist.");
        assert!(absent_vector_key(&key));
        let index = DripstoneError::storage("the vector index was not found");
        assert!(!absent_vector_key(&index));
        let denied = DripstoneError::storage("AccessDenied");
        assert!(!absent_vector_key(&denied));
    }
}

#[cfg(test)]
mod score_tests {
    use super::S3VectorBackend;
    use crate::backend::s3::vectors::{QueryResult, VectorDistanceMetric};
    use crate::core::{Chunk, Metric, SearchQuery, SearchResult};

    fn scored(
        metric: Metric,
        s3_metric: VectorDistanceMetric,
        distance: Option<f32>,
        vector: Option<&[f32]>,
        prefer_exact_vector: bool,
    ) -> Result<f32, String> {
        let query = SearchQuery::new(vec![1.0, 0.0]).metric(metric);
        let result = QueryResult {
            key: "docs/a#0".to_string(),
            distance,
            metadata: None,
        };
        S3VectorBackend::score_query_result(&query, s3_metric, &result, vector, prefer_exact_vector)
            .map_err(|error| error.to_string())
    }

    #[test]
    fn cosine_score_is_one_minus_the_reported_distance() {
        let cosine = |distance| {
            scored(
                Metric::Cosine,
                VectorDistanceMetric::Cosine,
                Some(distance),
                None,
                false,
            )
        };
        assert_eq!(cosine(0.0), Ok(1.0));
        assert_eq!(cosine(0.5), Ok(0.5));
        assert_eq!(cosine(1.5), Ok(-0.5));
        assert_eq!(cosine(2.0), Ok(-1.0));
    }

    #[test]
    fn euclidean_score_is_one_over_one_plus_the_reported_distance() {
        let euclidean = |distance| {
            scored(
                Metric::Euclidean,
                VectorDistanceMetric::Euclidean,
                Some(distance),
                None,
                false,
            )
        };
        assert_eq!(euclidean(0.0), Ok(1.0));
        assert_eq!(euclidean(1.0), Ok(0.5));
        assert_eq!(euclidean(3.0), Ok(0.25));
    }

    #[test]
    fn exact_vector_score_follows_the_contract() {
        let far: &[f32] = &[4.0, 0.0];
        let exact = |metric, s3_metric| scored(metric, s3_metric, Some(9.0), Some(far), true);
        assert_eq!(
            exact(Metric::Euclidean, VectorDistanceMetric::Euclidean),
            Ok(0.25)
        );
        assert_eq!(exact(Metric::Cosine, VectorDistanceMetric::Cosine), Ok(1.0));
        let missing_distance = scored(
            Metric::Euclidean,
            VectorDistanceMetric::Euclidean,
            None,
            Some(far),
            false,
        );
        assert_eq!(missing_distance, Ok(0.25));
    }

    #[test]
    fn a_query_metric_that_differs_from_the_index_is_rejected() {
        assert_eq!(
            S3VectorBackend::ensure_index_metric(Metric::Euclidean, Metric::Cosine)
                .map_err(|error| error.to_string()),
            Err("backend misconfiguration: s3 vectors index metric Euclidean differs from requested metric Cosine".to_string())
        );
        assert_eq!(
            S3VectorBackend::ensure_index_metric(Metric::Cosine, Metric::Cosine)
                .map_err(|error| error.to_string()),
            Ok(())
        );
    }

    #[test]
    fn result_with_no_distance_and_no_vector_is_an_error() {
        assert_eq!(
            scored(
                Metric::Euclidean,
                VectorDistanceMetric::Euclidean,
                None,
                None,
                false
            ),
            Err("storage error: s3 vectors query result docs/a#0 has no distance".to_string())
        );
    }

    #[test]
    fn results_sort_best_first() {
        let result = |doc: &str, score: f32| {
            let chunk = Chunk::new(doc, 0, "", vec![0.0], 0, 0, 1, serde_json::json!({}), None);
            SearchResult::new(chunk, score, 0)
        };
        let query = SearchQuery::new(vec![0.0])
            .limit(2)
            .metric(Metric::Euclidean);
        let mut results = vec![result("far", 0.25), result("near", 1.0), result("mid", 0.5)];
        S3VectorBackend::sort_results(&query, &mut results);
        let ranked: Vec<(&str, f32, usize)> = results
            .iter()
            .map(|r| (r.chunk.doc_id.as_str(), r.score, r.rank))
            .collect();
        assert_eq!(ranked, vec![("near", 1.0, 0), ("mid", 0.5, 1)]);
    }
}

#[cfg(test)]
mod filter_tests {
    use super::{S3VectorBackend, S3VectorBackendConfig, prefilter};
    use crate::backend::fake_http::{self, sent};
    use crate::backend::filter_checks::{Vectors, check_filters, elements};
    use crate::core::SearchQuery;
    use crate::errors::DripstoneError;
    use crate::search::Filter;
    use crate::traits::Backend;
    use serde_json::{Value, json};
    use std::sync::Arc;

    /// Hits per answer of the fake service.
    const PAGE: usize = 7;

    /// Whether S3 Vectors finds a vector with `metadata` for `filter`.
    fn passes(filter: &Value, metadata: &Value) -> bool {
        let all = |filters: &Value| elements(filters, "").iter().all(|f| passes(f, metadata));
        let any = |filters: &Value| elements(filters, "").iter().any(|f| passes(f, metadata));
        filter.as_object().is_none_or(|filter| {
            filter.iter().all(|(key, value)| match key.as_str() {
                "$and" => all(value),
                "$or" => any(value),
                field => {
                    let stored = &metadata[field];
                    let compares = |operator: &str, test: fn(&f64, &f64) -> bool| {
                        let numbers = stored.as_f64().zip(value[operator].as_f64());
                        numbers.is_some_and(|(stored, bound)| test(&stored, &bound))
                    };
                    // A list has every one of its elements as a value.
                    let is = |value: &Value| {
                        stored == value || elements(stored, "").iter().any(|one| one == value)
                    };
                    value.as_str().is_some_and(|value| stored == value)
                        || value.get("$eq").is_some_and(is)
                        || elements(value, "/$in").iter().any(is)
                        || compares("$gt", f64::gt)
                        || compares("$gte", f64::ge)
                        || compares("$lt", f64::lt)
                        || compares("$lte", f64::le)
                }
            })
        })
    }

    /// A fake S3 Vectors that answers in pages.
    fn answer(stored: &Vectors, path: &str, body: &Value) -> Value {
        match path {
            "/PutVectors" => {
                for vector in elements(body, "/vectors") {
                    let values = &vector["data"]["float32"];
                    stored.add(&vector["key"], values, &vector["metadata"]);
                }
                json!({})
            }
            "/QueryVectors" => {
                let query = &body["queryVector"]["float32"];
                let hits = stored.nearest(query, &body["topK"], |metadata| {
                    passes(&body["filter"], metadata)
                });
                let start = body["nextToken"]
                    .as_str()
                    .and_then(|token| token.parse().ok())
                    .unwrap_or(0);
                let end = start + PAGE;
                let page: Vec<Value> = hits
                    .iter()
                    .skip(start)
                    .take(PAGE)
                    .map(|(score, hit)| {
                        json!({
                            "key": hit.id,
                            "distance": 1.0 - score,
                            "metadata": hit.metadata,
                        })
                    })
                    .collect();
                if end < hits.len() {
                    json!({ "vectors": page, "nextToken": end.to_string() })
                } else {
                    json!({ "vectors": page })
                }
            }
            _ => json!({ "vectors": [] }),
        }
    }

    async fn backend() -> Result<(S3VectorBackend, fake_http::Log), DripstoneError> {
        let stored = Vectors::default();
        let (endpoint, log) =
            fake_http::start_logged(Arc::new(move |_method: &str, path: &str, body: &str| {
                let body = serde_json::from_str(body).unwrap_or(Value::Null);
                answer(&stored, path, &body)
            }))?;
        let config = S3VectorBackendConfig::new(
            "bucket",
            "index",
            2,
            Some("test-id".to_string()),
            Some("test-secret".to_string()),
            None,
        )
        .with_search_refine_with_vectors(false);
        let mut backend = S3VectorBackend::new(config).await?;
        let client = Arc::into_inner(backend.client)
            .ok_or_else(|| DripstoneError::storage("the client is shared"))?;
        backend.client = Arc::new(client.with_endpoint(endpoint));
        Ok((backend, log))
    }

    #[tokio::test]
    async fn a_search_returns_the_nearest_chunks_that_match() -> Result<(), DripstoneError> {
        let (backend, _) = backend().await?;
        check_filters(&backend, "filters").await?;
        // Without a filter, all pages of an answer are read.
        let query = SearchQuery::new(vec![1.0, 0.0])
            .namespace("filters")
            .limit(20);
        assert_eq!(backend.search(&query).await?.len(), 20);
        Ok(())
    }

    fn equal(field: &str, value: Value) -> Filter {
        Filter::Equal {
            field: field.to_string(),
            value,
        }
    }

    #[test]
    fn the_prefilter_never_leaves_out_a_match() {
        let group = || Box::new(equal("group", json!("a")));
        let negated = || Box::new(Filter::Not { filter: group() });
        assert_eq!(
            prefilter(&group()),
            Some(json!({ "group": { "$eq": "a" } }))
        );
        assert_eq!(prefilter(&negated()), None);
        // One side of an `And` is enough to select a superset.
        let and = Filter::And {
            left: negated(),
            right: group(),
        };
        assert_eq!(prefilter(&and), Some(json!({ "group": { "$eq": "a" } })));
        // One side of an `Or` is not.
        let or = Filter::Or {
            left: negated(),
            right: group(),
        };
        assert_eq!(prefilter(&or), None);
        assert_eq!(prefilter(&equal("owner.name", json!("a"))), None);
        assert_eq!(prefilter(&equal("group", json!(["a"]))), None);
        // Text has an order in Dripstone and none in S3 Vectors.
        let text_range = Filter::GreaterThan {
            field: "group".to_string(),
            value: json!("a"),
        };
        assert_eq!(prefilter(&text_range), None);
    }

    /// S3 Vectors takes 100 values, and the namespace is one of them.
    #[tokio::test]
    async fn a_filter_with_too_many_values_is_not_sent() -> Result<(), DripstoneError> {
        let (backend, log) = backend().await?;
        for count in [99, 100] {
            let filter = Filter::In {
                field: "ordinal".to_string(),
                values: (0..count).map(Value::from).collect(),
            };
            let query = SearchQuery::new(vec![1.0, 0.0])
                .namespace("filters")
                .limit(1)
                .filter(filter);
            assert_eq!(backend.search(&query).await?.len(), 0);
        }
        let mut filters = sent(&log, |path| path == "/QueryVectors", "/filter");
        filters.dedup();
        let namespace = json!({ "__dripstone_namespace": "filters" });
        let values: Vec<Value> = (0..99).map(Value::from).collect();
        assert_eq!(
            filters,
            [
                json!({ "$and": [namespace, { "ordinal": { "$in": values } }] }),
                namespace,
            ]
        );
        Ok(())
    }
}

#[cfg(test)]
mod delete_tests {
    use super::{S3VectorBackend, S3VectorBackendConfig};
    use crate::backend::fake_http;
    use crate::core::{Chunk, SearchQuery};
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use parking_lot::Mutex;
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    type Records = Arc<Mutex<BTreeMap<String, Value>>>;

    /// Keeps, returns and deletes records as they were sent. A missing key fails
    /// the whole `GetVectors` when `missing_fails`, and is left out otherwise.
    fn answer(records: &Records, missing_fails: bool, path: &str, body: &Value) -> Value {
        let mut records = records.lock();
        let list = |field: &str| body[field].as_array().cloned().unwrap_or_default();
        let key = |key: &Value| key.as_str().unwrap_or_default().to_string();
        match path {
            "/PutVectors" => {
                records.extend(
                    list("vectors")
                        .into_iter()
                        .map(|record| (key(&record["key"]), record)),
                );
            }
            "/DeleteVectors" => {
                for deleted in list("keys") {
                    records.remove(&key(&deleted));
                }
            }
            "/GetVectors" => {
                let wanted = list("keys").len();
                if wanted > 100 {
                    return fake_http::FORBIDDEN;
                }
                let found: Vec<Value> = list("keys")
                    .iter()
                    .filter_map(|wanted| records.get(&key(wanted)).cloned())
                    .collect();
                if missing_fails && found.len() < wanted {
                    return Value::Null;
                }
                return json!({ "vectors": found });
            }
            _ => {
                let mut hits: Vec<Value> = records.values().cloned().collect();
                for hit in &mut hits {
                    hit["distance"] = json!(0.0);
                }
                return json!({ "vectors": hits });
            }
        }
        json!({})
    }

    async fn backend() -> Result<(S3VectorBackend, Records), DripstoneError> {
        backend_with(false, 100).await
    }

    async fn backend_with(
        missing_fails: bool,
        batch_size: usize,
    ) -> Result<(S3VectorBackend, Records), DripstoneError> {
        let records = Records::default();
        let served = Arc::clone(&records);
        let endpoint = fake_http::start(Arc::new(move |_method: &str, path: &str, body: &str| {
            answer(
                &served,
                missing_fails,
                path,
                &serde_json::from_str(body).unwrap_or(Value::Null),
            )
        }))?;
        let id = Some("test-id".to_string());
        let secret = Some("test-secret".to_string());
        let config = S3VectorBackendConfig::new("bucket", "index", 2, id, secret, None)
            .with_batch_size(batch_size);
        let mut backend = S3VectorBackend::new(config).await?;
        let client = Arc::into_inner(backend.client)
            .ok_or_else(|| DripstoneError::storage("the client is shared"))?;
        backend.client = Arc::new(client.with_endpoint(endpoint));
        Ok((backend, records))
    }

    fn chunk(doc_id: &str, index: usize, namespace: &str) -> Chunk {
        let namespace = Some(namespace.to_string());
        let vector = vec![1.0, 0.0];
        Chunk::new(doc_id, index, "", vector, 0, 0, 1, json!({}), namespace)
    }

    fn with_id(id: &str, doc_id: &str, namespace: &str) -> Chunk {
        let mut chunk = chunk(doc_id, 0, namespace);
        chunk.id = id.to_string();
        chunk
    }

    fn keys(records: &Records) -> Vec<String> {
        records.lock().keys().cloned().collect()
    }

    /// The document `a#12` and the last chunk of `a` have the same ID.
    #[tokio::test]
    async fn a_delete_takes_only_the_chunks_of_its_document() -> Result<(), DripstoneError> {
        let (backend, records) = backend().await?;
        let of_a: Vec<Chunk> = (0..13).map(|index| chunk("a", index, "team")).collect();
        let mut keys_of_a: Vec<String> = (0..13).map(|index| format!("team:a#{index}")).collect();
        keys_of_a.sort();
        backend.upsert(&of_a).await?;
        backend
            .upsert(&[chunk("a#12", 0, "team"), chunk("a#b", 0, "team")])
            .await?;
        // The chunk IDs hold the document, so nothing more is stored.
        let stored = records.lock()["team:a#12"]["metadata"].clone();
        assert_eq!(stored, json!({ "__dripstone_namespace": "team" }));

        assert_eq!(backend.delete_document("a#12", Some("team")).await?, 1);
        assert_eq!(backend.delete_document("a#b", Some("team")).await?, 1);
        assert_eq!(keys(&records), keys_of_a);

        backend
            .upsert(&[chunk("a#12", 0, "team"), chunk("a#b", 0, "team")])
            .await?;
        assert_eq!(backend.delete_document("a", Some("team")).await?, 13);
        assert_eq!(keys(&records), ["team:a#12#0", "team:a#b#0"]);
        Ok(())
    }

    /// The stored document decides for a chunk with an ID of its own.
    #[tokio::test]
    async fn a_chunk_with_its_own_id_keeps_its_document() -> Result<(), DripstoneError> {
        let (backend, records) = backend().await?;
        backend
            .upsert(&[
                with_id("a", "a", "team"),
                with_id("a#intro", "a", "team"),
                with_id("a#intro#3", "a", "team"),
                with_id("a#1", "b", "team"),
            ])
            .await?;
        let read = backend.get("a#intro", Some("team")).await?.expect("stored");
        assert_eq!((read.id.as_str(), read.doc_id.as_str()), ("a#intro", "a"));
        assert_eq!(read.metadata, json!({}));
        let query = SearchQuery::new(vec![1.0, 0.0]).namespace("team").limit(9);
        let hits = backend.search(&query).await?;
        let mut found: Vec<_> = hits
            .iter()
            .map(|hit| (hit.chunk.id.as_str(), hit.chunk.doc_id.as_str()))
            .collect();
        found.sort_unstable();
        assert_eq!(
            found,
            [
                ("a", "a"),
                ("a#1", "b"),
                ("a#intro", "a"),
                ("a#intro#3", "a")
            ]
        );

        assert_eq!(backend.delete_document("a", Some("team")).await?, 3);
        assert_eq!(keys(&records), ["team:a#1"]);
        Ok(())
    }

    /// Earlier versions stored no document. The ID does not say it here.
    #[tokio::test]
    async fn a_delete_stops_at_an_old_record_without_a_document() -> Result<(), DripstoneError> {
        let (backend, records) = backend().await?;
        for old in ["a", "a#intro"] {
            backend
                .upsert(&[chunk("a", 0, "team"), with_id(old, "a", "team")])
                .await?;
            let key = format!("team:{old}");
            if let Some(record) = records.lock().get_mut(&key) {
                record["metadata"] = json!({ "__dripstone_namespace": "team" });
            }
            let before = keys(&records);
            let error = backend.delete_document("a", Some("team")).await;
            let error = error.expect_err("the document is not known").to_string();
            assert!(error.contains(&format!("the record '{key}'")), "{error}");
            assert_eq!(keys(&records), before);
            assert_eq!(backend.delete_document("b", Some("team")).await?, 0);

            backend.delete(old, Some("team")).await?;
            assert_eq!(backend.delete_document("a", Some("team")).await?, 1);
            assert_eq!(keys(&records), Vec::<String>::new());
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_delete_finds_the_chunks_of_its_namespace() -> Result<(), DripstoneError> {
        let (backend, records) = backend().await?;
        backend.upsert(&[chunk("a", 0, "team:x")]).await?;
        assert_eq!(keys(&records), ["team:x:a#0"]);
        assert_eq!(backend.delete_document("x:a", Some("team:x")).await?, 0);
        assert_eq!(backend.delete_document("a", Some("team:x")).await?, 1);
        assert_eq!(keys(&records), Vec::<String>::new());
        Ok(())
    }
    /// A delete that stopped after the records were gone left their keys in the
    /// list.
    #[tokio::test]
    async fn a_stopped_delete_can_be_repeated() -> Result<(), DripstoneError> {
        for missing_fails in [false, true] {
            let (backend, records) = backend_with(missing_fails, 100).await?;
            backend
                .upsert(&[
                    chunk("a", 0, "team"),
                    chunk("a", 1, "team"),
                    with_id("a#intro", "a", "team"),
                    chunk("a#b", 0, "team"),
                    chunk("b", 0, "team"),
                ])
                .await?;
            for gone in ["team:a#1", "team:a#intro", "team:a#b#0"] {
                records.lock().remove(gone);
            }
            assert_eq!(backend.delete_document("a", Some("team")).await?, 3);
            assert_eq!(keys(&records), ["team:b#0"]);
            // The key of `a#b` waits for a delete of `a#b`.
            assert_eq!(backend.count(Some("team")).await?, 2);
            assert_eq!(backend.delete_document("a#b", Some("team")).await?, 1);
            assert_eq!(backend.count(Some("team")).await?, 1);
        }
        Ok(())
    }

    #[tokio::test]
    async fn the_metadata_of_a_caller_does_not_set_the_document() -> Result<(), DripstoneError> {
        let (backend, records) = backend().await?;
        let mut named = chunk("a", 0, "team");
        named.metadata = json!({ "__dripstone_doc_id": "z" });
        backend.upsert(&[named]).await?;
        assert_eq!(backend.delete_document("a", Some("team")).await?, 1);
        assert_eq!(keys(&records), Vec::<String>::new());
        Ok(())
    }

    /// S3 Vectors returns at most 100 records for one request.
    #[tokio::test]
    async fn a_delete_reads_many_records_in_parts() -> Result<(), DripstoneError> {
        let (backend, records) = backend_with(false, 250).await?;
        let chunks: Vec<Chunk> = (0..150).map(|index| chunk("a", index, "team")).collect();
        backend.upsert(&chunks).await?;
        assert_eq!(backend.delete_document("a", Some("team")).await?, 150);
        assert_eq!(keys(&records), Vec::<String>::new());
        Ok(())
    }
}
