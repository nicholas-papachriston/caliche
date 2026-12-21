use async_trait::async_trait;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::time::Duration;
use time::OffsetDateTime;

use crate::backend::http::HttpClient;
use crate::embedding::{DEFAULT_NAMESPACE, EmbeddingRecord};
use crate::errors::DripstoneError;
use crate::search::filter_to_milvus::escape_milvus_string;
use crate::utils::numeric::checked_f64_to_f32;

const DEFAULT_COLLECTION_PREFIX: &str = "dripstone_";
const DEFAULT_BATCH_SIZE: usize = 1000; // Milvus supports larger batches
const CREATED_KEY: &str = "_dripstone_created_at";
const UPDATED_KEY: &str = "_dripstone_updated_at";

/// Policy for Milvus write flushes after upsert/delete.
///
/// Milvus persists mutations asynchronously unless an explicit `flush` is
/// triggered. Select the policy matching your durability requirements.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FlushPolicy {
    /// Do not call `flush`; rely on Milvus' own flush cadence.
    Never,
    /// Call `flush`; log at warn and continue if it fails. Default.
    #[default]
    BestEffort,
    /// Call `flush`; propagate any error. Use when durability is required.
    Required,
}

pub struct MilvusEmbeddingBackend {
    http: HttpClient,
    collection_prefix: String,
    vector_dimension: usize,
    index_type: String,
    metric_type: String,
    nlist: u32,
    batch_size: usize,
    flush_policy: FlushPolicy,
}

#[derive(Debug)]
pub struct MilvusBackendOptions {
    pub endpoint: String,
    pub collection_prefix: Option<String>,
    pub vector_dimension: usize,
    pub index_type: Option<String>,
    pub metric_type: Option<String>,
    pub nlist: Option<u32>,
    pub timeout: Option<Duration>,
    pub batch_size: Option<usize>,
    pub retry_config: Option<crate::backend::http::RetryConfig>,
    /// Optional flush policy override. Defaults to `FlushPolicy::BestEffort`.
    pub flush_policy: Option<FlushPolicy>,
}

impl MilvusBackendOptions {
    pub fn new(endpoint: impl Into<String>, vector_dimension: usize) -> Self {
        Self {
            endpoint: endpoint.into(),
            collection_prefix: None,
            vector_dimension,
            index_type: None,
            metric_type: None,
            nlist: None,
            timeout: None,
            batch_size: None,
            retry_config: None,
            flush_policy: None,
        }
    }

    /// Override the flush policy applied after upserts and deletes.
    #[must_use]
    pub const fn with_flush_policy(mut self, policy: FlushPolicy) -> Self {
        self.flush_policy = Some(policy);
        self
    }
}

/// Milvus REST v2 operations (`POST /v2/vectordb/<operation>`).
mod op {
    pub const COLLECTIONS_CREATE: &str = "collections/create";
    pub const COLLECTIONS_DROP: &str = "collections/drop";
    pub const COLLECTIONS_FLUSH: &str = "collections/flush";
    pub const COLLECTIONS_GET_LOAD_STATE: &str = "collections/get_load_state";
    pub const COLLECTIONS_HAS: &str = "collections/has";
    pub const COLLECTIONS_LIST: &str = "collections/list";
    pub const COLLECTIONS_LOAD: &str = "collections/load";
    pub const ENTITIES_DELETE: &str = "entities/delete";
    pub const ENTITIES_QUERY: &str = "entities/query";
    pub const ENTITIES_SEARCH: &str = "entities/search";
    pub const ENTITIES_UPSERT: &str = "entities/upsert";
}

/// The most rows one Milvus query returns (`limit` + `offset`).
const MAX_QUERY_WINDOW: usize = 16_384;
/// How long a new collection may take to load before writes fail.
const LOAD_TIMEOUT: Duration = Duration::from_secs(120);
const LOAD_POLL: Duration = Duration::from_millis(250);
const LOADED_STATE: &str = "LoadStateLoaded";
/// Reads see every write that returned before them.
const STRONG: &str = "Strong";
const RECORD_FIELDS: [&str; 5] = ["id", "vector", "metadata", CREATED_KEY, UPDATED_KEY];

/// Map a namespace to the suffix of its collection name.
///
/// Milvus collection names allow only ASCII letters, digits and `_`. Letters
/// and digits stay as they are, `_` becomes `__`, and every other byte becomes
/// `_` and two lower-case hex digits, so distinct namespaces never share a
/// collection and [`decode_namespace`] recovers the namespace.
fn encode_namespace(namespace: &str) -> String {
    let mut out = String::with_capacity(namespace.len());
    for byte in namespace.bytes() {
        match byte {
            b'_' => out.push_str("__"),
            b if b.is_ascii_alphanumeric() => out.push(char::from(b)),
            b => out.push_str(&format!("_{b:02x}")),
        }
    }
    out
}

/// Inverse of [`encode_namespace`]; `None` when `encoded` is not its output.
fn decode_namespace(encoded: &str) -> Option<String> {
    let bytes = encoded.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'_' if bytes.get(i + 1) == Some(&b'_') => {
                out.push(b'_');
                i += 2;
            }
            b'_' => {
                let hex = encoded.get(i + 1..i + 3)?;
                let byte = u8::from_str_radix(hex, 16).ok()?;
                if byte == b'_' || byte.is_ascii_alphanumeric() || hex.to_ascii_lowercase() != hex {
                    return None;
                }
                out.push(byte);
                i += 3;
            }
            b if b.is_ascii_alphanumeric() => {
                out.push(b);
                i += 1;
            }
            _ => return None,
        }
    }
    String::from_utf8(out).ok()
}

fn validate_prefix(prefix: &str) -> Result<(), DripstoneError> {
    let starts_ok = prefix
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    if starts_ok
        && prefix
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Ok(());
    }
    Err(DripstoneError::Misconfiguration(format!(
        "milvus collection prefix {prefix:?} must start with a letter or '_' and hold only ASCII letters, digits and '_'"
    )))
}

/// Milvus filter matching one primary key.
fn id_filter(id: &str) -> Result<String, DripstoneError> {
    Ok(format!("id == \"{}\"", escape_milvus_string(id)?))
}

impl MilvusEmbeddingBackend {
    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub async fn new(options: MilvusBackendOptions) -> Result<Self, DripstoneError> {
        if options.vector_dimension == 0 {
            return Err(DripstoneError::Misconfiguration(
                "milvus vector dimension must be greater than zero".to_string(),
            ));
        }

        let mut http_config = crate::backend::http::HttpClientConfig {
            timeout: options.timeout,
            default_headers: None,
            ..Default::default()
        };
        if let Some(retry) = options.retry_config {
            http_config.retry_config = Some(retry);
        }
        let http = HttpClient::with_config(options.endpoint, http_config)?;
        let prefix = options
            .collection_prefix
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| DEFAULT_COLLECTION_PREFIX.to_string());
        validate_prefix(&prefix)?;
        let batch_size = options.batch_size.unwrap_or(DEFAULT_BATCH_SIZE).max(1);
        let index_type = options.index_type.unwrap_or_else(|| "IVF_FLAT".to_string());
        let metric_type = options.metric_type.unwrap_or_else(|| "COSINE".to_string());
        let nlist = options.nlist.unwrap_or(128);

        let backend = Self {
            http,
            collection_prefix: prefix,
            vector_dimension: options.vector_dimension,
            index_type,
            metric_type,
            nlist,
            batch_size,
            flush_policy: options.flush_policy.unwrap_or_default(),
        };
        backend.health_check().await?;
        Ok(backend)
    }

    /// Run one REST v2 operation and return its `data`.
    ///
    /// Milvus answers REST v2 errors with HTTP 200 and a non-zero `code`, so
    /// the `code` decides success.
    async fn call(&self, operation: &str, payload: &Value) -> Result<Value, DripstoneError> {
        let path = format!("/v2/vectordb/{operation}");
        let response = self.http.post_json(&path, payload).await?;
        let mut body: Value = response.json().await.map_err(DripstoneError::from)?;
        match body.get("code").and_then(Value::as_i64) {
            Some(0) => Ok(body.get_mut("data").map(Value::take).unwrap_or(Value::Null)),
            code => {
                let message = body.get("message").and_then(Value::as_str).unwrap_or("");
                Err(DripstoneError::storage(format!(
                    "milvus {operation} failed with code {}: {message}",
                    code.map_or_else(|| "none".to_string(), |c| c.to_string())
                )))
            }
        }
    }

    /// Run a Milvus `flush` request subject to the configured policy.
    /// Errors from the flush itself are surfaced only when the policy
    /// requires durability.
    async fn maybe_flush(&self, collection: &str) -> Result<(), DripstoneError> {
        if matches!(self.flush_policy, FlushPolicy::Never) {
            return Ok(());
        }
        let result = self
            .call(
                op::COLLECTIONS_FLUSH,
                &json!({ "collectionName": collection }),
            )
            .await;
        match result {
            Ok(_) => Ok(()),
            Err(err) if matches!(self.flush_policy, FlushPolicy::Required) => Err(err),
            Err(err) => {
                tracing::warn!(error = %err, "milvus flush failed; policy=best_effort so it is ignored");
                Ok(())
            }
        }
    }

    fn collection_name(&self, namespace: &str) -> String {
        format!("{}{}", self.collection_prefix, encode_namespace(namespace))
    }

    async fn health_check(&self) -> Result<(), DripstoneError> {
        // Metrics `/healthz` listens on Milvus :9091. Compose publishes the
        // gRPC and REST v2 API on :19530, where GET /healthz is HTTP 404.
        if let Ok(response) = self.http.get("/healthz").await
            && response.status().is_success()
        {
            return Ok(());
        }
        self.call(op::COLLECTIONS_LIST, &json!({}))
            .await
            .map(|_| ())
            .map_err(|error| {
                DripstoneError::storage(format!(
                    "milvus health check failed: {error}. GET /healthz is on :9091; REST v2 is POST /v2/vectordb/collections/list on :19530."
                ))
            })
    }

    async fn collection_exists(&self, collection: &str) -> Result<bool, DripstoneError> {
        let data = self
            .call(
                op::COLLECTIONS_HAS,
                &json!({ "collectionName": collection }),
            )
            .await?;
        Ok(data.get("has").and_then(Value::as_bool) == Some(true))
    }

    /// Create the namespace's collection if it is missing, and wait until it
    /// is loaded. Create is idempotent for the same schema, so concurrent
    /// writers to a new namespace converge on one collection.
    async fn ensure_collection(&self, namespace: &str) -> Result<String, DripstoneError> {
        let collection = self.collection_name(namespace);
        if !self.collection_exists(&collection).await? {
            let varchar = |name: &str, max: u32| json!({ "fieldName": name, "dataType": "VarChar", "elementTypeParams": { "max_length": max } });
            let mut id = varchar("id", 65_535);
            id["isPrimary"] = json!(true);
            let payload = json!({
                "collectionName": collection,
                "description": format!("Dripstone embedding collection for namespace: {namespace}"),
                "schema": {
                    "autoId": false,
                    "enableDynamicField": false,
                    "fields": [
                        id,
                        { "fieldName": "vector", "dataType": "FloatVector",
                          "elementTypeParams": { "dim": self.vector_dimension } },
                        { "fieldName": "metadata", "dataType": "JSON" },
                        varchar(CREATED_KEY, 100),
                        varchar(UPDATED_KEY, 100),
                    ]
                },
                "indexParams": [{
                    "fieldName": "vector",
                    "indexName": "vector_idx",
                    "metricType": self.metric_type,
                    "indexType": self.index_type,
                    "params": { "nlist": self.nlist }
                }]
            });
            self.call(op::COLLECTIONS_CREATE, &payload).await?;
        }
        self.wait_loaded(&collection).await?;
        Ok(collection)
    }

    /// Wait until `collection` is loaded, asking Milvus to load it when it
    /// is not. Creating a collection with its index is not atomic, so a
    /// concurrent writer can see the collection before its index exists and
    /// have its load request refused; such a refusal is retried until
    /// [`LOAD_TIMEOUT`].
    async fn wait_loaded(&self, collection: &str) -> Result<(), DripstoneError> {
        let payload = json!({ "collectionName": collection });
        let deadline = tokio::time::Instant::now() + LOAD_TIMEOUT;
        let mut last_error = None;
        loop {
            let data = self.call(op::COLLECTIONS_GET_LOAD_STATE, &payload).await?;
            let state = data.get("loadState").and_then(Value::as_str).unwrap_or("");
            if state == LOADED_STATE {
                return Ok(());
            }
            if state == "LoadStateNotLoad" {
                last_error = self.call(op::COLLECTIONS_LOAD, &payload).await.err();
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(last_error.unwrap_or_else(|| {
                    DripstoneError::storage(format!(
                        "milvus collection {collection} did not load within {}s (state {state})",
                        LOAD_TIMEOUT.as_secs()
                    ))
                }));
            }
            tokio::time::sleep(LOAD_POLL).await;
        }
    }

    /// The namespace's collection, or `None` when it does not exist. Reads use
    /// this so they never create a collection.
    async fn existing_collection(&self, namespace: &str) -> Result<Option<String>, DripstoneError> {
        let collection = self.collection_name(namespace);
        if !self.collection_exists(&collection).await? {
            return Ok(None);
        }
        self.wait_loaded(&collection).await?;
        Ok(Some(collection))
    }

    fn row(&self, mut record: EmbeddingRecord) -> Result<Value, DripstoneError> {
        if record.vector.len() != self.vector_dimension {
            return Err(DripstoneError::InvalidVectorLength {
                expected: self.vector_dimension,
                actual: record.vector.len(),
            });
        }
        record.touch();
        Ok(json!({
            "id": record.id.as_ref(),
            "vector": record.vector.as_ref(),
            "metadata": record.metadata.unwrap_or_else(|| json!({})),
            CREATED_KEY: EmbeddingRecord::format_timestamp(&record.created_at)?,
            UPDATED_KEY: EmbeddingRecord::format_timestamp(&record.updated_at)?,
        }))
    }

    async fn upsert_entities(
        &self,
        namespace: &str,
        records: Vec<EmbeddingRecord>,
    ) -> Result<(), DripstoneError> {
        if records.is_empty() {
            return Ok(());
        }
        let rows = records
            .into_iter()
            .map(|record| self.row(record))
            .collect::<Result<Vec<_>, _>>()?;
        let collection = self.ensure_collection(namespace).await?;
        for batch in rows.chunks(self.batch_size) {
            self.call(
                op::ENTITIES_UPSERT,
                &json!({ "collectionName": collection, "data": batch }),
            )
            .await?;
        }
        self.maybe_flush(&collection).await
    }

    async fn query(
        &self,
        collection: &str,
        filter: &str,
        output_fields: &[&str],
        limit: Option<usize>,
    ) -> Result<Vec<Value>, DripstoneError> {
        let mut payload = json!({
            "collectionName": collection,
            "filter": filter,
            "outputFields": output_fields,
            "consistencyLevel": STRONG,
        });
        if let Some(limit) = limit {
            payload["limit"] = json!(limit.min(MAX_QUERY_WINDOW));
        }
        match self.call(op::ENTITIES_QUERY, &payload).await? {
            Value::Array(rows) => Ok(rows),
            Value::Null => Ok(Vec::new()),
            other => Err(DripstoneError::storage(format!(
                "milvus query returned unexpected data: {other}"
            ))),
        }
    }

    async fn count_matching(
        &self,
        collection: &str,
        filter: &str,
    ) -> Result<usize, DripstoneError> {
        let rows = self.query(collection, filter, &["count(*)"], None).await?;
        let count = rows
            .first()
            .and_then(|row| row.get("count(*)"))
            .and_then(Value::as_u64)
            .ok_or_else(|| DripstoneError::storage("milvus count response missing count(*)"))?;
        usize::try_from(count)
            .map_err(|_| DripstoneError::storage("milvus count exceeds addressable size"))
    }

    async fn query_entity(
        &self,
        namespace: &str,
        id: &str,
    ) -> Result<Option<EmbeddingRecord>, DripstoneError> {
        let Some(collection) = self.existing_collection(namespace).await? else {
            return Ok(None);
        };
        let rows = self
            .query(&collection, &id_filter(id)?, &RECORD_FIELDS, Some(1))
            .await?;
        rows.first()
            .map(|row| extract_record(namespace, row))
            .transpose()
    }

    /// Delete the rows matching `filter`; a missing collection holds none.
    async fn delete_matching(&self, namespace: &str, filter: &str) -> Result<(), DripstoneError> {
        let Some(collection) = self.existing_collection(namespace).await? else {
            return Ok(());
        };
        self.call(
            op::ENTITIES_DELETE,
            &json!({ "collectionName": collection, "filter": filter }),
        )
        .await?;
        self.maybe_flush(&collection).await
    }

    /// Fail when the namespace holds more records than one query returns.
    async fn ensure_fits_window(
        &self,
        namespace: &str,
        collection: &str,
    ) -> Result<(), DripstoneError> {
        let total = self.count_matching(collection, "").await?;
        if total > MAX_QUERY_WINDOW {
            return Err(DripstoneError::storage(format!(
                "milvus namespace {namespace} holds {total} records; list returns at most {MAX_QUERY_WINDOW}, so pass a limit of at most {MAX_QUERY_WINDOW}"
            )));
        }
        Ok(())
    }

    /// List the namespace's records, at most `limit` of them.
    ///
    /// One Milvus query returns at most [`MAX_QUERY_WINDOW`] rows. A list that
    /// asks for more (no limit, or a larger one) counts the namespace before
    /// the query and again after a full window, and fails if either count is
    /// above the window. This catches a list cut by records added during the
    /// call. It does not catch a cut when records are added after the first
    /// count and as many are deleted before the second: both counts then fit
    /// the window and the list returns cut without an error. Callers that
    /// write and delete during a list must pass a limit of at most
    /// [`MAX_QUERY_WINDOW`] or list again.
    async fn list_collection_entities(
        &self,
        namespace: &str,
        limit: Option<usize>,
    ) -> Result<Vec<EmbeddingRecord>, DripstoneError> {
        let Some(collection) = self.existing_collection(namespace).await? else {
            return Ok(Vec::new());
        };
        // One query returns at most MAX_QUERY_WINDOW rows. A list that asks
        // for more (no limit, or a larger one) fails if the namespace holds
        // more, rather than return a silently cut list.
        let wanted = limit.unwrap_or(usize::MAX);
        let past_window = wanted > MAX_QUERY_WINDOW;
        if past_window {
            self.ensure_fits_window(namespace, &collection).await?;
        }
        let rows = self
            .query(
                &collection,
                "",
                &RECORD_FIELDS,
                Some(wanted.min(MAX_QUERY_WINDOW)),
            )
            .await?;
        // A record written between the count and the query can fill the
        // window, so a full window is counted again.
        if past_window && rows.len() >= MAX_QUERY_WINDOW {
            self.ensure_fits_window(namespace, &collection).await?;
        }
        rows.iter()
            .map(|row| extract_record(namespace, row))
            .collect()
    }
}

/// A field of a Milvus row; JSON columns come back as JSON text.
fn json_field(entity: &Value, key: &str) -> Option<Value> {
    match entity.get(key)? {
        Value::String(text) => serde_json::from_str(text).ok(),
        Value::Null => None,
        other => Some(other.clone()),
    }
}

fn extract_record(namespace: &str, entity: &Value) -> Result<EmbeddingRecord, DripstoneError> {
    let id = entity
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| DripstoneError::storage("milvus entity missing id"))?;

    let vector = match entity.get("vector") {
        Some(v) => parse_vector_value(v)?,
        None => return Err(DripstoneError::storage("milvus entity missing vector")),
    };

    let metadata = json_field(entity, "metadata")
        .filter(|v| !(v.is_null() || v.as_object().is_some_and(serde_json::Map::is_empty)));

    let created_at = entity
        .get(CREATED_KEY)
        .and_then(Value::as_str)
        .map(EmbeddingRecord::parse_timestamp)
        .transpose()?
        .unwrap_or_else(OffsetDateTime::now_utc);
    let updated_at = entity
        .get(UPDATED_KEY)
        .and_then(Value::as_str)
        .map(EmbeddingRecord::parse_timestamp)
        .transpose()?
        .unwrap_or(created_at);

    Ok(EmbeddingRecord {
        id: std::sync::Arc::from(id),
        vector: vector.into(),
        namespace: Some(std::sync::Arc::from(namespace)),
        metadata,
        sparse_vector: None,
        multi_vectors: None,
        created_at,
        updated_at,
    })
}

fn parse_vector_value(value: &Value) -> Result<Vec<f32>, DripstoneError> {
    if let Some(array) = value.as_array() {
        let mut vector = Vec::with_capacity(array.len());
        for item in array {
            let number = item
                .as_f64()
                .ok_or_else(|| DripstoneError::storage("vector element was not numeric"))?;
            vector.push(checked_f64_to_f32(number).ok_or_else(|| {
                DripstoneError::storage("milvus vector element exceeds finite f32 range")
            })?);
        }
        return Ok(vector);
    }
    Err(DripstoneError::storage(
        "expected array of vector components from milvus",
    ))
}

// =============================================================================
// Backend trait implementation
// =============================================================================

use crate::backend::chunk_envelope;
use crate::core::{Capabilities, Chunk, Metric, SearchQuery, SearchResult};
use crate::traits::Backend;
use std::fmt;

impl fmt::Debug for MilvusEmbeddingBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MilvusBackend")
            .field("collection_prefix", &self.collection_prefix)
            .field("vector_dimension", &self.vector_dimension)
            .finish_non_exhaustive()
    }
}

/// Milvus backend for the new `Dripstone` API.
#[derive(Debug)]
pub struct MilvusBackend {
    inner: MilvusEmbeddingBackend,
}

impl MilvusBackend {
    /// Create a new Milvus backend.
    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub async fn with_options(options: MilvusBackendOptions) -> Result<Self, DripstoneError> {
        let inner = MilvusEmbeddingBackend::new(options).await?;
        Ok(Self { inner })
    }
}

/// The score of one search hit. A hit without a finite numeric `distance`
/// is an error: scoring it as 0 would make it the best `L2` or `L1` hit.
/// The error names only the hit's `id`, never its vector or metadata.
fn hit_score(metric: Metric, hit: &Value) -> Result<f32, DripstoneError> {
    let distance = hit.get("distance").and_then(Value::as_f64).ok_or_else(|| {
        let id = hit
            .get("id")
            .map_or_else(|| "<none>".to_string(), Value::to_string);
        DripstoneError::storage(format!("milvus search hit {id} has no numeric distance"))
    })?;
    let distance = checked_f64_to_f32(distance)
        .ok_or_else(|| DripstoneError::storage("milvus distance exceeds finite f32 range"))?;
    Ok(score_from_distance(metric, distance))
}

/// Turn the `distance` Milvus reports for a hit into [`Metric::score`]. For
/// `COSINE` and `IP` Milvus reports the similarity. For `L1` it reports the
/// distance. For `L2` it reports the squared distance, so its square root is
/// the distance that [`Metric::score`] maps.
pub(crate) fn score_from_distance(metric: Metric, distance: f32) -> f32 {
    match metric {
        Metric::Euclidean => metric.score(distance.max(0.0).sqrt()),
        Metric::Cosine | Metric::DotProduct | Metric::Manhattan => metric.score(distance),
    }
}

#[async_trait]
impl Backend for MilvusBackend {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            native_hybrid: false,
            native_full_text: false,
            native_hybrid_full_text: false,
            native_filter: true,
            requires_exact_filter_pass: true,
            supports_namespaces: true,
            native_maxsim: false,
            max_dimension: Some(self.inner.vector_dimension),
            max_batch: Some(self.inner.batch_size),
            supports_streaming: false,
        }
    }

    async fn upsert(&self, chunks: &[Chunk]) -> Result<(), DripstoneError> {
        if chunks.is_empty() {
            return Ok(());
        }

        // Group chunks by namespace
        let mut namespace_chunks: HashMap<String, Vec<&Chunk>> = HashMap::new();
        for chunk in chunks {
            let namespace = chunk
                .namespace
                .as_deref()
                .unwrap_or(DEFAULT_NAMESPACE)
                .to_string();
            namespace_chunks.entry(namespace).or_default().push(chunk);
        }

        // Process each namespace
        for (namespace, chunk_group) in namespace_chunks {
            let mut records = Vec::with_capacity(chunk_group.len());
            for chunk in chunk_group {
                records.push(chunk_envelope::embedding_record_from_chunk(chunk));
            }
            self.inner.upsert_entities(&namespace, records).await?;
        }

        Ok(())
    }

    async fn get(
        &self,
        id: &str,
        namespace: Option<&str>,
    ) -> Result<Option<Chunk>, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let record = self.inner.query_entity(namespace, id).await?;

        match record {
            Some(r) => Ok(Some(chunk_envelope::decode_chunk(&r, Some(namespace))?)),
            None => Ok(None),
        }
    }

    async fn delete(&self, id: &str, namespace: Option<&str>) -> Result<(), DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        self.inner.delete_matching(namespace, &id_filter(id)?).await
    }

    async fn delete_document(
        &self,
        doc_id: &str,
        namespace: Option<&str>,
    ) -> Result<usize, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let Some(collection) = self.inner.existing_collection(namespace).await? else {
            return Ok(0);
        };
        let filter = format!(
            "metadata[\"{}\"] == \"{}\"",
            chunk_envelope::KEY_DOC_ID,
            escape_milvus_string(doc_id)?
        );
        let matched = self.inner.count_matching(&collection, &filter).await?;
        if matched > 0 {
            self.inner.delete_matching(namespace, &filter).await?;
        }
        Ok(matched)
    }

    async fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, DripstoneError> {
        let namespace = query.namespace.as_deref().unwrap_or(DEFAULT_NAMESPACE);
        let Some(collection) = self.inner.existing_collection(namespace).await? else {
            return Ok(Vec::new());
        };

        let metric = match query.metric {
            Metric::Cosine => "COSINE",
            Metric::Euclidean => "L2",
            Metric::DotProduct => "IP",
            Metric::Manhattan => "L1",
        };

        let mut search_payload = json!({
            "collectionName": collection,
            "data": [query.vector.as_ref()],
            "annsField": "vector",
            "limit": query.limit,
            "outputFields": RECORD_FIELDS,
            "searchParams": { "metricType": metric },
            "consistencyLevel": STRONG,
        });

        if let Some(ref filter) = query.filter {
            let expr = crate::search::filter_to_milvus::filter_to_milvus(filter)?;
            search_payload["filter"] = json!(expr);
        }

        let hits = match self
            .inner
            .call(op::ENTITIES_SEARCH, &search_payload)
            .await?
        {
            Value::Array(hits) => hits,
            Value::Null => Vec::new(),
            other => {
                return Err(DripstoneError::storage(format!(
                    "milvus search returned unexpected data: {other}"
                )));
            }
        };

        let mut results = Vec::with_capacity(hits.len());
        for (i, hit) in hits.iter().enumerate() {
            let score = hit_score(query.metric, hit)?;

            let record = extract_record(namespace, hit)?;
            let chunk = chunk_envelope::decode_chunk(&record, Some(namespace))?;
            results.push(SearchResult::new(chunk, score, i));
        }

        Ok(results)
    }

    async fn namespaces(&self) -> Result<Vec<String>, DripstoneError> {
        let data = self.inner.call(op::COLLECTIONS_LIST, &json!({})).await?;
        let names = data.as_array().map(Vec::as_slice).unwrap_or_default();
        Ok(names
            .iter()
            .filter_map(Value::as_str)
            .filter_map(|name| name.strip_prefix(self.inner.collection_prefix.as_str()))
            .filter_map(decode_namespace)
            .collect())
    }

    async fn delete_namespace(&self, namespace: &str) -> Result<(), DripstoneError> {
        let collection = self.inner.collection_name(namespace);
        // Dropping a missing collection succeeds, so this is idempotent.
        self.inner
            .call(
                op::COLLECTIONS_DROP,
                &json!({ "collectionName": collection }),
            )
            .await
            .map(|_| ())
    }

    async fn count(&self, namespace: Option<&str>) -> Result<usize, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        match self.inner.existing_collection(namespace).await? {
            Some(collection) => self.inner.count_matching(&collection, "").await,
            None => Ok(0),
        }
    }

    async fn list(
        &self,
        namespace: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<Chunk>, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let records = self
            .inner
            .list_collection_entities(namespace, limit)
            .await?;
        records
            .iter()
            .map(|record| chunk_envelope::decode_chunk(record, Some(namespace)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        decode_namespace, encode_namespace, hit_score, score_from_distance, validate_prefix,
    };
    use crate::core::Metric;
    use serde_json::json;

    #[test]
    fn hit_without_a_numeric_distance_is_an_error_naming_only_the_id() {
        let cases = [
            (
                json!({ "id": "a#0" }),
                r#"storage error: milvus search hit "a#0" has no numeric distance"#,
            ),
            (
                json!({ "id": "a#0", "distance": null, "vector": [0.5, 0.25], "metadata": "{\"secret\":\"s3\"}", "content": "private text" }),
                r#"storage error: milvus search hit "a#0" has no numeric distance"#,
            ),
            (
                json!({ "id": 7, "distance": "0.5" }),
                "storage error: milvus search hit 7 has no numeric distance",
            ),
            (
                json!({ "content": "private text" }),
                "storage error: milvus search hit <none> has no numeric distance",
            ),
        ];
        for (hit, expected) in cases {
            let error = hit_score(Metric::Euclidean, &hit)
                .map_or_else(|error| error.to_string(), |score| format!("scored {score}"));
            assert_eq!(error, expected, "{hit}");
        }
    }

    #[test]
    fn hit_with_a_distance_is_scored_by_metric() -> Result<(), crate::errors::DripstoneError> {
        let hit = json!({ "id": "a#0", "distance": 0.25 });
        assert!((hit_score(Metric::Euclidean, &hit)? - 0.666_666_7).abs() < 1e-6);
        assert!((hit_score(Metric::Cosine, &hit)? - 0.25).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn score_is_the_similarity_for_cosine_and_ip_and_maps_the_l2_and_l1_distance() {
        let cases = [
            (Metric::Cosine, 0.6, 0.6),
            (Metric::DotProduct, 2.0, 2.0),
            // L2 reports the squared distance: 4 is a distance of 2.
            (Metric::Euclidean, 4.0, 0.333_333_34),
            (Metric::Euclidean, 0.0, 1.0),
            // Rounding can report a squared distance just below 0.
            (Metric::Euclidean, -1e-7, 1.0),
            (Metric::Manhattan, 1.0, 0.5),
        ];
        for (metric, distance, expected) in cases {
            let score = score_from_distance(metric, distance);
            assert!(
                (score - expected).abs() < 1e-6,
                "{metric:?}: distance {distance} gave score {score}, expected {expected}"
            );
        }
    }

    #[test]
    fn namespace_encoding_is_a_valid_collection_suffix() {
        assert_eq!(encode_namespace("default"), "default");
        assert_eq!(encode_namespace("a_b"), "a__b");
        assert_eq!(encode_namespace("milvus-func-1"), "milvus_2dfunc_2d1");
        assert_eq!(encode_namespace("a.b/c d"), "a_2eb_2fc_20d");
        assert_eq!(encode_namespace("世"), "_e4_b8_96");
    }

    #[test]
    fn namespace_encoding_keeps_distinct_namespaces_apart() {
        // "a-" and "a_2d" would collide if '_' were kept as it is.
        assert_eq!(encode_namespace("a-"), "a_2d");
        assert_eq!(encode_namespace("a_2d"), "a__2d");
    }

    #[test]
    fn namespace_decoding_inverts_encoding() {
        for ns in [
            "default",
            "a_b",
            "milvus-func-1",
            "a.b/c d",
            "世界",
            "a_2d",
            "__",
        ] {
            assert_eq!(decode_namespace(&encode_namespace(ns)).as_deref(), Some(ns));
        }
    }

    #[test]
    fn namespace_decoding_rejects_names_it_did_not_make() {
        assert_eq!(decode_namespace("a_"), None);
        assert_eq!(decode_namespace("a_zz"), None);
        assert_eq!(decode_namespace("a_61"), None); // 'a' is never escaped
        assert_eq!(decode_namespace("a_2D"), None); // escapes are lower case
    }

    #[test]
    fn collection_prefix_must_be_a_valid_name_start() {
        assert!(validate_prefix("dripstone_").is_ok());
        assert!(validate_prefix("_x1").is_ok());
        assert!(validate_prefix("1abc").is_err());
        assert!(validate_prefix("bad-prefix").is_err());
    }
}

#[cfg(test)]
mod list_window_tests {
    use super::{MAX_QUERY_WINDOW, MilvusBackendOptions, MilvusEmbeddingBackend};
    use crate::backend::fake_http;
    use crate::errors::DripstoneError;
    use serde_json::{Value, json};
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// A fake Milvus REST v2 server. Each `count(*)` query answers the next
    /// value of `counts`, which models records written between two steps of
    /// one list; a row query answers `rows` records.
    struct FakeMilvus {
        counts: Mutex<VecDeque<u64>>,
        count_calls: AtomicUsize,
        rows: usize,
    }

    impl FakeMilvus {
        fn answer(&self, path: &str, body: &str) -> Value {
            match path {
                "/v2/vectordb/collections/has" => json!({ "code": 0, "data": { "has": true } }),
                "/v2/vectordb/collections/get_load_state" => {
                    json!({ "code": 0, "data": { "loadState": "LoadStateLoaded" } })
                }
                "/v2/vectordb/entities/query" if body.contains("count(*)") => {
                    self.count_calls.fetch_add(1, Ordering::SeqCst);
                    let count = self
                        .counts
                        .lock()
                        .map_or(None, |mut counts| counts.pop_front())
                        .unwrap_or(0);
                    json!({ "code": 0, "data": [{ "count(*)": count }] })
                }
                "/v2/vectordb/entities/query" => {
                    let rows: Vec<Value> = (0..self.rows)
                        .map(|i| json!({ "id": format!("r{i}"), "vector": [0.0, 0.0] }))
                        .collect();
                    json!({ "code": 0, "data": rows })
                }
                _ => json!({ "code": 0, "data": {} }),
            }
        }
    }

    async fn list_against(
        counts: &[u64],
        rows: usize,
        limit: Option<usize>,
    ) -> Result<(Result<usize, String>, usize), DripstoneError> {
        let fake = Arc::new(FakeMilvus {
            counts: Mutex::new(counts.iter().copied().collect()),
            count_calls: AtomicUsize::new(0),
            rows,
        });
        let server = Arc::clone(&fake);
        let endpoint = fake_http::start(Arc::new(move |_method: &str, path: &str, body: &str| {
            server.answer(path, body)
        }))?;
        let backend = MilvusEmbeddingBackend::new(MilvusBackendOptions::new(endpoint, 2)).await?;
        let listed = backend
            .list_collection_entities("docs", limit)
            .await
            .map(|records| records.len())
            .map_err(|error| error.to_string());
        Ok((listed, fake.count_calls.load(Ordering::SeqCst)))
    }

    #[tokio::test]
    async fn list_fails_when_a_write_after_the_count_fills_the_window() -> Result<(), DripstoneError>
    {
        let (listed, count_calls) = list_against(&[16_000, 16_385], MAX_QUERY_WINDOW, None).await?;
        assert_eq!(
            listed,
            Err("storage error: milvus namespace docs holds 16385 records; list returns at most 16384, so pass a limit of at most 16384".to_string())
        );
        assert_eq!(count_calls, 2);

        let (listed, count_calls) =
            list_against(&[16_000, 16_385], MAX_QUERY_WINDOW, Some(20_000)).await?;
        assert_eq!(
            listed,
            Err("storage error: milvus namespace docs holds 16385 records; list returns at most 16384, so pass a limit of at most 16384".to_string())
        );
        assert_eq!(count_calls, 2);
        Ok(())
    }

    /// The documented limit: records added after the first count and as many
    /// deleted before the recount leave both counts in the window, so the
    /// list returns a full window without an error.
    #[tokio::test]
    async fn list_misses_a_cut_when_adds_and_deletes_balance_before_the_recount()
    -> Result<(), DripstoneError> {
        let (listed, count_calls) = list_against(&[16_000, 16_384], MAX_QUERY_WINDOW, None).await?;
        assert_eq!(listed, Ok(16_384));
        assert_eq!(count_calls, 2);
        Ok(())
    }

    #[tokio::test]
    async fn list_returns_a_full_window_when_the_namespace_still_fits() -> Result<(), DripstoneError>
    {
        let (listed, count_calls) = list_against(&[16_384, 16_384], MAX_QUERY_WINDOW, None).await?;
        assert_eq!(listed, Ok(16_384));
        assert_eq!(count_calls, 2);
        Ok(())
    }

    #[tokio::test]
    async fn list_counts_once_when_the_query_is_under_the_window() -> Result<(), DripstoneError> {
        let (listed, count_calls) = list_against(&[100], 100, None).await?;
        assert_eq!(listed, Ok(100));
        assert_eq!(count_calls, 1);

        let (listed, count_calls) = list_against(&[], MAX_QUERY_WINDOW, Some(16_384)).await?;
        assert_eq!(listed, Ok(16_384));
        assert_eq!(count_calls, 0);
        Ok(())
    }
}

#[cfg(test)]
mod read_back_tests {
    use super::{MilvusBackend, MilvusBackendOptions};
    use crate::backend::fake_http;
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::json;
    use std::sync::Arc;

    /// The query filters on the id the upsert sent, and an empty query is
    /// `None`.
    #[tokio::test]
    async fn a_read_names_the_id_the_upsert_sent() -> Result<(), DripstoneError> {
        let (endpoint, log) = fake_http::start_logged(Arc::new(
            |_method: &str, path: &str, _body: &str| match path {
                "/v2/vectordb/collections/has" => {
                    json!({ "code": 0, "data": { "has": true } })
                }
                "/v2/vectordb/collections/get_load_state" => {
                    json!({ "code": 0, "data": { "loadState": "LoadStateLoaded" } })
                }
                "/v2/vectordb/entities/query" => json!({ "code": 0, "data": [] }),
                _ => json!({ "code": 0, "data": {} }),
            },
        ))?;
        let backend = MilvusBackend::with_options(MilvusBackendOptions::new(endpoint, 2)).await?;
        backend.upsert(&[fake_http::item_one()]).await?;
        let read = backend.get("item-1#0", None).await?;
        let upserted = fake_http::sent(
            &log,
            |path| path == "/v2/vectordb/entities/upsert",
            "/data/0/id",
        );
        assert_eq!(upserted, vec![json!("item-1#0")]);
        assert_eq!(
            fake_http::sent(
                &log,
                |path| path == "/v2/vectordb/entities/query",
                "/filter"
            ),
            vec![json!("id == \"item-1#0\"")]
        );
        assert_eq!(read.map(|chunk| chunk.id), None);
        Ok(())
    }
}
