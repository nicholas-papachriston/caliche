use async_trait::async_trait;
use serde_json::{Map as JsonMap, Value, json};
use std::collections::HashMap;
use std::time::Duration;
use time::OffsetDateTime;

use crate::backend::http::HttpClient;
use crate::embedding::{DEFAULT_NAMESPACE, EmbeddingRecord};
use crate::errors::DripstoneError;
use crate::utils::numeric::checked_f64_to_f32;
use reqwest::header::{HeaderMap, HeaderValue};

/// `n_results` is a 32-bit number in Chroma.
const MAX_QUERY_RESULTS: usize = i32::MAX as usize;
const DEFAULT_COLLECTION_PREFIX: &str = "dripstone_";
const DEFAULT_BATCH_SIZE: usize = 500;
const CREATED_KEY: &str = "_dripstone_created_at";
const UPDATED_KEY: &str = "_dripstone_updated_at";
const CHROMA_TENANT: &str = "default_tenant";
const CHROMA_DATABASE: &str = "default_database";

/// Chroma HTTP API generation. Compose `chromadb/chroma:1.0.15` answers
/// `/api/v2/heartbeat` and returns HTTP 410 for `/api/v1/*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChromaApi {
    V1,
    V2,
}

pub struct ChromaEmbeddingBackend {
    http: HttpClient,
    collection_prefix: String,
    expected_dimension: Option<usize>,
    batch_size: usize,
    api: ChromaApi,
    /// Collections seen so far, by name.
    collections: std::sync::Mutex<HashMap<String, ChromaCollection>>,
}

/// The distance space of a Chroma collection (`hnsw:space`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChromaSpace {
    L2,
    Cosine,
    Ip,
}

impl ChromaSpace {
    /// The space Dripstone gives the collections it creates, which matches
    /// the default [`SearchQuery`] metric.
    const CREATED: Self = Self::Cosine;

    const fn name(self) -> &'static str {
        match self {
            Self::L2 => "l2",
            Self::Cosine => "cosine",
            Self::Ip => "ip",
        }
    }

    /// The query metric that ranks the same way as this space.
    const fn metric(self) -> Metric {
        match self {
            Self::L2 => Metric::Euclidean,
            Self::Cosine => Metric::Cosine,
            Self::Ip => Metric::DotProduct,
        }
    }

    /// Read the space from a collection body: `configuration_json.hnsw.space`
    /// or `configuration.hnsw.space` (Chroma 1.x), else the
    /// `metadata["hnsw:space"]` key (Chroma 0.x). Chroma's default is l2.
    fn from_collection_body(body: &Value) -> Result<Self, DripstoneError> {
        let body = if body.get("id").is_some() {
            body
        } else {
            body.get("data").unwrap_or(body)
        };
        let space = ["configuration_json", "configuration"]
            .iter()
            .find_map(|key| body.get(key)?.get("hnsw")?.get("space")?.as_str())
            .or_else(|| body.get("metadata")?.get("hnsw:space")?.as_str());
        match space {
            None | Some("l2") => Ok(Self::L2),
            Some("cosine") => Ok(Self::Cosine),
            Some("ip") => Ok(Self::Ip),
            Some(other) => Err(DripstoneError::storage(format!(
                "chroma collection space {other} is not l2, cosine or ip"
            ))),
        }
    }

    /// Map a distance Chroma reports to [`Metric::score`]. l2 reports the
    /// squared distance, so its square root is mapped to `1 / (1 + d)`.
    /// cosine reports `1 - cosine` and ip reports `1 - dot`, so the score is
    /// `1 - distance`.
    pub(crate) fn score(self, distance: f32) -> f32 {
        match self {
            Self::L2 => Metric::Euclidean.score(distance.max(0.0).sqrt()),
            Self::Cosine | Self::Ip => 1.0 - distance,
        }
    }
}

/// A Chroma collection: the key its record routes use (the UUID on v2, the
/// name on v1) and its distance space.
#[derive(Clone, Debug)]
struct ChromaCollection {
    name: String,
    key: String,
    space: ChromaSpace,
}

fn chroma_collection_root(api: ChromaApi) -> String {
    match api {
        ChromaApi::V1 => "/api/v1/collections".to_string(),
        ChromaApi::V2 => {
            format!("/api/v2/tenants/{CHROMA_TENANT}/databases/{CHROMA_DATABASE}/collections")
        }
    }
}

fn chroma_records_path(api: ChromaApi, collection_key: &str, action: &str) -> String {
    format!("{}/{collection_key}/{action}", chroma_collection_root(api))
}

#[derive(Debug)]
pub struct ChromaBackendOptions {
    pub base_url: String,
    pub collection_prefix: Option<String>,
    pub expected_dimension: Option<usize>,
    pub timeout: Option<Duration>,
    pub batch_size: Option<usize>,
    pub api_key: Option<String>,
    pub retry_config: Option<crate::backend::http::RetryConfig>,
}

impl ChromaBackendOptions {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            collection_prefix: None,
            expected_dimension: None,
            timeout: None,
            batch_size: None,
            api_key: None,
            retry_config: None,
        }
    }
}

impl ChromaEmbeddingBackend {
    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub async fn new(options: ChromaBackendOptions) -> Result<Self, DripstoneError> {
        let headers = options
            .api_key
            .as_ref()
            .map(|key| build_chroma_headers(key))
            .transpose()?;

        let mut http_config = crate::backend::http::HttpClientConfig {
            timeout: options.timeout,
            default_headers: headers,
            ..Default::default()
        };
        if let Some(retry) = options.retry_config {
            http_config.retry_config = Some(retry);
        }
        let http = HttpClient::with_config(options.base_url, http_config)?;
        let api = detect_chroma_api(&http).await?;
        let prefix = options
            .collection_prefix
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| DEFAULT_COLLECTION_PREFIX.to_string());
        let batch_size = options.batch_size.unwrap_or(DEFAULT_BATCH_SIZE).max(1);
        Ok(Self {
            http,
            collection_prefix: prefix,
            expected_dimension: options.expected_dimension,
            batch_size,
            api,
            collections: std::sync::Mutex::new(HashMap::new()),
        })
    }

    fn collection_name(&self, namespace: &str) -> String {
        format!("{}{}", self.collection_prefix, namespace)
    }

    fn cached_collection(&self, name: &str) -> Option<ChromaCollection> {
        let guard = self
            .collections
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.get(name).cloned()
    }

    fn remember_collection(&self, collection: &ChromaCollection) {
        let mut guard = self
            .collections
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.insert(collection.name.clone(), collection.clone());
    }

    fn forget_collection(&self, name: &str) {
        let mut guard = self
            .collections
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.remove(name);
    }

    /// The namespace's collection, created with [`ChromaSpace::CREATED`]
    /// when it does not exist.
    async fn ensure_collection(&self, namespace: &str) -> Result<ChromaCollection, DripstoneError> {
        let name = self.collection_name(namespace);
        if let Some(collection) = self.cached_collection(&name) {
            return Ok(collection);
        }
        let collection = match self.api {
            ChromaApi::V1 => self.ensure_v1_collection(&name).await?,
            ChromaApi::V2 => match self.lookup_v2_collection(&name).await? {
                Some(collection) => collection,
                None => self.create_v2_collection(&name).await?,
            },
        };
        self.remember_collection(&collection);
        Ok(collection)
    }

    async fn ensure_v1_collection(&self, name: &str) -> Result<ChromaCollection, DripstoneError> {
        let collection = |space| ChromaCollection {
            name: name.to_string(),
            key: name.to_string(),
            space,
        };
        let get_path = format!("{}/{name}", chroma_collection_root(ChromaApi::V1));
        match self.http.get(get_path.as_str()).await {
            Ok(response) => {
                if response.status() == reqwest::StatusCode::OK {
                    let body: Value = response.json().await.map_err(DripstoneError::from)?;
                    return Ok(collection(ChromaSpace::from_collection_body(&body)?));
                }
                if response.status() != reqwest::StatusCode::NOT_FOUND {
                    return Err(DripstoneError::storage(format!(
                        "failed to inspect chroma collection {name}: status {}",
                        response.status()
                    )));
                }
            }
            Err(error) if error.is_not_found() => {}
            Err(error) => return Err(error),
        }
        let payload = json!({
            "name": name,
            "metadata": { "hnsw:space": ChromaSpace::CREATED.name() },
        });
        let create_path = chroma_collection_root(ChromaApi::V1);
        let create_response = self.http.post_json(create_path.as_str(), &payload).await?;
        if !create_response.status().is_success() {
            return Err(DripstoneError::storage(format!(
                "failed to create chroma collection {name}: status {}",
                create_response.status()
            )));
        }
        Ok(collection(ChromaSpace::CREATED))
    }

    /// Build a collection from a v2 collection body.
    fn v2_collection(name: &str, body: &Value) -> Result<ChromaCollection, DripstoneError> {
        let key = collection_id_from_body(body).ok_or_else(|| {
            DripstoneError::storage(format!("chroma collection {name} response missing id"))
        })?;
        Ok(ChromaCollection {
            name: name.to_string(),
            key,
            space: ChromaSpace::from_collection_body(body)?,
        })
    }

    async fn lookup_v2_collection(
        &self,
        name: &str,
    ) -> Result<Option<ChromaCollection>, DripstoneError> {
        let path = format!("{}/{name}", chroma_collection_root(ChromaApi::V2));
        match self.http.get(path.as_str()).await {
            Ok(response) => {
                if response.status() == reqwest::StatusCode::NOT_FOUND {
                    return Ok(None);
                }
                if !response.status().is_success() {
                    return Err(DripstoneError::storage(format!(
                        "failed to inspect chroma collection {name}: status {}",
                        response.status()
                    )));
                }
                let body: Value = response.json().await.map_err(DripstoneError::from)?;
                Self::v2_collection(name, &body).map(Some)
            }
            Err(error) if error.is_not_found() => Ok(None),
            Err(error) => Err(error),
        }
    }

    async fn create_v2_collection(&self, name: &str) -> Result<ChromaCollection, DripstoneError> {
        let path = chroma_collection_root(ChromaApi::V2);
        let payload = json!({
            "name": name,
            "get_or_create": true,
            "metadata": { "hnsw:space": ChromaSpace::CREATED.name() },
        });
        let response = match self.http.post_json(path.as_str(), &payload).await {
            Ok(response) => response,
            Err(error) => {
                if let Some(collection) = self.lookup_v2_collection(name).await? {
                    return Ok(collection);
                }
                return Err(error);
            }
        };
        if !response.status().is_success() {
            if let Some(collection) = self.lookup_v2_collection(name).await? {
                return Ok(collection);
            }
            return Err(DripstoneError::storage(format!(
                "failed to create chroma collection {name}: status {}",
                response.status()
            )));
        }
        let body: Value = response.json().await.map_err(DripstoneError::from)?;
        Self::v2_collection(name, &body)
    }

    async fn upsert_records(
        &self,
        namespace: &str,
        records: Vec<EmbeddingRecord>,
    ) -> Result<(), DripstoneError> {
        if records.is_empty() {
            return Ok(());
        }

        let collection = self.ensure_collection(namespace).await?.key;
        // `add` answers 201 for a stored ID and keeps the old record.
        let path = chroma_records_path(self.api, &collection, "upsert");

        let mut ids = Vec::with_capacity(records.len());
        let mut embeddings = Vec::with_capacity(records.len());
        let mut metadatas = Vec::with_capacity(records.len());
        for mut record in records {
            if let Some(dimension) = self.expected_dimension
                && record.vector.len() != dimension
            {
                return Err(DripstoneError::InvalidVectorLength {
                    expected: dimension,
                    actual: record.vector.len(),
                });
            }
            record.touch();
            ids.push(record.id);
            embeddings.push(record.vector);
            metadatas.push(coerce_chroma_metadata(encode_metadata(
                record.metadata.take(),
                record.created_at,
                record.updated_at,
            )?));
        }

        let payload = json!({
            "ids": ids,
            "embeddings": embeddings,
            "metadatas": metadatas,
        });

        let response = self.http.post_json(path.as_str(), &payload).await?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_else(|_| String::new());
            return Err(DripstoneError::storage(format!(
                "failed to upsert chroma embeddings: status {status} body {body}"
            )));
        }
        Ok(())
    }

    async fn get_records(
        &self,
        namespace: &str,
        ids: Option<Vec<String>>,
        filter: Option<Value>,
    ) -> Result<Vec<EmbeddingRecord>, DripstoneError> {
        let collection = self.ensure_collection(namespace).await?.key;
        let path = chroma_records_path(self.api, &collection, "get");
        let payload = json!({
            "ids": ids,
            "where": filter,
            "include": ["embeddings", "metadatas"],
        });
        let response = self.http.post_json(path.as_str(), &payload).await?;
        let status = response.status();
        if !status.is_success() {
            if status == reqwest::StatusCode::NOT_FOUND {
                return Ok(Vec::new());
            }
            let body = response.text().await.unwrap_or_else(|_| String::new());
            return Err(DripstoneError::storage(format!(
                "failed to fetch chroma records: status {status} body {body}"
            )));
        }
        let body: Value = response.json().await.map_err(DripstoneError::from)?;
        extract_records(namespace, &body)
    }

    async fn delete_records(
        &self,
        namespace: &str,
        ids: Vec<String>,
    ) -> Result<(), DripstoneError> {
        let collection = self.ensure_collection(namespace).await?.key;
        let path = chroma_records_path(self.api, &collection, "delete");
        let payload = json!({ "ids": ids });
        let response = self.http.post_json(path.as_str(), &payload).await?;
        let status = response.status();
        if status == reqwest::StatusCode::NOT_FOUND {
            return Ok(());
        }
        if !status.is_success() {
            let body = response.text().await.unwrap_or_else(|_| String::new());
            return Err(DripstoneError::storage(format!(
                "failed to delete chroma records: status {status} body {body}"
            )));
        }
        Ok(())
    }

    async fn query_collection(
        &self,
        collection: &str,
        vector: &[f32],
        limit: usize,
    ) -> Result<Value, DripstoneError> {
        let path = chroma_records_path(self.api, collection, "query");
        let include = match self.api {
            ChromaApi::V1 => json!(["embeddings", "metadatas", "distances", "ids"]),
            // v2 rejects `ids` in `include`; ids are always returned.
            ChromaApi::V2 => json!(["embeddings", "metadatas", "distances"]),
        };
        let payload = json!({
            "query_embeddings": [vector],
            "n_results": limit,
            "include": include,
        });
        let response = self.http.post_json(path.as_str(), &payload).await?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_else(|_| String::new());
            return Err(DripstoneError::storage(format!(
                "failed to query chroma collection: status {status} body {body}"
            )));
        }
        let body: Value = response.json().await.map_err(DripstoneError::from)?;
        Ok(body)
    }
}

fn encode_metadata(
    metadata: Option<Value>,
    created_at: OffsetDateTime,
    updated_at: OffsetDateTime,
) -> Result<Value, DripstoneError> {
    let mut map = match metadata {
        Some(Value::Object(map)) => map,
        Some(other) => {
            let mut map = JsonMap::new();
            map.insert("value".to_string(), other);
            map
        }
        None => JsonMap::new(),
    };

    let created = EmbeddingRecord::format_timestamp(&created_at)?;
    let updated = EmbeddingRecord::format_timestamp(&updated_at)?;
    map.insert(CREATED_KEY.to_string(), Value::from(created));
    map.insert(UPDATED_KEY.to_string(), Value::from(updated));

    Ok(Value::Object(map))
}

fn decode_metadata(
    value: Value,
) -> Result<(Option<Value>, OffsetDateTime, OffsetDateTime), DripstoneError> {
    match value {
        Value::Object(mut map) => {
            let created = map
                .remove(CREATED_KEY)
                .map(parse_timestamp_node)
                .transpose()?
                .unwrap_or_else(OffsetDateTime::now_utc);
            let updated = map
                .remove(UPDATED_KEY)
                .map(parse_timestamp_node)
                .transpose()?
                .unwrap_or(created);

            if let Some(Value::String(raw)) = map.get("original_metadata").cloned()
                && let Ok(parsed) = serde_json::from_str::<Value>(&raw)
            {
                map.insert("original_metadata".to_string(), parsed);
            }
            let metadata = if map.is_empty() {
                None
            } else {
                Some(Value::Object(map))
            };
            Ok((metadata, created, updated))
        }
        other => Ok((
            Some(other),
            OffsetDateTime::now_utc(),
            OffsetDateTime::now_utc(),
        )),
    }
}

fn parse_timestamp_node(node: Value) -> Result<OffsetDateTime, DripstoneError> {
    match node {
        Value::String(string) => EmbeddingRecord::parse_timestamp(string.as_str()),
        other => EmbeddingRecord::parse_timestamp(other.to_string().as_str()),
    }
}

fn stringify_identifier(value: &Value) -> Result<String, DripstoneError> {
    if let Some(string) = value.as_str() {
        return Ok(string.to_string());
    }
    if let Some(int) = value.as_i64() {
        return Ok(int.to_string());
    }
    if let Some(uint) = value.as_u64() {
        return Ok(uint.to_string());
    }
    if let Some(float) = value.as_f64() {
        return Ok(float.to_string());
    }
    Err(DripstoneError::storage(
        "chroma identifier must be string or numeric",
    ))
}

fn extract_records(namespace: &str, body: &Value) -> Result<Vec<EmbeddingRecord>, DripstoneError> {
    let empty = Vec::new();
    let ids = body.get("ids").and_then(Value::as_array).unwrap_or(&empty);
    let embeddings = body
        .get("embeddings")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let metadatas = body
        .get("metadatas")
        .and_then(Value::as_array)
        .unwrap_or(&empty);

    let mut records = Vec::new();
    for (index, id_value) in ids.iter().enumerate() {
        let id = stringify_identifier(id_value)?;

        let vector = embeddings
            .get(index)
            .map(parse_vector_value)
            .transpose()?
            .unwrap_or_default();

        let metadata_value = metadatas.get(index).cloned().unwrap_or(Value::Null);
        let (metadata, created_at, updated_at) = decode_metadata(metadata_value)?;

        records.push(EmbeddingRecord {
            id: std::sync::Arc::from(id),
            vector: vector.into(),
            namespace: Some(std::sync::Arc::from(namespace)),
            metadata,
            sparse_vector: None,
            multi_vectors: None,
            created_at,
            updated_at,
        });
    }
    Ok(records)
}

fn parse_vector_value(value: &Value) -> Result<Vec<f32>, DripstoneError> {
    if let Some(array) = value.as_array() {
        let mut vector = Vec::with_capacity(array.len());
        for item in array {
            let number = item
                .as_f64()
                .ok_or_else(|| DripstoneError::storage("vector element was not numeric"))?;
            vector.push(checked_f64_to_f32(number).ok_or_else(|| {
                DripstoneError::storage("chroma vector element exceeds finite f32 range")
            })?);
        }
        return Ok(vector);
    }
    Err(DripstoneError::storage(
        "expected list of vector components from chroma",
    ))
}

fn build_chroma_headers(api_key: &str) -> Result<HeaderMap, DripstoneError> {
    let trimmed = api_key.trim();
    if trimmed.is_empty() {
        return Err(DripstoneError::Misconfiguration(
            "chroma api key cannot be empty".to_string(),
        ));
    }
    let mut headers = HeaderMap::new();
    headers.insert(
        "X-Chroma-Token",
        HeaderValue::from_str(trimmed).map_err(|_| {
            DripstoneError::Misconfiguration("invalid characters in chroma api key".to_string())
        })?,
    );
    Ok(headers)
}

// =============================================================================
// Backend trait implementation
// =============================================================================

use crate::backend::chunk_envelope::{self, decode_chunk_from_envelope};
use crate::backend::filtered_search::{first_request, search_matching};
use crate::core::{Capabilities, Chunk, Metric, SearchQuery, SearchResult};
use crate::traits::Backend;
use std::fmt;

impl fmt::Debug for ChromaEmbeddingBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChromaBackend")
            .field("collection_prefix", &self.collection_prefix)
            .finish_non_exhaustive()
    }
}

/// Chroma backend for the new `Dripstone` API.
#[derive(Debug)]
pub struct ChromaBackend {
    inner: ChromaEmbeddingBackend,
}

impl ChromaBackend {
    /// Create a new Chroma backend.
    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub async fn with_options(options: ChromaBackendOptions) -> Result<Self, DripstoneError> {
        let inner = ChromaEmbeddingBackend::new(options).await?;
        Ok(Self { inner })
    }

    /// The `limit` nearest chunks of a collection, without a filter.
    async fn nearest(
        &self,
        namespace: &str,
        collection: &ChromaCollection,
        vector: &[f32],
        limit: usize,
    ) -> Result<Vec<SearchResult>, DripstoneError> {
        let query_result = self
            .inner
            .query_collection(&collection.key, vector, limit)
            .await?;
        let empty: Vec<Value> = Vec::new();
        let distances = query_result
            .get("distances")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_array)
            .unwrap_or(&empty);

        let ids = query_result
            .get("ids")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_array)
            .unwrap_or(&empty);

        let embeddings = query_result
            .get("embeddings")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_array)
            .unwrap_or(&empty);

        let metadatas = query_result
            .get("metadatas")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(Value::as_array)
            .unwrap_or(&empty);

        let mut results = Vec::new();
        for (i, id_value) in ids.iter().enumerate() {
            let id = stringify_identifier(id_value)?;
            let distance = distances
                .get(i)
                .and_then(Value::as_f64)
                .and_then(checked_f64_to_f32)
                .ok_or_else(|| {
                    DripstoneError::storage(format!(
                        "chroma search hit {id} has no finite numeric distance"
                    ))
                })?;
            let score = collection.space.score(distance);

            let vector = embeddings
                .get(i)
                .map(parse_vector_value)
                .transpose()?
                .unwrap_or_default();

            let metadata_value = metadatas.get(i).cloned().unwrap_or(Value::Null);
            let (metadata, _, _) = decode_metadata(metadata_value)?;
            let envelope = metadata.unwrap_or_else(|| serde_json::json!({}));
            let chunk = decode_chunk_from_envelope(
                id,
                vector.into(),
                &envelope,
                Some(namespace.to_string()),
            );
            results.push(SearchResult::new(chunk, score, i));
        }

        Ok(results)
    }
}

#[async_trait]
impl Backend for ChromaBackend {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            native_hybrid: false,
            native_full_text: false,
            native_hybrid_full_text: false,
            native_filter: false,
            requires_exact_filter_pass: false,
            supports_namespaces: true,
            native_maxsim: false,
            max_dimension: self.inner.expected_dimension,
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
            self.inner.upsert_records(&namespace, records).await?;
        }

        Ok(())
    }

    async fn get(
        &self,
        id: &str,
        namespace: Option<&str>,
    ) -> Result<Option<Chunk>, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let records = self
            .inner
            .get_records(namespace, Some(vec![id.to_string()]), None)
            .await?;

        match records.first() {
            Some(r) => Ok(Some(chunk_envelope::decode_chunk(r, Some(namespace))?)),
            None => Ok(None),
        }
    }

    async fn delete(&self, id: &str, namespace: Option<&str>) -> Result<(), DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        self.inner
            .delete_records(namespace, vec![id.to_string()])
            .await
    }

    async fn delete_document(
        &self,
        doc_id: &str,
        namespace: Option<&str>,
    ) -> Result<usize, DripstoneError> {
        // Chroma supports filtering in get_records, so we can query then delete
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let filter = json!({
            "doc_id": { "$eq": doc_id }
        });

        let records = self
            .inner
            .get_records(namespace, None, Some(filter))
            .await?;
        if records.is_empty() {
            return Ok(0);
        }

        let ids: Vec<String> = records.iter().map(|r| r.id.to_string()).collect();
        self.inner.delete_records(namespace, ids.clone()).await?;
        Ok(ids.len())
    }

    async fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, DripstoneError> {
        let namespace = query.namespace.as_deref().unwrap_or(DEFAULT_NAMESPACE);

        let collection = self.inner.ensure_collection(namespace).await?;
        if collection.space.metric() != query.metric {
            return Err(DripstoneError::Misconfiguration(format!(
                "chroma collection {} uses space {}; requested metric {:?}",
                collection.name,
                collection.space.name(),
                query.metric
            )));
        }
        // The metadata of a chunk is one JSON text in Chroma, so a `where`
        // clause cannot reach into it.
        search_matching(query, first_request(query), MAX_QUERY_RESULTS, |limit| {
            self.nearest(namespace, &collection, &query.vector, limit)
        })
        .await
    }

    async fn namespaces(&self) -> Result<Vec<String>, DripstoneError> {
        let path = chroma_collection_root(self.inner.api);
        let response = self.inner.http.get(path.as_str()).await?;
        let body: Value = response.json().await.map_err(DripstoneError::from)?;
        let collections = chroma_collection_list(&body);

        let mut namespaces = Vec::new();
        let prefix_len = self.inner.collection_prefix.len();
        for collection in collections {
            if let Some(name) = collection.get("name").and_then(Value::as_str)
                && name.starts_with(&self.inner.collection_prefix)
            {
                let namespace = name[prefix_len..].to_string();
                if !namespace.is_empty() {
                    namespaces.push(namespace);
                }
            }
        }

        Ok(namespaces)
    }

    async fn delete_namespace(&self, namespace: &str) -> Result<(), DripstoneError> {
        let collection = self.inner.collection_name(namespace);
        let path = format!("{}/{collection}", chroma_collection_root(self.inner.api));
        match self.inner.http.delete(path.as_str()).await {
            Ok(response) => {
                let status = response.status();
                if !status.is_success() && status != reqwest::StatusCode::NOT_FOUND {
                    let body = response.text().await.unwrap_or_default();
                    return Err(DripstoneError::storage(format!(
                        "chroma delete namespace failed: status {status} body {body}"
                    )));
                }
            }
            Err(error) if error.is_not_found() => {}
            Err(error) => return Err(error),
        }
        self.inner.forget_collection(&collection);
        Ok(())
    }

    async fn count(&self, namespace: Option<&str>) -> Result<usize, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let records = self.inner.get_records(namespace, None, None).await?;
        Ok(records.len())
    }

    async fn list(
        &self,
        namespace: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<Chunk>, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let records = self.inner.get_records(namespace, None, None).await?;

        let mut chunks = Vec::with_capacity(records.len());
        for record in records {
            chunks.push(chunk_envelope::decode_chunk(&record, None)?);
        }

        if let Some(limit) = limit {
            chunks.truncate(limit);
        }

        Ok(chunks)
    }
}

async fn detect_chroma_api(http: &HttpClient) -> Result<ChromaApi, DripstoneError> {
    let v2_error = match http.get("/api/v2/heartbeat").await {
        Ok(response) if response.status().is_success() => return Ok(ChromaApi::V2),
        Ok(response) => DripstoneError::storage(format!(
            "chroma v2 heartbeat failed with status {}",
            response.status()
        )),
        Err(error) => error,
    };
    if !v2_error.is_not_found() {
        if let Ok(response) = http.get("/api/v1/heartbeat").await
            && response.status().is_success()
        {
            return Ok(ChromaApi::V1);
        }
        return Err(v2_error);
    }
    match http.get("/api/v1/heartbeat").await {
        Ok(response) if response.status().is_success() => Ok(ChromaApi::V1),
        Ok(response) => Err(DripstoneError::storage(format!(
            "chroma health check failed with status {}",
            response.status()
        ))),
        Err(error) => Err(error),
    }
}

fn collection_id_from_body(body: &Value) -> Option<String> {
    body.get("id")
        .or_else(|| body.get("data").and_then(|data| data.get("id")))
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn chroma_collection_list(body: &Value) -> Vec<&Value> {
    if let Some(list) = body.as_array() {
        return list.iter().collect();
    }
    body.get("data")
        .and_then(Value::as_array)
        .map(|list| list.iter().collect())
        .unwrap_or_default()
}

/// Chroma metadata values must be bool, number, or string. Nested envelope
/// objects (notably `original_metadata`) are stored as JSON strings. So is
/// null, because Chroma keeps the old value of a key that an upsert leaves out.
fn coerce_chroma_metadata(value: Value) -> Value {
    let Value::Object(map) = value else {
        return value;
    };
    let mut out = JsonMap::new();
    for (key, item) in map {
        match item {
            Value::Bool(flag) => {
                out.insert(key, Value::Bool(flag));
            }
            Value::Number(number) => {
                out.insert(key, Value::Number(number));
            }
            Value::String(text) => {
                out.insert(key, Value::String(text));
            }
            other => {
                out.insert(key, Value::String(other.to_string()));
            }
        }
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::{
        ChromaApi, chroma_collection_list, chroma_records_path, coerce_chroma_metadata,
        decode_metadata,
    };
    use serde_json::json;

    #[test]
    fn v2_record_path_uses_collection_id() {
        let path = chroma_records_path(ChromaApi::V2, "abc-id", "upsert");
        assert_eq!(
            path,
            "/api/v2/tenants/default_tenant/databases/default_database/collections/abc-id/upsert"
        );
    }

    #[test]
    fn v1_record_path_keeps_collection_name() {
        let path = chroma_records_path(ChromaApi::V1, "dripstone_ns", "query");
        assert_eq!(path, "/api/v1/collections/dripstone_ns/query");
    }

    #[test]
    fn v2_list_body_is_a_bare_array() {
        let body = json!([{"name": "dripstone_ns", "id": "abc"}]);
        let list = chroma_collection_list(&body);
        assert_eq!(list.len(), 1);
        assert_eq!(list[0]["name"], "dripstone_ns");
    }

    #[test]
    fn nested_envelope_metadata_round_trips_as_string() {
        let coerced = coerce_chroma_metadata(json!({
            "doc_id": "item-3",
            "original_metadata": {"segment": "alpha"},
            "chunk_index": 0
        }));
        assert_eq!(coerced["doc_id"], "item-3");
        assert!(coerced["original_metadata"].is_string());
        let (metadata, _, _) = decode_metadata(coerced).expect("decode");
        let metadata = metadata.expect("metadata");
        assert_eq!(metadata["original_metadata"]["segment"], "alpha");
    }

    #[test]
    fn decode_metadata_keeps_timestamps() {
        let coerced = coerce_chroma_metadata(json!({
            "_dripstone_created_at": "2020-01-01T00:00:00Z",
            "_dripstone_updated_at": "2020-01-01T00:00:00Z",
            "doc_id": "a"
        }));
        let (metadata, _, _) = decode_metadata(coerced).expect("decode");
        assert_eq!(metadata.expect("meta")["doc_id"], "a");
    }
}

#[cfg(test)]
mod score_tests {
    use super::{ChromaBackend, ChromaBackendOptions, ChromaSpace};
    use crate::backend::fake_http;
    use crate::core::{Metric, SearchQuery};
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::{Value, json};
    use std::sync::{Arc, Mutex};

    const COLLECTIONS: &str =
        "/api/v2/tenants/default_tenant/databases/default_database/collections";

    /// A fake Chroma 1.x server. `existing` is the stored collection body, or
    /// `None` when the collection does not exist yet; a create answers with
    /// the space its payload asked for. Every create payload is kept.
    struct FakeChroma {
        existing: Option<Value>,
        distances: Vec<Value>,
        creates: Mutex<Vec<Value>>,
    }

    impl FakeChroma {
        fn answer(&self, method: &str, path: &str, body: &str) -> Value {
            let ids: Vec<String> = (0..self.distances.len())
                .map(|i| format!("d{i}#0"))
                .collect();
            let embeddings: Vec<Value> = ids.iter().map(|_| json!([0.0, 0.0])).collect();
            let metadatas: Vec<Value> = ids.iter().map(|_| json!({})).collect();
            match (method, path) {
                ("GET", "/api/v2/heartbeat") => json!({ "nanosecond heartbeat": 1 }),
                ("GET", p) if p == format!("{COLLECTIONS}/dripstone_default") => {
                    self.existing.clone().unwrap_or(Value::Null)
                }
                ("POST", p) if p == COLLECTIONS => {
                    let payload: Value = serde_json::from_str(body).unwrap_or(Value::Null);
                    let space = payload["metadata"]["hnsw:space"].clone();
                    if let Ok(mut creates) = self.creates.lock() {
                        creates.push(payload);
                    }
                    json!({ "id": "uuid-1", "configuration_json": { "hnsw": { "space": space } } })
                }
                ("POST", p) if p.ends_with("/query") => json!({
                    "ids": [ids],
                    "distances": [self.distances],
                    "embeddings": [embeddings],
                    "metadatas": [metadatas],
                }),
                _ => json!({}),
            }
        }
    }

    type Searched = (Result<Vec<(String, f32)>, String>, Vec<Value>);

    async fn search_scores(
        existing: Option<Value>,
        distances: Vec<Value>,
        metric: Metric,
    ) -> Result<Searched, DripstoneError> {
        let fake = Arc::new(FakeChroma {
            existing,
            distances,
            creates: Mutex::new(Vec::new()),
        });
        let server = Arc::clone(&fake);
        let base_url = fake_http::start(Arc::new(move |method: &str, path: &str, body: &str| {
            server.answer(method, path, body)
        }))?;
        let backend = ChromaBackend::with_options(ChromaBackendOptions::new(base_url)).await?;
        let query = SearchQuery::new(vec![1.0, 0.0]).limit(10).metric(metric);
        let scores = backend
            .search(&query)
            .await
            .map(|results| {
                results
                    .into_iter()
                    .map(|result| (result.chunk.id, result.score))
                    .collect()
            })
            .map_err(|error| error.to_string());
        let creates = fake.creates.lock().map(|c| c.clone()).unwrap_or_default();
        Ok((scores, creates))
    }

    fn collection(space: &str) -> Value {
        json!({ "id": "uuid-1", "configuration_json": { "hnsw": { "space": space } } })
    }

    fn d(distances: &[f64]) -> Vec<Value> {
        distances.iter().map(|distance| json!(distance)).collect()
    }

    fn ids(scores: &[f32]) -> Vec<(String, f32)> {
        scores
            .iter()
            .enumerate()
            .map(|(i, score)| (format!("d{i}#0"), *score))
            .collect()
    }

    #[tokio::test]
    async fn l2_squared_distance_maps_to_one_over_one_plus_distance() -> Result<(), DripstoneError>
    {
        let (scores, _) = search_scores(
            Some(collection("l2")),
            d(&[0.0, 1.0, 9.0]),
            Metric::Euclidean,
        )
        .await?;
        assert_eq!(scores, Ok(ids(&[1.0, 0.5, 0.25])));
        Ok(())
    }

    #[tokio::test]
    async fn cosine_and_ip_score_is_one_minus_the_distance() -> Result<(), DripstoneError> {
        let (scores, _) = search_scores(
            Some(collection("cosine")),
            d(&[0.0, 0.5, 1.5, 2.0]),
            Metric::Cosine,
        )
        .await?;
        assert_eq!(scores, Ok(ids(&[1.0, 0.5, -0.5, -1.0])));
        let (scores, _) = search_scores(
            Some(collection("ip")),
            d(&[-2.0, 0.5, 3.0]),
            Metric::DotProduct,
        )
        .await?;
        assert_eq!(scores, Ok(ids(&[3.0, 0.5, -2.0])));
        Ok(())
    }

    #[tokio::test]
    async fn a_query_metric_that_differs_from_the_space_is_rejected() -> Result<(), DripstoneError>
    {
        let (scores, _) = search_scores(Some(collection("l2")), d(&[0.0]), Metric::Cosine).await?;
        assert_eq!(
            scores,
            Err("backend misconfiguration: chroma collection dripstone_default uses space l2; requested metric Cosine".to_string())
        );
        // A collection with no space set is l2, Chroma's default.
        let (scores, _) =
            search_scores(Some(json!({ "id": "uuid-1" })), d(&[0.0]), Metric::Cosine).await?;
        assert_eq!(
            scores,
            Err("backend misconfiguration: chroma collection dripstone_default uses space l2; requested metric Cosine".to_string())
        );
        Ok(())
    }

    #[tokio::test]
    async fn a_new_collection_is_created_with_cosine_space() -> Result<(), DripstoneError> {
        let (scores, creates) = search_scores(None, d(&[0.25]), Metric::Cosine).await?;
        assert_eq!(scores, Ok(ids(&[0.75])));
        assert_eq!(
            creates,
            vec![json!({
                "name": "dripstone_default",
                "get_or_create": true,
                "metadata": { "hnsw:space": "cosine" },
            })]
        );
        Ok(())
    }

    #[tokio::test]
    async fn hit_without_a_distance_is_an_error() -> Result<(), DripstoneError> {
        let (scores, _) = search_scores(
            Some(collection("cosine")),
            vec![Value::Null],
            Metric::Cosine,
        )
        .await?;
        assert_eq!(
            scores,
            Err("storage error: chroma search hit d0#0 has no finite numeric distance".to_string())
        );
        Ok(())
    }

    #[test]
    fn space_is_read_from_configuration_or_metadata() -> Result<(), DripstoneError> {
        let cases = [
            (
                json!({ "id": "a", "configuration_json": { "hnsw": { "space": "ip" } } }),
                ChromaSpace::Ip,
            ),
            (
                json!({ "id": "a", "configuration": { "hnsw": { "space": "cosine" } } }),
                ChromaSpace::Cosine,
            ),
            (
                json!({ "id": "a", "metadata": { "hnsw:space": "cosine" } }),
                ChromaSpace::Cosine,
            ),
            (
                json!({ "id": "a", "configuration_json": { "hnsw": null }, "metadata": null }),
                ChromaSpace::L2,
            ),
            (
                json!({ "data": { "id": "a", "metadata": { "hnsw:space": "ip" } } }),
                ChromaSpace::Ip,
            ),
        ];
        for (body, expected) in cases {
            assert_eq!(
                ChromaSpace::from_collection_body(&body)?,
                expected,
                "{body}"
            );
        }
        assert_eq!(
            ChromaSpace::from_collection_body(
                &json!({ "id": "a", "metadata": { "hnsw:space": "hamming" } })
            )
            .map_err(|error| error.to_string()),
            Err(
                "storage error: chroma collection space hamming is not l2, cosine or ip"
                    .to_string()
            )
        );
        Ok(())
    }
}

#[cfg(test)]
mod read_back_tests {
    use super::{ChromaBackend, ChromaBackendOptions};
    use crate::backend::fake_http;
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::json;
    use std::sync::Arc;

    const COLLECTIONS: &str =
        "/api/v2/tenants/default_tenant/databases/default_database/collections";

    /// The get names the id the upsert sent, and an empty get is `None`.
    #[tokio::test]
    async fn a_read_names_the_id_the_upsert_sent() -> Result<(), DripstoneError> {
        let (base_url, log) =
            fake_http::start_logged(Arc::new(|method: &str, path: &str, _body: &str| {
                match (method, path) {
                    ("GET", "/api/v2/heartbeat") => json!({ "nanosecond heartbeat": 1 }),
                    ("GET", p) if p == format!("{COLLECTIONS}/dripstone_default") => json!({
                        "id": "uuid-1",
                        "configuration_json": { "hnsw": { "space": "cosine" } }
                    }),
                    ("POST", p) if p.ends_with("/get") => {
                        json!({ "ids": [], "embeddings": [], "metadatas": [] })
                    }
                    _ => json!({}),
                }
            }))?;
        let backend = ChromaBackend::with_options(ChromaBackendOptions::new(base_url)).await?;
        backend.upsert(&[fake_http::item_one()]).await?;
        let read = backend.get("item-1#0", None).await?;
        let sent = fake_http::sent(&log, |path| path.ends_with("/upsert"), "/ids/0");
        assert_eq!(sent, vec![json!("item-1#0")]);
        assert_eq!(
            fake_http::sent(&log, |path| path.ends_with("/get"), "/ids/0"),
            sent
        );
        assert_eq!(read.map(|chunk| chunk.id), None);
        Ok(())
    }
}

#[cfg(test)]
mod replace_tests {
    use super::{ChromaBackend, ChromaBackendOptions};
    use crate::backend::fake_http;
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::{Value, json};
    use std::sync::Arc;

    /// Chroma's `add` ignores a stored ID, and its `upsert` keeps the old value
    /// of a metadata key that is not sent.
    #[tokio::test]
    async fn a_chunk_is_sent_to_upsert_with_every_metadata_key() -> Result<(), DripstoneError> {
        let (base_url, log) =
            fake_http::start_logged(Arc::new(|_method: &str, path: &str, _body: &str| {
                if path.ends_with("/dripstone_default") {
                    json!({ "id": "abc", "configuration_json": { "hnsw": { "space": "cosine" } } })
                } else {
                    json!({})
                }
            }))?;
        let backend = ChromaBackend::with_options(ChromaBackendOptions::new(base_url)).await?;
        let mut chunk = fake_http::item_one();
        chunk.metadata = Value::Null;
        backend.upsert(&[chunk]).await?;
        assert_eq!(
            fake_http::sent(&log, |path| path.ends_with("/abc/upsert"), "/ids/0"),
            [json!("item-1#0")]
        );
        assert_eq!(
            fake_http::sent(
                &log,
                |path| path.ends_with("/abc/upsert"),
                "/metadatas/0/original_metadata"
            ),
            [json!("null")]
        );
        Ok(())
    }
}

#[cfg(test)]
mod filter_tests {
    use super::{ChromaBackend, ChromaBackendOptions};
    use crate::backend::fake_http;
    use crate::backend::filter_checks::{StoredVector, Vectors, check_filters, elements};
    use crate::errors::DripstoneError;
    use serde_json::{Value, json};
    use std::sync::Arc;

    #[tokio::test]
    async fn a_search_returns_the_nearest_chunks_that_match() -> Result<(), DripstoneError> {
        let stored = Vectors::default();
        let base_url = fake_http::start(Arc::new(move |_method: &str, path: &str, body: &str| {
            let body: Value = serde_json::from_str(body).unwrap_or(Value::Null);
            if path.ends_with("/upsert") {
                let rows = elements(&body, "/ids")
                    .iter()
                    .zip(elements(&body, "/embeddings"))
                    .zip(elements(&body, "/metadatas"));
                for ((id, values), metadata) in rows {
                    stored.add(id, values, metadata);
                }
                json!({})
            } else if path.ends_with("/query") {
                let query = &body["query_embeddings"][0];
                let hits = stored.nearest(query, &body["n_results"], |_| true);
                let column = |of: fn(&(f64, StoredVector)) -> Value| -> Value {
                    hits.iter().map(of).collect()
                };
                json!({
                    "ids": [column(|(_, hit)| hit.id.clone())],
                    "distances": [column(|(score, _)| json!(1.0 - score))],
                    "embeddings": [column(|(_, hit)| hit.values.clone())],
                    "metadatas": [column(|(_, hit)| hit.metadata.clone())],
                })
            } else {
                json!({
                    "id": "uuid-1",
                    "configuration_json": { "hnsw": { "space": "cosine" } },
                })
            }
        }))?;
        let backend = ChromaBackend::with_options(ChromaBackendOptions::new(base_url)).await?;
        check_filters(&backend, "filters").await
    }
}
