//! DynamoDB native vector search backend (`SearchVectors`).

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};

use super::attrs::{
    ATTR_DOC_ID, ATTR_EMBEDDING, ATTR_PK, ATTR_SK, AttributeMap, attribute_map_from_value,
    attribute_map_to_value, chunk_to_item, distance_function_name, encode_search_vector,
    item_filter_metadata, item_to_chunk, map_dynamodb_score, namespace_key,
};
use super::client::DynamoDbJsonClient;
use super::config::DynamoDbVectorConfig;
use crate::core::{Capabilities, Chunk, SearchQuery, SearchResult};
use crate::errors::DripstoneError;
use crate::search::Filter;
use crate::traits::Backend;

/// How often a batch is sent until DynamoDB has processed all of it.
const WRITE_ATTEMPTS: u32 = 8;

/// The wait before the second attempt. It doubles each time, to 6.4 seconds.
const WRITE_RETRY_DELAY: Duration = Duration::from_millis(if cfg!(test) { 1 } else { 100 });

/// Native DynamoDB vector-index backend.
///
/// Standalone `Backend` using PutItem / GetItem / `SearchVectors`. Works with
/// [`crate::backend::tiered::TieredChainBuilder`], [`crate::backend::indexed::IndexedBackend`],
/// [`crate::backend::late_interaction::LateInteractionIndexedBackend`], and
/// [`crate::traits::search_with_maxsim_fallback`] (`native_maxsim: false`).
#[derive(Debug, Clone)]
pub struct DynamoDbVectorBackend {
    client: Arc<DynamoDbJsonClient>,
    config: DynamoDbVectorConfig,
}

impl DynamoDbVectorBackend {
    /// Create a backend using the default AWS credentials chain.
    ///
    /// # Errors
    ///
    /// Returns when credentials/config cannot be loaded or table/index ensure fails.
    pub async fn new(config: DynamoDbVectorConfig) -> Result<Self, DripstoneError> {
        distance_function_name(config.distance_metric)?;
        let search_endpoint = config
            .search_endpoint_url
            .clone()
            .or_else(|| std::env::var("DRIPSTONE_DYNAMODB_SEARCH_ENDPOINT").ok());
        let client = DynamoDbJsonClient::connect(
            config.region.as_deref(),
            config.endpoint_url.as_deref(),
            search_endpoint.as_deref(),
            config.access_key_id.as_deref(),
            config.secret_access_key.as_deref(),
            config.session_token.as_deref(),
        )
        .await?;
        Self::with_client(config, Arc::new(client)).await
    }

    /// Create with an existing JSON client (internal / tests).
    ///
    /// # Errors
    ///
    /// Returns when optional table/index ensure fails.
    pub(crate) async fn with_client(
        config: DynamoDbVectorConfig,
        client: Arc<DynamoDbJsonClient>,
    ) -> Result<Self, DripstoneError> {
        distance_function_name(config.distance_metric)?;
        let backend = Self { client, config };
        if backend.config.ensure_table {
            backend.ensure_table().await?;
        } else if backend.config.ensure_index {
            backend.ensure_vector_index().await?;
        }
        Ok(backend)
    }

    #[must_use]
    pub const fn config(&self) -> &DynamoDbVectorConfig {
        &self.config
    }

    fn vector_index_definition(&self) -> Result<Value, DripstoneError> {
        Ok(json!({
            "IndexName": self.config.index_name,
            "VectorAttribute": {
                "AttributeName": self.config.vector_attribute
            },
            "SearchSchema": [
                {
                    "AttributeName": self.config.pk_attribute,
                    "SearchSchemaElementType": "HASH"
                },
                {
                    "AttributeName": ATTR_DOC_ID,
                    "SearchSchemaElementType": "INLINE_FILTER"
                }
            ],
            "Projection": { "ProjectionType": "ALL" },
            "Dimensions": self.config.dimension,
            "DistanceFunction": distance_function_name(self.config.distance_metric)?
        }))
    }

    async fn ensure_table(&self) -> Result<(), DripstoneError> {
        match self.describe_table().await {
            Ok(_) => {
                if self.config.ensure_index {
                    self.ensure_vector_index().await?;
                }
                Ok(())
            }
            Err(err) if err.is_not_found() => {
                let body = json!({
                    "TableName": self.config.table_name,
                    "BillingMode": "PAY_PER_REQUEST",
                    "AttributeDefinitions": [
                        { "AttributeName": self.config.pk_attribute, "AttributeType": "S" },
                        { "AttributeName": self.config.sk_attribute, "AttributeType": "S" }
                    ],
                    "KeySchema": [
                        { "AttributeName": self.config.pk_attribute, "KeyType": "HASH" },
                        { "AttributeName": self.config.sk_attribute, "KeyType": "RANGE" }
                    ],
                    "VectorIndexes": [self.vector_index_definition()?]
                });
                self.client.call("CreateTable", &body).await?;
                self.wait_for_table_active().await?;
                self.wait_for_index_active().await
            }
            Err(err) => Err(err),
        }
    }

    async fn ensure_vector_index(&self) -> Result<(), DripstoneError> {
        let description = self.describe_table().await?;
        let exists = description
            .pointer("/Table/VectorIndexes")
            .and_then(Value::as_array)
            .is_some_and(|indexes| {
                indexes.iter().any(|idx| {
                    idx.get("IndexName").and_then(Value::as_str)
                        == Some(self.config.index_name.as_str())
                })
            });
        if exists {
            return Ok(());
        }
        let body = json!({
            "TableName": self.config.table_name,
            "VectorIndexUpdates": [{
                "Create": self.vector_index_definition()?
            }]
        });
        self.client.call("UpdateTable", &body).await?;
        self.wait_for_index_active().await
    }

    async fn describe_table(&self) -> Result<Value, DripstoneError> {
        self.client
            .call(
                "DescribeTable",
                &json!({ "TableName": self.config.table_name }),
            )
            .await
    }

    async fn wait_for_table_active(&self) -> Result<(), DripstoneError> {
        for _ in 0..60 {
            let description = self.describe_table().await?;
            if description
                .pointer("/Table/TableStatus")
                .and_then(Value::as_str)
                == Some("ACTIVE")
            {
                return Ok(());
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
        Err(DripstoneError::storage(
            "timed out waiting for DynamoDB table to become ACTIVE",
        ))
    }

    async fn wait_for_index_active(&self) -> Result<(), DripstoneError> {
        for _ in 0..120 {
            let description = self.describe_table().await?;
            let active = description
                .pointer("/Table/VectorIndexes")
                .and_then(Value::as_array)
                .is_some_and(|indexes| {
                    indexes.iter().any(|idx| {
                        idx.get("IndexName").and_then(Value::as_str)
                            == Some(self.config.index_name.as_str())
                            && idx.get("IndexStatus").and_then(Value::as_str) == Some("ACTIVE")
                    })
                });
            if active {
                return Ok(());
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
        Err(DripstoneError::storage(
            "timed out waiting for DynamoDB vector index to become ACTIVE",
        ))
    }

    fn insert_field(body: &mut Value, key: &str, value: Value) -> Result<(), DripstoneError> {
        let obj = body.as_object_mut().ok_or_else(|| {
            DripstoneError::storage("DynamoDB request body must be a JSON object")
        })?;
        obj.insert(key.to_string(), value);
        Ok(())
    }

    fn key_for(&self, id: &str, namespace: Option<&str>) -> AttributeMap {
        let mut key = AttributeMap::new();
        key.insert(
            self.config.pk_attribute.clone(),
            json!({ "S": namespace_key(namespace) }),
        );
        key.insert(self.config.sk_attribute.clone(), json!({ "S": id }));
        key
    }

    fn remap_item_keys(&self, item: AttributeMap) -> AttributeMap {
        let mut out = item;
        if self.config.pk_attribute != ATTR_PK
            && let Some(v) = out.remove(&self.config.pk_attribute)
        {
            out.insert(ATTR_PK.to_string(), v);
        }
        if self.config.sk_attribute != ATTR_SK
            && let Some(v) = out.remove(&self.config.sk_attribute)
        {
            out.insert(ATTR_SK.to_string(), v);
        }
        if self.config.vector_attribute != ATTR_EMBEDDING
            && let Some(v) = out.remove(&self.config.vector_attribute)
        {
            out.insert(ATTR_EMBEDDING.to_string(), v);
        }
        out
    }

    fn prepare_write_item(&self, chunk: &Chunk) -> Result<AttributeMap, DripstoneError> {
        let mut item = chunk_to_item(chunk, self.config.dimension)?;
        if self.config.pk_attribute != ATTR_PK
            && let Some(v) = item.remove(ATTR_PK)
        {
            item.insert(self.config.pk_attribute.clone(), v);
        }
        if self.config.sk_attribute != ATTR_SK
            && let Some(v) = item.remove(ATTR_SK)
        {
            item.insert(self.config.sk_attribute.clone(), v);
        }
        if self.config.vector_attribute != ATTR_EMBEDDING
            && let Some(v) = item.remove(ATTR_EMBEDDING)
        {
            item.insert(self.config.vector_attribute.clone(), v);
        }
        Ok(item)
    }

    fn requested_top_k(&self, limit: usize, has_filter: bool) -> usize {
        let base = limit.max(1);
        let oversampled = if has_filter {
            base.saturating_mul(self.config.filter_oversample_factor.max(1))
        } else {
            base
        };
        oversampled.min(self.config.top_k_cap.max(1)).min(100)
    }

    /// Sort best first: every score is higher-is-better.
    fn sort_results(results: &mut [SearchResult]) {
        results.sort_by(|a, b| b.score.total_cmp(&a.score));
        for (i, result) in results.iter_mut().enumerate() {
            result.rank = i;
        }
    }

    /// Send `requests` in one `BatchWriteItem`, and send again what DynamoDB
    /// did not process: it returns those requests with the status 200.
    ///
    /// # Errors
    ///
    /// Returns an error when requests are left after the last attempt.
    async fn write_batch(&self, requests: Vec<Value>) -> Result<(), DripstoneError> {
        let sent = requests.len();
        let mut items = json!({ self.config.table_name.clone(): requests });
        let mut delay = WRITE_RETRY_DELAY;
        for attempt in 1..=WRITE_ATTEMPTS {
            let body = json!({ "RequestItems": items });
            let mut output = self.client.call("BatchWriteItem", &body).await?;
            items = output
                .get_mut("UnprocessedItems")
                .map(Value::take)
                .unwrap_or_default();
            if items.as_object().is_none_or(serde_json::Map::is_empty) {
                return Ok(());
            }
            if attempt < WRITE_ATTEMPTS {
                tokio::time::sleep(delay).await;
                delay *= 2;
            }
        }
        let left = items
            .get(&self.config.table_name)
            .and_then(Value::as_array)
            .map_or(sent, Vec::len);
        Err(DripstoneError::storage(format!(
            "DynamoDB did not process {left} of {sent} writes in {WRITE_ATTEMPTS} attempts; the \
             table may need more write capacity"
        )))
    }

    async fn query_namespace_keys(
        &self,
        namespace: &str,
    ) -> Result<Vec<AttributeMap>, DripstoneError> {
        let mut keys = Vec::new();
        let mut exclusive_start_key = None::<Value>;
        loop {
            let mut body = json!({
                "TableName": self.config.table_name,
                "KeyConditionExpression": "#pk = :ns",
                "ExpressionAttributeNames": {
                    "#pk": self.config.pk_attribute,
                    "#sk": self.config.sk_attribute
                },
                "ExpressionAttributeValues": {
                    ":ns": { "S": namespace }
                },
                "ProjectionExpression": "#pk, #sk"
            });
            if let Some(start) = exclusive_start_key.take() {
                Self::insert_field(&mut body, "ExclusiveStartKey", start)?;
            }
            let output = self.client.call("Query", &body).await?;
            if let Some(items) = output.get("Items").and_then(Value::as_array) {
                for item in items {
                    keys.push(attribute_map_from_value(item)?);
                }
            }
            match output.get("LastEvaluatedKey") {
                Some(last) if !last.is_null() => exclusive_start_key = Some(last.clone()),
                _ => break,
            }
        }
        Ok(keys)
    }

    async fn scan_items(&self, limit: Option<usize>) -> Result<Vec<AttributeMap>, DripstoneError> {
        let mut items = Vec::new();
        let mut exclusive_start_key = None::<Value>;
        loop {
            let mut body = json!({ "TableName": self.config.table_name });
            if let Some(start) = exclusive_start_key.take() {
                Self::insert_field(&mut body, "ExclusiveStartKey", start)?;
            }
            let output = self.client.call("Scan", &body).await?;
            if let Some(batch) = output.get("Items").and_then(Value::as_array) {
                for item in batch {
                    items.push(attribute_map_from_value(item)?);
                    if limit.is_some_and(|n| items.len() >= n) {
                        return Ok(items);
                    }
                }
            }
            match output.get("LastEvaluatedKey") {
                Some(last) if !last.is_null() => exclusive_start_key = Some(last.clone()),
                _ => break,
            }
        }
        Ok(items)
    }
}

#[async_trait]
impl Backend for DynamoDbVectorBackend {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            native_hybrid: false,
            native_full_text: false,
            native_hybrid_full_text: false,
            native_filter: true,
            requires_exact_filter_pass: true,
            supports_namespaces: true,
            native_maxsim: false,
            max_dimension: Some(4096),
            max_batch: Some(self.config.batch_size.min(25)),
            supports_streaming: false,
        }
    }

    async fn upsert(&self, chunks: &[Chunk]) -> Result<(), DripstoneError> {
        if chunks.is_empty() {
            return Ok(());
        }
        let batch_size = self.config.batch_size.clamp(1, 25);
        for batch in chunks.chunks(batch_size) {
            let requests: Vec<Value> = batch
                .iter()
                .map(|chunk| {
                    let item = self.prepare_write_item(chunk)?;
                    Ok(json!({
                        "PutRequest": { "Item": attribute_map_to_value(&item) }
                    }))
                })
                .collect::<Result<_, DripstoneError>>()?;
            self.write_batch(requests).await?;
        }
        Ok(())
    }

    async fn get(
        &self,
        id: &str,
        namespace: Option<&str>,
    ) -> Result<Option<Chunk>, DripstoneError> {
        let body = json!({
            "TableName": self.config.table_name,
            "Key": attribute_map_to_value(&self.key_for(id, namespace))
        });
        let output = self.client.call("GetItem", &body).await?;
        match output.get("Item") {
            Some(item) if !item.is_null() => {
                let mapped = self.remap_item_keys(attribute_map_from_value(item)?);
                Ok(Some(item_to_chunk(&mapped)?))
            }
            _ => Ok(None),
        }
    }

    async fn delete(&self, id: &str, namespace: Option<&str>) -> Result<(), DripstoneError> {
        let body = json!({
            "TableName": self.config.table_name,
            "Key": attribute_map_to_value(&self.key_for(id, namespace))
        });
        self.client.call("DeleteItem", &body).await?;
        Ok(())
    }

    async fn delete_document(
        &self,
        doc_id: &str,
        namespace: Option<&str>,
    ) -> Result<usize, DripstoneError> {
        let ns = namespace_key(namespace);
        let mut deleted = 0usize;
        let mut exclusive_start_key = None::<Value>;
        loop {
            let mut body = json!({
                "TableName": self.config.table_name,
                "KeyConditionExpression": "#pk = :ns",
                "FilterExpression": "#doc = :doc",
                "ExpressionAttributeNames": {
                    "#pk": self.config.pk_attribute,
                    "#sk": self.config.sk_attribute,
                    "#doc": ATTR_DOC_ID
                },
                "ExpressionAttributeValues": {
                    ":ns": { "S": ns },
                    ":doc": { "S": doc_id }
                },
                "ProjectionExpression": "#pk, #sk"
            });
            if let Some(start) = exclusive_start_key.take() {
                Self::insert_field(&mut body, "ExclusiveStartKey", start)?;
            }
            let output = self.client.call("Query", &body).await?;
            if let Some(items) = output.get("Items").and_then(Value::as_array) {
                for item in items {
                    let del = json!({
                        "TableName": self.config.table_name,
                        "Key": item
                    });
                    self.client.call("DeleteItem", &del).await?;
                    deleted += 1;
                }
            }
            match output.get("LastEvaluatedKey") {
                Some(last) if !last.is_null() => exclusive_start_key = Some(last.clone()),
                _ => break,
            }
        }
        Ok(deleted)
    }

    async fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, DripstoneError> {
        if query.vector.len() != self.config.dimension {
            return Err(DripstoneError::storage(format!(
                "query vector dimension mismatch: expected {}, got {}",
                self.config.dimension,
                query.vector.len()
            )));
        }
        if query.metric != self.config.distance_metric {
            return Err(DripstoneError::storage(format!(
                "query metric {:?} does not match DynamoDB index metric {:?}",
                query.metric, self.config.distance_metric
            )));
        }

        let has_filter = query.filter.is_some();
        let top_k = self.requested_top_k(query.limit, has_filter);
        let ns = namespace_key(query.namespace.as_deref());

        let mut names = json!({ "#pk": self.config.pk_attribute });
        let mut values = json!({ ":ns": { "S": ns } });
        let mut condition = "#pk = :ns".to_string();

        if let Some(Filter::Equal { field, value }) = query.filter.as_ref()
            && field == ATTR_DOC_ID
            && let Some(doc_id) = value.as_str()
        {
            Self::insert_field(&mut names, "#doc", json!(ATTR_DOC_ID))?;
            Self::insert_field(&mut values, ":doc", json!({ "S": doc_id }))?;
            condition.push_str(" AND #doc = :doc");
        }

        let body = json!({
            "TableName": self.config.table_name,
            "IndexName": self.config.index_name,
            "SearchVector": encode_search_vector(&query.vector),
            "TopK": top_k,
            "SearchConditionExpression": condition,
            "ExpressionAttributeNames": names,
            "ExpressionAttributeValues": values
        });
        let output = self.client.call("SearchVectors", &body).await?;

        let mut results = Vec::new();
        let hits = output
            .get("SearchResults")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for (rank, hit) in hits.iter().enumerate() {
            let Some(item_value) = hit.get("Item") else {
                continue;
            };
            let mapped = self.remap_item_keys(attribute_map_from_value(item_value)?);
            if let Some(filter) = query.filter.as_ref() {
                let meta = item_filter_metadata(&mapped);
                if !filter.matches(&meta) {
                    continue;
                }
            }
            let chunk = item_to_chunk(&mapped)?;
            let score = map_dynamodb_score(query.metric, hit.get("Score").and_then(Value::as_f64))?;
            results.push(SearchResult::new(chunk, score, rank));
            if results.len() >= query.limit {
                break;
            }
        }

        Self::sort_results(&mut results);
        results.truncate(query.limit);
        for (i, result) in results.iter_mut().enumerate() {
            result.rank = i;
        }
        Ok(results)
    }

    async fn namespaces(&self) -> Result<Vec<String>, DripstoneError> {
        let items = self.scan_items(None).await?;
        let mut set = HashSet::new();
        for item in items {
            let mapped = self.remap_item_keys(item);
            if let Some(ns) = mapped
                .get(ATTR_PK)
                .and_then(|v| v.get("S"))
                .and_then(Value::as_str)
            {
                set.insert(ns.to_string());
            }
        }
        let mut out: Vec<String> = set.into_iter().collect();
        out.sort();
        Ok(out)
    }

    async fn delete_namespace(&self, namespace: &str) -> Result<(), DripstoneError> {
        let keys = self.query_namespace_keys(namespace).await?;
        let batch_size = self.config.batch_size.clamp(1, 25);
        for batch in keys.chunks(batch_size) {
            let requests: Vec<Value> = batch
                .iter()
                .map(|key| {
                    json!({
                        "DeleteRequest": { "Key": attribute_map_to_value(key) }
                    })
                })
                .collect();
            if requests.is_empty() {
                continue;
            }
            self.write_batch(requests).await?;
        }
        Ok(())
    }

    async fn count(&self, namespace: Option<&str>) -> Result<usize, DripstoneError> {
        if let Some(ns) = namespace {
            let mut total = 0usize;
            let mut exclusive_start_key = None::<Value>;
            loop {
                let mut body = json!({
                    "TableName": self.config.table_name,
                    "KeyConditionExpression": "#pk = :ns",
                    "ExpressionAttributeNames": { "#pk": self.config.pk_attribute },
                    "ExpressionAttributeValues": { ":ns": { "S": ns } },
                    "Select": "COUNT"
                });
                if let Some(start) = exclusive_start_key.take() {
                    Self::insert_field(&mut body, "ExclusiveStartKey", start)?;
                }
                let output = self.client.call("Query", &body).await?;
                total += output.get("Count").and_then(Value::as_u64).unwrap_or(0) as usize;
                match output.get("LastEvaluatedKey") {
                    Some(last) if !last.is_null() => exclusive_start_key = Some(last.clone()),
                    _ => break,
                }
            }
            return Ok(total);
        }

        let mut total = 0usize;
        let mut exclusive_start_key = None::<Value>;
        loop {
            let mut body = json!({
                "TableName": self.config.table_name,
                "Select": "COUNT"
            });
            if let Some(start) = exclusive_start_key.take() {
                Self::insert_field(&mut body, "ExclusiveStartKey", start)?;
            }
            let output = self.client.call("Scan", &body).await?;
            total += output.get("Count").and_then(Value::as_u64).unwrap_or(0) as usize;
            match output.get("LastEvaluatedKey") {
                Some(last) if !last.is_null() => exclusive_start_key = Some(last.clone()),
                _ => break,
            }
        }
        Ok(total)
    }

    async fn list(
        &self,
        namespace: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<Chunk>, DripstoneError> {
        let mut chunks = Vec::new();
        if let Some(ns) = namespace {
            let mut exclusive_start_key = None::<Value>;
            loop {
                let mut body = json!({
                    "TableName": self.config.table_name,
                    "KeyConditionExpression": "#pk = :ns",
                    "ExpressionAttributeNames": { "#pk": self.config.pk_attribute },
                    "ExpressionAttributeValues": { ":ns": { "S": ns } }
                });
                if let Some(start) = exclusive_start_key.take() {
                    Self::insert_field(&mut body, "ExclusiveStartKey", start)?;
                }
                let output = self.client.call("Query", &body).await?;
                if let Some(items) = output.get("Items").and_then(Value::as_array) {
                    for item in items {
                        let mapped = self.remap_item_keys(attribute_map_from_value(item)?);
                        chunks.push(item_to_chunk(&mapped)?);
                        if limit.is_some_and(|n| chunks.len() >= n) {
                            return Ok(chunks);
                        }
                    }
                }
                match output.get("LastEvaluatedKey") {
                    Some(last) if !last.is_null() => exclusive_start_key = Some(last.clone()),
                    _ => break,
                }
            }
            return Ok(chunks);
        }

        for item in self.scan_items(limit).await? {
            let mapped = self.remap_item_keys(item);
            chunks.push(item_to_chunk(&mapped)?);
        }
        Ok(chunks)
    }
}

#[cfg(test)]
mod sort_tests {
    use super::DynamoDbVectorBackend;
    use crate::core::{Chunk, SearchResult};

    #[test]
    fn results_sort_best_first() {
        let result = |doc: &str, score: f32| {
            let chunk = Chunk::new(doc, 0, "", vec![0.0], 0, 0, 1, serde_json::json!({}), None);
            SearchResult::new(chunk, score, 0)
        };
        let mut results = vec![result("far", 0.25), result("near", 1.0), result("mid", 0.5)];
        DynamoDbVectorBackend::sort_results(&mut results);
        let ranked: Vec<(&str, f32, usize)> = results
            .iter()
            .map(|r| (r.chunk.doc_id.as_str(), r.score, r.rank))
            .collect();
        assert_eq!(
            ranked,
            vec![("near", 1.0, 0), ("mid", 0.5, 1), ("far", 0.25, 2)]
        );
    }
}

#[cfg(test)]
mod batch_tests {
    use super::{DynamoDbVectorBackend, WRITE_ATTEMPTS};
    use crate::backend::dynamodb::DynamoDbVectorConfig;
    use crate::backend::fake_http::{self, Log};
    use crate::core::Chunk;
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::{Value, json};
    use std::sync::Arc;

    /// A fake DynamoDB that processes the first `processed` writes of each
    /// batch, and has three stored chunks.
    async fn backend(processed: usize) -> Result<(DynamoDbVectorBackend, Log), DripstoneError> {
        let (endpoint, log) =
            fake_http::start_logged(Arc::new(move |_method: &str, _path: &str, body: &str| {
                let body: Value = serde_json::from_str(body).unwrap_or_default();
                if body.get("KeyConditionExpression").is_some() {
                    let key = |id: &str| json!({ "pk": { "S": "docs" }, "sk": { "S": id } });
                    return json!({ "Items": [key("a"), key("b"), key("c")] });
                }
                let writes = body.pointer("/RequestItems/chunks");
                let writes = writes.and_then(Value::as_array).cloned();
                let left: Vec<Value> = writes.into_iter().flatten().skip(processed).collect();
                if left.is_empty() {
                    json!({ "UnprocessedItems": {} })
                } else {
                    json!({ "UnprocessedItems": { "chunks": left } })
                }
            }))?;
        let config = DynamoDbVectorConfig::new("chunks", "vectors", 2)
            .with_endpoint_url(endpoint)
            .with_credentials("test-id", "test-secret", None);
        Ok((DynamoDbVectorBackend::new(config).await?, log))
    }

    fn chunks() -> Vec<Chunk> {
        let chunk = |id: &str| {
            let namespace = Some("docs".to_string());
            Chunk::new(id, 0, "", vec![1.0, 0.0], 0, 0, 1, json!({}), namespace)
        };
        vec![chunk("a"), chunk("b"), chunk("c")]
    }

    /// How many writes each batch had.
    fn batches(log: &Log) -> Vec<usize> {
        fake_http::sent(log, |_| true, "/RequestItems/chunks")
            .iter()
            .filter_map(|writes| writes.as_array().map(Vec::len))
            .collect()
    }

    #[tokio::test]
    async fn writes_that_are_left_are_sent_again() -> Result<(), DripstoneError> {
        let (backend, log) = backend(1).await?;
        backend.upsert(&chunks()).await?;
        assert_eq!(batches(&log), [3, 2, 1]);
        backend.delete_namespace("docs").await?;
        assert_eq!(batches(&log), [3, 2, 1, 3, 2, 1]);
        Ok(())
    }

    #[tokio::test]
    async fn writes_that_stay_left_are_an_error() -> Result<(), DripstoneError> {
        let (backend, log) = backend(0).await?;
        let error = backend.upsert(&chunks()).await.err();
        let error = error.map(|error| error.to_string()).unwrap_or_default();
        assert!(
            error.contains("did not process 3 of 3 writes in 8 attempts"),
            "{error}"
        );
        assert_eq!(batches(&log), vec![3; WRITE_ATTEMPTS as usize]);
        Ok(())
    }
}
