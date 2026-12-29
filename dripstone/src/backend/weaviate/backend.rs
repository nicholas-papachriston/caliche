use super::client::{WeaviateBackendOptions, WeaviateEmbeddingBackend};
use super::convert::extract_record;
use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;
use std::fmt;

use crate::backend::chunk_envelope;
use crate::core::{Capabilities, Chunk, Metric, SearchQuery, SearchResult};
use crate::embedding::{DEFAULT_NAMESPACE, EmbeddingRecord};
use crate::errors::DripstoneError;
use crate::search::filter_to_weaviate::filter_to_weaviate;
use crate::traits::Backend;
use crate::utils::numeric::{checked_f64_to_f32, usize_to_f32};

// Backend trait implementation
// =============================================================================

impl fmt::Debug for WeaviateEmbeddingBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeaviateBackend")
            .field("class_prefix", &self.class_prefix)
            .field("vector_dimension", &self.vector_dimension)
            .finish_non_exhaustive()
    }
}

/// Weaviate backend for the new `Dripstone` API.
#[derive(Debug)]
pub struct WeaviateBackend {
    inner: WeaviateEmbeddingBackend,
}

impl WeaviateBackend {
    /// Create a new Weaviate backend.
    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub async fn with_options(options: WeaviateBackendOptions) -> Result<Self, DripstoneError> {
        let inner = WeaviateEmbeddingBackend::new(options).await?;
        Ok(Self { inner })
    }
}

#[async_trait]
impl Backend for WeaviateBackend {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            native_hybrid: false,
            native_full_text: false,
            native_hybrid_full_text: false,
            native_filter: true,
            supports_namespaces: true,
            native_maxsim: false,
            max_dimension: Some(self.inner.vector_dimension),
            max_batch: Some(self.inner.batch_size),
            supports_streaming: false,
            requires_exact_filter_pass: true,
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
            self.inner.upsert_objects(&namespace, records).await?;
        }

        Ok(())
    }

    async fn get(
        &self,
        id: &str,
        namespace: Option<&str>,
    ) -> Result<Option<Chunk>, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let record = self.inner.get_object(namespace, id).await?;

        match record {
            Some(r) => Ok(Some(chunk_envelope::decode_chunk(&r, Some(namespace))?)),
            None => Ok(None),
        }
    }

    async fn delete(&self, id: &str, namespace: Option<&str>) -> Result<(), DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        self.inner.delete_object(namespace, id).await
    }

    async fn delete_document(
        &self,
        doc_id: &str,
        namespace: Option<&str>,
    ) -> Result<usize, DripstoneError> {
        // Query for all chunks with this doc_id, then delete them
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        // Metadata is stored as JSON text, and `Like` can match other documents
        // too, so each object is checked before it is deleted.
        let escaped = doc_id.replace('\\', "\\\\").replace('"', "\\\"");
        let where_filter = Some(format!(
            r#"path: ["metadata"], operator: Like, valueText: "*\"doc_id\":\"{escaped}\""#
        ));

        // Use query_class to find matching objects, then extract and delete
        let query_result = self
            .inner
            .query_class(
                namespace,
                &vec![0.0; self.inner.vector_dimension],
                10000,
                where_filter,
            )
            .await?;
        let class_name = self.inner.class_name(namespace);
        let empty_vec: Vec<Value> = Vec::new();
        let objects = query_result
            .get("data")
            .and_then(|d| d.get("Get"))
            .and_then(|g| g.get(class_name))
            .and_then(Value::as_array)
            .unwrap_or(&empty_vec);

        if objects.is_empty() {
            return Ok(0);
        }

        // Delete each object individually (Weaviate doesn't have batch delete by filter)
        let mut deleted = 0;
        for obj in objects {
            if let Ok(Some(record)) = extract_record(namespace, obj)
                && record
                    .metadata
                    .as_ref()
                    .and_then(chunk_envelope::doc_id_from_envelope)
                    == Some(doc_id)
            {
                self.inner.delete_object(namespace, &record.id).await?;
                deleted += 1;
            }
        }
        Ok(deleted)
    }

    async fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, DripstoneError> {
        const MAX_OVERSAMPLE: usize = 1024;
        // Dripstone creates every Weaviate class with cosine distance, so the
        // distances it reports are cosine distances.
        if query.metric != Metric::Cosine {
            return Err(DripstoneError::Misconfiguration(format!(
                "weaviate classes use cosine distance; requested metric {:?}",
                query.metric
            )));
        }
        let namespace = query.namespace.as_deref().unwrap_or(DEFAULT_NAMESPACE);

        let (where_filter, client_filter_fallback) =
            query.filter.as_ref().map_or((None, false), |filter| {
                filter_to_weaviate(filter).map_or((None, true), |value| (Some(value), false))
            });

        let fetch_limit = if client_filter_fallback {
            query
                .limit
                .saturating_mul(2)
                .min(MAX_OVERSAMPLE)
                .max(query.limit)
        } else {
            query.limit
        };

        let query_result = self
            .inner
            .query_class(namespace, &query.vector, fetch_limit, where_filter)
            .await?;

        // Extract records from GraphQL query result
        let class_name = self.inner.class_name(namespace);
        let empty_vec: Vec<Value> = Vec::new();
        let objects = query_result
            .get("data")
            .and_then(|d| d.get("Get"))
            .and_then(|g| g.get(class_name))
            .and_then(Value::as_array)
            .unwrap_or(&empty_vec);

        // Extract (record, optional Weaviate-returned distance/certainty) pairs
        // so the per-result score reflects Weaviate's scoring rather than a
        // rank-based placeholder. When `_additional.distance` is present we
        // derive `score = 1 - distance` (cosine), otherwise we fall back to
        // `_additional.certainty`. If neither is present we keep a monotonic
        // placeholder but flag it as non-authoritative via `new_unscored`.
        let mut records_with_score: Vec<(EmbeddingRecord, Option<f32>)> = Vec::new();
        for obj in objects {
            if let Ok(Some(record)) = extract_record(namespace, obj) {
                let additional = obj.get("_additional");
                let distance = additional
                    .and_then(|a| a.get("distance"))
                    .and_then(Value::as_f64)
                    .map(|distance| {
                        checked_f64_to_f32(distance).ok_or_else(|| {
                            DripstoneError::storage("weaviate distance exceeds finite f32 range")
                        })
                    })
                    .transpose()?;
                let certainty = additional
                    .and_then(|a| a.get("certainty"))
                    .and_then(Value::as_f64)
                    .map(|certainty| {
                        checked_f64_to_f32(certainty).ok_or_else(|| {
                            DripstoneError::storage("weaviate certainty exceeds finite f32 range")
                        })
                    })
                    .transpose()?;
                // For cosine, Weaviate reports `distance = 1 - cosine` and
                // `certainty = 1 - distance / 2`, so the cosine is `1 - distance`
                // or `2 * certainty - 1`.
                let score = distance
                    .map(|d| 1.0 - d)
                    .or_else(|| certainty.map(|c| 2.0f32.mul_add(c, -1.0)));
                records_with_score.push((record, score));
            }
        }

        let total = usize_to_f32(records_with_score.len().max(1));
        let mut results = Vec::with_capacity(records_with_score.len());
        for (i, (record, score_opt)) in records_with_score.into_iter().enumerate() {
            let chunk = chunk_envelope::decode_chunk(&record, Some(namespace))?;

            if client_filter_fallback
                && let Some(ref f) = query.filter
                && !f.matches(&chunk.metadata)
            {
                continue;
            }

            if let Some(score) = score_opt {
                results.push(SearchResult::new(chunk, score, results.len()));
            } else {
                let placeholder = 1.0 - (usize_to_f32(i) / total);
                results.push(SearchResult::new_unscored(
                    chunk,
                    placeholder,
                    results.len(),
                ));
            }

            if results.len() >= query.limit {
                break;
            }
        }

        Ok(results)
    }

    async fn namespaces(&self) -> Result<Vec<String>, DripstoneError> {
        self.inner.list_classes().await
    }

    async fn delete_namespace(&self, namespace: &str) -> Result<(), DripstoneError> {
        // One Weaviate class per namespace; drop the class (and all objects).
        let class = self.inner.class_name(namespace);
        let path = format!("/v1/schema/{class}");
        let response = self.inner.http.delete(path.as_str()).await?;
        let status = response.status();
        if !status.is_success() && status != reqwest::StatusCode::NOT_FOUND {
            let body = response.text().await.unwrap_or_default();
            return Err(DripstoneError::storage(format!(
                "weaviate delete namespace failed: status {status} body {body}"
            )));
        }
        Ok(())
    }

    async fn count(&self, namespace: Option<&str>) -> Result<usize, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        self.inner.count_class(namespace).await
    }

    async fn list(
        &self,
        namespace: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<Chunk>, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let records = self.inner.list_class_objects(namespace).await?;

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
mod score_tests {
    use super::WeaviateBackend;
    use crate::backend::fake_http;
    use crate::backend::weaviate::WeaviateBackendOptions;
    use crate::core::{Metric, SearchQuery};
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::{Value, json};
    use std::sync::Arc;

    /// The class a GraphQL `Get` query asks for.
    fn queried_class(body: &str) -> String {
        let query = serde_json::from_str::<Value>(body)
            .ok()
            .and_then(|body| {
                body.get("query")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_default();
        query
            .split_once("Get {")
            .map(|(_, rest)| {
                rest.trim_start()
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Search a fake Weaviate whose `nearVector` query answers `objects`, and
    /// return each result's id and score.
    async fn search_scores(
        metric: Metric,
        objects: Value,
    ) -> Result<Result<Vec<(String, f32)>, String>, DripstoneError> {
        let base_url = fake_http::start(Arc::new(move |_method: &str, path: &str, body: &str| {
            if path == "/v1/graphql" {
                let mut get = serde_json::Map::new();
                get.insert(queried_class(body), objects.clone());
                json!({ "data": { "Get": get } })
            } else {
                json!({})
            }
        }))?;
        let backend =
            WeaviateBackend::with_options(WeaviateBackendOptions::new(base_url, 2)).await?;
        let query = SearchQuery::new(vec![1.0, 0.0]).limit(10).metric(metric);
        Ok(backend
            .search(&query)
            .await
            .map(|results| {
                results
                    .into_iter()
                    .map(|result| (result.chunk.id, result.score))
                    .collect()
            })
            .map_err(|error| error.to_string()))
    }

    fn object(id: &str, additional: Value) -> Value {
        let mut additional = additional;
        additional["vector"] = json!([0.0, 0.0]);
        json!({ "record_id": id, "metadata": "{}", "_additional": additional })
    }

    #[tokio::test]
    async fn cosine_score_is_one_minus_the_reported_distance() -> Result<(), DripstoneError> {
        let objects = json!([
            object("same#0", json!({ "distance": 0.0 })),
            object("mid#0", json!({ "distance": 0.5 })),
            object("away#0", json!({ "distance": 1.5 })),
        ]);
        assert_eq!(
            search_scores(Metric::Cosine, objects).await?,
            Ok(vec![
                ("same#0".to_string(), 1.0),
                ("mid#0".to_string(), 0.5),
                ("away#0".to_string(), -0.5),
            ])
        );
        Ok(())
    }

    #[tokio::test]
    async fn certainty_maps_to_the_cosine() -> Result<(), DripstoneError> {
        let objects = json!([
            object("same#0", json!({ "certainty": 1.0 })),
            object("mid#0", json!({ "certainty": 0.75 })),
            object("away#0", json!({ "certainty": 0.25 })),
        ]);
        assert_eq!(
            search_scores(Metric::Cosine, objects).await?,
            Ok(vec![
                ("same#0".to_string(), 1.0),
                ("mid#0".to_string(), 0.5),
                ("away#0".to_string(), -0.5),
            ])
        );
        Ok(())
    }

    /// `Like` takes `*` in the document ID as any text.
    #[tokio::test]
    async fn delete_document_leaves_other_documents() -> Result<(), DripstoneError> {
        let stored = |id: &str, doc_id: &str| {
            let mut object = object(id, json!({}));
            object["metadata"] = json!(json!({ "doc_id": doc_id }).to_string());
            object
        };
        let objects = json!([stored("a*#0", "a*"), stored("ab#0", "ab")]);
        let base_url = fake_http::start(Arc::new(move |_method: &str, path: &str, body: &str| {
            if path == "/v1/graphql" {
                let mut get = serde_json::Map::new();
                get.insert(queried_class(body), objects.clone());
                json!({ "data": { "Get": get } })
            } else {
                json!({})
            }
        }))?;
        let backend =
            WeaviateBackend::with_options(WeaviateBackendOptions::new(base_url, 2)).await?;
        assert_eq!(backend.delete_document("a*", None).await?, 1);
        Ok(())
    }

    #[tokio::test]
    async fn non_cosine_search_is_rejected() -> Result<(), DripstoneError> {
        for metric in [Metric::Euclidean, Metric::DotProduct, Metric::Manhattan] {
            assert_eq!(
                search_scores(metric, json!([])).await?,
                Err(format!(
                    "backend misconfiguration: weaviate classes use cosine distance; requested metric {metric:?}"
                ))
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod read_back_tests {
    use super::{WeaviateBackend, WeaviateBackendOptions};
    use crate::backend::fake_http;
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::{Value, json};
    use std::sync::Arc;

    /// The version 5 UUID of `default:item-1#0` in the DNS namespace. Stored
    /// objects are found by it, so it must not change.
    const ITEM_ONE_UUID: &str = "ea6b0e4a-2c03-5695-ac3d-11e23d8153e8";

    /// The object get names the UUID the batch upsert sent, and a missing
    /// object is `None`.
    #[tokio::test]
    async fn a_read_names_the_id_the_upsert_sent() -> Result<(), DripstoneError> {
        let (base_url, log) =
            fake_http::start_logged(Arc::new(|_method: &str, path: &str, _body: &str| {
                if path.starts_with("/v1/objects/") {
                    Value::Null
                } else {
                    json!({})
                }
            }))?;
        let backend =
            WeaviateBackend::with_options(WeaviateBackendOptions::new(base_url, 2)).await?;
        backend.upsert(&[fake_http::item_one()]).await?;
        let read = backend.get("item-1#0", None).await?;
        assert_eq!(
            fake_http::sent(&log, |path| path == "/v1/batch/objects", "/objects/0/id"),
            vec![json!(ITEM_ONE_UUID)]
        );
        let read_uuids: Vec<String> =
            fake_http::requests(&log, |path| path.starts_with("/v1/objects/"))
                .iter()
                .filter_map(|request| {
                    let path = request.path.split('?').next()?;
                    path.rsplit('/').next().map(str::to_string)
                })
                .collect();
        assert_eq!(read_uuids, vec![ITEM_ONE_UUID]);
        assert_eq!(read.map(|chunk| chunk.id), None);
        Ok(())
    }
}
