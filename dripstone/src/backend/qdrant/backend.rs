use super::client::{QdrantBackendOptions, QdrantEmbeddingBackend};
use super::helpers::{SCROLL_PAGE_SIZE, check_query_metric, count_namespace, is_missing};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt;

use crate::backend::chunk_envelope;
use crate::core::{Capabilities, Chunk, SearchQuery, SearchResult};
use crate::embedding::{DEFAULT_NAMESPACE, SimilarityMetric};
use crate::errors::DripstoneError;
use crate::search::filter_to_qdrant::filter_to_qdrant;
use crate::traits::Backend;
use crate::utils::numeric::checked_f64_to_f32;

impl fmt::Debug for QdrantEmbeddingBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QdrantHttpBackend")
            .field("collection_prefix", &self.collection_prefix)
            .field("vector_dimension", &self.vector_dimension)
            .finish_non_exhaustive()
    }
}

/// Qdrant HTTP backend for the new `Dripstone` API.
#[derive(Debug)]
pub struct QdrantHttpBackend {
    inner: QdrantEmbeddingBackend,
}

impl QdrantHttpBackend {
    /// Create a new Qdrant HTTP backend.
    ///
    /// # Errors
    ///
    /// Returns an error when the operation cannot be completed.
    pub async fn with_options(options: QdrantBackendOptions) -> Result<Self, DripstoneError> {
        let inner = QdrantEmbeddingBackend::new(options).await?;
        Ok(Self { inner })
    }
}

/// The raw `score` Qdrant reports for one search hit: the similarity for
/// `Cosine` and `Dot`, the distance for `Euclid`. A hit without a finite
/// numeric score is an error, because scoring it 0 would make it the best
/// `Euclid` hit. The error names only the hit's `id`.
fn point_score(point: &Value) -> Result<f32, DripstoneError> {
    let score = point.get("score").and_then(Value::as_f64).ok_or_else(|| {
        let id = point
            .get("id")
            .map_or_else(|| "<none>".to_string(), Value::to_string);
        DripstoneError::storage(format!("qdrant search hit {id} has no numeric score"))
    })?;
    checked_f64_to_f32(score)
        .ok_or_else(|| DripstoneError::storage("qdrant score exceeds finite f32 range"))
}

#[async_trait]
impl Backend for QdrantHttpBackend {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            native_hybrid: false,
            native_full_text: false,
            native_hybrid_full_text: false,
            native_filter: true,
            supports_namespaces: true,
            native_maxsim: false,
            max_dimension: None,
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
            let mut points = Vec::with_capacity(chunk_group.len());
            for chunk in chunk_group {
                let record = chunk_envelope::embedding_record_from_chunk(chunk);
                let (_, point) = self.inner.point_from_record(record)?;
                points.push(point);
            }
            self.inner.upsert_points(&namespace, points).await?;
        }

        Ok(())
    }

    async fn get(
        &self,
        id: &str,
        namespace: Option<&str>,
    ) -> Result<Option<Chunk>, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let collection = self.inner.collection_name(namespace);

        let record = if QdrantEmbeddingBackend::qdrant_id_is_native_point_key(id) {
            let path = format!("/collections/{collection}/points/{id}");
            match self.inner.http.get(path.as_str()).await {
                Ok(response) => {
                    if response.status() == reqwest::StatusCode::NOT_FOUND {
                        None
                    } else {
                        let body = self.inner.expect_ok(response).await?;
                        let result = body.get("result").ok_or_else(|| {
                            DripstoneError::storage("qdrant get response missing result")
                        })?;
                        Some(self.inner.record_from_point(namespace, result)?)
                    }
                }
                // Preserve the historical semantics where "not found" is surfaced as
                // `None`, but do not silently swallow genuine transport / server
                // failures: those still propagate as errors so the caller can
                // distinguish "missing document" from "qdrant unreachable".
                Err(e) if is_missing(&e) => None,
                Err(e) => return Err(e),
            }
        } else {
            None
        };

        let record = match record {
            Some(r) => Some(r),
            None => {
                self.inner
                    .get_record_by_original_id_scroll(&collection, namespace, id)
                    .await?
            }
        };

        let Some(record) = record else {
            return Ok(None);
        };

        Ok(Some(chunk_envelope::decode_chunk(
            &record,
            Some(namespace),
        )?))
    }

    async fn delete(&self, id: &str, namespace: Option<&str>) -> Result<(), DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let collection = self.inner.collection_name(namespace);
        let path = format!("/collections/{collection}/points/delete?wait=true");

        let Some(point_id) = self
            .inner
            .qdrant_delete_point_value(&collection, namespace, id)
            .await?
        else {
            return Ok(());
        };

        let payload = json!({
            "points": [point_id]
        });

        let response = self.inner.http.post_json(path.as_str(), &payload).await?;
        self.inner.expect_operation_finished(response).await?;
        Ok(())
    }

    async fn delete_document(
        &self,
        doc_id: &str,
        namespace: Option<&str>,
    ) -> Result<usize, DripstoneError> {
        // Search for all chunks with this doc_id and delete them
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let collection = self.inner.collection_name(namespace);
        let path = format!("/collections/{collection}/points/scroll");

        let mut request = json!({
            "limit": SCROLL_PAGE_SIZE,
            "filter": {
                "must": [{
                    "key": "metadata.doc_id",
                    "match": { "value": doc_id }
                }]
            },
            "with_payload": false,
            "with_vector": false,
        });

        let mut deleted = 0;
        loop {
            let response = match self.inner.http.post_json(path.as_str(), &request).await {
                Ok(response) => response,
                Err(e) if is_missing(&e) => break, // No collection, so no chunks
                Err(e) => return Err(e),
            };

            if response.status() == reqwest::StatusCode::NOT_FOUND {
                break;
            }

            let body = self.inner.expect_ok(response).await?;
            let result = body
                .get("result")
                .and_then(Value::as_object)
                .ok_or_else(|| DripstoneError::storage("scroll response missing result"))?;

            let empty: Vec<Value> = Vec::new();
            let points = result
                .get("points")
                .and_then(Value::as_array)
                .unwrap_or(&empty);

            if points.is_empty() {
                break;
            }

            let ids: Vec<Value> = points.iter().filter_map(|p| p.get("id").cloned()).collect();

            if !ids.is_empty() {
                let delete_path = format!("/collections/{collection}/points/delete?wait=true");
                let delete_payload = json!({ "points": ids });
                let delete_response = self
                    .inner
                    .http
                    .post_json(delete_path.as_str(), &delete_payload)
                    .await?;
                self.inner
                    .expect_operation_finished(delete_response)
                    .await?;
                deleted += ids.len();
            }

            match result.get("next_page_offset") {
                Some(offset) if !offset.is_null() => {
                    request["offset"] = offset.clone();
                }
                _ => break,
            }
        }

        Ok(deleted)
    }

    async fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, DripstoneError> {
        const MAX_OVERSAMPLE: usize = 1024;
        let namespace = query.namespace.as_deref().unwrap_or(DEFAULT_NAMESPACE);
        let metric = SimilarityMetric::from(query.metric);
        check_query_metric(metric, self.inner.distance)?;
        self.inner.check_collection_once(namespace).await?;

        let collection = self.inner.collection_name(namespace);
        let path = format!("/collections/{collection}/points/search");

        // Decide whether the filter can be pushed down to Qdrant. If not, we
        // oversample and apply `Filter::matches` client-side to preserve
        // correctness (mirrors the postgres backend behaviour so empty
        // `In([])` doesn't silently return unrelated rows, and empty
        // `NotIn([])` doesn't get turned into a hard-fail).
        let (pushdown_filter, client_filter_fallback) =
            query.filter.as_ref().map_or((None, false), |filter| {
                filter_to_qdrant(filter).map_or((None, true), |value| (Some(value), false))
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

        // Always request vectors: `record_from_point` needs them to build `Chunk`. Callers can use
        // `SearchQuery::include_vectors` only for other backends; stripping vectors here would
        // require a placeholder of the correct dimension for every hit.
        let mut search_request = json!({
            "vector": query.vector,
            "limit": fetch_limit,
            "with_payload": true,
            "with_vector": true,
        });

        if let Some(qdrant_filter) = pushdown_filter {
            search_request["filter"] = qdrant_filter;
        }

        let response = self
            .inner
            .http
            .post_json(path.as_str(), &search_request)
            .await?;
        let body = self.inner.expect_ok(response).await?;
        let result = body
            .get("result")
            .and_then(Value::as_array)
            .ok_or_else(|| DripstoneError::storage("search response missing result array"))?;

        let mut results = Vec::with_capacity(result.len());
        for point in result {
            let score = query.metric.score(point_score(point)?);

            let record = self.inner.record_from_point(namespace, point)?;
            let chunk = chunk_envelope::decode_chunk(&record, Some(namespace))?;

            if client_filter_fallback
                && let Some(ref f) = query.filter
                && !f.matches(&chunk.metadata)
            {
                continue;
            }

            results.push(SearchResult::new(chunk, score, results.len()));
            if results.len() >= query.limit {
                break;
            }
        }

        Ok(results)
    }

    async fn namespaces(&self) -> Result<Vec<String>, DripstoneError> {
        let path = "/collections";
        let response = self.inner.http.get(path).await?;
        let body = self.inner.expect_ok(response).await?;
        let result = body
            .get("result")
            .and_then(Value::as_object)
            .and_then(|o| o.get("collections"))
            .and_then(Value::as_array)
            .ok_or_else(|| DripstoneError::storage("collections response missing result"))?;

        let mut namespaces = Vec::new();
        let prefix_len = self.inner.collection_prefix.len();
        for collection in result {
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
        self.inner.delete_collection(namespace).await
    }

    async fn count(&self, namespace: Option<&str>) -> Result<usize, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        count_namespace(&self.inner.http, &self.inner.collection_name(namespace)).await
    }

    async fn list(
        &self,
        namespace: Option<&str>,
        limit: Option<usize>,
    ) -> Result<Vec<Chunk>, DripstoneError> {
        let namespace = namespace.unwrap_or(DEFAULT_NAMESPACE);
        let records = self.inner.list_namespace_embeddings(namespace).await?;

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

#[cfg(test)]
mod test_collection {
    use serde_json::{Value, json};

    /// Qdrant's answer for a collection that stores `distance`.
    pub(super) fn info(distance: &str) -> Value {
        json!({
            "status": "ok",
            "result": {
                "config": { "params": { "vectors": { "size": 2, "distance": distance } } }
            }
        })
    }
}

#[cfg(test)]
mod score_tests {
    use super::QdrantHttpBackend;
    use crate::backend::fake_http;
    use crate::backend::qdrant::QdrantBackendOptions;
    use crate::backend::qdrant::helpers::qdrant_distance;
    use crate::core::{Metric, SearchQuery};
    use crate::embedding::SimilarityMetric;
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::{Value, json};
    use std::sync::Arc;

    /// Search a fake Qdrant whose collection uses `distance` and whose search
    /// answers `hits`, and return each result's id and score.
    async fn search_scores(
        distance: SimilarityMetric,
        metric: Metric,
        hits: Value,
    ) -> Result<Result<Vec<(String, f32)>, String>, DripstoneError> {
        let name = qdrant_distance(distance)?;
        let base_url =
            fake_http::start(Arc::new(move |_method: &str, path: &str, _body: &str| {
                if path.ends_with("/points/search") {
                    json!({ "status": "ok", "result": hits.clone() })
                } else {
                    super::test_collection::info(name)
                }
            }))?;
        let mut options = QdrantBackendOptions::new(base_url, 2);
        options.distance = distance;
        let backend = QdrantHttpBackend::with_options(options).await?;
        let query = SearchQuery::new(vec![0.0, 0.0]).limit(10).metric(metric);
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

    fn hit(id: &str, score: f64) -> Value {
        json!({ "id": id, "score": score, "vector": [0.0, 0.0], "payload": {} })
    }

    #[tokio::test]
    async fn euclid_distance_maps_to_one_over_one_plus_distance() -> Result<(), DripstoneError> {
        let hits = json!([hit("near", 0.0), hit("mid", 1.0), hit("far", 3.0)]);
        let scores = search_scores(SimilarityMetric::Euclidean, Metric::Euclidean, hits).await?;
        assert_eq!(
            scores,
            Ok(vec![
                ("near".to_string(), 1.0),
                ("mid".to_string(), 0.5),
                ("far".to_string(), 0.25),
            ])
        );
        Ok(())
    }

    #[tokio::test]
    async fn manhattan_distance_maps_to_one_over_one_plus_distance() -> Result<(), DripstoneError> {
        let hits = json!([hit("near", 1.0), hit("far", 3.0)]);
        let scores = search_scores(SimilarityMetric::Manhattan, Metric::Manhattan, hits).await?;
        assert_eq!(
            scores,
            Ok(vec![("near".to_string(), 0.5), ("far".to_string(), 0.25)])
        );
        Ok(())
    }

    #[tokio::test]
    async fn cosine_similarity_is_the_score() -> Result<(), DripstoneError> {
        let hits = json!([hit("same", 1.0), hit("opposite", -1.0)]);
        let scores = search_scores(SimilarityMetric::Cosine, Metric::Cosine, hits).await?;
        assert_eq!(
            scores,
            Ok(vec![
                ("same".to_string(), 1.0),
                ("opposite".to_string(), -1.0)
            ])
        );
        Ok(())
    }

    #[tokio::test]
    async fn hit_without_a_score_is_an_error() -> Result<(), DripstoneError> {
        let hits = json!([{ "id": "a", "vector": [0.0, 0.0], "payload": {} }]);
        let scores = search_scores(SimilarityMetric::Euclidean, Metric::Euclidean, hits).await?;
        assert_eq!(
            scores,
            Err("storage error: qdrant search hit \"a\" has no numeric score".to_string())
        );
        Ok(())
    }
}

#[cfg(test)]
mod collection_distance_tests {
    use super::{QdrantBackendOptions, QdrantHttpBackend};
    use crate::backend::fake_http;
    use crate::embedding::SimilarityMetric;
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::{Value, json};
    use std::sync::Arc;

    /// Upsert into a fake Qdrant that has no collection yet, and return the
    /// `vectors` config of each request to the collection: `null` for the
    /// lookup, the created config, then `null` for the check after it.
    async fn collection_requests(distance: SimilarityMetric) -> Result<Vec<Value>, DripstoneError> {
        let (base_url, log) =
            fake_http::start_logged(Arc::new(|method: &str, path: &str, _body: &str| {
                if method == "GET" && path.starts_with("/collections/") {
                    Value::Null
                } else {
                    json!({ "status": "ok", "result": { "status": "completed" } })
                }
            }))?;
        let mut options = QdrantBackendOptions::new(base_url, 2);
        options.distance = distance;
        let backend = QdrantHttpBackend::with_options(options).await?;
        backend.upsert(&[fake_http::item_one()]).await?;
        Ok(fake_http::sent(
            &log,
            |path| path == "/collections/embeddings_default",
            "/vectors",
        ))
    }

    #[tokio::test]
    async fn a_collection_is_created_with_the_configured_distance() -> Result<(), DripstoneError> {
        for (metric, distance) in [
            (SimilarityMetric::Cosine, "Cosine"),
            (SimilarityMetric::Dot, "Dot"),
            (SimilarityMetric::Euclidean, "Euclid"),
            (SimilarityMetric::Manhattan, "Manhattan"),
        ] {
            assert_eq!(
                collection_requests(metric).await?,
                [
                    Value::Null,
                    json!({ "size": 2, "distance": distance }),
                    Value::Null
                ],
                "{metric:?}"
            );
        }
        Ok(())
    }

    #[tokio::test]
    async fn chebyshev_is_rejected_before_connecting() {
        let mut options = QdrantBackendOptions::new("http://127.0.0.1:1", 2);
        options.distance = SimilarityMetric::Chebyshev;
        let error = QdrantHttpBackend::with_options(options)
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
}

#[cfg(test)]
mod read_back_tests {
    use super::{QdrantBackendOptions, QdrantHttpBackend};
    use crate::backend::fake_http;
    use crate::backend::qdrant::helpers::ORIGINAL_ID_KEY;
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::json;
    use std::sync::Arc;

    /// The scroll names the original id the upsert stored, and an empty
    /// scroll is `None`.
    #[tokio::test]
    async fn a_read_names_the_id_the_upsert_sent() -> Result<(), DripstoneError> {
        let (base_url, log) =
            fake_http::start_logged(Arc::new(|_method: &str, path: &str, _body: &str| {
                if path.ends_with("/points/scroll") {
                    json!({ "status": "ok", "result": { "points": [] } })
                } else if path == "/collections/embeddings_default" {
                    super::test_collection::info("Cosine")
                } else {
                    json!({ "status": "ok", "result": { "status": "completed" } })
                }
            }))?;
        let backend =
            QdrantHttpBackend::with_options(QdrantBackendOptions::new(base_url, 2)).await?;
        backend.upsert(&[fake_http::item_one()]).await?;
        let read = backend.get("item-1#0", None).await?;
        let upserted = fake_http::sent(
            &log,
            |path| path.ends_with("/points"),
            &format!("/points/0/payload/{ORIGINAL_ID_KEY}"),
        );
        assert_eq!(upserted, vec![json!("item-1#0")]);
        assert_eq!(
            fake_http::sent(
                &log,
                |path| path.ends_with("/points/scroll"),
                "/filter/must/0/match/value"
            ),
            upserted
        );
        assert_eq!(read.map(|chunk| chunk.id), None);
        Ok(())
    }
}

#[cfg(test)]
mod delete_document_tests {
    use super::{QdrantBackendOptions, QdrantHttpBackend};
    use crate::backend::fake_http;
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::{Value, json};
    use std::sync::Arc;

    /// A backend on a fake Qdrant that finds one chunk of the document on the
    /// first page and answers `second_page` for the page after it.
    async fn backend(
        second_page: Value,
    ) -> Result<(QdrantHttpBackend, fake_http::Log), DripstoneError> {
        let (base_url, log) =
            fake_http::start_logged(Arc::new(move |_method: &str, path: &str, body: &str| {
                if path == "/collections/embeddings_missing/points/scroll" {
                    Value::Null
                } else if path.ends_with("/points/scroll") && body.contains("offset") {
                    second_page.clone()
                } else if path.ends_with("/points/scroll") {
                    json!({ "status": "ok", "result": {
                        "points": [{ "id": 1 }], "next_page_offset": 2
                    } })
                } else {
                    json!({ "status": "ok", "result": { "status": "completed" } })
                }
            }))?;
        let options = QdrantBackendOptions::new(base_url, 2);
        Ok((QdrantHttpBackend::with_options(options).await?, log))
    }

    fn deleted(log: &fake_http::Log) -> Vec<Value> {
        fake_http::sent(log, |path| path.ends_with("/points/delete"), "/points")
    }

    #[tokio::test]
    async fn a_page_that_cannot_be_read_is_an_error() -> Result<(), DripstoneError> {
        let (backend, log) = backend(fake_http::FORBIDDEN).await?;

        let result = backend.delete_document("notes.md", None).await;

        assert!(result.is_err(), "{result:?}");
        assert_eq!(deleted(&log), [json!([1])]);
        Ok(())
    }

    #[tokio::test]
    async fn a_refused_request_is_not_a_missing_chunk() -> Result<(), DripstoneError> {
        let refuse = |_: &str, path: &str, _: &str| {
            if path.starts_with("/collections/embeddings_") {
                fake_http::FORBIDDEN
            } else {
                json!({ "status": "ok", "result": { "collections": [] } })
            }
        };
        let options = QdrantBackendOptions::new(fake_http::start(Arc::new(refuse))?, 2);
        let backend = QdrantHttpBackend::with_options(options).await?;

        let id = "5f0c5c1e-0f4b-4c58-9d0c-4f3f0f9e7a11";
        for id in [id, "notes.md#0"] {
            assert!(backend.get(id, None).await.is_err(), "get {id}");
            assert!(backend.delete(id, None).await.is_err(), "delete {id}");
        }
        assert!(backend.count(None).await.is_err());
        assert!(backend.list(None, None).await.is_err());
        assert!(backend.delete_namespace("default").await.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn every_page_is_deleted() -> Result<(), DripstoneError> {
        let page = json!({ "status": "ok", "result": { "points": [{ "id": 2 }, { "id": 3 }] } });
        let (backend, log) = backend(page).await?;

        assert_eq!(backend.delete_document("notes.md", None).await?, 3);
        assert_eq!(deleted(&log), [json!([1]), json!([2, 3])]);
        Ok(())
    }

    #[tokio::test]
    async fn a_missing_collection_holds_no_chunks() -> Result<(), DripstoneError> {
        let (backend, _log) = backend(Value::Null).await?;

        let deleted = backend.delete_document("notes.md", Some("missing")).await?;

        assert_eq!(deleted, 0);
        Ok(())
    }
}

#[cfg(test)]
mod stored_distance_tests {
    use super::{QdrantBackendOptions, QdrantHttpBackend};
    use crate::backend::fake_http;
    use crate::core::{Metric, SearchQuery};
    use crate::embedding::SimilarityMetric;
    use crate::errors::DripstoneError;
    use crate::traits::Backend;
    use serde_json::json;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    const OLD_IS_EUCLID: &str = "backend misconfiguration: qdrant collection embeddings_old uses \
         Euclid distance, but the backend is configured for Manhattan; to keep the data, set the \
         backend distance and query metric to Euclidean; to change the distance, delete the \
         collection itself in Qdrant, which deletes every point in it, and re-ingest from the \
         source; deleting only its points or its namespace can leave the distance in place";

    /// A backend for `distance` on a fake Qdrant where the `old` namespace
    /// stores Euclid and every other one stores Manhattan.
    async fn backend(
        distance: SimilarityMetric,
    ) -> Result<(QdrantHttpBackend, fake_http::Log), DripstoneError> {
        let (base_url, log) =
            fake_http::start_logged(Arc::new(|_method: &str, path: &str, _body: &str| {
                if path.ends_with("/points/search") {
                    json!({ "status": "ok", "result": [] })
                } else if path.contains("/points") {
                    json!({ "status": "ok", "result": { "status": "completed" } })
                } else if path == "/collections/embeddings_old" {
                    super::test_collection::info("Euclid")
                } else {
                    super::test_collection::info("Manhattan")
                }
            }))?;
        let mut options = QdrantBackendOptions::new(base_url, 2);
        options.distance = distance;
        Ok((QdrantHttpBackend::with_options(options).await?, log))
    }

    fn query(metric: Metric, namespace: &str) -> SearchQuery {
        SearchQuery::new(vec![1.0, 0.0])
            .metric(metric)
            .namespace(namespace)
    }

    fn count(log: &fake_http::Log, path: &str) -> usize {
        fake_http::requests(log, |requested| requested == path).len()
    }

    #[tokio::test]
    async fn a_search_rejects_only_the_namespace_that_differs() -> Result<(), DripstoneError> {
        let (backend, log) = backend(SimilarityMetric::Manhattan).await?;
        backend.search(&query(Metric::Manhattan, "new")).await?;
        let error = backend
            .search(&query(Metric::Manhattan, "old"))
            .await
            .err()
            .map(|error| error.to_string());
        assert_eq!(error.as_deref(), Some(OLD_IS_EUCLID));
        assert_eq!(count(&log, "/collections/embeddings_new/points/search"), 1);
        assert_eq!(count(&log, "/collections/embeddings_old/points/search"), 0);
        Ok(())
    }

    #[tokio::test]
    async fn an_upsert_into_a_collection_that_differs_is_rejected() -> Result<(), DripstoneError> {
        let (backend, log) = backend(SimilarityMetric::Manhattan).await?;
        let mut chunk = fake_http::item_one();
        chunk.namespace = Some("old".to_string());
        let error = backend
            .upsert(&[chunk])
            .await
            .err()
            .map(|error| error.to_string());
        assert_eq!(error.as_deref(), Some(OLD_IS_EUCLID));
        assert_eq!(count(&log, "/collections/embeddings_old/points"), 0);
        Ok(())
    }

    /// Another client replaces a collection that passed. The upsert reads it
    /// again and fails, and that takes back the pass the search relied on.
    #[tokio::test]
    async fn a_failed_check_clears_an_earlier_pass() -> Result<(), DripstoneError> {
        let replaced = Arc::new(AtomicBool::new(false));
        let is_replaced = Arc::clone(&replaced);
        let (base_url, log) =
            fake_http::start_logged(Arc::new(move |_method: &str, path: &str, _body: &str| {
                if path.ends_with("/points/search") {
                    json!({ "status": "ok", "result": [] })
                } else if is_replaced.load(Ordering::SeqCst) {
                    super::test_collection::info("Euclid")
                } else {
                    super::test_collection::info("Manhattan")
                }
            }))?;
        let mut options = QdrantBackendOptions::new(base_url, 2);
        options.distance = SimilarityMetric::Manhattan;
        let backend = QdrantHttpBackend::with_options(options).await?;
        backend.search(&query(Metric::Manhattan, "old")).await?;
        replaced.store(true, Ordering::SeqCst);
        let mut chunk = fake_http::item_one();
        chunk.namespace = Some("old".to_string());
        let upsert = backend.upsert(&[chunk]).await.err();
        assert_eq!(
            upsert.map(|error| error.to_string()).as_deref(),
            Some(OLD_IS_EUCLID)
        );
        let search = backend.search(&query(Metric::Manhattan, "old")).await.err();
        assert_eq!(
            search.map(|error| error.to_string()).as_deref(),
            Some(OLD_IS_EUCLID)
        );
        assert_eq!(count(&log, "/collections/embeddings_old/points/search"), 1);
        Ok(())
    }

    /// Search a collection whose `vectors` config is a map with one name.
    async fn search_named(name: &str) -> Result<Option<String>, DripstoneError> {
        let vectors = json!({ name: { "size": 2, "distance": "Manhattan" } });
        let base_url =
            fake_http::start(Arc::new(move |_method: &str, path: &str, _body: &str| {
                if path.ends_with("/points/search") {
                    json!({ "status": "ok", "result": [] })
                } else {
                    json!({
                        "status": "ok",
                        "result": { "config": { "params": { "vectors": vectors.clone() } } }
                    })
                }
            }))?;
        let mut options = QdrantBackendOptions::new(base_url, 2);
        options.distance = SimilarityMetric::Manhattan;
        let backend = QdrantHttpBackend::with_options(options).await?;
        let result = backend.search(&query(Metric::Manhattan, "a")).await;
        Ok(result.err().map(|error| error.to_string()))
    }

    #[tokio::test]
    async fn a_vector_with_the_empty_name_is_the_unnamed_vector() -> Result<(), DripstoneError> {
        assert_eq!(search_named("").await?, None);
        for name in ["title", "distance"] {
            assert_eq!(
                search_named(name).await?.as_deref(),
                Some(
                    "backend misconfiguration: qdrant collection embeddings_a has no unnamed \
                     vector with a distance"
                ),
                "vector named {name}"
            );
        }
        Ok(())
    }

    /// The remedy the error names works, and a collection is read once.
    #[tokio::test]
    async fn an_old_collection_can_be_searched_as_euclidean() -> Result<(), DripstoneError> {
        let (backend, log) = backend(SimilarityMetric::Euclidean).await?;
        for _ in 0..2 {
            backend.search(&query(Metric::Euclidean, "old")).await?;
        }
        assert_eq!(count(&log, "/collections/embeddings_old"), 1);
        assert_eq!(count(&log, "/collections/embeddings_old/points/search"), 2);
        Ok(())
    }
}
