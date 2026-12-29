#![cfg(any(feature = "qdrant-backend", feature = "qdrant-grpc-backend"))]

// Items without a feature gate serve both clients; the rest serves only the
// HTTP backend.
#[cfg(feature = "qdrant-backend")]
use serde_json::{Value, json};
#[cfg(feature = "qdrant-backend")]
use time::OffsetDateTime;

#[cfg(feature = "qdrant-backend")]
use crate::backend::http::HttpClient;
#[cfg(feature = "qdrant-backend")]
use crate::embedding::EmbeddingRecord;
use crate::embedding::SimilarityMetric;
use crate::errors::DripstoneError;
#[cfg(feature = "qdrant-backend")]
use crate::utils::numeric::checked_f64_to_f32;

pub const DEFAULT_COLLECTION_PREFIX: &str = "embeddings_";
#[cfg(feature = "qdrant-backend")]
pub const SCROLL_PAGE_SIZE: usize = 64;
pub const ORIGINAL_ID_KEY: &str = "__dripstone_original_id";
pub const ORIGINAL_NORM_KEY: &str = "__dripstone_vector_norm";

/// The point ID of a chunk. It is the same each time, so storing the chunk
/// again replaces its point.
pub fn point_uuid(id: &str, namespace: &str) -> String {
    let material = format!("dripstone|qdrant|{namespace}|{id}");
    uuid::Uuid::new_v5(&uuid::Uuid::NAMESPACE_URL, material.as_bytes()).to_string()
}

/// Qdrant has no Chebyshev distance, and any other distance would rank wrongly.
pub fn chebyshev_unsupported() -> DripstoneError {
    DripstoneError::configuration(
        "qdrant does not support Chebyshev distance; a collection that an earlier version \
         created for it uses Euclid, so set the backend distance and query metric to \
         Euclidean to keep it",
    )
}

/// Reject a collection whose stored distance is not the configured one,
/// because Qdrant ranks by the stored distance. The advice names the Qdrant
/// collection, because `delete_namespace` on the gRPC backend deletes the
/// points and keeps the collection with its distance.
pub fn check_stored_distance(
    collection: &str,
    stored: Option<&str>,
    configured: SimilarityMetric,
) -> Result<(), DripstoneError> {
    let expected = qdrant_distance(configured)?;
    let Some(stored) = stored else {
        return Err(DripstoneError::configuration(format!(
            "qdrant collection {collection} has no unnamed vector with a distance"
        )));
    };
    if stored == expected {
        return Ok(());
    }
    let to_keep = match stored {
        "Euclid" => "backend distance and query metric to Euclidean".to_string(),
        "Dot" => "backend distance to Dot and the query metric to DotProduct".to_string(),
        _ => format!("backend distance and query metric to {stored}"),
    };
    Err(DripstoneError::configuration(format!(
        "qdrant collection {collection} uses {stored} distance, but the backend is configured \
         for {expected}; to keep the data, set the {to_keep}; to change the distance, delete \
         the collection itself in Qdrant, which deletes every point in it, and re-ingest from the \
         source; deleting only its points or its namespace can leave the distance in place"
    )))
}

/// Reject a query metric that is not the configured distance.
pub fn check_query_metric(
    requested: SimilarityMetric,
    configured: SimilarityMetric,
) -> Result<(), DripstoneError> {
    if requested == configured {
        return Ok(());
    }
    Err(DripstoneError::configuration(format!(
        "requested metric {requested:?} differs from collection metric {configured:?}"
    )))
}

pub fn normalize_prefix(prefix: Option<String>) -> String {
    match prefix {
        Some(value) if !value.is_empty() => value,
        Some(_) | None => DEFAULT_COLLECTION_PREFIX.to_string(),
    }
}

pub fn qdrant_distance(metric: SimilarityMetric) -> Result<&'static str, DripstoneError> {
    match metric {
        SimilarityMetric::Cosine => Ok("Cosine"),
        SimilarityMetric::Dot => Ok("Dot"),
        SimilarityMetric::Euclidean => Ok("Euclid"),
        SimilarityMetric::Manhattan => Ok("Manhattan"),
        SimilarityMetric::Chebyshev => Err(chebyshev_unsupported()),
    }
}

#[cfg(feature = "qdrant-backend")]
pub fn parse_vector(value: &Value) -> Result<Vec<f32>, DripstoneError> {
    if let Some(array) = value.as_array() {
        let mut output = Vec::with_capacity(array.len());
        for item in array {
            let number = item
                .as_f64()
                .ok_or_else(|| DripstoneError::storage("vector element was not numeric"))?;
            output.push(checked_f64_to_f32(number).ok_or_else(|| {
                DripstoneError::storage("vector element exceeds finite f32 range")
            })?);
        }
        return Ok(output);
    }

    if let Some(object) = value.as_object()
        && let Some(first) = object.values().next()
    {
        return parse_vector(first);
    }

    Err(DripstoneError::storage(
        "unexpected vector structure returned by qdrant",
    ))
}

#[cfg(feature = "qdrant-backend")]
pub fn parse_timestamp_field(value: Option<&Value>) -> Result<OffsetDateTime, DripstoneError> {
    match value {
        Some(Value::String(string)) => EmbeddingRecord::parse_timestamp(string.as_str()),
        Some(other) => EmbeddingRecord::parse_timestamp(other.to_string().as_str()),
        None => Ok(OffsetDateTime::now_utc()),
    }
}

/// True when Qdrant answered with status 404. The text of another answer can
/// say "not found" too, such as a refused filter on a field without an index.
#[cfg(feature = "qdrant-backend")]
pub fn is_missing(error: &DripstoneError) -> bool {
    // `HttpClient` puts the status in front of the text of the server.
    matches!(error, DripstoneError::Storage { message, .. }
        if message.starts_with("permanent error: HTTP 404:"))
}

#[cfg(feature = "qdrant-backend")]
pub async fn count_namespace(http: &HttpClient, collection: &str) -> Result<usize, DripstoneError> {
    let response = match http
        .post_json(
            &format!("/collections/{collection}/points/count"),
            &json!({ "exact": true }),
        )
        .await
    {
        Ok(response) => {
            if response.status() == reqwest::StatusCode::NOT_FOUND {
                return Ok(0);
            }
            response
        }
        Err(e) if is_missing(&e) => return Ok(0),
        Err(e) => return Err(e),
    };
    let response = response.error_for_status().map_err(DripstoneError::from)?;
    let body: Value = response.json().await.map_err(DripstoneError::from)?;
    let status = body
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("error");
    if status != "ok" {
        return Err(DripstoneError::storage(format!(
            "qdrant count failed: {body}"
        )));
    }
    let count = body
        .get("result")
        .and_then(Value::as_object)
        .and_then(|result| result.get("count"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    usize::try_from(count)
        .map_err(|_| DripstoneError::storage("qdrant count exceeds addressable size"))
}

#[cfg(test)]
mod advice_tests {
    use super::check_stored_distance;
    use crate::embedding::SimilarityMetric;

    /// Each stored distance is advised under the names the options take.
    #[test]
    fn the_advice_names_the_settings_that_keep_the_data() {
        for (stored, configured, expected, to_keep) in [
            (
                "Cosine",
                SimilarityMetric::Dot,
                "Dot",
                "set the backend distance and query metric to Cosine",
            ),
            (
                "Dot",
                SimilarityMetric::Cosine,
                "Cosine",
                "set the backend distance to Dot and the query metric to DotProduct",
            ),
            (
                "Euclid",
                SimilarityMetric::Cosine,
                "Cosine",
                "set the backend distance and query metric to Euclidean",
            ),
            (
                "Manhattan",
                SimilarityMetric::Cosine,
                "Cosine",
                "set the backend distance and query metric to Manhattan",
            ),
        ] {
            let error = check_stored_distance("docs", Some(stored), configured)
                .err()
                .map(|error| error.to_string());
            assert_eq!(
                error,
                Some(format!(
                    "backend misconfiguration: qdrant collection docs uses {stored} distance, but \
                     the backend is configured for {expected}; to keep the data, {to_keep}; to \
                     change the distance, delete the collection itself in Qdrant, which deletes \
                     every point in it, and re-ingest from the source; deleting only its points \
                     or its namespace can leave the distance in place"
                ))
            );
        }
    }
}
