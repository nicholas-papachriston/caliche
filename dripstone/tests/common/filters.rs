//! What every backend must do with a metadata filter.
//!
//! Unit tests include this file too, so the parent module names the crate's
//! types.

use super::{Backend, Chunk, DripstoneError, Filter, SearchQuery};
use serde_json::{Value, json};

fn equal(field: &str, value: Value) -> Filter {
    Filter::Equal {
        field: field.to_string(),
        value,
    }
}

fn not_equal(field: &str, value: Value) -> Filter {
    Filter::NotEqual {
        field: field.to_string(),
        value,
    }
}

/// The documents of the best `limit` results for the query `[1, 0]`.
async fn found(
    backend: &dyn Backend,
    namespace: &str,
    limit: usize,
    filter: Filter,
) -> Result<Vec<String>, DripstoneError> {
    let query = SearchQuery::new(vec![1.0, 0.0])
        .namespace(namespace)
        .limit(limit)
        .filter(filter);
    let hits = backend.search(&query).await?;
    let ranks: Vec<usize> = hits.iter().map(|hit| hit.rank).collect();
    assert_eq!(ranks, (0..hits.len()).collect::<Vec<_>>());
    Ok(hits.into_iter().map(|hit| hit.chunk.doc_id).collect())
}

/// Store 60 documents, `c0` nearest to the query and `c59` furthest from it,
/// and search them with filters. `c0` to `c49` are in group `a`, `c50` to
/// `c56` in group `b`, and the last three have no group.
///
/// The backend holds two-dimensional vectors and compares them by cosine.
///
/// # Errors
///
/// Returns the backend's error.
///
/// # Panics
///
/// Panics when a search returns other documents than the filter selects.
pub async fn check_filters(backend: &dyn Backend, namespace: &str) -> Result<(), DripstoneError> {
    let chunks: Vec<Chunk> = (0_u8..60)
        .map(|i| {
            let angle = f32::from(i) * 0.02;
            let metadata = match i {
                0..50 => json!({ "group": "a", "ordinal": i }),
                50..57 => json!({ "group": "b", "ordinal": i }),
                _ => json!({ "ordinal": i }),
            };
            Chunk::new(
                format!("c{i}"),
                0,
                "text",
                vec![angle.cos(), angle.sin()],
                0,
                4,
                1,
                metadata,
                Some(namespace.to_string()),
            )
        })
        .collect();
    backend.upsert(&chunks).await?;

    let search = |limit, filter| found(backend, namespace, limit, filter);

    assert_eq!(
        search(3, equal("group", json!("a"))).await?,
        ["c0", "c1", "c2"]
    );
    // The 50 nearest documents do not match.
    assert_eq!(
        search(3, equal("group", json!("b"))).await?,
        ["c50", "c51", "c52"]
    );
    // A document without the field is not equal to any value.
    assert_eq!(
        search(20, not_equal("group", json!("a"))).await?,
        [
            "c50", "c51", "c52", "c53", "c54", "c55", "c56", "c57", "c58", "c59"
        ]
    );
    assert_eq!(
        search(2, not_equal("group", json!("b"))).await?,
        ["c0", "c1"]
    );
    assert_eq!(search(3, equal("group", json!("c"))).await?, [""; 0]);
    assert_eq!(
        search(
            5,
            Filter::And {
                left: Box::new(not_equal("group", json!("a"))),
                right: Box::new(Filter::LessThan {
                    field: "ordinal".to_string(),
                    value: json!(52),
                }),
            }
        )
        .await?,
        ["c50", "c51"]
    );
    assert_eq!(
        search(
            5,
            Filter::Or {
                left: Box::new(equal("ordinal", json!(59))),
                right: Box::new(equal("ordinal", json!(7))),
            }
        )
        .await?,
        ["c7", "c59"]
    );
    Ok(())
}
