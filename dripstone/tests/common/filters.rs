//! What every backend must do with a metadata filter.
//!
//! Unit tests include this file too, so the parent module names the crate's
//! types.

use super::{Backend, Chunk, DripstoneError, Filter, SearchQuery};
use serde_json::{Value, json};
use std::sync::Arc;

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
    by_tokens: bool,
) -> Result<Vec<String>, DripstoneError> {
    let mut query = SearchQuery::new(vec![1.0, 0.0])
        .namespace(namespace)
        .limit(limit)
        .filter(filter);
    if by_tokens {
        query = query.with_multi_vectors(Arc::from([Arc::from([1.0, 0.0])]));
    }
    let hits = backend.search(&query).await?;
    let ranks: Vec<usize> = hits.iter().map(|hit| hit.rank).collect();
    assert_eq!(ranks, (0..hits.len()).collect::<Vec<_>>());
    Ok(hits.into_iter().map(|hit| hit.chunk.doc_id).collect())
}

/// Store 60 documents, `c0` nearest to the query and `c59` furthest from it,
/// and search them with filters. `c0` to `c49` are in group `a`, `c50` to
/// `c56` in group `b`, and the last three have no group. The first documents
/// also have lists, a size that is not always a number, and a count.
///
/// A backend that searches by token vectors itself does the same with one token
/// for each document.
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
    check(backend, namespace, false).await?;
    if backend.capabilities().native_maxsim {
        check(backend, &format!("{namespace}-tokens"), true).await?;
    }
    Ok(())
}

async fn check(
    backend: &dyn Backend,
    namespace: &str,
    by_tokens: bool,
) -> Result<(), DripstoneError> {
    let chunks: Vec<Chunk> = (0_u8..60)
        .map(|i| {
            let angle = f32::from(i) * 0.02;
            let metadata = match i {
                0 => json!({ "group": "a", "ordinal": i, "tags": ["x", "y"], "size": 3 }),
                1 => json!({ "group": "a", "ordinal": i, "tags": ["x"], "size": "3" }),
                2 => json!({ "group": "a", "ordinal": i, "tags": "x" }),
                3 => json!({ "group": "a", "ordinal": i, "count": 1, "null": 7 }),
                4 => json!({ "group": "a", "ordinal": i, "count": 1.0 }),
                5 => json!({ "group": "a", "ordinal": i, "count": [7] }),
                6..50 => json!({ "group": "a", "ordinal": i }),
                50..57 => json!({ "group": "b", "ordinal": i }),
                _ => json!({ "ordinal": i }),
            };
            let vector = vec![angle.cos(), angle.sin()];
            let tokens = by_tokens.then(|| Arc::from([Arc::from(vector.as_slice())]));
            let mut chunk = Chunk::new(
                format!("c{i}"),
                0,
                "text",
                vector,
                0,
                4,
                1,
                metadata,
                Some(namespace.to_string()),
            );
            chunk.multi_vectors = tokens;
            chunk
        })
        .collect();
    backend.upsert(&chunks).await?;

    let search = |limit, filter| found(backend, namespace, limit, filter, by_tokens);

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
    // A list is equal to the same list only, not to one of its elements.
    assert_eq!(search(5, equal("tags", json!("x"))).await?, ["c2"]);
    assert_eq!(search(5, equal("tags", json!(["x"]))).await?, ["c1"]);
    assert_eq!(
        search(
            5,
            Filter::In {
                field: "tags".to_string(),
                values: vec![json!("x"), json!("z")],
            }
        )
        .await?,
        ["c2"]
    );
    assert_eq!(
        search(3, not_equal("tags", json!("x"))).await?,
        ["c0", "c1", "c3"]
    );
    // A size that is missing or a text is not below 5.
    let below_5 = Filter::LessThan {
        field: "size".to_string(),
        value: json!(5),
    };
    assert_eq!(search(5, below_5.clone()).await?, ["c0"]);
    assert_eq!(
        search(
            2,
            Filter::Not {
                filter: Box::new(below_5)
            }
        )
        .await?,
        ["c1", "c2"]
    );
    check_numbers(backend, namespace, by_tokens).await
}

/// `1` and `1.0` are different values that are as large as each other, and a
/// path does not go into a list.
async fn check_numbers(
    backend: &dyn Backend,
    namespace: &str,
    by_tokens: bool,
) -> Result<(), DripstoneError> {
    let above = |field: &str, value: i32| Filter::GreaterThan {
        field: field.to_string(),
        value: json!(value),
    };
    let not = |filter| Filter::Not {
        filter: Box::new(filter),
    };
    let count_is = |value| equal("count", value);
    for (limit, filter, expected) in [
        (5, count_is(json!(1)), vec!["c3"]),
        (5, count_is(json!(1.0)), vec!["c4"]),
        (4, not(count_is(json!(1))), vec!["c0", "c1", "c2", "c4"]),
        (4, not(count_is(json!(1.0))), vec!["c0", "c1", "c2", "c3"]),
        (
            4,
            not_equal("count", json!(1)),
            vec!["c0", "c1", "c2", "c4"],
        ),
        (5, above("count", 0), vec!["c3", "c4"]),
        (5, above("count.0", 1), vec![]),
        (
            6,
            not(above("count.0", 1)),
            vec!["c0", "c1", "c2", "c3", "c4", "c5"],
        ),
        (5, above("null", 1), vec!["c3"]),
    ] {
        let hits = found(backend, namespace, limit, filter.clone(), by_tokens).await?;
        assert_eq!(hits, expected, "{filter:?}");
    }
    Ok(())
}
