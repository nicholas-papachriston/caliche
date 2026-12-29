//! Convert dripstone Filter DSL to Qdrant filter JSON format.
//!
//! Qdrant stores chunk metadata at `metadata.original_metadata` in the payload.
//! Filter fields map to keys under that path (e.g. "category" -> "`metadata.original_metadata.category`").

use crate::search::Filter;
use serde_json::{Value, json};

const METADATA_PREFIX: &str = "metadata.original_metadata.";

/// Convert a dripstone Filter to a Qdrant filter that narrows a search.
///
/// The Qdrant filter selects every chunk that `filter` matches, and can select
/// others: Qdrant matches a list when one of its elements matches. Check each
/// hit with [`crate::search::Filter::matches`].
///
/// Returns `None` when Qdrant cannot narrow the search. Negations are never
/// converted, because they would leave out lists that `filter` matches.
#[must_use]
pub fn filter_to_qdrant(filter: &Filter) -> Option<Value> {
    match filter {
        Filter::Equal { field, value } => {
            is_matchable(value).then(|| condition(field, "match", &json!({ "value": value })))?
        }
        Filter::In { field, values } => {
            let same_type = !values.is_empty()
                && (values.iter().all(Value::is_string) || values.iter().all(Value::is_i64));
            same_type.then(|| condition(field, "match", &json!({ "any": values })))?
        }
        Filter::GreaterThan { field, value } => range(field, "gt", value),
        Filter::LessThan { field, value } => range(field, "lt", value),
        Filter::GreaterThanOrEqual { field, value } => range(field, "gte", value),
        Filter::LessThanOrEqual { field, value } => range(field, "lte", value),
        Filter::And { left, right } => match (filter_to_qdrant(left), filter_to_qdrant(right)) {
            (Some(left), Some(right)) => Some(json!({ "must": [left, right] })),
            (one, other) => one.or(other),
        },
        Filter::Or { left, right } => Some(json!({
            "should": [filter_to_qdrant(left)?, filter_to_qdrant(right)?]
        })),
        Filter::NotEqual { .. } | Filter::NotIn { .. } | Filter::Not { .. } => None,
    }
}

/// Whether Qdrant can compare a field with `value`.
fn is_matchable(value: &Value) -> bool {
    value.is_string() || value.is_boolean() || value.is_i64()
}

fn range(field: &str, bound: &str, value: &Value) -> Option<Value> {
    let number = value.as_number()?.as_f64()?;
    condition(field, "range", &json!({ bound: number }))
}

/// `None` for a field name that a Qdrant path would have to quote.
fn condition(field: &str, kind: &str, test: &Value) -> Option<Value> {
    let is_plain = field.split('.').all(|part| {
        !part.is_empty()
            && part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
    });
    is_plain
        .then(|| json!({ "must": [{ "key": format!("{METADATA_PREFIX}{field}"), kind: test }] }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn equal(field: &str, value: Value) -> Filter {
        Filter::Equal {
            field: field.to_string(),
            value,
        }
    }

    fn key(field: &str) -> String {
        format!("metadata.original_metadata.{field}")
    }

    #[test]
    fn conditions_that_qdrant_can_test_are_converted() {
        let price =
            |bound: &str| json!({ "must": [{ "key": key("price"), "range": { bound: 100.0 } }] });
        let (field, value) = (|| "price".to_string(), json!(100));
        for (filter, expected) in [
            (
                equal("user.name", json!("A")),
                json!({ "must": [{ "key": key("user.name"), "match": { "value": "A" } }] }),
            ),
            (
                Filter::In {
                    field: "category".to_string(),
                    values: vec![json!("A"), json!("B")],
                },
                json!({ "must": [{ "key": key("category"), "match": { "any": ["A", "B"] } }] }),
            ),
            (
                Filter::GreaterThan {
                    field: field(),
                    value: value.clone(),
                },
                price("gt"),
            ),
            (
                Filter::LessThan {
                    field: field(),
                    value: value.clone(),
                },
                price("lt"),
            ),
            (
                Filter::GreaterThanOrEqual {
                    field: field(),
                    value: value.clone(),
                },
                price("gte"),
            ),
            (
                Filter::LessThanOrEqual {
                    field: field(),
                    value,
                },
                price("lte"),
            ),
        ] {
            assert_eq!(filter_to_qdrant(&filter), Some(expected), "{filter:?}");
        }
    }

    #[test]
    fn what_qdrant_would_test_differently_is_left_out() {
        for filter in [
            equal("tags", json!(["a"])),
            equal("price", json!(1.5)),
            equal("gone", Value::Null),
            equal("two words", json!("a")),
            equal("a..b", json!("a")),
            Filter::In {
                field: "a".to_string(),
                values: vec![],
            },
            Filter::In {
                field: "a".to_string(),
                values: vec![json!("a"), json!(1)],
            },
            Filter::NotEqual {
                field: "a".to_string(),
                value: json!("a"),
            },
            Filter::NotIn {
                field: "a".to_string(),
                values: vec![json!("a")],
            },
            Filter::Not {
                filter: Box::new(equal("a", json!("a"))),
            },
        ] {
            assert_eq!(filter_to_qdrant(&filter), None, "{filter:?}");
        }
    }

    #[test]
    fn both_needs_one_side_and_either_needs_two() {
        let known = || Box::new(equal("a", json!("x")));
        let unknown = || Box::new(equal("b", json!(["y"])));
        let a = json!({ "must": [{ "key": key("a"), "match": { "value": "x" } }] });

        assert_eq!(
            filter_to_qdrant(&Filter::And {
                left: unknown(),
                right: known()
            }),
            Some(a.clone())
        );
        assert_eq!(
            filter_to_qdrant(&Filter::And {
                left: known(),
                right: known()
            }),
            Some(json!({ "must": [a, a] }))
        );
        assert_eq!(
            filter_to_qdrant(&Filter::Or {
                left: known(),
                right: known()
            }),
            Some(json!({ "should": [a, a] }))
        );
        assert_eq!(
            filter_to_qdrant(&Filter::Or {
                left: known(),
                right: unknown()
            }),
            None
        );
    }
}
