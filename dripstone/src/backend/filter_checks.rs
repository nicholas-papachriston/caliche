//! The filter checks of `tests/metadata_filters.rs`, for backends that need a
//! fake server.

use crate::search::Filter;
use crate::{Backend, Chunk, DripstoneError, SearchQuery};
use serde_json::Value;
use std::sync::Mutex;

#[path = "../../tests/common/filters.rs"]
mod shared;

pub(super) use shared::check_filters;

/// The vectors a fake service holds.
#[derive(Debug, Default)]
pub(crate) struct Vectors(Mutex<Vec<StoredVector>>);

#[derive(Clone, Debug)]
pub(crate) struct StoredVector {
    pub(crate) id: Value,
    pub(crate) values: Value,
    pub(crate) metadata: Value,
}

impl Vectors {
    pub(crate) fn add(&self, id: &Value, values: &Value, metadata: &Value) {
        if let Ok(mut vectors) = self.0.lock() {
            vectors.push(StoredVector {
                id: id.clone(),
                values: values.clone(),
                metadata: metadata.clone(),
            });
        }
    }

    /// The `limit` vectors with the highest dot product with `query`, best
    /// first, of those that `keep` accepts, and the dot product of each.
    pub(crate) fn nearest(
        &self,
        query: &Value,
        limit: &Value,
        keep: impl Fn(&Value) -> bool,
    ) -> Vec<(f64, StoredVector)> {
        let numbers = |values: &Value| -> Vec<f64> {
            let values = values.as_array().map(Vec::as_slice).unwrap_or_default();
            values.iter().filter_map(Value::as_f64).collect()
        };
        let query = numbers(query);
        let mut hits: Vec<(f64, StoredVector)> = self
            .0
            .lock()
            .map(|vectors| vectors.clone())
            .unwrap_or_default()
            .into_iter()
            .filter(|vector| keep(&vector.metadata))
            .map(|vector| {
                let values = numbers(&vector.values);
                (query.iter().zip(&values).map(|(a, b)| a * b).sum(), vector)
            })
            .collect();
        hits.sort_by(|a, b| b.0.total_cmp(&a.0));
        hits.truncate(
            limit
                .as_u64()
                .and_then(|limit| usize::try_from(limit).ok())
                .unwrap_or(0),
        );
        hits
    }
}

/// The elements of the array at `pointer`, or none.
pub(crate) fn elements<'a>(body: &'a Value, pointer: &str) -> &'a [Value] {
    body.pointer(pointer)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default()
}
