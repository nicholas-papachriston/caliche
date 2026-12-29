//! Exact post-filtering for ANN search candidates after native index filtering.
//!
//! An index may use a native filter only to narrow the search: SPFresh picks
//! whole clusters. So each candidate's namespace and metadata are checked here.

use serde_json::Value;

use crate::search::Filter;

/// Context for exact post-filtering of ANN candidates.
#[derive(Debug, Clone, Copy)]
pub struct SearchPostFilter<'a> {
    pub query_namespace: Option<&'a str>,
    pub filter: Option<&'a Filter>,
}

impl SearchPostFilter<'_> {
    /// Returns whether `candidate_namespace` / `metadata` survive exact post-filtering.
    #[must_use]
    pub fn passes(&self, candidate_namespace: Option<&str>, metadata: &Value) -> bool {
        self.query_namespace
            .is_none_or(|namespace| candidate_namespace.unwrap_or("default") == namespace)
            && self.filter.is_none_or(|filter| filter.matches(metadata))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::SearchPostFilter;
    use crate::search::Filter;

    #[test]
    fn a_candidate_needs_the_namespace_and_the_filter() {
        let docs = Filter::Equal {
            field: "domain".to_string(),
            value: json!("docs"),
        };
        for (query_namespace, filter, candidate, domain, expected) in [
            (None, None, Some("other"), "code", true),
            (Some("forge"), None, Some("forge"), "code", true),
            (Some("forge"), None, Some("other"), "code", false),
            (Some("forge"), None, None, "code", false),
            (Some("default"), None, None, "code", true),
            (Some("forge"), Some(&docs), Some("forge"), "docs", true),
            (Some("forge"), Some(&docs), Some("forge"), "code", false),
            (Some("forge"), Some(&docs), Some("other"), "docs", false),
        ] {
            let post_filter = SearchPostFilter {
                query_namespace,
                filter,
            };
            assert_eq!(
                post_filter.passes(candidate, &json!({ "domain": domain })),
                expected,
                "{query_namespace:?} {candidate:?} {domain}"
            );
        }
    }
}
