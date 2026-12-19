//! Apache AGE graph backend using sqlx (raw SQL).
//!
//! Uses the same sqlx pool as PostgresBackend for connection sharing with pgvector.
//! AGE Cypher is executed via ag_catalog.cypher() wrapped in SQL.

mod backend;
mod graph_ops;
mod parse;
mod query;
mod quoting;

pub use backend::{AgeBackend, AgeConfig};

#[cfg(test)]
mod age_query_params_tests {
    use super::AgeBackend;

    #[test]
    fn agtype_out_projection_avoids_scalar_text_cast() {
        let sql =
            AgeBackend::agtype_out_projection("(graph_id agtype, label agtype, props agtype)")
                .expect("projection");
        assert!(sql.contains("ag_catalog.agtype_out(graph_id)::text"));
        assert!(sql.contains("ag_catalog.agtype_out(props)::text"));
        assert!(!sql.contains("props::text"));
    }

    #[test]
    fn agtype_path_annotations_parse_as_alternating_array() {
        let raw = r#"[{"id": 1, "label": "Person", "properties": {"id": "person-0", "name": "Person 0"}}::vertex, {"id": 2, "label": "WORKS_AT", "start_id": 1, "end_id": 3, "properties": {}}::edge, {"id": 3, "label": "Company", "properties": {"id": "company-0"}}::vertex]::path"#;
        let val = AgeBackend::parse_agtype_cell(raw);
        let path = AgeBackend::path_from_agtype(&val).expect("path");
        assert_eq!(path.nodes.len(), 2);
        assert_eq!(path.edges.len(), 1);
        assert_eq!(path.nodes[0].id, "person-0");
        assert_eq!(path.nodes[1].node_type, "Company");
        assert_eq!(path.edges[0].edge_type, "WORKS_AT");
    }

    #[test]
    fn properties_map_from_agtype_out_is_object() {
        let raw = r#"{"id": "person-0", "name": "Person 0", "age": 25}"#;
        let val = AgeBackend::parse_agtype_cell(raw);
        assert_eq!(val["id"], "person-0");
        assert_eq!(val["age"], 25);
    }

    #[test]
    fn age_count_text_accepts_numeric_suffix() {
        assert_eq!(super::backend::parse_age_count_text("45"), Some(45));
        assert_eq!(super::backend::parse_age_count_text("\"75\""), Some(75));
        assert_eq!(
            super::backend::parse_age_count_text("45::numeric"),
            Some(45)
        );
    }
}
