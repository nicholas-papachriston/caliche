//! Live checks that the read-only query path cannot change a graph and that
//! query text stays Cypher.
//!
//! AGE:   AGE_URL, e.g. postgres://caliche_graph:<password>@127.0.0.1:5455/age
//! Neo4j: NEO4J_URI and NEO4J_PASSWORD (NEO4J_USER defaults to neo4j)
//!
//! cargo test -p dripstone --features graph-age,graph-neo4j --test graph_query_safety -- --ignored
#![cfg(all(feature = "graph-age", feature = "graph-neo4j"))]

use dripstone::graph::age::{AgeBackend, AgeConfig};
use dripstone::graph::neo4j::{Neo4jBackend, Neo4jConfig};
use dripstone::graph::{
    GraphBackend, GraphError, GraphValue, Node, QueryParams, QueryResult, QueryableGraphBackend,
};
use serde_json::json;

fn run_id() -> String {
    format!(
        "{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    )
}

fn required_env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this test"))
}

async fn age_backend() -> (AgeBackend, String) {
    let graph_name = format!("query_safety_{}", run_id());
    let config = AgeConfig {
        graph_name: graph_name.clone(),
        ..AgeConfig::default()
    };
    let backend = AgeBackend::new(&required_env("AGE_URL"), config)
        .await
        .expect("connect to AGE");
    (backend, graph_name)
}

/// Drops the graph a test made, so runs leave nothing behind.
async fn drop_age_graph(graph: &str) {
    let pool = sqlx::PgPool::connect(&required_env("AGE_URL"))
        .await
        .expect("connect to AGE");
    sqlx::query("SELECT ag_catalog.drop_graph($1, true)")
        .bind(graph)
        .execute(&pool)
        .await
        .expect("drop test graph");
}

async fn neo4j_backend() -> Neo4jBackend {
    Neo4jBackend::new(Neo4jConfig {
        uri: required_env("NEO4J_URI"),
        username: std::env::var("NEO4J_USER").unwrap_or_else(|_| "neo4j".to_owned()),
        password: required_env("NEO4J_PASSWORD"),
        ..Neo4jConfig::default()
    })
    .await
    .expect("connect to Neo4j")
}

fn refusal(clause: &str) -> String {
    format!(
        "Query execution error: the query operation only reads the graph; {clause} is a write clause. Use the typed write operations to change the graph"
    )
}

fn error_text(result: Result<QueryResult, GraphError>) -> String {
    match result {
        Ok(result) => format!("query ran and returned {} rows", result.records.len()),
        Err(error) => error.to_string(),
    }
}

fn first_cell(result: &QueryResult) -> Option<&GraphValue> {
    result
        .records
        .first()
        .and_then(|record| record.fields.values().next())
}

/// Write clauses sent to the read-only path are refused and the graph keeps
/// its one node, unchanged.
async fn check_writes_refused(backend: &dyn QueryableGraphBackend, id: &str) {
    backend
        .add_node(
            Node::new(id.to_owned(), "Person".to_owned())
                .with_property("name".to_owned(), json!("Ada")),
        )
        .await
        .expect("add node");
    let params = QueryParams::new();
    let attempts = [
        format!("CREATE (n:Person {{id: '{id}-new'}}) RETURN n"),
        format!("MATCH (n {{id: '{id}'}}) SET n.name = 'Bob' RETURN n"),
        format!("MATCH (n {{id: '{id}'}}) DETACH DELETE n"),
        format!("MERGE (n:Person {{id: '{id}-merged'}}) RETURN n"),
    ];
    let mut got = Vec::new();
    for cypher in &attempts {
        got.push(error_text(
            backend.execute_read_query(cypher, &params).await,
        ));
    }
    assert_eq!(
        got,
        vec![
            refusal("CREATE"),
            refusal("SET"),
            refusal("DETACH"),
            refusal("MERGE")
        ]
    );
    let node = backend
        .get_node(id)
        .await
        .expect("get node")
        .expect("node kept");
    assert_eq!(node.properties.get("name"), Some(&json!("Ada")));
    for missing in [format!("{id}-new"), format!("{id}-merged")] {
        assert!(
            backend
                .get_node(&missing)
                .await
                .expect("get node")
                .is_none()
        );
    }
}

#[tokio::test]
#[ignore = "requires AGE_URL; run with --ignored"]
async fn age_read_query_refuses_writes_and_keeps_the_graph() {
    let (backend, graph) = age_backend().await;
    check_writes_refused(&backend, "person-1").await;
    assert_eq!(backend.count_nodes().await.expect("count"), 1);
    drop_age_graph(&graph).await;
}

#[tokio::test]
#[ignore = "requires NEO4J_URI and NEO4J_PASSWORD; run with --ignored"]
async fn neo4j_read_query_refuses_writes_and_keeps_the_graph() {
    let backend = neo4j_backend().await;
    let id = format!("query-safety-{}", run_id());
    check_writes_refused(&backend, &id).await;
    backend.delete_node(&id).await.expect("clean up");
}

/// Text that holds a dollar-quote sequence is refused on both AGE paths
/// before it reaches the server.
#[tokio::test]
#[ignore = "requires AGE_URL; run with --ignored"]
async fn age_refuses_dollar_quote_sequences_on_every_path() {
    let (backend, graph) = age_backend().await;
    let params = QueryParams::new();
    let mut got = Vec::new();
    for cypher in ["RETURN 1 $$", "RETURN 1 $tag$", "RETURN '$cypher$' AS x"] {
        got.push(error_text(
            backend.execute_read_query(cypher, &params).await,
        ));
        got.push(error_text(backend.execute_query(cypher, &params).await));
    }
    let message = |sequence: &str| {
        format!(
            "Query execution error: Cypher text must not contain the dollar-quote sequence \"{sequence}\""
        )
    };
    assert_eq!(
        got,
        vec![
            message("$$"),
            message("$$"),
            message("$tag$"),
            message("$tag$"),
            message("$cypher$"),
            message("$cypher$"),
        ]
    );
    let stored = backend
        .add_node(
            Node::new("note-1".to_owned(), "Note".to_owned())
                .with_property("text".to_owned(), json!("costs $$5")),
        )
        .await;
    assert_eq!(
        stored.map_err(|e| e.to_string()),
        Err(message("$$")),
        "the typed write path quotes the same way"
    );
    drop_age_graph(&graph).await;
}

/// Text that reads as SQL, inside a Cypher string, comes back as that string:
/// AGE parsed it as Cypher.
#[tokio::test]
#[ignore = "requires AGE_URL; run with --ignored"]
async fn age_query_text_stays_cypher() {
    let (backend, graph) = age_backend().await;
    let text = "') AS (result agtype); SELECT current_user; --";
    let result = backend
        .execute_read_query(&format!("RETURN \"{text}\""), &QueryParams::new())
        .await
        .expect("query runs");
    assert_eq!(result.records.len(), 1);
    match first_cell(&result) {
        Some(GraphValue::String(value)) => assert_eq!(value, text),
        other => panic!("expected the string back, got {other:?}"),
    }
    drop_age_graph(&graph).await;
}
