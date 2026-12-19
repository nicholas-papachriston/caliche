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
    Edge, GraphBackend, GraphError, GraphValue, Node, QueryParams, QueryResult,
    QueryableGraphBackend,
};
use serde_json::json;

#[expect(
    clippy::expect_used,
    reason = "the ignored live tests need their services; a missing or failing one fails the run"
)]
fn run_id() -> String {
    format!(
        "{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    )
}

#[expect(
    clippy::panic,
    reason = "the ignored live tests need their services; a missing or failing one fails the run"
)]
fn required_env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this test"))
}

#[expect(
    clippy::expect_used,
    reason = "the ignored live tests need their services; a missing or failing one fails the run"
)]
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
#[expect(
    clippy::expect_used,
    reason = "the ignored live tests need their services; a missing or failing one fails the run"
)]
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

#[expect(
    clippy::expect_used,
    reason = "the ignored live tests need their services; a missing or failing one fails the run"
)]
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

fn refusal(what: &str) -> String {
    format!(
        "Query execution error: the query operation only reads the graph and refuses {what}. Use the typed write operations to change the graph"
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
#[expect(
    clippy::expect_used,
    reason = "the ignored live tests need their services; a missing or failing one fails the run"
)]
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
        "CALL db.labels() YIELD label RETURN label".to_owned(),
        "CALL { MATCH (n) RETURN n } IN TRANSACTIONS RETURN n".to_owned(),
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
            refusal("the write clause CREATE"),
            refusal("the write clause SET"),
            refusal("the write clause DETACH"),
            refusal("the write clause MERGE"),
            refusal("a CALL of a named procedure"),
            refusal("IN TRANSACTIONS"),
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

/// A schema-qualified name in AGE's Cypher calls a Postgres function, and a
/// session lock it takes outlives the rollback, so the read-only path refuses
/// the call and no lock is held afterwards.
#[tokio::test]
#[ignore = "requires AGE_URL; run with --ignored"]
async fn age_read_query_refuses_namespaced_functions() {
    let (backend, graph) = age_backend().await;
    let cypher = "RETURN pg_catalog.concat(pg_catalog.pg_advisory_lock(4242::pg_bigint))";
    let got = error_text(
        backend
            .execute_read_query(cypher, &QueryParams::new())
            .await,
    );
    let pool = sqlx::PgPool::connect(&required_env("AGE_URL"))
        .await
        .expect("connect to AGE");
    let locks: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND objid = 4242",
    )
    .fetch_one(&pool)
    .await
    .expect("count advisory locks");
    assert_eq!(
        (got, locks),
        (
            refusal("a call of the namespaced function pg_catalog.concat"),
            0
        )
    );
    drop_age_graph(&graph).await;
}

/// A call hidden after a carriage return in a line comment, or behind
/// vertical tabs, is refused before it reaches AGE, and no lock is taken.
#[tokio::test]
#[ignore = "requires AGE_URL; run with --ignored"]
async fn age_read_query_refuses_calls_hidden_by_line_ends_and_control_bytes() {
    let (backend, graph) = age_backend().await;
    let params = QueryParams::new();
    let mut got = Vec::new();
    for cypher in [
        "RETURN 1 AS a // note\r, pg_catalog.concat(pg_catalog.pg_advisory_lock(4243::pg_bigint)) AS b",
        "RETURN pg_catalog\u{0b}.concat(pg_catalog\u{0b}.pg_advisory_lock(4244::pg_bigint))",
    ] {
        got.push(error_text(
            backend.execute_read_query(cypher, &params).await,
        ));
    }
    let pool = sqlx::PgPool::connect(&required_env("AGE_URL"))
        .await
        .expect("connect to AGE");
    let locks: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND objid IN (4243, 4244)",
    )
    .fetch_one(&pool)
    .await
    .expect("count advisory locks");
    assert_eq!(
        (got, locks),
        (
            vec![
                refusal("a call of the namespaced function pg_catalog.concat"),
                refusal("a control or non-ASCII character outside a string or quoted name"),
            ],
            0
        )
    );
    drop_age_graph(&graph).await;
}

/// The same hidden calls are refused before they reach Neo4j.
#[tokio::test]
#[ignore = "requires NEO4J_URI and NEO4J_PASSWORD; run with --ignored"]
async fn neo4j_read_query_refuses_calls_hidden_by_line_ends_and_control_bytes() {
    let backend = neo4j_backend().await;
    let params = QueryParams::new();
    let mut got = Vec::new();
    for cypher in [
        "RETURN 1 AS a // note\r, apoc.util.md5(['a']) AS b",
        "RETURN apoc.util\u{0b}.md5(['a']) AS b",
    ] {
        got.push(error_text(
            backend.execute_read_query(cypher, &params).await,
        ));
    }
    assert_eq!(
        got,
        vec![
            refusal("a call of the namespaced function apoc.util.md5"),
            refusal("a control or non-ASCII character outside a string or quoted name"),
        ]
    );
}

/// Neo4j refuses a namespaced function outside the built-in namespaces and
/// runs a built-in one.
#[tokio::test]
#[ignore = "requires NEO4J_URI and NEO4J_PASSWORD; run with --ignored"]
async fn neo4j_read_query_refuses_namespaced_functions_and_runs_built_ins() {
    let backend = neo4j_backend().await;
    let params = QueryParams::new();
    let got = vec![
        error_text(
            backend
                .execute_read_query("RETURN apoc.util.md5(['a']) AS hash", &params)
                .await,
        ),
        error_text(
            backend
                .execute_read_query(
                    "RETURN date.truncate('day', date('2026-12-18')) AS day",
                    &params,
                )
                .await,
        ),
    ];
    assert_eq!(
        got,
        vec![
            refusal("a call of the namespaced function apoc.util.md5"),
            "query ran and returned 1 rows".to_owned(),
        ]
    );
}

/// Values and query text holding dollar-quote sequences go through both AGE
/// paths unchanged.
#[tokio::test]
#[ignore = "requires AGE_URL; run with --ignored"]
async fn age_keeps_dollar_quote_sequences_unchanged() {
    let (backend, graph) = age_backend().await;
    let text = "costs $$5, $word$ and $cypher$ $$";
    backend
        .add_node(
            Node::new("note-1".to_owned(), "Note".to_owned())
                .with_property("text".to_owned(), json!(text)),
        )
        .await
        .expect("add node");
    let node = backend
        .get_node("note-1")
        .await
        .expect("get node")
        .expect("node stored");
    assert_eq!(node.properties.get("text"), Some(&json!(text)));
    let params = QueryParams::new();
    let cypher = format!("RETURN '{text}'");
    let returned: Vec<Result<String, String>> = [
        backend.execute_read_query(&cypher, &params).await,
        backend.execute_query(&cypher, &params).await,
    ]
    .into_iter()
    .map(|result| match result {
        Ok(result) => Ok(format!("{:?}", first_cell(&result))),
        Err(error) => Err(error.to_string()),
    })
    .collect();
    let expected = format!("{:?}", Some(&GraphValue::String(text.to_owned())));
    assert_eq!(returned, vec![Ok(expected.clone()), Ok(expected)]);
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

fn invalid_name(kind: &str, name: &str) -> String {
    format!(
        "Invalid operation: {kind} {name:?} is not a valid name: use a letter or underscore, then letters, digits or underscores, at most 63 characters"
    )
}

/// Names that are not plain identifiers are refused on the typed paths, and
/// ids and values that look like Cypher are stored and matched literally.
#[expect(
    clippy::expect_used,
    reason = "the ignored live tests need their services; a missing or failing one fails the run"
)]
async fn check_typed_paths(backend: &dyn QueryableGraphBackend, prefix: &str) {
    let id = format!("{prefix}a'}}) DETACH DELETE (n) //");
    let value = "x' + 'y \" $$ $word$ \\' `z`";
    backend
        .add_node(
            Node::new(id.clone(), "Person".to_owned())
                .with_property("note".to_owned(), json!(value)),
        )
        .await
        .expect("hostile id and value are stored");
    let other = format!("{prefix}other");
    backend
        .add_node(Node::new(other.clone(), "Person".to_owned()))
        .await
        .expect("add node");

    let refused = vec![
        backend
            .add_node(Node::new(
                format!("{prefix}b"),
                "Person) DETACH DELETE (m".to_owned(),
            ))
            .await,
        backend
            .add_node(
                Node::new(format!("{prefix}c"), "Person".to_owned())
                    .with_property("x}) DETACH DELETE (n".to_owned(), json!(1)),
            )
            .await,
        backend
            .add_edge(Edge::new(
                id.clone(),
                other.clone(),
                "KNOWS]->(m) DETACH DELETE m //".to_owned(),
            ))
            .await,
        backend
            .get_nodes_by_type("Person) DETACH DELETE (n")
            .await
            .map(|_| ()),
    ];
    assert_eq!(
        refused
            .into_iter()
            .map(|r| r.map_err(|e| e.to_string()))
            .collect::<Vec<_>>(),
        vec![
            Err(invalid_name("node type", "Person) DETACH DELETE (m")),
            Err(invalid_name("property key", "x}) DETACH DELETE (n")),
            Err(invalid_name("edge type", "KNOWS]->(m) DETACH DELETE m //")),
            Err(invalid_name("node type", "Person) DETACH DELETE (n")),
        ]
    );

    let stored = backend
        .get_node(&id)
        .await
        .map(|node| node.map(|node| (node.id, node.properties.get("note").cloned())))
        .map_err(|e| e.to_string());
    assert_eq!(stored, Ok(Some((id.clone(), Some(json!(value))))));
    // An id that would match every node if it were text matches none.
    backend
        .delete_node("x' OR true //")
        .await
        .expect("delete runs");
    let neighbors = backend
        .get_neighbors(&id, Some(&["KNOWS' OR true //"]))
        .await
        .expect("neighbors");
    assert_eq!(neighbors.len(), 0);
    for kept in [&id, &other] {
        assert!(backend.get_node(kept).await.expect("get node").is_some());
    }
    backend.delete_node(&id).await.expect("clean up");
    backend.delete_node(&other).await.expect("clean up");
}

#[tokio::test]
#[ignore = "requires AGE_URL; run with --ignored"]
async fn age_typed_paths_refuse_bad_names_and_store_values_literally() {
    let (backend, graph) = age_backend().await;
    check_typed_paths(&backend, "").await;
    assert_eq!(backend.count_nodes().await.expect("count"), 0);
    drop_age_graph(&graph).await;
}

#[tokio::test]
#[ignore = "requires NEO4J_URI and NEO4J_PASSWORD; run with --ignored"]
async fn neo4j_typed_paths_refuse_bad_names_and_store_values_literally() {
    let backend = neo4j_backend().await;
    check_typed_paths(&backend, &format!("typed-{}-", run_id())).await;
}
