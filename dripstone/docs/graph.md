# Dripstone Graph Backends

Dripstone provides graph backends for nodes, edges, schema inspection, neighbor queries, path search, and raw Cypher execution.

## Apache AGE

Apache AGE is a PostgreSQL extension that adds Cypher support.

```rust
use std::sync::Arc;
use dripstone::graph::age::{AgeBackend, AgeConfig};
use dripstone::graph::QueryableGraphBackend;

let config = AgeConfig {
    graph_name: "my_graph".to_string(),
    schema_cache_ttl_secs: 300,
    auto_create_graph: true,
};

let backend: Arc<dyn QueryableGraphBackend> = Arc::new(
    AgeBackend::new("postgres://caliche_graph:age_app@127.0.0.1:5455/age", config).await?
);
```

Requires `graph-age` and `sqlx`.

## Neo4j

```rust
use std::sync::Arc;
use dripstone::graph::neo4j::{Neo4jBackend, Neo4jConfig};
use dripstone::graph::QueryableGraphBackend;

let config = Neo4jConfig {
    uri: "bolt://127.0.0.1:7687".to_string(),
    username: "neo4j".to_string(),
    password: "password".to_string(),
    database: None,
    max_connections: 8,
    schema_cache_ttl_secs: 300,
};

let backend: Arc<dyn QueryableGraphBackend> = Arc::new(
    Neo4jBackend::new(config).await?
);
```

Requires `graph-neo4j` and the Neo4j Rust driver.

## Operations

Both backends support:

- `add_node`
- `add_edge`
- `get_node`
- `get_neighbors`
- `get_nodes_by_type`
- `get_edges_by_type`
- `find_path`
- `execute_query`
- `execute_read_query`: refuses write clauses, `CALL` of a named procedure,
  `IN TRANSACTIONS`, and calls of namespaced functions other than the
  built-in temporal, spatial and vector ones (`date.*`, `datetime.*`,
  `localdatetime.*`, `localtime.*`, `time.*`, `duration.*`, `point.*`,
  `vector.similarity.*`). It rolls back whatever the query did, so it cannot
  change the graph. Use it for query text you do not control, such as text a
  model writes.
- `get_schema`
- `count_nodes`
- `count_edges`
- bulk delete

Query results include node and edge properties.

Node types, edge types and property keys go into the Cypher text, so each
must be a plain name: a letter or underscore, then letters, digits or
underscores, at most 63 characters. Any other name is refused with
`GraphError::InvalidOperation`; turn free text into such a name before
storing it. Ids and property values are always sent as query parameters and
stored exactly as given.

## Local Services

Start Apache AGE and Neo4j from the example Compose file:

```bash
docker compose -f docker-compose.example.yml --profile graph up -d
```

Common environment variables:

```bash
AGE_URL=postgres://caliche_graph:age_app@127.0.0.1:5455/age
NEO4J_URI=bolt://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
```

`caliche_graph` is not a superuser. Never put the `postgres` superuser in
`AGE_URL`: a query runs with the rights of the role that connects. The `age-db`
service creates `caliche_graph` with `scripts/age-app-role.sh` when it
creates a new data directory.

If your `AGE_URL` still names `postgres`, switch it to `caliche_graph` now.
For a data directory made before the role existed, first run the script once
and name each graph the application uses; it is safe to run again:

```bash
docker compose -f docker-compose.example.yml exec age-db \
  bash /docker-entrypoint-initdb.d/10-age-app-role.sh <graph>...
```

Cypher text is sent inside an SQL dollar-quoted string under a random
128-bit tag drawn for each call, and drawn again if the text contains it, so
any text, `$$` and `$name$` included, stays Cypher and is stored unchanged.

Run the comparison example:

```bash
cargo run -p dripstone --example graph_age_neo4j_example --features "graph-age,graph-neo4j"
```
