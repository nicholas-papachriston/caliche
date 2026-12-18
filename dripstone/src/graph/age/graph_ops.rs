//! [`GraphBackend`] implementation for [`super::AgeBackend`].

use super::AgeBackend;
use super::backend::CypherParams;
use crate::graph::{Edge, GraphBackend, GraphError, Neighbor, Node, Path, checked_identifier};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::HashMap;

/// `params` holding each `(name, value)`.
fn params<const N: usize>(pairs: [(&str, Value); N]) -> CypherParams {
    pairs
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect()
}

/// A Cypher property map `{key: $p_key, ...}` for `properties`, with each
/// key checked and each value added to `params` as `p_<key>`.
fn property_map(
    properties: &HashMap<String, Value>,
    params: &mut CypherParams,
) -> Result<String, GraphError> {
    let mut entries = Vec::with_capacity(properties.len());
    for (key, value) in properties {
        let key = checked_identifier("property key", key)?;
        entries.push(format!("{key}: $p_{key}"));
        params.insert(format!("p_{key}"), value.clone());
    }
    entries.sort();
    Ok(format!("{{{}}}", entries.join(", ")))
}

#[async_trait]
impl GraphBackend for AgeBackend {
    async fn add_node(&self, node: Node) -> Result<(), GraphError> {
        let label = checked_identifier("node type", &node.node_type)?;
        let mut props = node.properties;
        props.insert("id".to_string(), Value::String(node.id));
        let mut bound = CypherParams::new();
        let map = property_map(&props, &mut bound)?;
        let cypher = format!("CREATE (n:{label} {map}) RETURN n");
        self.execute_cypher_raw(&cypher, &bound, "(n agtype)")
            .await?;
        Ok(())
    }

    async fn get_node(&self, node_id: &str) -> Result<Option<Node>, GraphError> {
        let cypher = "MATCH (n {id: $id}) RETURN id(n), head(labels(n)), properties(n)";
        let result_columns = "(graph_id agtype, label agtype, props agtype)";
        let rows = self
            .execute_cypher_raw_text(cypher, &params([("id", node_id.into())]), result_columns)
            .await?;
        Ok(rows.first().and_then(|r| {
            if r.len() >= 3 {
                let props = r.get(2).and_then(|v| v.as_object())?;
                let props_map: HashMap<String, serde_json::Value> =
                    props.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                let id = props_map
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| r.get(0).map(|v| v.to_string()).unwrap_or_default());
                let node_type_str = r
                    .get(1)
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_default();
                Some(Node {
                    id,
                    node_type: node_type_str,
                    properties: props_map,
                    embedding: None,
                })
            } else {
                None
            }
        }))
    }

    async fn add_edge(&self, edge: Edge) -> Result<(), GraphError> {
        let edge_type = checked_identifier("edge type", &edge.edge_type)?;
        let mut bound = params([
            ("from_id", edge.source_id.into()),
            ("to_id", edge.target_id.into()),
        ]);
        let map = if edge.properties.is_empty() {
            String::new()
        } else {
            format!(" {}", property_map(&edge.properties, &mut bound)?)
        };
        let cypher = format!(
            "MATCH (a {{id: $from_id}}), (b {{id: $to_id}}) CREATE (a)-[r:{edge_type}{map}]->(b) RETURN r"
        );
        self.execute_cypher_raw(&cypher, &bound, "(r agtype)")
            .await?;
        Ok(())
    }

    async fn get_neighbors(
        &self,
        node_id: &str,
        edge_types: Option<&[&str]>,
    ) -> Result<Vec<Neighbor>, GraphError> {
        const RETURNED: &str = "RETURN type(r), properties(r), properties(startNode(r)), properties(endNode(r)), head(labels(endNode(r)))";
        let (cypher, bound) = match edge_types {
            None => (
                format!("MATCH (n {{id: $id}})-[r]->(m) {RETURNED}"),
                params([("id", node_id.into())]),
            ),
            Some(types) => (
                format!("MATCH (n {{id: $id}})-[r]->(m) WHERE type(r) IN $types {RETURNED}"),
                params([("id", node_id.into()), ("types", types.to_vec().into())]),
            ),
        };
        let result_columns = "(type_r agtype, props_r agtype, start_props agtype, end_props agtype, end_label agtype)";
        let rows = self
            .execute_cypher_raw_text(&cypher, &bound, result_columns)
            .await?;
        let mut neighbors = Vec::new();
        for row in rows {
            if row.len() >= 5 {
                let (type_r, props_r, start_props, end_props, end_label) =
                    (row.get(0), row.get(1), row.get(2), row.get(3), row.get(4));
                let edge_type = type_r.and_then(|v| v.as_str()).unwrap_or("").to_string();
                let props_r_map: HashMap<String, serde_json::Value> = props_r
                    .and_then(|v| v.as_object())
                    .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                    .unwrap_or_default();
                let start_props_map: HashMap<String, serde_json::Value> = start_props
                    .and_then(|v| v.as_object())
                    .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                    .unwrap_or_default();
                let end_props_map: HashMap<String, serde_json::Value> = end_props
                    .and_then(|v| v.as_object())
                    .map(|o| o.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
                    .unwrap_or_default();
                let source_id = start_props_map
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| {
                        start_props_map
                            .get("id")
                            .map(|v| v.to_string())
                            .unwrap_or_default()
                    });
                let target_id = end_props_map
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| {
                        end_props_map
                            .get("id")
                            .map(|v| v.to_string())
                            .unwrap_or_default()
                    });
                let node_id_str = target_id.clone();
                let node_type = end_label
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| "".to_string());
                let node = Node {
                    id: node_id_str,
                    node_type,
                    properties: end_props_map,
                    embedding: None,
                };
                let edge = Edge {
                    source_id,
                    target_id,
                    edge_type,
                    properties: props_r_map,
                    weight: None,
                };
                neighbors.push(Neighbor { node, edge });
            }
        }
        Ok(neighbors)
    }

    async fn find_path(
        &self,
        source_id: &str,
        target_id: &str,
        max_hops: usize,
    ) -> Result<Option<Path>, GraphError> {
        // AGE does not support shortestPath(); use variable-length path and take first result
        let cypher = format!(
            "MATCH p = (a {{id: $from_id}})-[*1..{max_hops}]->(b {{id: $to_id}}) RETURN p LIMIT 1"
        );
        let bound = params([("from_id", source_id.into()), ("to_id", target_id.into())]);
        let rows = self
            .execute_cypher_raw(&cypher, &bound, "(p agtype)")
            .await?;
        let first = rows.first().and_then(|r| r.first());
        Ok(first.and_then(Self::path_from_agtype))
    }

    async fn get_nodes_by_type(&self, node_type: &str) -> Result<Vec<Node>, GraphError> {
        let label = checked_identifier("node type", node_type)?;
        let cypher = format!("MATCH (n:{label}) RETURN id(n), head(labels(n)), properties(n)");
        let result_columns = "(graph_id agtype, label agtype, props agtype)";
        let rows = self
            .execute_cypher_raw_text(&cypher, &CypherParams::new(), result_columns)
            .await?;
        let nodes: Vec<Node> = rows
            .iter()
            .filter_map(|r| {
                if r.len() >= 3 {
                    let props = r.get(2).and_then(|v| v.as_object())?;
                    let props_map: HashMap<String, serde_json::Value> =
                        props.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                    let id = props_map
                        .get("id")
                        .and_then(|v| v.as_str())
                        .map(String::from)
                        .unwrap_or_else(|| r.get(0).map(|v| v.to_string()).unwrap_or_default());
                    let node_type_str = r
                        .get(1)
                        .and_then(|v| v.as_str())
                        .map(String::from)
                        .unwrap_or_else(|| node_type.to_string());
                    Some(Node {
                        id,
                        node_type: node_type_str,
                        properties: props_map,
                        embedding: None,
                    })
                } else {
                    None
                }
            })
            .collect();
        Ok(nodes)
    }

    async fn get_edges_by_type(&self, edge_type: &str) -> Result<Vec<Edge>, GraphError> {
        let edge_type = checked_identifier("edge type", edge_type)?;
        let cypher = format!("MATCH (a)-[r:{edge_type}]->(b) RETURN r");
        let rows = self
            .execute_cypher_raw(&cypher, &CypherParams::new(), "(r agtype)")
            .await?;
        let edges = rows
            .iter()
            .filter_map(|r| r.first().and_then(Self::parse_age_edge))
            .collect();
        Ok(edges)
    }

    async fn delete_node(&self, node_id: &str) -> Result<(), GraphError> {
        self.execute_cypher_raw(
            "MATCH (n {id: $id}) DETACH DELETE n",
            &params([("id", node_id.into())]),
            "(dummy agtype)",
        )
        .await?;
        Ok(())
    }

    async fn delete_edge(
        &self,
        source_id: &str,
        target_id: &str,
        edge_type: &str,
    ) -> Result<(), GraphError> {
        let edge_type = checked_identifier("edge type", edge_type)?;
        let cypher =
            format!("MATCH (a {{id: $from_id}})-[r:{edge_type}]->(b {{id: $to_id}}) DELETE r");
        let bound = params([("from_id", source_id.into()), ("to_id", target_id.into())]);
        self.execute_cypher_raw(&cypher, &bound, "(dummy agtype)")
            .await?;
        Ok(())
    }

    async fn count_nodes(&self) -> Result<usize, GraphError> {
        let cypher = "MATCH (n) RETURN count(n) AS c";
        let values = self.execute_cypher_scalar_text(cypher, "c").await?;
        let count = values
            .first()
            .and_then(|s| super::backend::parse_age_count_text(s))
            .unwrap_or(0) as usize;
        Ok(count)
    }

    async fn count_edges(&self) -> Result<usize, GraphError> {
        let cypher = "MATCH ()-[r]->() RETURN count(r) AS c";
        let values = self.execute_cypher_scalar_text(cypher, "c").await?;
        let count = values
            .first()
            .and_then(|s| super::backend::parse_age_count_text(s))
            .unwrap_or(0) as usize;
        Ok(count)
    }
}
