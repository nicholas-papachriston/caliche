//! Refusal of Cypher that writes, for queries that must only read.
//!
//! Backends also run such a query in a transaction that is rolled back, so
//! nothing it does is kept even when this check misses a write. The check
//! gives a clear refusal before the query reaches the server.

use super::GraphError;

/// Cypher clauses that change the graph or its schema.
const WRITE_CLAUSES: [&str; 9] = [
    "CREATE", "MERGE", "SET", "DELETE", "DETACH", "REMOVE", "FOREACH", "DROP", "LOAD",
];

/// `Err` naming the first write clause in `cypher`, outside string literals,
/// quoted names and comments. A word right after `.` or `:`, or right before
/// `:`, is a property name, label or map key, not a clause.
pub(crate) fn refuse_writes(cypher: &str) -> Result<(), GraphError> {
    match words_outside_literals(cypher).into_iter().find(|word| {
        WRITE_CLAUSES
            .iter()
            .any(|clause| clause.eq_ignore_ascii_case(word))
    }) {
        Some(word) => Err(GraphError::QueryError(format!(
            "the query operation only reads the graph; {} is a write clause. Use the typed write operations to change the graph",
            word.to_ascii_uppercase()
        ))),
        None => Ok(()),
    }
}

/// Bare words of `cypher` that can be clauses, skipping '...' and "..."
/// strings, `...` names, // line comments and /* */ block comments.
fn words_outside_literals(cypher: &str) -> Vec<&str> {
    let bytes = cypher.as_bytes();
    let mut words = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            quote @ (b'\'' | b'"' | b'`') => i = skip_quoted(bytes, i, quote),
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                i = bytes[i..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .map_or(bytes.len(), |n| i + n);
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => {
                i = cypher[i + 2..]
                    .find("*/")
                    .map_or(bytes.len(), |n| i + 2 + n + 2);
            }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let before = cypher[..start].trim_end().as_bytes().last();
                let after = cypher[i..].trim_start().as_bytes().first();
                let is_name = matches!(before, Some(b'.' | b':')) || after == Some(&b':');
                if !is_name {
                    words.push(&cypher[start..i]);
                }
            }
            _ => i += 1,
        }
    }
    words
}

/// Index just past the quoted run that opens at `start`. A backslash escapes
/// the next byte in a string, and a doubled quote stands for itself.
fn skip_quoted(bytes: &[u8], start: usize, quote: u8) -> usize {
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if quote != b'`' => i += 2,
            b if b == quote && bytes.get(i + 1) == Some(&quote) => i += 2,
            b if b == quote => return i + 1,
            _ => i += 1,
        }
    }
    bytes.len()
}

#[cfg(test)]
mod tests {
    use super::refuse_writes;
    use crate::graph::GraphError;

    fn verdict(cypher: &str) -> Result<(), String> {
        refuse_writes(cypher).map_err(|e| match e {
            GraphError::QueryError(message) => message,
            other => format!("unexpected error {other:?}"),
        })
    }

    fn refusal(clause: &str) -> Result<(), String> {
        Err(format!(
            "the query operation only reads the graph; {clause} is a write clause. Use the typed write operations to change the graph"
        ))
    }

    #[test]
    fn write_clauses_are_refused_in_any_case() {
        let got: Vec<_> = [
            "CREATE (n:Person {id: 'a'})",
            "MATCH (n) detach delete n",
            "MATCH (n) Set n.x = 1",
            "MERGE (n:Person {id: 'a'})",
            "MATCH (n) REMOVE n.x",
            "MATCH (n) WITH collect(n) AS ns FOREACH (x IN ns | SET x.y = 1)",
            "MATCH (n) CALL { WITH n DELETE n } RETURN 1",
        ]
        .iter()
        .map(|cypher| verdict(cypher))
        .collect();
        assert_eq!(
            got,
            vec![
                refusal("CREATE"),
                refusal("DETACH"),
                refusal("SET"),
                refusal("MERGE"),
                refusal("REMOVE"),
                refusal("FOREACH"),
                refusal("DELETE"),
            ]
        );
    }

    /// Write words inside strings, quoted names, comments or longer names are
    /// not clauses.
    #[test]
    fn reads_that_mention_write_words_are_allowed() {
        let got: Vec<_> = [
            "MATCH (n:Person) RETURN n",
            "MATCH (n) WHERE n.note = 'CREATE a node' RETURN n",
            "MATCH (n) WHERE n.note = \"it's a SET\" RETURN n",
            "MATCH (n) WHERE n.note = 'it\\'s DELETE' RETURN n",
            "MATCH (n) WHERE n.note = 'a ''SET'' b' RETURN n",
            "MATCH (n:`CREATE`) RETURN n",
            "MATCH (n) // DELETE later\nRETURN n",
            "MATCH (n) /* SET */ RETURN n",
            "MATCH (n) RETURN n.created_at, n.dataset, n.offset",
            "MATCH (n:Delete) WHERE n.load > 1 RETURN {set: n.set}",
        ]
        .iter()
        .map(|cypher| verdict(cypher))
        .collect();
        assert_eq!(got, vec![Ok(()); 10]);
    }
}
