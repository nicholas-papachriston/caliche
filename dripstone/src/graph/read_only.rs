//! Refusal of Cypher that writes, for queries that must only read.
//!
//! Backends also run such a query in a transaction that is rolled back, so
//! nothing it does is kept even when this check misses a write. The check
//! gives a clear refusal before the query reaches the server, and it refuses
//! what a rollback cannot undo: a named procedure (which may open its own
//! transaction) and `IN TRANSACTIONS` (which commits as it goes).

use super::GraphError;

/// Cypher clauses that change the graph or its schema.
const WRITE_CLAUSES: [&str; 9] = [
    "CREATE", "MERGE", "SET", "DELETE", "DETACH", "REMOVE", "FOREACH", "DROP", "LOAD",
];

/// `Err` naming the first thing in `cypher` a read-only query may not hold:
/// a write clause, a `CALL` of a named procedure (a `CALL { }` subquery is
/// fine), or `IN TRANSACTIONS`. Words inside strings, quoted names and
/// comments do not count, nor does a word right after `.` or `:`, or right
/// before `:`, which is a property name, label or map key.
pub(crate) fn refuse_writes(cypher: &str) -> Result<(), GraphError> {
    let words = words_outside_literals(cypher);
    let refused = words.iter().enumerate().find_map(|(index, word)| {
        let is = |name: &str| word.text.eq_ignore_ascii_case(name);
        let after_in = index
            .checked_sub(1)
            .and_then(|before| words.get(before))
            .is_some_and(|before| before.text.eq_ignore_ascii_case("IN"));
        if WRITE_CLAUSES.iter().any(|clause| is(clause)) {
            Some(format!(
                "the write clause {}",
                word.text.to_ascii_uppercase()
            ))
        } else if is("CALL") && word.next != Some(b'{') {
            Some("a CALL of a named procedure".to_owned())
        } else if is("TRANSACTIONS") && after_in {
            Some("IN TRANSACTIONS".to_owned())
        } else {
            None
        }
    });
    match refused {
        Some(what) => Err(GraphError::QueryError(format!(
            "the query operation only reads the graph and refuses {what}. Use the typed write operations to change the graph"
        ))),
        None => Ok(()),
    }
}

/// A bare word and the first byte after it that is not white space.
struct Word<'a> {
    text: &'a str,
    next: Option<u8>,
}

/// Bare words of `cypher` that can be clauses, skipping '...' and "..."
/// strings, `...` names, // line comments and /* */ block comments.
fn words_outside_literals(cypher: &str) -> Vec<Word<'_>> {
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
                let next = cypher[i..].trim_start().as_bytes().first().copied();
                let is_name = matches!(before, Some(b'.' | b':')) || next == Some(b':');
                if !is_name {
                    words.push(Word {
                        text: &cypher[start..i],
                        next,
                    });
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

    fn refusal(what: &str) -> Result<(), String> {
        Err(format!(
            "the query operation only reads the graph and refuses {what}. Use the typed write operations to change the graph"
        ))
    }

    fn clause(name: &str) -> Result<(), String> {
        refusal(&format!("the write clause {name}"))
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
                clause("CREATE"),
                clause("DETACH"),
                clause("SET"),
                clause("MERGE"),
                clause("REMOVE"),
                clause("FOREACH"),
                clause("DELETE"),
            ]
        );
    }

    /// A rollback cannot undo a named procedure or `IN TRANSACTIONS`, so both
    /// are refused; a `CALL { }` subquery that only reads is not.
    #[test]
    fn procedures_and_in_transactions_are_refused() {
        let got: Vec<_> = [
            "CALL db.labels()",
            "MATCH (n) call  apoc.periodic.iterate('a', 'b', {}) YIELD batches RETURN batches",
            "CALL { MATCH (n) RETURN n } IN TRANSACTIONS OF 10 ROWS",
            "CALL { MATCH (n) RETURN n } in\ntransactions",
            "MATCH (n) CALL { WITH n MATCH (n)-->(m) RETURN m } RETURN m",
        ]
        .iter()
        .map(|cypher| verdict(cypher))
        .collect();
        let procedure = refusal("a CALL of a named procedure");
        assert_eq!(
            got,
            vec![
                procedure.clone(),
                procedure,
                refusal("IN TRANSACTIONS"),
                refusal("IN TRANSACTIONS"),
                Ok(()),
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
            "MATCH (n) WHERE n.state IN ['CALL'] RETURN n.call, n.transactions",
        ]
        .iter()
        .map(|cypher| verdict(cypher))
        .collect();
        assert_eq!(got, vec![Ok(()); 11]);
    }
}
