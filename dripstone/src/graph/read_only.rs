//! Refusal of Cypher that writes, for queries that must only read.
//!
//! Backends also run such a query in a transaction that is rolled back, so
//! nothing it does is kept even when this check misses a write. The check
//! gives a clear refusal before the query reaches the server, and it refuses
//! what a rollback cannot undo: a named procedure (which may open its own
//! transaction), `IN TRANSACTIONS` (which commits as it goes), and a call of
//! a namespaced function, which can reach server functions outside Cypher
//! (Postgres functions on AGE, plugin functions on Neo4j).

use super::GraphError;

/// Cypher clauses that change the graph or its schema.
const WRITE_CLAUSES: [&str; 9] = [
    "CREATE", "MERGE", "SET", "DELETE", "DETACH", "REMOVE", "FOREACH", "DROP", "LOAD",
];

/// Namespaces of the built-in Neo4j functions a read may call: temporal,
/// spatial and vector functions. AGE's own functions have no namespace.
const BUILT_IN_NAMESPACES: [&str; 8] = [
    "date",
    "datetime",
    "localdatetime",
    "localtime",
    "time",
    "duration",
    "point",
    "vector.similarity",
];

/// `Err` naming the first thing in `cypher` a read-only query may not hold:
/// a write clause, a `CALL` of a named procedure (a `CALL { }` subquery is
/// fine), `IN TRANSACTIONS`, or a call of a namespaced function outside
/// [`BUILT_IN_NAMESPACES`]. Strings and comments do not count. A word right
/// after `.` or `:`, or right before `:`, is a property name, label or map
/// key, not a clause. A namespace is found across white space, comments and
/// backtick-quoted parts.
pub(crate) fn refuse_writes(cypher: &str) -> Result<(), GraphError> {
    let tokens = tokens(cypher);
    let refused = (0..tokens.len())
        .find_map(|index| refused_clause(&tokens, index))
        .or_else(|| (0..tokens.len()).find_map(|index| refused_function(&tokens, index)));
    match refused {
        Some(what) => Err(GraphError::QueryError(format!(
            "the query operation only reads the graph and refuses {what}. Use the typed write operations to change the graph"
        ))),
        None => Ok(()),
    }
}

/// A piece of Cypher text, with white space and comments left out.
#[derive(Debug, PartialEq, Eq)]
enum Token<'a> {
    /// A bare word.
    Word(&'a str),
    /// A backtick-quoted name, without its backticks.
    Quoted(String),
    /// A string or number.
    Literal,
    /// Any other single byte.
    Punct(u8),
}

impl Token<'_> {
    fn is_punct(&self, byte: u8) -> bool {
        *self == Token::Punct(byte)
    }

    /// The name of a word or quoted name.
    fn name(&self) -> Option<&str> {
        match self {
            Token::Word(text) => Some(*text),
            Token::Quoted(text) => Some(text.as_str()),
            Token::Literal | Token::Punct(_) => None,
        }
    }
}

/// What the bare word at `index` refuses, if it is a clause.
fn refused_clause(tokens: &[Token<'_>], index: usize) -> Option<String> {
    let Token::Word(word) = tokens[index] else {
        return None;
    };
    let before = index.checked_sub(1).and_then(|before| tokens.get(before));
    let next = tokens.get(index + 1);
    let is_name = before.is_some_and(|t| t.is_punct(b'.') || t.is_punct(b':'))
        || next.is_some_and(|t| t.is_punct(b':'));
    let is = |name: &str| word.eq_ignore_ascii_case(name);
    if is_name {
        None
    } else if WRITE_CLAUSES.iter().any(|clause| is(clause)) {
        Some(format!("the write clause {}", word.to_ascii_uppercase()))
    } else if is("CALL") && !next.is_some_and(|t| t.is_punct(b'{')) {
        Some("a CALL of a named procedure".to_owned())
    } else if is("TRANSACTIONS")
        && matches!(before, Some(Token::Word(w)) if w.eq_ignore_ascii_case("IN"))
    {
        Some("IN TRANSACTIONS".to_owned())
    } else {
        None
    }
}

/// What the name chain starting at `index` refuses, if it is a call of a
/// function outside the built-in namespaces: `a.b(`, `a . b (`, `` `a`.`b`( ``
/// or `` `a.b`( ``.
fn refused_function(tokens: &[Token<'_>], index: usize) -> Option<String> {
    let starts_chain = index
        .checked_sub(1)
        .is_none_or(|before| !tokens[before].is_punct(b'.'));
    let mut parts = vec![tokens[index].name()?];
    let mut next = index + 1;
    while tokens.get(next).is_some_and(|t| t.is_punct(b'.')) {
        parts.push(tokens.get(next + 1)?.name()?);
        next += 2;
    }
    let is_call = tokens.get(next).is_some_and(|t| t.is_punct(b'('));
    let full = parts.join(".");
    let (namespace, _) = full.rsplit_once('.')?;
    let built_in = BUILT_IN_NAMESPACES
        .iter()
        .any(|allowed| namespace.eq_ignore_ascii_case(allowed));
    (starts_chain && is_call && !built_in)
        .then(|| format!("a call of the namespaced function {full}"))
}

/// The tokens of `cypher`, skipping white space, // line comments and
/// /* */ block comments.
fn tokens(cypher: &str) -> Vec<Token<'_>> {
    let bytes = cypher.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        i = match bytes[i] {
            b if b.is_ascii_whitespace() => i + 1,
            b'/' if bytes.get(i + 1) == Some(&b'/') => bytes[i..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(bytes.len(), |n| i + n),
            b'/' if bytes.get(i + 1) == Some(&b'*') => cypher[i + 2..]
                .find("*/")
                .map_or(bytes.len(), |n| i + 2 + n + 2),
            b'`' => {
                let end = skip_quoted(bytes, i, b'`');
                let inner = cypher.get(i + 1..end.saturating_sub(1)).unwrap_or("");
                tokens.push(Token::Quoted(inner.replace("``", "`")));
                end
            }
            quote @ (b'\'' | b'"') => {
                tokens.push(Token::Literal);
                skip_quoted(bytes, i, quote)
            }
            b if b.is_ascii_digit() => {
                tokens.push(Token::Literal);
                skip_number(bytes, i)
            }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                let end = skip_word(bytes, i);
                tokens.push(Token::Word(&cypher[start..end]));
                end
            }
            b => {
                tokens.push(Token::Punct(b));
                i + 1
            }
        };
    }
    tokens
}

/// Index just past the word of letters, digits and underscores at `start`.
fn skip_word(bytes: &[u8], start: usize) -> usize {
    bytes[start..]
        .iter()
        .position(|&b| !(b.is_ascii_alphanumeric() || b == b'_'))
        .map_or(bytes.len(), |n| start + n)
}

/// Index just past the number at `start`, a decimal point included.
fn skip_number(bytes: &[u8], start: usize) -> usize {
    let end = skip_word(bytes, start);
    match (bytes.get(end), bytes.get(end + 1)) {
        (Some(b'.'), Some(digit)) if digit.is_ascii_digit() => skip_word(bytes, end + 1),
        _ => end,
    }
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

    /// A namespaced function can reach server functions outside Cypher, so a
    /// call of one is refused however the name is spelled, unless it is a
    /// built-in temporal, spatial or vector function.
    #[test]
    fn namespaced_function_calls_are_refused() {
        let got: Vec<_> = [
            "RETURN pg_catalog.concat('a')",
            "RETURN PG_CATALOG.CONCAT('a')",
            "RETURN pg_catalog . concat ('a')",
            "RETURN pg_catalog\n.\nconcat\n('a')",
            "RETURN pg_catalog/* a */./* b */concat/* c */('a')",
            "RETURN pg_catalog // a\n. // b\nconcat('a')",
            "RETURN `pg_catalog`.`concat`('a')",
            "RETURN `pg_catalog.concat`('a')",
            "RETURN `pg_catalog`.concat('a')",
            "MATCH (n) RETURN apoc.util.md5([n.name])",
            "MATCH (n) WHERE public.f(n.id) RETURN n",
            "RETURN graph.names()",
            "RETURN date.truncate('day', date()) + pg_catalog.concat('a')",
        ]
        .iter()
        .map(|cypher| verdict(cypher))
        .collect();
        let function = |name: &str| refusal(&format!("a call of the namespaced function {name}"));
        assert_eq!(
            got,
            vec![
                function("pg_catalog.concat"),
                function("PG_CATALOG.CONCAT"),
                function("pg_catalog.concat"),
                function("pg_catalog.concat"),
                function("pg_catalog.concat"),
                function("pg_catalog.concat"),
                function("pg_catalog.concat"),
                function("pg_catalog.concat"),
                function("pg_catalog.concat"),
                function("apoc.util.md5"),
                function("public.f"),
                function("graph.names"),
                function("pg_catalog.concat"),
            ]
        );
    }

    /// Built-in namespaced functions, unqualified functions and property
    /// chains that look like a namespace stay allowed.
    #[test]
    fn built_in_functions_and_property_chains_are_allowed() {
        let got: Vec<_> = [
            "RETURN date.truncate('day', date())",
            "RETURN DateTime.fromEpoch(1, 0), duration.between(date(), date())",
            "RETURN localdatetime.truncate('hour', localdatetime()), localtime.realtime()",
            "RETURN time.statement(), point.distance(point({x: 1, y: 2}), point({x: 0, y: 0}))",
            "RETURN `vector`.`similarity`.cosine([1.0, 2.0], [1.5, 2.5])",
            "MATCH (n) RETURN count(n), toUpper(n.name), size(n.a.b)",
            "MATCH (n) WHERE n.a.b = 1 RETURN n.a.b, n {.name}, [x IN n.list | x.c]",
            "MATCH (n) WHERE n.note = 'pg_catalog.concat(1)' RETURN n",
            "MATCH (n) // pg_catalog.concat(1)\nRETURN 1.5, n.x",
        ]
        .iter()
        .map(|cypher| verdict(cypher))
        .collect();
        assert_eq!(got, vec![Ok(()); 9]);
    }
}
