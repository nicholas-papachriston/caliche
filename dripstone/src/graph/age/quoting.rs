//! Cypher text as the SQL string constant `ag_catalog.cypher` takes.

use crate::graph::GraphError;

/// `cypher` as an SQL dollar-quoted string constant, under a tag drawn for
/// this call.
///
/// Text that holds any dollar-quote sequence (`$$`, or `$name$`) is refused,
/// so no part of it can end the constant early, whatever tag is chosen.
pub(crate) fn dollar_quoted(cypher: &str) -> Result<String, GraphError> {
    if let Some(sequence) = dollar_quote_sequence(cypher) {
        return Err(GraphError::QueryError(format!(
            "Cypher text must not contain the dollar-quote sequence {sequence:?}"
        )));
    }
    let tag = format!("$cypher_{:016x}$", fastrand::u64(..));
    if cypher.contains(&tag) {
        return Err(GraphError::QueryError(
            "Cypher text must not contain the quoting tag".to_owned(),
        ));
    }
    Ok(format!("{tag} {cypher} {tag}"))
}

/// The first `$`, then letters, digits or `_`, then `$` in `text`: anything
/// Postgres could read as a dollar-quote tag. Letters outside ASCII count,
/// as Postgres takes them in a tag.
fn dollar_quote_sequence(text: &str) -> Option<&str> {
    text.match_indices('$').find_map(|(start, _)| {
        let rest = &text[start + 1..];
        let name_len = rest
            .find(|c: char| !(c.is_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        rest[name_len..]
            .starts_with('$')
            .then(|| &text[start..start + name_len + 2])
    })
}

#[cfg(test)]
mod tests {
    use super::dollar_quoted;
    use crate::graph::GraphError;

    fn refused(text: &str) -> Option<String> {
        match dollar_quoted(text) {
            Err(GraphError::QueryError(message)) => Some(message),
            Err(other) => Some(format!("unexpected error {other:?}")),
            Ok(_) => None,
        }
    }

    /// Every dollar-quote sequence is refused: empty, named, the old fixed
    /// tag, one that overlaps another, repeated, nested, and one with a
    /// letter outside ASCII.
    #[test]
    fn text_holding_a_dollar_quote_sequence_is_refused() {
        let cases = [
            ("RETURN 1 $$", "\"$$\""),
            ("RETURN 1 $a$", "\"$a$\""),
            ("RETURN 1 $cypher$", "\"$cypher$\""),
            ("RETURN 1 $cypher$cypher$", "\"$cypher$\""),
            ("RETURN 1 $$$$", "\"$$\""),
            ("RETURN $x$ $y$ 1 $y$ $x$", "\"$x$\""),
            ("RETURN 1 $é$", "\"$é$\""),
        ];
        let got: Vec<(&str, Option<String>)> = cases
            .iter()
            .map(|(text, _)| (*text, refused(text)))
            .collect();
        let want: Vec<(&str, Option<String>)> = cases
            .iter()
            .map(|(text, sequence)| {
                (
                    *text,
                    Some(format!(
                        "Cypher text must not contain the dollar-quote sequence {sequence}"
                    )),
                )
            })
            .collect();
        assert_eq!(got, want);
    }

    /// Cypher parameters and a lone `$` are not dollar-quote sequences.
    #[test]
    fn parameters_and_a_lone_dollar_are_quoted() {
        for text in [
            "MATCH (n {id: $id}) RETURN n",
            "MATCH (n) WHERE n.a = $a AND n.b = $b RETURN n",
            "RETURN 'costs $5 and $ 6'",
        ] {
            let quoted = dollar_quoted(text).expect("quoted");
            let tag = &quoted[..quoted.find(' ').expect("tag")];
            assert_eq!(quoted, format!("{tag} {text} {tag}"));
        }
    }

    /// Each call draws its own tag: `$cypher_` then 16 hex digits then `$`.
    #[test]
    fn each_call_draws_a_new_tag() {
        let tags: Vec<String> = (0..2)
            .map(|_| {
                let quoted = dollar_quoted("RETURN 1").expect("quoted");
                quoted[..quoted.find(' ').expect("tag")].to_owned()
            })
            .collect();
        for tag in &tags {
            let digits = tag
                .strip_prefix("$cypher_")
                .and_then(|rest| rest.strip_suffix('$'))
                .expect("tag shape");
            assert_eq!(
                (digits.len(), digits.chars().all(|c| c.is_ascii_hexdigit())),
                (16, true)
            );
        }
        assert_ne!(tags[0], tags[1]);
    }
}
