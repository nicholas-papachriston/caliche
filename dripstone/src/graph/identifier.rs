//! Names that go into Cypher text: labels, edge types and property keys.
//!
//! Cypher cannot take these as parameters, so each one is checked against a
//! strict pattern before it is written into a query. Values never go into
//! the text; they travel as parameters.

use super::GraphError;

/// Longest name accepted: the Postgres identifier limit, which AGE labels
/// share.
const MAX_LEN: usize = 63;

/// `Ok(name)` when `name` is a letter or `_`, then letters, digits or `_`,
/// at most 63 ASCII characters. `kind` names what the value is in the error,
/// for example "node type".
pub fn checked_identifier<'a>(kind: &str, name: &'a str) -> Result<&'a str, GraphError> {
    let mut chars = name.chars();
    let starts_well = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    let rest_well = chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if starts_well && rest_well && name.len() <= MAX_LEN {
        Ok(name)
    } else {
        Err(GraphError::InvalidOperation(format!(
            "{kind} {name:?} is not a valid name: use a letter or underscore, then letters, digits or underscores, at most {MAX_LEN} characters"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::checked_identifier;

    fn verdict(name: &str) -> Result<&str, String> {
        checked_identifier("node type", name).map_err(|e| e.to_string())
    }

    fn refusal(name: &str) -> Result<&'static str, String> {
        Err(format!(
            "Invalid operation: node type {name:?} is not a valid name: use a letter or underscore, then letters, digits or underscores, at most 63 characters"
        ))
    }

    #[test]
    fn plain_names_pass() {
        let long = "a".repeat(63);
        for name in ["Person", "_x", "WORKS_AT", "n2", long.as_str()] {
            assert_eq!(verdict(name), Ok(name));
        }
    }

    #[test]
    fn names_that_could_change_the_query_are_refused() {
        let too_long = "a".repeat(64);
        for name in [
            "",
            "Person) DETACH DELETE (m",
            "Person {id: 'x'}",
            "Person`",
            "a-b",
            "a b",
            "2x",
            "Personé",
            "x//",
            too_long.as_str(),
        ] {
            assert_eq!(verdict(name), refusal(name), "{name:?}");
        }
    }
}
