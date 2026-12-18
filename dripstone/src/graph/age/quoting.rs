//! Cypher text as the SQL string constant `ag_catalog.cypher` takes.

/// `cypher` as an SQL dollar-quoted string constant, under a random 128-bit
/// tag drawn for this call.
///
/// The constant ends at the first copy of its tag. The tag has no space and
/// the text sits between two spaces, so a copy can only come from inside the
/// text; a tag the text contains is drawn again. Any text, `$` included,
/// therefore stays inside the constant unchanged.
pub(crate) fn dollar_quoted(cypher: &str) -> String {
    dollar_quoted_with(cypher, || format!("$cypher_{:032x}$", fastrand::u128(..)))
}

fn dollar_quoted_with(cypher: &str, mut next_tag: impl FnMut() -> String) -> String {
    let tag = std::iter::repeat_with(&mut next_tag)
        .find(|tag| !cypher.contains(tag.as_str()))
        .unwrap_or_default();
    format!("{tag} {cypher} {tag}")
}

#[cfg(test)]
mod tests {
    use super::{dollar_quoted, dollar_quoted_with};

    /// The tag and the text between its two copies.
    fn split(quoted: &str) -> (&str, &str) {
        let tag = &quoted[..quoted.find(' ').expect("tag")];
        let body = quoted
            .strip_prefix(tag)
            .and_then(|rest| rest.strip_suffix(tag))
            .expect("closing tag");
        (tag, &body[1..body.len() - 1])
    }

    /// Text holding dollar-quote sequences, overlapping, nested and repeated,
    /// is quoted unchanged, and its tag appears nowhere inside it.
    #[test]
    fn text_with_dollar_quote_sequences_is_quoted_unchanged() {
        for text in [
            "RETURN 1 $$",
            "RETURN 1 $cypher$",
            "RETURN 1 $cypher$cypher$",
            "RETURN '$x$ $y$ 1 $y$ $x$'",
            "RETURN '$$$$ $a$$a$'",
            "RETURN 'a $word$ and $$5'",
            "MATCH (n {id: $id}) RETURN n",
        ] {
            let quoted = dollar_quoted(text);
            let (tag, body) = split(&quoted);
            assert_eq!(body, text);
            assert!(!body.contains(tag));
            assert_eq!(quoted.matches(tag).count(), 2);
        }
    }

    /// A tag the text already holds is drawn again.
    #[test]
    fn a_tag_the_text_holds_is_drawn_again() {
        let mut tags = ["$t1$", "$t2$", "$t3$"].into_iter().map(str::to_owned);
        let quoted = dollar_quoted_with("RETURN '$t1$ and $t2$'", || tags.next().expect("tag"));
        assert_eq!(quoted, "$t3$ RETURN '$t1$ and $t2$' $t3$");
    }

    /// Each call draws its own tag: `$cypher_` then 32 hex digits then `$`.
    #[test]
    fn each_call_draws_a_new_128_bit_tag() {
        let tags: Vec<String> = (0..2)
            .map(|_| split(&dollar_quoted("RETURN 1")).0.to_owned())
            .collect();
        for tag in &tags {
            let digits = tag
                .strip_prefix("$cypher_")
                .and_then(|rest| rest.strip_suffix('$'))
                .expect("tag shape");
            assert_eq!(
                (digits.len(), digits.chars().all(|c| c.is_ascii_hexdigit())),
                (32, true)
            );
        }
        assert_ne!(tags[0], tags[1]);
    }
}
