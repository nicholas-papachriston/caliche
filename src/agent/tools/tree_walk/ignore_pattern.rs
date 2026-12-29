//! One ignore pattern, read and matched as gitignore(5) describes it.
//!
//! A pattern is matched against the bytes of a `/`-separated path, never
//! as text, so a name or a pattern that is not UTF-8 matches byte for
//! byte. Where gitignore(5) and glob(7) say nothing, the behavior follows
//! what the git binary does, as the parity tests check.

/// How a pattern compares letters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Case {
    /// Byte for byte.
    Exact,
    /// ASCII letters without regard to case, as git does with
    /// `core.ignorecase`: the name is lowered, a plain pattern letter
    /// matches either case, a range matches a letter when either case of
    /// it is in the range, and `[:upper:]` and `[:lower:]` match every
    /// letter. A bracket member or an escaped letter is compared with the
    /// lowered name as written, as git does.
    Folded,
}

/// How far a `**` reaches that comes right after the plain letters a
/// pattern starts with, as in `a**/b`. git versions differ here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LeadingStars {
    /// Two regular asterisks, as gitignore(5) says: it stays in one name.
    OneName,
    /// As a `**` that starts a part of the path, as git 2.47 reads it. This
    /// matches all that [`LeadingStars::OneName`] matches.
    CrossDirs,
}

/// A POSIX character class inside brackets, ASCII only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Posix {
    Alnum,
    Alpha,
    Blank,
    Cntrl,
    Digit,
    Graph,
    Lower,
    Print,
    Punct,
    Space,
    Upper,
    Xdigit,
}

impl Posix {
    fn named(name: &[u8]) -> Option<Self> {
        Some(match name {
            b"alnum" => Self::Alnum,
            b"alpha" => Self::Alpha,
            b"blank" => Self::Blank,
            b"cntrl" => Self::Cntrl,
            b"digit" => Self::Digit,
            b"graph" => Self::Graph,
            b"lower" => Self::Lower,
            b"print" => Self::Print,
            b"punct" => Self::Punct,
            b"space" => Self::Space,
            b"upper" => Self::Upper,
            b"xdigit" => Self::Xdigit,
            _ => return None,
        })
    }

    fn matches(self, byte: u8, case: Case) -> bool {
        match self {
            Self::Alnum => byte.is_ascii_alphanumeric(),
            Self::Alpha => byte.is_ascii_alphabetic(),
            Self::Blank => byte == b' ' || byte == b'\t',
            Self::Cntrl => byte.is_ascii_control(),
            Self::Digit => byte.is_ascii_digit(),
            Self::Graph => byte.is_ascii_graphic(),
            Self::Lower | Self::Upper if case == Case::Folded => byte.is_ascii_alphabetic(),
            Self::Lower => byte.is_ascii_lowercase(),
            Self::Print => byte.is_ascii_graphic() || byte == b' ',
            Self::Punct => byte.is_ascii_punctuation(),
            Self::Space => matches!(byte, b' ' | b'\t' | b'\n' | b'\r'),
            Self::Upper => byte.is_ascii_uppercase(),
            Self::Xdigit => byte.is_ascii_hexdigit(),
        }
    }
}

/// One member of a bracket expression.
#[derive(Debug, Clone, Copy)]
enum Member {
    Byte(u8),
    Range(u8, u8),
    Posix(Posix),
}

impl Member {
    fn matches(self, byte: u8, case: Case) -> bool {
        match self {
            Self::Byte(member) => member == byte,
            Self::Range(low, high) => {
                (low..=high).contains(&byte)
                    || (case == Case::Folded
                        && byte.is_ascii_lowercase()
                        && (low..=high).contains(&byte.to_ascii_uppercase()))
            }
            Self::Posix(class) => class.matches(byte, case),
        }
    }
}

/// One element of a compiled pattern.
#[derive(Debug, Clone)]
enum Token {
    /// One byte; `escaped` when a backslash quoted it.
    Byte { byte: u8, escaped: bool },
    /// `?`: one byte other than `/`.
    One,
    /// `*`: any run of bytes without a `/`.
    Star,
    /// `**/` at the start of a part: zero or more whole directories.
    Dirs,
    /// `**` at the end, or before an escaped `/`, at the start of a part:
    /// any run of bytes, `/` among them.
    Any,
    /// A bracket expression: one byte other than `/`.
    Class { negated: bool, members: Vec<Member> },
}

/// A compiled pattern, without its `!`, trailing `/` or leading `/`.
#[derive(Debug, Clone)]
pub(super) struct Glob {
    tokens: Vec<Token>,
    /// How many tokens lead, and how many end, the glob as plain bytes, as
    /// git's literal fast paths use them: a text whose bytes there do not
    /// match those tokens matches nothing. All tokens are the prefix, and
    /// none the suffix, when every token is a byte.
    prefix: usize,
    suffix: usize,
    /// The tokens that each take one byte: a shorter text matches nothing.
    min_len: usize,
}

/// The position buffers of a match, kept across the matches of one
/// decision so that each match allocates nothing.
#[derive(Debug, Default)]
pub(super) struct Scratch {
    reached: Vec<bool>,
    next: Vec<bool>,
}

impl Glob {
    /// Compile `pattern`, in time linear in its length. `None` when it can
    /// match nothing: a bracket with no closing `]`, an unknown POSIX
    /// class name, or a backslash at the end.
    pub(super) fn compile(pattern: &[u8], stars: LeadingStars) -> Option<Self> {
        let closes = next_closes(pattern);
        let mut tokens = Vec::new();
        let mut at = 0;
        while let Some(&byte) = pattern.get(at) {
            match byte {
                b'\\' => {
                    tokens.push(Token::Byte {
                        byte: *pattern.get(at + 1)?,
                        escaped: true,
                    });
                    at += 2;
                }
                b'?' => {
                    tokens.push(Token::One);
                    at += 1;
                }
                b'*' => at = star(pattern, at, stars, &mut tokens),
                b'[' => {
                    let (class, next) = class(pattern, &closes, at + 1)?;
                    tokens.push(class);
                    at = next;
                }
                _ => {
                    tokens.push(Token::Byte {
                        byte,
                        escaped: false,
                    });
                    at += 1;
                }
            }
        }
        let (prefix, suffix) = literal_ends(&tokens);
        let min_len = tokens
            .iter()
            .filter(|token| !matches!(token, Token::Star | Token::Dirs | Token::Any))
            .count();
        Some(Self {
            tokens,
            prefix,
            suffix,
            min_len,
        })
    }

    /// Whether the glob matches all of `text`. A glob without wildcards
    /// is compared byte by byte, and a text shorter than the glob, or whose
    /// bytes do not match its literal prefix and suffix, is rejected at
    /// once; both compare each byte as a `Byte` token does under `case`.
    /// Otherwise the match walks the tokens once, keeping the set of text
    /// positions reached so far, so time is the product of the two lengths
    /// and the stack stays flat.
    pub(super) fn matches(&self, text: &[u8], case: Case, scratch: &mut Scratch) -> bool {
        if self.prefix == self.tokens.len() {
            return text.len() == self.prefix && literal(&self.tokens, text, case);
        }
        let (head, tail) = (self.prefix, self.suffix);
        text.len() >= self.min_len
            && literal(&self.tokens[..head], &text[..head], case)
            && literal(
                &self.tokens[self.tokens.len() - tail..],
                &text[text.len() - tail..],
                case,
            )
            && self.walk(text, case, scratch)
    }

    fn walk(&self, text: &[u8], case: Case, scratch: &mut Scratch) -> bool {
        let Scratch { reached, next } = scratch;
        reached.clear();
        reached.resize(text.len() + 1, false);
        reached[0] = true;
        next.clear();
        next.resize(text.len() + 1, false);
        for token in &self.tokens {
            charge(text.len() + 1);
            if !step(token, text, case, reached, next) {
                return false;
            }
            std::mem::swap(reached, next);
        }
        reached[text.len()]
    }
}

/// Whether each byte of `text` matches the token at its place, as `one`
/// reads them; `tokens` and `text` have the same length.
fn literal(tokens: &[Token], text: &[u8], case: Case) -> bool {
    tokens
        .iter()
        .zip(text)
        .all(|(token, &byte)| one(token, byte, case))
}

/// How many `Byte` tokens lead `tokens`, and how many end it; all of them
/// lead and none end when every token is a byte.
fn literal_ends(tokens: &[Token]) -> (usize, usize) {
    let byte = |token: &&Token| matches!(token, Token::Byte { .. });
    let prefix = tokens.iter().take_while(byte).count();
    let suffix = if prefix == tokens.len() {
        0
    } else {
        tokens.iter().rev().take_while(byte).count()
    };
    (prefix, suffix)
}

#[cfg(test)]
thread_local! {
    /// The match steps left before a test's walk fails; none by default.
    static TEST_STEP_BUDGET: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Fail matching on this test thread once it takes more than `budget`
/// steps in all, a step being one text position over one token.
#[cfg(test)]
pub(crate) fn set_test_step_budget(budget: Option<usize>) {
    TEST_STEP_BUDGET.with(|left| left.set(budget));
}

#[cfg(test)]
fn charge(steps: usize) {
    TEST_STEP_BUDGET.with(|left| {
        if let Some(budget) = left.get() {
            assert!(steps <= budget, "matching went over its step budget");
            left.set(Some(budget - steps));
        }
    });
}

#[cfg(not(test))]
const fn charge(_steps: usize) {}

/// For each index of `pattern`, the index of the first `]` at or after it.
fn next_closes(pattern: &[u8]) -> Vec<Option<usize>> {
    let mut closes = vec![None; pattern.len() + 1];
    for at in (0..pattern.len()).rev() {
        closes[at] = if pattern[at] == b']' {
            Some(at)
        } else {
            closes[at + 1]
        };
    }
    closes
}

/// Compile the run of `*` at `at`; returns the index after it. A run of
/// two or more that starts a part of the path crosses directories, as git
/// reads it: before a `/` as whole directories, at the end or before an
/// escaped `/` as any bytes. With [`LeadingStars::CrossDirs`] so does a run
/// with only plain bytes before it. Any other run is one `*`.
fn star(pattern: &[u8], at: usize, stars: LeadingStars, tokens: &mut Vec<Token>) -> usize {
    let run = pattern[at..]
        .iter()
        .take_while(|&&byte| byte == b'*')
        .count();
    let end = at + run;
    let starts_part = at == 0
        || pattern[at - 1] == b'/'
        || (stars == LeadingStars::CrossDirs
            && !pattern[..at].iter().any(|byte| b"*?[\\".contains(byte)));
    let after = (pattern.get(end), pattern.get(end + 1));
    match (run >= 2 && starts_part, after) {
        (true, (Some(b'/'), _)) => {
            // A run of `**/` is one: each matches zero or more directories.
            if !matches!(tokens.last(), Some(Token::Dirs)) {
                tokens.push(Token::Dirs);
            }
            end + 1
        }
        (true, (None, _) | (Some(b'\\'), Some(b'/'))) => {
            tokens.push(Token::Any);
            end
        }
        _ => {
            tokens.push(Token::Star);
            end
        }
    }
}

/// Compile the bracket expression whose body starts at `at`, after its
/// `[`; returns it and the index after its `]`. `None` when it can match
/// nothing.
fn class(pattern: &[u8], closes: &[Option<usize>], mut at: usize) -> Option<(Token, usize)> {
    let negated = matches!(pattern.get(at), Some(b'!' | b'^'));
    if negated {
        at += 1;
    }
    let mut members = Vec::new();
    let mut first = true;
    loop {
        let byte = *pattern.get(at)?;
        if byte == b']' && !first {
            return Some((Token::Class { negated, members }, at + 1));
        }
        first = false;
        if byte == b'['
            && pattern.get(at + 1) == Some(&b':')
            && let Some((member, next)) = posix(pattern, closes, at + 2)?
        {
            members.push(member);
            at = next;
            continue;
        }
        let (low, next) = member_byte(pattern, at)?;
        at = next;
        if pattern.get(at) == Some(&b'-') && !matches!(pattern.get(at + 1), None | Some(b']')) {
            let (high, next) = member_byte(pattern, at + 1)?;
            members.push(Member::Range(low, high));
            at = next;
        } else {
            members.push(Member::Byte(low));
        }
    }
}

/// The POSIX class whose name starts at `at`, after `[:`, and the index
/// after its closing `]`. As git reads it, the name runs to the first `]`:
/// `Ok(None)` when no `:` comes right before that `]`, so the `[` is a
/// plain member; `None` when there is no `]` at all or the name is not a
/// class, so the pattern can match nothing.
fn posix(pattern: &[u8], closes: &[Option<usize>], at: usize) -> Option<Option<(Member, usize)>> {
    let close = (*closes.get(at)?)?;
    if close == at || pattern[close - 1] != b':' {
        return Some(None);
    }
    let class = Posix::named(&pattern[at..close - 1])?;
    Some(Some((Member::Posix(class), close + 1)))
}

/// The bracket member byte at `at`, unescaped, and the index after it.
fn member_byte(pattern: &[u8], at: usize) -> Option<(u8, usize)> {
    match *pattern.get(at)? {
        b'\\' => Some((*pattern.get(at + 1)?, at + 2)),
        byte => Some((byte, at + 1)),
    }
}

/// Advance the positions `reached` in `text` over `token` into `next`;
/// whether any position is reached.
fn step(token: &Token, text: &[u8], case: Case, reached: &[bool], next: &mut [bool]) -> bool {
    next.fill(false);
    let mut any = false;
    match token {
        Token::Star | Token::Any => {
            let crosses = matches!(token, Token::Any);
            let mut open = false;
            for at in 0..=text.len() {
                open = open || reached[at];
                next[at] = open;
                any = any || open;
                if !crosses && text.get(at) == Some(&b'/') {
                    open = false;
                }
            }
        }
        Token::Dirs => {
            let mut seen = false;
            for at in 0..=text.len() {
                let after_slash = at > 0 && text[at - 1] == b'/';
                seen = seen || (at > 0 && reached[at - 1]);
                next[at] = reached[at] || (seen && after_slash);
                any = any || next[at];
            }
        }
        Token::One | Token::Byte { .. } | Token::Class { .. } => {
            for (at, &byte) in text.iter().enumerate() {
                next[at + 1] = reached[at] && one(token, byte, case);
                any = any || next[at + 1];
            }
        }
    }
    any
}

/// Whether the single-byte token `token` matches `byte`.
fn one(token: &Token, byte: u8, case: Case) -> bool {
    let folded = case == Case::Folded;
    let byte = if folded {
        byte.to_ascii_lowercase()
    } else {
        byte
    };
    match token {
        Token::One => byte != b'/',
        Token::Byte {
            byte: wanted,
            escaped,
        } => {
            if folded && !escaped {
                wanted.to_ascii_lowercase() == byte
            } else {
                *wanted == byte
            }
        }
        Token::Class { negated, members } => {
            byte != b'/' && members.iter().any(|member| member.matches(byte, case)) != *negated
        }
        Token::Star | Token::Dirs | Token::Any => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{Case, Glob, LeadingStars, Scratch};

    fn hits_with(pattern: &str, text: &str, case: Case, stars: LeadingStars) -> bool {
        Glob::compile(pattern.as_bytes(), stars)
            .is_some_and(|glob| glob.matches(text.as_bytes(), case, &mut Scratch::default()))
    }

    fn hits(pattern: &str, text: &str, case: Case) -> bool {
        hits_with(pattern, text, case, LeadingStars::OneName)
    }

    #[test]
    fn double_stars_match_whole_directories_only() {
        let exact = Case::Exact;
        assert!(hits("a/**/b", "a/b", exact));
        assert!(hits("a/**/b", "a/x/y/b", exact));
        assert!(!hits("a/**/b", "a/xb", exact));
        assert!(hits("**/b", "x/y/b", exact));
        assert!(hits("a/**", "a/x/y", exact));
        assert!(!hits("a/**", "a", exact));
        assert!(hits("a/***/b", "a/x/y/b", exact));
        assert!(hits("a/***/b", "a/b", exact));
        assert!(!hits("a**b", "a/b", exact));
    }

    #[test]
    fn many_stars_stay_fast() {
        let pattern = format!("{}b", "*a".repeat(40));
        let text = "a".repeat(400);
        assert!(!hits(&pattern, &text, Case::Exact));
    }

    #[test]
    fn folding_keeps_gits_member_and_escape_reading() {
        let folded = Case::Folded;
        assert!(hits("secret.env", "Secret.ENV", folded));
        assert!(hits("[q]x", "Qx", folded));
        assert!(!hits("[Q]x", "Qx", folded));
        assert!(!hits("\\Secret", "Secret", folded));
        assert!(hits("[A-Z]x", "qx", folded));
        assert!(hits("x[[:upper:]]y", "xay", folded));
        assert!(!hits("x[[:upper:]]y", "xay", Case::Exact));
    }

    /// The literal fast paths compare as the walk does under folding: a
    /// plain letter in either case, an escaped one as written.
    #[test]
    fn literal_fast_paths_fold_as_the_walk_does() {
        let folded = Case::Folded;
        assert!(hits("SECRET", "secret", folded));
        assert!(hits("Abc*", "abcd", folded));
        assert!(hits("*.ENV", "x.env", folded));
        assert!(!hits("\\Ab*", "ab", folded));
        assert!(!hits("a*\\Q", "aq", folded));
        assert!(!hits("SECRET", "secret", Case::Exact));
        assert!(!hits("Abc*", "abcd", Case::Exact));
    }

    /// A POSIX name runs to the first `]`; with no `:` right before it,
    /// the `[` is a plain member, as git reads it.
    #[test]
    fn a_posix_name_ends_at_the_first_bracket() {
        let exact = Case::Exact;
        assert!(hits("[[:a]b:]", "ab:]", exact));
        assert!(hits("[[:a]b:]", "[b:]", exact));
        assert!(!hits("[[:a]b:]", "bb:]", exact));
        assert!(hits("a[[:b]x", "a[x", exact));
        assert!(hits("a[[:b]x", "a:x", exact));
        assert!(hits("a[[:b]x", "abx", exact));
        assert!(!hits("a[[:b]x", "acx", exact));
        assert!(hits("x[[:]y", "x[y", exact));
        assert!(hits("x[[:]y", "x:y", exact));
        assert!(!hits("x[[:]y", "x]y", exact));
        assert!(!hits("x[[::]]y", "x:y", exact));
        assert!(!hits("x[[:a", "x[", exact));
    }

    /// `?` never matches a `/`, and `**` inside a name is one `*`.
    #[test]
    fn single_wildcards_stay_in_one_name() {
        let exact = Case::Exact;
        assert!(!hits("a?b", "a/b", exact));
        assert!(hits("a?b", "axb", exact));
        assert!(!hits("a**/b", "ab", exact));
        assert!(hits("a**/b", "ax/b", exact));
        assert!(!hits("a**/b", "a/x/b", exact));
    }

    /// The two readings of a `**` after the plain letters that start a
    /// pattern, each as (pattern, path, one name, across directories). A
    /// wildcard or an escape before the `**` leaves one reading.
    #[test]
    fn stars_after_leading_letters_have_two_readings() {
        for (pattern, path, one_name, cross_dirs) in [
            ("a**/b", "ax/b", true, true),
            ("a**/b", "a/b", true, true),
            ("a**/b", "a/x/b", false, true),
            ("a**/b", "a/x/y/b", false, true),
            ("a**/b", "ab", false, true),
            ("a**/b", "a/xb", false, false),
            ("d/a**/b", "d/a/x/b", false, true),
            ("a***/b", "a/x/b", false, true),
            ("a**\\/b", "a/x/b", false, true),
            ("a**x/b", "a/yx/b", false, false),
            ("?**/b", "a/x/b", false, false),
            ("*a**/b", "a/x/b", false, false),
            ("\\a**/b", "a/x/b", false, false),
            ("[a]**/b", "a/x/b", false, false),
        ] {
            let read = |stars| hits_with(pattern, path, Case::Exact, stars);
            assert_eq!(
                (read(LeadingStars::OneName), read(LeadingStars::CrossDirs)),
                (one_name, cross_dirs),
                "{pattern} {path}"
            );
        }
    }

    /// `**` before an escaped `/` crosses directories but needs at least
    /// one, as git reads it.
    #[test]
    fn double_stars_before_an_escaped_slash_cross_directories() {
        let exact = Case::Exact;
        assert!(hits("a/**\\/b", "a/x/b", exact));
        assert!(hits("a/**\\/b", "a/x/y/b", exact));
        assert!(!hits("a/**\\/b", "a/b", exact));
        assert!(hits("**\\/b", "x/y/b", exact));
        assert!(!hits("**\\/b", "b", exact));
    }

    /// git's `[:space:]` is space, tab, newline and carriage return only.
    #[test]
    fn the_space_class_is_gits() {
        let exact = Case::Exact;
        assert!(hits("x[[:space:]]y", "x\ty", exact));
        assert!(hits("x[[:space:]]y", "x\ry", exact));
        assert!(!hits("x[[:space:]]y", "x\x0by", exact));
        assert!(!hits("x[[:space:]]y", "x\x0cy", exact));
    }

    /// A pattern of a million `**/` matches without deep recursion.
    #[test]
    fn a_long_chain_of_double_stars_matches_on_a_flat_stack() {
        let mut pattern = "**/".repeat(1 << 20);
        pattern.push_str("zz");
        let glob = Glob::compile(pattern.as_bytes(), LeadingStars::OneName).expect("compiles");
        let run = std::thread::Builder::new()
            .stack_size(64 * 1024)
            .spawn(move || {
                let mut scratch = Scratch::default();
                (
                    glob.matches(b"a/zz", Case::Exact, &mut scratch),
                    glob.matches(b"a.txt", Case::Exact, &mut scratch),
                )
            })
            .expect("thread")
            .join()
            .expect("no overflow");
        assert_eq!(run, (true, false));
    }

    /// A line of a million `[:` after a `[` compiles in linear time: it
    /// has no `]`, so it matches nothing.
    #[test]
    fn many_posix_openers_compile_in_linear_time() {
        let mut pattern = b"[".to_vec();
        pattern.extend(b"[:".repeat(1 << 20));
        let start = std::time::Instant::now();
        assert!(Glob::compile(&pattern, LeadingStars::OneName).is_none());
        let mut closed = b"[".to_vec();
        closed.extend(b"[:x".repeat(1 << 18));
        closed.extend(b"]y");
        assert!(
            Glob::compile(&closed, LeadingStars::OneName).is_some_and(|glob| glob.matches(
                b"xy",
                Case::Exact,
                &mut Scratch::default()
            ))
        );
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
    }
}
