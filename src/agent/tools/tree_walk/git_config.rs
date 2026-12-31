//! The `core.ignorecase` value git reads, which decides whether ignore
//! patterns compare letters without regard to case.
//!
//! The files are read in git's order, a later value winning, as
//! git-config(1) FILES describes: the system config (`GIT_CONFIG_SYSTEM`,
//! else `/etc/gitconfig`, none with `GIT_CONFIG_NOSYSTEM`), the global
//! config (`GIT_CONFIG_GLOBAL`, else `$XDG_CONFIG_HOME/git/config` and
//! `~/.gitconfig`), the repository's `config`, and its `config.worktree`
//! when `extensions.worktreeConfig` is set. `include.path` is read where
//! it appears.
//!
//! Anything the reader cannot tell exactly gives [`Fold::Unknown`]: a file
//! that cannot be read or parsed, a value that is not a boolean, includes
//! nested too deep, looping, or past [`MAX_CONFIG_FILES`] files, an
//! `includeIf` whose file sets the value, since its condition is not
//! evaluated, and settings from `GIT_CONFIG_PARAMETERS` or
//! `GIT_CONFIG_COUNT`, which are not read.
//!
//! Known limit: a git build can carry its own system config, such as the
//! `share/git-core/gitconfig` Xcode's git reads, at a path only that build
//! knows. It is not read.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use super::ignore_file::Fold;
use crate::agent::tools::common::path::open_resolved_file;

/// git refuses includes nested deeper than this.
const MAX_INCLUDE_DEPTH: usize = 10;

/// A config file larger than this is not read.
const MAX_CONFIG_BYTES: u64 = 1 << 20;

/// One reading opens at most this many config files, includes among them,
/// so a file that includes itself many times cannot stall a walk.
const MAX_CONFIG_FILES: usize = 64;

/// The fold for paths in the repository whose common git dir is `common`
/// and whose own git dir is `git_dir`; they differ in a linked work tree.
pub(super) fn repo_fold(common: &Path, git_dir: &Path) -> Fold {
    let mut reading = Reading::user();
    reading.in_repo = true;
    reading.file(&common.join("config"), 0);
    if reading.worktree_config == Some(true) {
        reading.file(&git_dir.join("config.worktree"), 0);
    }
    reading.fold()
}

/// The fold for paths in no git repository: only the system and global
/// configs apply.
pub(super) fn plain_fold() -> Fold {
    Reading::user().fold()
}

/// What the files read so far say.
#[derive(Default)]
struct Reading {
    /// The last `core.ignorecase`.
    ignorecase: Option<bool>,
    /// The last `extensions.worktreeConfig` of the repository's config.
    worktree_config: Option<bool>,
    /// The repository's own config is being read; git honours
    /// `extensions.worktreeConfig` only in that file, not in the files it
    /// includes. `config.worktree` is read after the setting is decided.
    in_repo: bool,
    /// The home directory a `~/` include starts from.
    home: Option<PathBuf>,
    /// The config files opened so far.
    opened: usize,
    /// The canonical files being read, outermost first.
    reading: Vec<PathBuf>,
    /// Something could not be told exactly.
    unknown: bool,
}

impl Reading {
    /// A reading of the system and global configs, from the environment.
    fn user() -> Self {
        Self::user_from(&Env::current())
    }

    /// A reading of the system and global configs `env` names.
    fn user_from(env: &Env) -> Self {
        let mut reading = Self {
            home: env.var("HOME").map(PathBuf::from),
            unknown: env.overrides() || env.global_unlocated(),
            ..Self::default()
        };
        for file in user_files(env) {
            reading.file(&file, 0);
        }
        reading
    }

    fn fold(&self) -> Fold {
        match (self.unknown, self.ignorecase) {
            (true, _) => Fold::Unknown,
            (false, Some(true)) => Fold::On,
            (false, Some(false) | None) => Fold::Off,
        }
    }

    /// Read `path`, `depth` includes deep. A missing file adds nothing.
    /// Once something is unknown the fold is, so no more is read.
    fn file(&mut self, path: &Path, depth: usize) {
        if self.unknown {
            return;
        }
        if depth > MAX_INCLUDE_DEPTH || self.opened >= MAX_CONFIG_FILES {
            self.unknown = true;
            return;
        }
        let (target, bytes) = match read_config(path) {
            Ok(Some(read)) => read,
            Ok(None) => return,
            Err(()) => {
                self.unknown = true;
                return;
            }
        };
        self.opened += 1;
        if self.reading.contains(&target) {
            self.unknown = true;
            return;
        }
        let dir = path.parent().unwrap_or(path);
        let mut entries = Vec::new();
        if parse(&bytes, &mut entries).is_err() {
            self.unknown = true;
            return;
        }
        self.reading.push(target);
        for entry in entries {
            self.entry(entry, dir, depth);
        }
        self.reading.pop();
    }

    fn entry(&mut self, entry: Entry, dir: &Path, depth: usize) {
        let value = entry.value.as_deref();
        match (
            entry.section.as_str(),
            entry.subsection.as_deref(),
            entry.key.as_str(),
        ) {
            ("core", None, "ignorecase") => match boolean(value) {
                Some(on) => self.ignorecase = Some(on),
                None => self.unknown = true,
            },
            ("extensions", None, "worktreeconfig") if self.in_repo && depth == 0 => {
                match boolean(value) {
                    Some(on) => self.worktree_config = Some(on),
                    None => self.unknown = true,
                }
            }
            ("include", None, "path") => {
                match value.and_then(|value| include_path(value, dir, self.home.as_deref())) {
                    Some(path) => self.file(&path, depth + 1),
                    None => self.unknown = true,
                }
            }
            ("includeif", Some(_), "path") => {
                let Some(path) =
                    value.and_then(|value| include_path(value, dir, self.home.as_deref()))
                else {
                    self.unknown = true;
                    return;
                };
                let mut target = Self {
                    home: self.home.clone(),
                    opened: self.opened,
                    reading: std::mem::take(&mut self.reading),
                    ..Self::default()
                };
                target.file(&path, depth + 1);
                self.opened = target.opened;
                self.reading = target.reading;
                if target.unknown || target.ignorecase.is_some() {
                    self.unknown = true;
                }
            }
            _ => {}
        }
    }
}

/// The environment variables a reading looks at.
struct Env {
    vars: Vec<(&'static str, Option<OsString>)>,
}

/// The variables [`Env`] holds.
const ENV_VARS: [&str; 7] = [
    "GIT_CONFIG_NOSYSTEM",
    "GIT_CONFIG_SYSTEM",
    "GIT_CONFIG_GLOBAL",
    "XDG_CONFIG_HOME",
    "HOME",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
];

impl Env {
    /// The process environment. A test's walks see none of it but the
    /// global config the test sets, so no developer config decides a
    /// result.
    #[cfg(not(test))]
    fn current() -> Self {
        Self {
            vars: ENV_VARS
                .into_iter()
                .map(|name| (name, std::env::var_os(name)))
                .collect(),
        }
    }

    #[cfg(test)]
    fn current() -> Self {
        let global = super::test_global_config()
            .map_or_else(|| OsString::from("/dev/null"), PathBuf::into_os_string);
        Self::of(&[
            ("GIT_CONFIG_NOSYSTEM", "1".into()),
            ("GIT_CONFIG_GLOBAL", global),
        ])
    }

    #[cfg(test)]
    fn of(vars: &[(&'static str, OsString)]) -> Self {
        Self {
            vars: ENV_VARS
                .into_iter()
                .map(|name| {
                    let value = vars.iter().find(|(set, _)| *set == name);
                    (name, value.map(|(_, value)| value.clone()))
                })
                .collect(),
        }
    }

    /// The variable `name`, as set; `None` when unset.
    fn raw(&self, name: &str) -> Option<&OsString> {
        self.vars
            .iter()
            .find(|(set, _)| *set == name)
            .and_then(|(_, value)| value.as_ref())
    }

    /// The variable `name`; `None` when unset or empty.
    fn var(&self, name: &str) -> Option<&OsString> {
        self.raw(name).filter(|value| !value.is_empty())
    }

    /// The global config cannot be located: no `GIT_CONFIG_GLOBAL` and no
    /// home directory, as on Windows, where git finds it another way.
    fn global_unlocated(&self) -> bool {
        self.raw("GIT_CONFIG_GLOBAL").is_none() && self.var("HOME").is_none()
    }

    /// Settings come from the environment, which the reader does not read.
    fn overrides(&self) -> bool {
        ["GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS"]
            .into_iter()
            .any(|name| self.var(name).is_some())
    }
}

/// The system and global config files git reads, in order.
fn user_files(env: &Env) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if env
        .var("GIT_CONFIG_NOSYSTEM")
        .is_none_or(|value| boolean(Some(value.as_encoded_bytes())) != Some(true))
    {
        files.push(
            env.var("GIT_CONFIG_SYSTEM")
                .map_or_else(|| PathBuf::from("/etc/gitconfig"), PathBuf::from),
        );
    }
    if let Some(global) = env.raw("GIT_CONFIG_GLOBAL") {
        files.push(PathBuf::from(global));
        return files;
    }
    let home = env.var("HOME").map(PathBuf::from);
    match (env.var("XDG_CONFIG_HOME"), &home) {
        (Some(xdg), _) => files.push(PathBuf::from(xdg).join("git").join("config")),
        (None, Some(home)) => files.push(home.join(".config").join("git").join("config")),
        (None, None) => {}
    }
    files.extend(home.map(|home| home.join(".gitconfig")));
    files
}

/// The canonical file at `path` and its bytes: `Ok(None)` when it is
/// missing, `Err` when it cannot be read or is too large. A link is
/// followed, as git follows one; the target is opened as a regular file
/// only, without blocking, except `/dev/null`, which reads as empty.
#[cfg_attr(
    tool_file_lint,
    expect(
        clippy::disallowed_methods,
        reason = "git configuration, often outside the workspace and often a dotfiles link; it only decides case folding"
    )
)]
fn read_config(path: &Path) -> Result<Option<(PathBuf, Vec<u8>)>, ()> {
    use std::io::Read as _;
    let target = match std::fs::canonicalize(path) {
        Ok(target) => target,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(()),
    };
    if target == Path::new("/dev/null") {
        return Ok(Some((target, Vec::new())));
    }
    let mut bytes = Vec::new();
    open_resolved_file(&target)
        .map_err(|_| ())?
        .take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| ())?;
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err(());
    }
    Ok(Some((target, bytes)))
}

/// The file an include names: `~/` is `home`, and a relative path is
/// relative to the directory of the file that includes it. `None` for an
/// empty path or another user's `~name/`, which are not resolved here.
fn include_path(value: &[u8], dir: &Path, home: Option<&Path>) -> Option<PathBuf> {
    let text = std::str::from_utf8(value).ok()?;
    if let Some(rest) = text.strip_prefix("~/") {
        return Some(home?.join(rest));
    }
    // git expands `~user/` and `%(prefix)/` to places this reader does not
    // know.
    if text.is_empty() || text.starts_with('~') || text.starts_with("%(prefix)/") {
        return None;
    }
    Some(dir.join(text))
}

/// A config boolean, as git-config(1) Values describes it: a name with no
/// value is true, and an integer is true when it is not zero.
fn boolean(value: Option<&[u8]>) -> Option<bool> {
    let Some(value) = value else {
        return Some(true);
    };
    match value.to_ascii_lowercase().as_slice() {
        b"true" | b"yes" | b"on" => Some(true),
        b"false" | b"no" | b"off" | b"" => Some(false),
        number => integer(number).map(|number| number != 0),
    }
}

/// A decimal integer with an optional sign and `k`, `m` or `g` unit, in
/// the range of a C `int`, as git reads one for a boolean. `None` for
/// anything else, hexadecimal and octal among them.
fn integer(text: &[u8]) -> Option<i64> {
    let (digits, factor) = match text.split_last()? {
        (b'k', rest) => (rest, 1 << 10),
        (b'm', rest) => (rest, 1 << 20),
        (b'g', rest) => (rest, 1 << 30),
        _ => (text, 1),
    };
    let unsigned = digits
        .strip_prefix(b"-")
        .or_else(|| digits.strip_prefix(b"+"));
    let magnitude = unsigned.unwrap_or(digits);
    if magnitude.is_empty()
        || !magnitude.iter().all(u8::is_ascii_digit)
        || (magnitude.len() > 1 && magnitude[0] == b'0')
    {
        return None;
    }
    let number: i64 = std::str::from_utf8(digits).ok()?.parse().ok()?;
    let number = number.checked_mul(factor)?;
    (i64::from(i32::MIN)..=i64::from(i32::MAX))
        .contains(&number)
        .then_some(number)
}

/// One `key = value` line.
struct Entry {
    /// The section name, lower-cased.
    section: String,
    /// The subsection, as written.
    subsection: Option<Vec<u8>>,
    /// The key, lower-cased.
    key: String,
    /// The value, unquoted; `None` for a key with no `=`.
    value: Option<Vec<u8>>,
}

/// Parse a config file as git-config(1) CONFIGURATION FILE, Syntax
/// describes it. `Err` for anything git would refuse.
fn parse(bytes: &[u8], entries: &mut Vec<Entry>) -> Result<(), ()> {
    let mut input = Cursor { bytes, at: 0 };
    let mut section: Option<(String, Option<Vec<u8>>)> = None;
    loop {
        input.skip_blanks_and_newlines();
        match input.peek() {
            None => return Ok(()),
            Some(b'#' | b';') => input.skip_line(),
            Some(b'[') => section = Some(input.header()?),
            Some(byte) if byte.is_ascii_alphabetic() => {
                let (name, sub) = section.clone().ok_or(())?;
                let (key, value) = input.entry()?;
                entries.push(Entry {
                    section: name,
                    subsection: sub,
                    key,
                    value,
                });
            }
            Some(_) => return Err(()),
        }
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.at).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.at += 1;
        Some(byte)
    }

    fn skip_blanks(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.at += 1;
        }
    }

    fn skip_blanks_and_newlines(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.at += 1;
        }
    }

    fn skip_line(&mut self) {
        while !matches!(self.next(), None | Some(b'\n')) {}
    }

    /// `[name]`, `[name "subsection"]` or `[name.subsection]`.
    fn header(&mut self) -> Result<(String, Option<Vec<u8>>), ()> {
        self.at += 1;
        let start = self.at;
        while matches!(self.peek(), Some(byte) if byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'.')
        {
            self.at += 1;
        }
        let name = self.bytes[start..self.at].to_ascii_lowercase();
        if name.is_empty() {
            return Err(());
        }
        match self.next() {
            Some(b']') => {
                let name = String::from_utf8(name).map_err(|_| ())?;
                Ok(match name.split_once('.') {
                    Some((section, sub)) => (section.to_owned(), Some(sub.as_bytes().to_vec())),
                    None => (name, None),
                })
            }
            Some(b' ' | b'\t') => {
                self.skip_blanks();
                if self.next() != Some(b'"') {
                    return Err(());
                }
                let mut sub = Vec::new();
                loop {
                    match self.next().ok_or(())? {
                        b'"' => break,
                        b'\n' => return Err(()),
                        b'\\' => sub.push(self.next().filter(|&byte| byte != b'\n').ok_or(())?),
                        byte => sub.push(byte),
                    }
                }
                if self.next() != Some(b']') {
                    return Err(());
                }
                Ok((String::from_utf8(name).map_err(|_| ())?, Some(sub)))
            }
            _ => Err(()),
        }
    }

    /// `key`, `key = value` or `key = "value"`, to the end of the line.
    fn entry(&mut self) -> Result<(String, Option<Vec<u8>>), ()> {
        let start = self.at;
        while matches!(self.peek(), Some(byte) if byte.is_ascii_alphanumeric() || byte == b'-') {
            self.at += 1;
        }
        let key =
            String::from_utf8(self.bytes[start..self.at].to_ascii_lowercase()).map_err(|_| ())?;
        self.skip_blanks();
        match self.peek() {
            None | Some(b'\n') => Ok((key, None)),
            Some(b'\r') if self.bytes.get(self.at + 1) == Some(&b'\n') => Ok((key, None)),
            Some(b'=') => {
                self.at += 1;
                Ok((key, Some(self.value()?)))
            }
            Some(_) => Err(()),
        }
    }

    /// A value to the end of its line: quotes removed, escapes read, a
    /// comment outside quotes dropped, and unquoted space at the ends
    /// trimmed, a line continuation among them.
    fn value(&mut self) -> Result<Vec<u8>, ()> {
        self.skip_blanks();
        let mut value = Vec::new();
        let mut quoted = false;
        // The length of `value` up to its last byte that is not unquoted
        // trailing space.
        let mut keep = 0;
        loop {
            let Some(byte) = self.next() else {
                break;
            };
            match byte {
                b'\n' if !quoted => break,
                b'\n' => return Err(()),
                b'\r' if !quoted && self.peek() == Some(b'\n') => {}
                b'"' => {
                    quoted = !quoted;
                    keep = value.len();
                }
                b'#' | b';' if !quoted => {
                    self.skip_line();
                    break;
                }
                b'\\' => {
                    self.escape(&mut value)?;
                    keep = value.len();
                }
                b' ' | b'\t' if !quoted => {
                    if !value.is_empty() {
                        value.push(byte);
                    }
                }
                byte => {
                    value.push(byte);
                    keep = value.len();
                }
            }
        }
        if quoted {
            return Err(());
        }
        value.truncate(keep);
        Ok(value)
    }

    /// Read the escape after a backslash into `value`: a newline continues
    /// the line, `\b` is a backspace byte, and an unknown escape is an
    /// error.
    fn escape(&mut self, value: &mut Vec<u8>) -> Result<(), ()> {
        match self.next().ok_or(())? {
            b'\n' => {}
            b'\r' if self.peek() == Some(b'\n') => self.at += 1,
            b'n' => value.push(b'\n'),
            b't' => value.push(b'\t'),
            b'b' => value.push(0x08),
            b'"' => value.push(b'"'),
            b'\\' => value.push(b'\\'),
            _ => return Err(()),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    use super::{Entry, Env, Fold, Reading, boolean, include_path, parse, repo_fold, user_files};

    fn entries(text: &str) -> Option<Vec<(String, Option<String>, String, Option<String>)>> {
        let mut entries = Vec::new();
        parse(text.as_bytes(), &mut entries).ok()?;
        let text = |bytes: Vec<u8>| String::from_utf8(bytes).expect("utf-8");
        Some(
            entries
                .into_iter()
                .map(
                    |Entry {
                         section,
                         subsection,
                         key,
                         value,
                     }| {
                        (section, subsection.map(text), key, value.map(text))
                    },
                )
                .collect(),
        )
    }

    #[test]
    fn values_are_read_as_git_config_describes() {
        let read = entries(
            "[Core]\n\tIgnoreCase = \"tr\\\"ue\" ; note\n\tbare\n[a \"Sub\"] k = v  w  \n[b.c]\nk=\\\n x\n",
        );
        let owned = |text: &str| text.to_owned();
        assert_eq!(
            read,
            Some(vec![
                (
                    owned("core"),
                    None,
                    owned("ignorecase"),
                    Some(owned("tr\"ue"))
                ),
                (owned("core"), None, owned("bare"), None),
                (
                    owned("a"),
                    Some(owned("Sub")),
                    owned("k"),
                    Some(owned("v  w"))
                ),
                (owned("b"), Some(owned("c")), owned("k"), Some(owned("x"))),
            ])
        );
    }

    #[test]
    fn what_git_refuses_does_not_parse() {
        assert_eq!(entries("[core\n\tignorecase = true\n"), None);
        assert_eq!(entries("[core]\n\tignorecase = \"true\n"), None);
        assert_eq!(entries("ignorecase = true\n"), None);
        assert_eq!(entries("[core]\n\tignore case = true\n"), None);
        assert_eq!(entries("[core]\n\tignorecase # note\n"), None);
        assert_eq!(entries("[core]\n\tignorecase = tru\\e\n"), None);
        assert_eq!(entries("[core]\n\t!ignorecase = true\n"), None);
        assert_eq!(entries("[]\n\tignorecase = true\n"), None);
        assert_eq!(entries("[a \"b\nc\"]\n\tx = 1\n"), None);
        assert_eq!(entries("[a \"b\"junk\n\tx = 1\n"), None);
        assert_eq!(entries("[a b\"]\n\tx = 1\n"), None);
    }

    /// Spaces before a quote are kept, so `true ""` is the value `true `,
    /// which git refuses as a boolean.
    #[test]
    fn spaces_before_a_quote_are_kept() {
        let value = entries("[core]\n\tignorecase = true \"\"\n")
            .and_then(|entries| entries.into_iter().next())
            .and_then(|(_, _, _, value)| value);
        assert_eq!(value.as_deref(), Some("true "));
        assert_eq!(boolean(value.as_deref().map(str::as_bytes)), None);
    }

    /// git keeps `\b` as a backspace byte, and reads `[a.b "c"]` as the
    /// section `a.b` with the subsection `c`.
    #[test]
    fn backspaces_and_dotted_sections_read_as_git_reads_them() {
        let owned = |text: &str| text.to_owned();
        assert_eq!(
            entries("[core]\n\tignorecase = falsee\\b\n[core.x \"y\"]\n\tignorecase\n"),
            Some(vec![
                (
                    owned("core"),
                    None,
                    owned("ignorecase"),
                    Some(owned("falsee\u{8}"))
                ),
                (owned("core.x"), Some(owned("y")), owned("ignorecase"), None),
            ])
        );
    }

    #[test]
    fn booleans_read_as_git_reads_them() {
        let read = |text: &str| boolean(Some(text.as_bytes()));
        assert_eq!(read("Yes"), Some(true));
        assert_eq!(read("off"), Some(false));
        assert_eq!(read(""), Some(false));
        assert_eq!(read("2"), Some(true));
        assert_eq!(read("-0"), Some(false));
        assert_eq!(read("+1"), Some(true));
        assert_eq!(read("1k"), Some(true));
        assert_eq!(read("0g"), Some(false));
        assert_eq!(read("99999999999"), None);
        assert_eq!(read("2g"), None);
        assert_eq!(read("17179869184g"), None);
        assert_eq!(read("0x0"), None);
        assert_eq!(read("010"), None);
        assert_eq!(read("falsee\u{8}"), None);
        assert_eq!(boolean(None), Some(true));
    }

    #[test]
    fn include_paths_resolve_as_git_resolves_them() {
        let dir = Path::new("/c");
        let home = Some(Path::new("/h"));
        assert_eq!(
            include_path(b"~/inc", dir, home),
            Some(PathBuf::from("/h/inc"))
        );
        assert_eq!(include_path(b"~/inc", dir, None), None);
        assert_eq!(include_path(b"~other/inc", dir, home), None);
        assert_eq!(include_path(b"", dir, home), None);
        assert_eq!(include_path(b"%(prefix)/inc", dir, home), None);
        assert_eq!(
            include_path(b"%(prefix)inc", dir, home),
            Some(PathBuf::from("/c/%(prefix)inc"))
        );
        assert_eq!(
            include_path(b"inc", dir, home),
            Some(PathBuf::from("/c/inc"))
        );
        assert_eq!(
            include_path(b"/abs", dir, home),
            Some(PathBuf::from("/abs"))
        );
    }

    fn env(vars: &[(&'static str, &str)]) -> Env {
        let vars: Vec<(&'static str, OsString)> = vars
            .iter()
            .map(|(name, value)| (*name, OsString::from(value)))
            .collect();
        Env::of(&vars)
    }

    #[test]
    fn user_files_are_found_where_git_looks() {
        let files = |vars: &[(&'static str, &str)]| user_files(&env(vars));
        let paths = |list: &[&str]| list.iter().map(PathBuf::from).collect::<Vec<_>>();
        assert_eq!(files(&[]), paths(&["/etc/gitconfig"]));
        assert_eq!(
            files(&[("GIT_CONFIG_NOSYSTEM", "1"), ("HOME", "/h")]),
            paths(&["/h/.config/git/config", "/h/.gitconfig"])
        );
        assert_eq!(
            files(&[
                ("GIT_CONFIG_NOSYSTEM", "no"),
                ("HOME", "/h"),
                ("XDG_CONFIG_HOME", "/x")
            ]),
            paths(&["/etc/gitconfig", "/x/git/config", "/h/.gitconfig"])
        );
        assert_eq!(
            files(&[
                ("GIT_CONFIG_SYSTEM", "/s"),
                ("GIT_CONFIG_GLOBAL", "/g"),
                ("HOME", "/h")
            ]),
            paths(&["/s", "/g"])
        );
    }

    #[test]
    fn a_global_config_that_cannot_be_located_is_unknown() {
        let fold = |vars: &[(&'static str, &str)]| Reading::user_from(&env(vars)).fold();
        assert_eq!(
            (
                fold(&[("GIT_CONFIG_NOSYSTEM", "1")]),
                fold(&[("GIT_CONFIG_NOSYSTEM", "1"), ("HOME", "")]),
                fold(&[
                    ("GIT_CONFIG_NOSYSTEM", "1"),
                    ("XDG_CONFIG_HOME", "/nonexistent-x")
                ]),
                fold(&[("GIT_CONFIG_NOSYSTEM", "1"), ("HOME", "/nonexistent-h")]),
                fold(&[
                    ("GIT_CONFIG_NOSYSTEM", "1"),
                    ("GIT_CONFIG_GLOBAL", "/nonexistent-g")
                ]),
            ),
            (
                Fold::Unknown,
                Fold::Unknown,
                Fold::Unknown,
                Fold::Off,
                Fold::Off
            )
        );
    }

    /// Write `files` under a new directory and return it.
    fn tree(files: &[(&str, &[u8])]) -> (tempfile::TempDir, PathBuf) {
        let tmp = tempfile::tempdir().expect("tmp");
        let dir = tmp.path().canonicalize().expect("dir");
        for (name, bytes) in files {
            let path = dir.join(name);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("dirs");
            std::fs::write(path, bytes).expect("file");
        }
        (tmp, dir)
    }

    /// The fold of a repository whose git dir holds `files`, `config`
    /// among them, with no user config.
    fn repo(files: &[(&str, &[u8])]) -> Fold {
        let (_tmp, dir) = tree(files);
        repo_fold(&dir, &dir)
    }

    #[test]
    fn a_repository_config_sets_the_fold() {
        assert_eq!(
            repo(&[("config", b"[core]\n\tignorecase = true\n")]),
            Fold::On
        );
        assert_eq!(repo(&[("config", b"[core]\n\tignorecase\n")]), Fold::On);
        assert_eq!(repo(&[("config", b"[core]\n\tignorecase = 2\n")]), Fold::On);
        assert_eq!(repo(&[("config", b"[core]\n\tignorecase =\n")]), Fold::Off);
        assert_eq!(repo(&[("config", b"[core]\n\tbare = true\n")]), Fold::Off);
        assert_eq!(
            repo(&[("config", b"[core.x \"y\"]\n\tignorecase = true\n")]),
            Fold::Off
        );
        assert_eq!(
            repo(&[
                ("config", b"[extensions]\n\tworktreeConfig = true\n"),
                ("config.worktree", b"[core]\n\tignorecase = true\n"),
            ]),
            Fold::On
        );
        assert_eq!(
            repo(&[
                ("config", b"[include]\n\tpath = inc\n"),
                ("inc", b"[core]\n\tignorecase = true\n"),
            ]),
            Fold::On
        );
    }

    #[test]
    fn what_the_reader_cannot_tell_is_unknown() {
        let cases: [(&str, &[(&str, &[u8])]); 12] = [
            (
                "not-boolean",
                &[("config", b"[core]\n\tignorecase = maybe\n")],
            ),
            (
                "backspace",
                &[("config", b"[core]\n\tignorecase = falsee\\b\n")],
            ),
            (
                "out-of-range",
                &[("config", b"[core]\n\tignorecase = 99999999999\n")],
            ),
            (
                "bad-escape",
                &[("config", b"[core]\n\tignorecase = tru\\e\n")],
            ),
            (
                "unclosed-quote",
                &[("config", b"[core]\n\tignorecase = \"true")],
            ),
            (
                "worktree-not-boolean",
                &[("config", b"[extensions]\n\tworktreeConfig = maybe\n")],
            ),
            ("include-no-value", &[("config", b"[include]\n\tpath\n")]),
            (
                "includeif-no-value",
                &[("config", b"[includeIf \"gitdir:/x\"]\n\tpath\n")],
            ),
            (
                "includeif-sets",
                &[
                    ("config", b"[includeIf \"gitdir:/x\"]\n\tpath = inc\n"),
                    ("inc", b"[core]\n\tignorecase = false\n"),
                ],
            ),
            (
                "includeif-unreadable",
                &[
                    ("config", b"[includeIf \"gitdir:/x\"]\n\tpath = dir\n"),
                    ("dir/x", b""),
                ],
            ),
            ("unreadable", &[("config/x", b"")]),
            (
                "self-include",
                &[("config", b"[include]\n\tpath = config\n")],
            ),
        ];
        for (name, files) in cases {
            assert_eq!((name, repo(files)), (name, Fold::Unknown));
        }
    }

    /// A value of 300,000 empty continuations, or 100,000 empty quote
    /// pairs, under the size limit, reads as git reads it, `true`, in time
    /// linear in its size.
    #[test]
    fn a_long_continued_or_quoted_value_reads_in_linear_time() {
        let mut continued = b"[core]\n\tignorecase = tr".to_vec();
        continued.extend(b"\\\n".repeat(300_000));
        continued.extend(b"ue\n");
        let mut quoted = b"[core]\n\tignorecase = t".to_vec();
        quoted.extend(b"\"\"".repeat(100_000));
        quoted.extend(b"rue\n");
        let start = std::time::Instant::now();
        assert_eq!(
            (
                repo(&[("config", &continued)]),
                repo(&[("config", &quoted)])
            ),
            (Fold::On, Fold::On)
        );
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
    }

    /// A config over the size limit is unknown, though it sets the value
    /// past the limit.
    #[test]
    fn a_config_too_large_to_read_is_unknown() {
        let mut big = b"[core]\n".to_vec();
        big.extend(std::iter::repeat_n(b'#', 1 << 20));
        big.extend(b"\n\tignorecase = true\n");
        assert_eq!(repo(&[("config", &big)]), Fold::Unknown);
    }

    /// A config that includes itself ten times on each line is read in a
    /// bounded number of files and gives an unknown fold.
    #[test]
    fn many_self_includes_stop_at_the_file_cap() {
        let mut config = "[core]\n\tignorecase = true\n[include]\n".to_owned();
        config.push_str(&"\tpath = config\n".repeat(10));
        let (_tmp, dir) = tree(&[("config", config.as_bytes())]);
        let start = std::time::Instant::now();
        assert_eq!(repo_fold(&dir, &dir), Fold::Unknown);
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
        let mut reading = Reading::default();
        reading.file(&dir.join("config"), 0);
        assert_eq!(reading.opened, 2);
    }

    /// A chain of distinct files, each including the next three times,
    /// stops at the file cap and gives an unknown fold.
    #[test]
    fn an_include_fan_out_stops_at_the_file_cap() {
        let (_tmp, dir) = tree(&[]);
        for level in 0..10 {
            let next = format!("\tpath = f{}\n", level + 1);
            let name = if level == 0 {
                "config".to_owned()
            } else {
                format!("f{level}")
            };
            std::fs::write(dir.join(name), format!("[include]\n{}", next.repeat(3))).expect("f");
        }
        std::fs::write(dir.join("f10"), "[core]\n\tignorecase = false\n").expect("last");
        let mut reading = Reading::default();
        reading.file(&dir.join("config"), 0);
        assert_eq!(
            (reading.unknown, reading.opened),
            (true, super::MAX_CONFIG_FILES)
        );
    }

    /// A chain of includes ten deep is read, as git reads it; at eleven
    /// git refuses, and the fold is unknown.
    #[test]
    fn an_include_chain_past_ten_deep_is_unknown() {
        let chain = |depth: usize| {
            let (_tmp, dir) = tree(&[]);
            for level in 0..depth {
                let line = format!("[include]\n\tpath = c{}\n", level + 1);
                std::fs::write(dir.join(format!("c{level}")), line).expect("include");
            }
            std::fs::write(
                dir.join(format!("c{depth}")),
                "[core]\n\tignorecase = false\n",
            )
            .expect("last");
            let mut reading = Reading::default();
            reading.file(&dir.join("c0"), 0);
            reading.fold()
        };
        assert_eq!((chain(10), chain(11)), (Fold::Off, Fold::Unknown));
    }

    /// The depth limit and the file cap count `includeIf` as they count
    /// `include`: eleven deep is unknown, and a fan-out stops at the cap.
    #[test]
    fn include_if_counts_toward_the_depth_limit_and_file_cap() {
        let chain = |depth: usize| {
            let (_tmp, dir) = tree(&[]);
            for level in 0..depth {
                let line = format!("[includeIf \"gitdir:/x/\"]\n\tpath = c{}\n", level + 1);
                std::fs::write(dir.join(format!("c{level}")), line).expect("include");
            }
            std::fs::write(dir.join(format!("c{depth}")), "[user]\n\tname = x\n").expect("last");
            let mut reading = Reading::default();
            reading.file(&dir.join("c0"), 0);
            reading.fold()
        };
        assert_eq!((chain(10), chain(11)), (Fold::Off, Fold::Unknown));

        let (_tmp, dir) = tree(&[]);
        for level in 0..10 {
            let next = format!("\tpath = f{}\n", level + 1);
            let name = if level == 0 {
                "config".to_owned()
            } else {
                format!("f{level}")
            };
            let text = format!("[includeIf \"gitdir:/x/\"]\n{}", next.repeat(3));
            std::fs::write(dir.join(name), text).expect("f");
        }
        std::fs::write(dir.join("f10"), "[user]\n\tname = x\n").expect("last");
        let mut reading = Reading::default();
        reading.file(&dir.join("config"), 0);
        assert_eq!(
            (reading.unknown, reading.opened),
            (true, super::MAX_CONFIG_FILES)
        );
    }

    /// Two files that include each other loop, which git refuses.
    #[test]
    fn an_include_loop_is_unknown() {
        let (_tmp, dir) = tree(&[]);
        let inc = dir.join("inc");
        let line = format!("[include]\n\tpath = {}\n", inc.display());
        std::fs::write(&inc, &line).expect("inc");
        std::fs::write(dir.join("config"), &line).expect("config");
        assert_eq!(repo_fold(&dir, &dir), Fold::Unknown);
    }

    /// `extensions.worktreeConfig` counts only in the repository's own
    /// config, as git reads it.
    #[test]
    fn a_user_worktree_extension_does_not_read_the_worktree_config() {
        let (_tmp, dir) = tree(&[
            (
                "home/.gitconfig",
                b"[extensions]\n\tworktreeConfig = true\n",
            ),
            ("config", b""),
            ("config.worktree", b"[core]\n\tignorecase = true\n"),
        ]);
        let home = dir.join("home");
        let mut reading = Reading::user_from(&env(&[
            ("GIT_CONFIG_NOSYSTEM", "1"),
            ("HOME", home.to_str().expect("utf-8")),
        ]));
        reading.in_repo = true;
        reading.file(&dir.join("config"), 0);
        assert_eq!(reading.worktree_config, None);
    }

    /// The fold the system and global configs `vars` name give, with
    /// `files` written under a new directory, `{dir}` in a value standing
    /// for it. The directory is not canonical, as in a user's environment:
    /// a Windows `\\?\` path cannot hold the `/` a value adds.
    fn user(vars: &[(&'static str, &str)], files: &[(&str, &[u8])]) -> Fold {
        let (tmp, _) = tree(files);
        let base = tmp.path().to_str().expect("utf-8");
        let vars: Vec<(&'static str, String)> = vars
            .iter()
            .map(|(name, value)| (*name, value.replace("{dir}", base)))
            .collect();
        let vars: Vec<(&'static str, &str)> = vars
            .iter()
            .map(|(name, value)| (*name, value.as_str()))
            .collect();
        Reading::user_from(&env(&vars)).fold()
    }

    #[test]
    fn user_configs_set_the_fold_where_git_finds_them() {
        let on: &[u8] = b"[core]\n\tignorecase = true\n";
        let nosystem = ("GIT_CONFIG_NOSYSTEM", "1");
        let home = ("HOME", "{dir}");
        assert_eq!(user(&[nosystem, home], &[(".gitconfig", on)]), Fold::On);
        assert_eq!(
            user(&[nosystem, home], &[(".config/git/config", on)]),
            Fold::On
        );
        assert_eq!(
            user(
                &[nosystem, home, ("XDG_CONFIG_HOME", "{dir}/x")],
                &[("x/git/config", on)]
            ),
            Fold::On
        );
        assert_eq!(
            user(
                &[nosystem, home],
                &[(".gitconfig", b"[include]\n\tpath = ~/inc\n"), ("inc", on)]
            ),
            Fold::On
        );
        assert_eq!(
            user(
                &[nosystem, home, ("GIT_CONFIG_GLOBAL", "{dir}/g")],
                &[("g", on)]
            ),
            Fold::On
        );
        assert_eq!(
            user(
                &[nosystem, home, ("GIT_CONFIG_GLOBAL", "{dir}/g")],
                &[(".gitconfig", on)]
            ),
            Fold::Off
        );
        let system = ("GIT_CONFIG_SYSTEM", "{dir}/sys");
        let no_global = ("GIT_CONFIG_GLOBAL", "/dev/null");
        assert_eq!(user(&[system, no_global], &[("sys", on)]), Fold::On);
        assert_eq!(
            user(&[system, no_global, nosystem], &[("sys", on)]),
            Fold::Off
        );
        assert_eq!(user(&[nosystem, no_global], &[]), Fold::Off);
    }

    #[test]
    fn settings_from_the_environment_are_unknown() {
        let base = [
            ("GIT_CONFIG_NOSYSTEM", "1"),
            ("GIT_CONFIG_GLOBAL", "/dev/null"),
        ];
        for name in ["GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS"] {
            let vars = [base[0], base[1], (name, "1")];
            assert_eq!((name, user(&vars, &[])), (name, Fold::Unknown));
        }
        assert_eq!(
            user(&[base[0], base[1], ("GIT_CONFIG_COUNT", "")], &[]),
            Fold::Off
        );
    }
}
