//! File ignore patterns for context management.
//!
//! `.caliche_ignore` is read as the walks read it: as git reads an ignore
//! file and as the `ignore` crate reads it, a path hidden when either
//! reading hides it, with case folding as the repository's git config
//! says.

use anyhow::Result;
use caliche::agent::tools::{IgnoreFile, ignore_fold};
use std::path::{Component, Path, PathBuf};

/// Check if a file should be ignored based on `.caliche_ignore` patterns.
///
/// Uses gitignore semantics (wildcards, leading `/`, directory-only `trailing/`,
/// negation with `!`, `**` recursive globs, comments with `#`).
pub fn should_ignore_file(path: &Path, project_root: &Path) -> bool {
    let ignore_file = project_root.join(".caliche_ignore");
    let bytes = match std::fs::read(&ignore_file) {
        Ok(bytes) => bytes,
        Err(err) => {
            if err.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!("Failed to read {}: {err}", ignore_file.display());
            }
            return false;
        }
    };
    let matcher = IgnoreFile::parse(project_root, &bytes);
    if hidden_parent(&matcher, path, project_root) {
        return true;
    }
    let is_dir = project_root.join(path).is_dir();
    matcher.decide(path, is_dir, ignore_fold(&fold_dir(path, project_root))) == Some(true)
}

/// Whether a directory between `project_root` and `path` is hidden, checked
/// from the top down. The walks never enter a hidden directory, so nothing
/// below it is listed, and as in git a later negation of `path` does not
/// bring it back. Each directory is decided as a directory, since `path`
/// lies inside it.
///
/// `path` is placed below the root three ways, and it is hidden when any
/// placement finds a hidden directory:
/// - by name: joined onto the root with `.` and `..` removed, so a
///   spelling such as `x/../secrets` or `../<root>/secrets` is read as the
///   directories it names;
/// - on disk: its parent resolved, against the resolved root, so a link
///   inside the root to a hidden directory is read;
/// - from the root: the nearest directory above the parent, by name, that
///   resolves to the root, then the names below it as written. So another
///   spelling of the root (a symlink to it, `/tmp` against `/private/tmp`)
///   is read even where a symlinked hidden directory below it leads out of
///   the root.
///
/// Each reads a case the other two miss. A path outside the root under
/// all three is decided by its own name only.
fn hidden_parent(matcher: &IgnoreFile, path: &Path, project_root: &Path) -> bool {
    let full = project_root.join(path);
    let Some(parent) = full.parent() else {
        return false;
    };
    let by_name = lexically_normal(parent)
        .strip_prefix(lexically_normal(project_root))
        .ok()
        .map(Path::to_path_buf);
    let resolved_root = project_root.canonicalize().ok();
    let on_disk = parent
        .canonicalize()
        .ok()
        .zip(resolved_root.as_deref())
        .and_then(|(dir, root)| dir.strip_prefix(root).ok().map(Path::to_path_buf));
    let from_root = resolved_root.as_deref().and_then(|root| {
        let named = lexically_normal(parent);
        let anchor = named.ancestors().find(|dir| {
            dir.canonicalize()
                .is_ok_and(|resolved| resolved.as_path() == root)
        })?;
        named.strip_prefix(anchor).ok().map(Path::to_path_buf)
    });
    [by_name, on_disk, from_root]
        .iter()
        .flatten()
        .any(|rel| hidden_dir_on(matcher, rel, project_root))
}

/// Whether a directory on `rel`, a path of plain names below
/// `project_root`, is hidden, from the top down.
fn hidden_dir_on(matcher: &IgnoreFile, rel: &Path, project_root: &Path) -> bool {
    if !rel
        .components()
        .all(|part| matches!(part, Component::Normal(_)))
    {
        return false;
    }
    let mut dir = project_root.to_path_buf();
    rel.components().any(|part| {
        dir.push(part);
        matcher.decide(&dir, true, ignore_fold(&fold_dir(&dir, project_root))) == Some(true)
    })
}

/// `path` with `.` dropped and each `..` taking off the name before it,
/// without reading the disk. A `..` at the top of an absolute path stays
/// at the top; one at the start of a relative path is kept.
fn lexically_normal(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !out.has_root() {
                    out.push(part);
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// The directory whose repository decides how `path` folds case: the
/// innermost existing directory above it. The walks check an entry, a
/// repository's own root among them, with its parent's rules, as git
/// does. A relative `path` is relative to `project_root`.
fn fold_dir(path: &Path, project_root: &Path) -> PathBuf {
    let full = project_root.join(path);
    full.ancestors()
        .skip(1)
        .find(|dir| dir.is_dir())
        .map_or_else(|| project_root.to_path_buf(), Path::to_path_buf)
}

/// Load the raw pattern lines from `.caliche_ignore` for display/inspection.
///
/// This is intentionally lossy; the canonical matcher used at runtime is the
/// one [`should_ignore_file`] reads.
pub fn load_ignore_patterns(project_root: &Path) -> Result<Vec<String>> {
    let ignore_file = project_root.join(".caliche_ignore");

    if !ignore_file.exists() {
        return Ok(Vec::new());
    }

    let content = std::fs::read_to_string(&ignore_file)?;
    let patterns: Vec<String> = content
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();

    Ok(patterns)
}

#[cfg(test)]
mod tests {
    use super::should_ignore_file;
    use std::collections::BTreeSet;
    use std::path::Path;

    /// `.caliche_ignore` content read in a way a plain text read does not,
    /// and the files each case adds next to `a.secret` and `ok.rs`.
    const CASES: [(&str, &[u8], &[&str]); 46] = [
        ("plain", b"*.secret\n", &[]),
        ("bad-pattern", b"[z-a]\n*.secret\n", &[]),
        ("bom", b"\xEF\xBB\xBF*.secret\n", &[]),
        ("bad-before", b"# caf\xE9\n*.secret\n", &[]),
        ("bad-after", b"*.secret\n# caf\xE9\n", &[]),
        ("crlf", b"*.secret\r\n", &[]),
        ("space-crlf", b"sp\\ \r\n", &["sp "]),
        ("nul", b"*.secret\0junk\n", &[]),
        ("tab", b"a.secret\t\n", &["a.secret\t"]),
        ("esc-tab", b"a.secret\\\t\n", &["a.secret\t"]),
        (
            "ideo-space",
            b"a.secret\xE3\x80\x80\n",
            &["a.secret\u{3000}"],
        ),
        ("trail-spaces", b"*.secret  \n", &[]),
        ("space-esc-space", b"a \\ \n", &["a", "a  "]),
        (
            "bad-negation",
            b"*.txt\n!caf\xE9.txt\n",
            &["caf\u{FFFD}.txt"],
        ),
        ("braces", b"a{b}.secret\n", &["a{b}.secret", "ab.secret"]),
        ("braces-comma", b"x{y,z}\n", &["x{y,z}", "xy"]),
        ("esc-in-class", b"a[\\]]b\n", &["a]b"]),
        ("neg-brace", b"x*\n!x{y}\n", &["x{y}", "xy"]),
        (
            "neg-after-tab",
            b"secret.env\t\n!s[[:alpha:]]cret.env\n",
            &["secret.env"],
        ),
        (
            "neg-posix-space",
            b"*.env\n!a[[:space:]].env\n",
            &["a .env", "ab.env"],
        ),
        ("neg-unclosed", b"*.c\n!a[b.c\n", &["a[b.c"]),
        ("bad-then-brace", b"\xff\nx{y,z}\n", &["xy", "x{y,z}"]),
        ("bom-brace", b"\xEF\xBB\xBFx{y,z}\n", &["xy", "x{y,z}"]),
        ("crlf-brace", b"x{y,z}\r\n", &["xy", "x{y,z}"]),
        ("negated-tab", b"*.secret\n!a.secret\t\n", &["a.secret\t"]),
        ("negation", b"*.c\n!keep.c\n", &["keep.c", "x.c"]),
        ("negation-star", b"*\n!*.c\n", &["x.c", "x.h"]),
        (
            "negation-esc-class",
            b"*.c\n!a[\\x]b.c\n",
            &["axb.c", "ayb.c"],
        ),
        (
            "negation-posix-dash",
            b"*.c\n!a[[:digit:]-]b.c\n",
            &["a1b.c", "a-b.c", "ayb.c"],
        ),
        ("negation-brace", b"*.c\n!{a}.c\n", &["{a}.c", "a.c"]),
        ("negation-escape", b"*.c\n!\\k.c\n", &["k.c"]),
        (
            "negation-esc-dash",
            b"*.env\n!a[\\-].env\n",
            &["a-.env", "ab.env"],
        ),
        (
            "negation-posix-unknown",
            b"*.env\n!a[[:foo:]].env\n",
            &["af.env", "ab.env"],
        ),
        (
            "negation-posix-dash-end",
            b"*.env\n!a[[:alpha:]-].env\n",
            &["ab.env", "a-.env", "a1.env"],
        ),
        ("negation-brace-comma", b"x*\n!x{y,z}\n", &["x{y,z}", "xy"]),
        ("negation-esc-close", b"a*\n!a[\\]]\n", &["a]", "a\\"]),
        ("negation-trail-space", b"a*\n!a \n", &["a", "a "]),
        ("negation-crlf", b"a*\r\n!ab\r\n", &["ab", "ab\r"]),
        ("negation-nul", b"a*\n!ab\0c\n", &["ab", "abc"]),
        (
            "negation-brace-tab",
            b"a*\n!a{b}\t\n",
            &["a{b}\t", "ab", "a{b}"],
        ),
        (
            "negation-posix-alpha",
            b"a*\n!a[[:alpha:]]\n",
            &["ab", "a1"],
        ),
        (
            "negation-posix-space",
            b"*.c\n!a[[:space:]]b.c\n",
            &["a b.c", "ayb.c"],
        ),
        ("posix-upper-name", b"x[[:alpha:]]y\n", &["xAy", "x1y"]),
        ("posix", b"a[[:alpha:]]b\n", &["axb", "a1b"]),
        ("posix-bad", b"a[[:alpha:]\xE9]b\n", &["axb", "a1b"]),
        (
            "mixed",
            b"[z-a]\n*.txt\n# caf\xE9\n!caf\xE9.txt\n*.secret\r\n",
            &["caf\u{FFFD}.txt"],
        ),
    ];

    /// A `git` command for the oracle: no system or global config, no
    /// inherited variable that points it at another repository, and no
    /// way to reach a network, since ssh fails and git never prompts.
    fn oracle_git() -> std::process::Command {
        let mut command = caliche::policy::git_command();
        command
            .env("GIT_SSH_COMMAND", "false")
            .env("GIT_TERMINAL_PROMPT", "0");
        command
    }

    /// The files of `dir` that git lists as untracked when `content` is
    /// its `.gitignore`.
    fn git_listed(dir: &Path, content: &[u8]) -> BTreeSet<String> {
        std::fs::write(dir.join(".gitignore"), content).expect(".gitignore");
        let init = oracle_git()
            .args(["init", "-q"])
            .current_dir(dir)
            .status()
            .expect("git init");
        assert!(init.success());
        let output = oracle_git()
            .args(["-c", "core.excludesFile=", "-c", "core.ignorecase=false"])
            .args(["ls-files", "--others"])
            .args(["--exclude-standard", "-z"])
            .current_dir(dir)
            .output()
            .expect("git ls-files");
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout)
            .expect("utf-8 names")
            .split('\0')
            .filter(|name| !name.is_empty() && !name.starts_with('.'))
            .map(str::to_owned)
            .collect()
    }

    /// One case where `should_ignore_file` and its references disagree.
    #[derive(Debug, PartialEq, Eq)]
    struct Difference {
        case: &'static str,
        /// Files a reference hides that `should_ignore_file` keeps.
        leaks: Vec<String>,
        /// Files `should_ignore_file` hides that no reference hides.
        over: Vec<String>,
    }

    /// Whether Windows can store a file called `name` as spelled: no
    /// control character, no `\` (a separator there), and no space at the
    /// end.
    fn windows_holds(name: &str) -> bool {
        !name.ends_with(' ') && !name.chars().any(|ch| ch.is_control() || ch == '\\')
    }

    /// The cases a Windows run leaves out, so no other one is lost there.
    #[test]
    fn windows_leaves_out_only_the_cases_it_cannot_store() {
        let left_out: Vec<&str> = CASES
            .iter()
            .filter(|(_, _, extra)| !extra.iter().all(|name| windows_holds(name)))
            .map(|(case, _, _)| *case)
            .collect();
        assert_eq!(
            left_out,
            [
                "space-crlf",
                "tab",
                "esc-tab",
                "space-esc-space",
                "negated-tab",
                "negation-esc-close",
                "negation-trail-space",
                "negation-crlf",
                "negation-brace-tab",
            ]
        );
    }

    /// For each case, with `content` as the `.caliche_ignore`: the files a
    /// reference hides that `should_ignore_file` keeps, and the files it
    /// hides that no reference hides. git never reads `.caliche_ignore`, so
    /// a file is hidden by the references when git hides it with the same
    /// content as a `.gitignore`, or when the `ignore` crate's own reader
    /// of the file hides it.
    ///
    /// Windows cannot store the names of some cases, so it leaves those
    /// out ([`windows_holds`]).
    fn differences() -> Vec<Difference> {
        let mut rows = Vec::new();
        for (case, content, extra) in CASES {
            if cfg!(windows) && !extra.iter().all(|name| windows_holds(name)) {
                continue;
            }
            let mut files = vec!["a.secret", "ok.rs"];
            files.extend(extra);
            let git_dir = tempfile::tempdir().expect("git dir");
            let caliche_dir = tempfile::tempdir().expect("caliche dir");
            let git_root = git_dir.path().canonicalize().expect("git root");
            let root = caliche_dir.path().canonicalize().expect("caliche root");
            for name in &files {
                std::fs::write(git_root.join(name), "x").expect("file");
                std::fs::write(root.join(name), "x").expect("file");
            }
            let git = git_listed(&git_root, content);
            let file = root.join(".caliche_ignore");
            std::fs::write(&file, content).expect(".caliche_ignore");
            let mut builder = ignore::gitignore::GitignoreBuilder::new(&root);
            let _ = builder.add(&file);
            let reader = builder.build().expect("crate reader");
            let hidden_by_ref = |name: &str| {
                !git.contains(name) || reader.matched(root.join(name), false).is_ignore()
            };
            let hidden = |name: &str| should_ignore_file(&root.join(name), &root);
            let leaks: Vec<String> = files
                .iter()
                .filter(|name| !hidden(name) && hidden_by_ref(name))
                .map(|name| (*name).to_owned())
                .collect();
            let over: Vec<String> = files
                .iter()
                .filter(|name| hidden(name) && !hidden_by_ref(name))
                .map(|name| (*name).to_owned())
                .collect();
            if !leaks.is_empty() || !over.is_empty() {
                rows.push(Difference { case, leaks, over });
            }
        }
        rows
    }

    /// `.caliche_ignore` hides exactly what its references hide, in every
    /// case: patterns that do not parse, lines that are not UTF-8, NULs,
    /// trailing whitespace, braces, unclosed classes, backslashes in
    /// classes, POSIX classes and the negations of each.
    ///
    /// Limit: the crate half of the reference is also half of the reader
    /// under test, so only the git half can show a file the reader hides
    /// wrongly.
    #[test]
    fn the_caliche_ignore_file_hides_what_its_references_hide() {
        if rerun_without_git_config(
            "core::ignore::tests::the_caliche_ignore_file_hides_what_its_references_hide",
        ) {
            return;
        }
        assert_eq!(differences(), Vec::<Difference>::new());
    }

    /// Write `files` under a new directory and return it, canonical.
    fn tree(files: &[(&str, &str)]) -> (tempfile::TempDir, std::path::PathBuf) {
        let tmp = tempfile::tempdir().expect("tmp");
        let top = tmp.path().canonicalize().expect("top");
        for (name, content) in files {
            let path = top.join(name);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("dirs");
            std::fs::write(path, content).expect("file");
        }
        (tmp, top)
    }

    /// A relative path, with or without `./`, is read below the project
    /// root, as the `ignore` crate reads one; a glob that starts with `.`
    /// yields such paths.
    #[test]
    fn relative_paths_are_read_below_the_root() {
        let (_tmp, root) = tree(&[(".caliche_ignore", "*.secret\n"), ("a.secret", "x")]);
        let hidden = |path: &str| should_ignore_file(Path::new(path), &root);
        assert_eq!(
            (
                should_ignore_file(&root.join("a.secret"), &root),
                hidden("a.secret"),
                hidden("./a.secret"),
                hidden("ok.rs"),
            ),
            (true, true, true, false)
        );
    }

    /// A pattern that ends in `/` hides a directory and not a file of the
    /// same name.
    #[test]
    fn a_directory_pattern_hides_only_directories() {
        let (_tmp, root) = tree(&[
            (".caliche_ignore", "build/\nout/\n"),
            ("build/a.rs", "x"),
            ("out", "x"),
        ]);
        assert_eq!(
            (
                should_ignore_file(&root.join("build"), &root),
                should_ignore_file(&root.join("out"), &root),
            ),
            (true, false)
        );
    }

    /// A file inside a hidden directory is hidden, at any depth and given
    /// either way, as a glob such as `secrets/*` yields it; the walks never
    /// list it. A file beside the directory stays visible.
    #[test]
    fn a_file_inside_a_hidden_directory_is_hidden() {
        let (_tmp, root) = tree(&[
            (".caliche_ignore", "secrets/\n"),
            ("secrets/a.key", "x"),
            ("secrets/deep/b.key", "x"),
            ("ok.rs", "x"),
        ]);
        let hidden = |path: &str| should_ignore_file(Path::new(path), &root);
        assert_eq!(
            (
                should_ignore_file(&root.join("secrets/a.key"), &root),
                should_ignore_file(&root.join("secrets/deep/b.key"), &root),
                hidden("secrets/a.key"),
                hidden("./secrets/deep/b.key"),
                should_ignore_file(&root.join("ok.rs"), &root),
            ),
            (true, true, true, true, false)
        );
    }

    /// As in git, a negation of a file does not bring it back out of a
    /// hidden directory.
    #[test]
    fn a_negation_does_not_reopen_a_hidden_directory() {
        let (_tmp, root) = tree(&[
            (".caliche_ignore", "secrets/\n!secrets/a.key\n"),
            ("secrets/a.key", "x"),
        ]);
        assert!(should_ignore_file(&root.join("secrets/a.key"), &root));
    }

    /// A hidden directory that is a symlink still hides what is under it:
    /// the path is decided as given, not where the link leads.
    #[cfg(unix)]
    #[test]
    fn a_symlinked_hidden_directory_still_hides_its_files() {
        let (_tmp, top) = tree(&[
            ("project/.caliche_ignore", "secrets/\n"),
            ("vault/a.key", "x"),
        ]);
        let root = top.join("project");
        std::os::unix::fs::symlink(top.join("vault"), root.join("secrets")).expect("symlink");
        assert!(should_ignore_file(&root.join("secrets/a.key"), &root));
    }

    /// A `..` that climbs back into the root, or out of a directory inside
    /// it, does not get past a hidden directory, given relative, with `./`
    /// or absolute. A file it leads to beside the directory stays visible.
    #[test]
    fn a_dotdot_spelling_does_not_get_past_a_hidden_directory() {
        let (_tmp, top) = tree(&[
            ("proj/.caliche_ignore", "secrets/\n"),
            ("proj/secrets/a.key", "x"),
            ("proj/x/keep.rs", "x"),
            ("proj/ok.rs", "x"),
        ]);
        let root = top.join("proj");
        let hidden = |path: &str| should_ignore_file(Path::new(path), &root);
        assert_eq!(
            (
                hidden("../proj/secrets/a.key"),
                hidden("./x/../secrets/a.key"),
                hidden("x/../secrets/a.key"),
                should_ignore_file(&root.join("x/../secrets/a.key"), &root),
                hidden("x/../ok.rs"),
            ),
            (true, true, true, true, false)
        );
    }

    /// A `..` spelling of a hidden directory that is a symlink to a place
    /// outside the root is read by name, so it still hides the file.
    #[cfg(unix)]
    #[test]
    fn a_dotdot_spelling_of_a_symlinked_hidden_directory_is_hidden() {
        let (_tmp, top) = tree(&[
            ("proj/.caliche_ignore", "secrets/\n"),
            ("proj/x/keep.rs", "x"),
            ("vault/a.key", "x"),
        ]);
        let root = top.join("proj");
        std::os::unix::fs::symlink(top.join("vault"), root.join("secrets")).expect("symlink");
        assert_eq!(
            (
                should_ignore_file(Path::new("../proj/secrets/a.key"), &root),
                should_ignore_file(&root.join("x/../secrets/a.key"), &root),
            ),
            (true, true)
        );
    }

    /// Another spelling of the root, through a symlink to it, still hides
    /// what is in a hidden directory: given the root by one spelling and
    /// the path by the other, either way round. On macOS a temporary
    /// directory has the same two spellings, `/tmp` and `/private/tmp`.
    #[cfg(unix)]
    #[test]
    fn another_spelling_of_the_root_still_hides() {
        let (_tmp, top) = tree(&[
            ("proj/.caliche_ignore", "secrets/\n"),
            ("proj/secrets/a.key", "x"),
            ("proj/ok.rs", "x"),
        ]);
        let root = top.join("proj");
        let link = top.join("link");
        std::os::unix::fs::symlink(&root, &link).expect("symlink");
        assert_eq!(
            (
                should_ignore_file(&link.join("secrets/a.key"), &root),
                should_ignore_file(&root.join("secrets/a.key"), &link),
                should_ignore_file(&link.join("ok.rs"), &root),
            ),
            (true, true, false)
        );
    }

    /// Another spelling of the root, combined with a hidden directory that
    /// is a symlink out of the root, still hides the file: given the root
    /// by one spelling and the path by the other, either way round, and
    /// with `..` through the other spelling.
    #[cfg(unix)]
    #[test]
    fn another_root_spelling_with_a_symlinked_hidden_directory_still_hides() {
        let (_tmp, top) = tree(&[
            ("proj/.caliche_ignore", "secrets/\n"),
            ("proj/ok.rs", "x"),
            ("vault/a.key", "x"),
        ]);
        let root = top.join("proj");
        let link = top.join("link");
        std::os::unix::fs::symlink(top.join("vault"), root.join("secrets")).expect("secrets");
        std::os::unix::fs::symlink(&root, &link).expect("link");
        assert_eq!(
            (
                should_ignore_file(&link.join("secrets/a.key"), &root),
                should_ignore_file(Path::new("../link/secrets/a.key"), &root),
                should_ignore_file(&root.join("secrets/a.key"), &link),
                should_ignore_file(&link.join("ok.rs"), &root),
            ),
            (true, true, true, false)
        );
    }

    /// A link inside the root, under a name that is not hidden, to a hidden
    /// directory still hides what the directory holds.
    #[cfg(unix)]
    #[test]
    fn a_link_inside_the_root_to_a_hidden_directory_hides_its_files() {
        let (_tmp, root) = tree(&[
            (".caliche_ignore", "secrets/\n"),
            ("secrets/a.key", "x"),
            ("ok.rs", "x"),
        ]);
        std::os::unix::fs::symlink(root.join("secrets"), root.join("alias")).expect("alias");
        assert_eq!(
            (
                should_ignore_file(&root.join("alias/a.key"), &root),
                should_ignore_file(&root.join("ok.rs"), &root),
            ),
            (true, false)
        );
    }

    /// A hidden name for a symlink back to the root itself hides what is
    /// reached through it, spelled with `..` too, though the file it leads
    /// to is visible under its own path.
    #[cfg(unix)]
    #[test]
    fn a_hidden_name_for_a_link_to_the_root_hides_what_it_reaches() {
        let (_tmp, root) = tree(&[
            (".caliche_ignore", "secrets/\n"),
            ("a.key", "x"),
            ("x/keep.rs", "x"),
        ]);
        std::os::unix::fs::symlink(&root, root.join("secrets")).expect("secrets");
        assert_eq!(
            (
                should_ignore_file(&root.join("x/../secrets/a.key"), &root),
                should_ignore_file(&root.join("a.key"), &root),
            ),
            (true, false)
        );
    }

    /// A path outside the project root is decided by its own name only, as
    /// before: a directory of the same name as a hidden one does not hide
    /// it, while a pattern that names the file still does.
    #[test]
    fn a_path_outside_the_root_is_decided_by_its_own_name() {
        let (_tmp, top) = tree(&[
            ("project/.caliche_ignore", "secrets/\n*.secret\n"),
            ("other/secrets/b.txt", "x"),
            ("other/c.secret", "x"),
        ]);
        let root = top.join("project");
        assert_eq!(
            (
                should_ignore_file(&top.join("other/secrets/b.txt"), &root),
                should_ignore_file(&top.join("other/c.secret"), &root),
                should_ignore_file(Path::new("../other/secrets/b.txt"), &root),
            ),
            (false, true, false)
        );
    }

    /// Letters fold as the walks fold them: as the config of the innermost
    /// `.git` above the path says, a `.jj` alone not counting, else unset,
    /// which is no folding. A repository nested below the project root
    /// folds its own paths.
    #[test]
    fn the_reader_folds_case_as_the_walks_do() {
        if rerun_without_git_config("core::ignore::tests::the_reader_folds_case_as_the_walks_do") {
            return;
        }
        let fold = "[core]\n\tignorecase = true\n";
        let rule = "SECRET.env\n";
        let (_a, repo) = tree(&[
            GIT_DIR[0],
            GIT_DIR[1],
            GIT_DIR[2],
            (".git/config", fold),
            (".caliche_ignore", rule),
            ("secret.env", "x"),
        ]);
        let (_b, top) = tree(&[
            GIT_DIR[0],
            GIT_DIR[1],
            GIT_DIR[2],
            (".git/config", fold),
            ("proj/.jj/x", ""),
            ("proj/.caliche_ignore", rule),
            ("proj/secret.env", "x"),
        ]);
        let (_c, plain) = tree(&[(".caliche_ignore", rule), ("secret.env", "x")]);
        let (_d, inner) = tree(&[
            GIT_DIR[0],
            GIT_DIR[1],
            GIT_DIR[2],
            (".git/config", fold),
            ("proj/.git/HEAD", GIT_DIR[0].1),
            ("proj/.git/objects/.keep", ""),
            ("proj/.git/refs/.keep", ""),
            ("proj/.git/config", "[core]\n\tignorecase = false\n"),
            ("proj/.caliche_ignore", rule),
            ("proj/secret.env", "x"),
        ]);
        let (_e, outer) = tree(&[
            GIT_DIR[0],
            GIT_DIR[1],
            GIT_DIR[2],
            (".git/config", "[core]\n\tignorecase = false\n"),
            (".caliche_ignore", rule),
            ("secret.env", "x"),
            ("vendor/x/.git/HEAD", GIT_DIR[0].1),
            ("vendor/x/.git/objects/.keep", ""),
            ("vendor/x/.git/refs/.keep", ""),
            ("vendor/x/.git/config", fold),
            ("vendor/x/secret.env", "x"),
        ]);
        let proj = top.join("proj");
        let inner = inner.join("proj");
        assert_eq!(
            (
                should_ignore_file(&repo.join("secret.env"), &repo),
                should_ignore_file(&proj.join("secret.env"), &proj),
                should_ignore_file(&plain.join("secret.env"), &plain),
                should_ignore_file(&inner.join("secret.env"), &inner),
                should_ignore_file(&outer.join("secret.env"), &outer),
                should_ignore_file(&outer.join("vendor/x/secret.env"), &outer),
                should_ignore_file(Path::new("vendor/x/secret.env"), &outer),
            ),
            (true, true, false, false, false, true, true)
        );
    }

    /// The entries that make `.git` a directory git takes as a git
    /// directory: a `HEAD`, `objects` and `refs`.
    const GIT_DIR: [(&str, &str); 3] = [
        (".git/HEAD", "ref: refs/heads/main\n"),
        (".git/objects/.keep", ""),
        (".git/refs/.keep", ""),
    ];

    /// A repository made by `git init` at `dir`, with `core.ignorecase`
    /// set to `fold`.
    fn git_repo(dir: &Path, fold: bool) {
        std::fs::create_dir_all(dir).expect("repo dir");
        for args in [
            vec!["init", "-q"],
            vec![
                "config",
                "core.ignorecase",
                if fold { "true" } else { "false" },
            ],
        ] {
            let status = oracle_git()
                .args(&args)
                .current_dir(dir)
                .status()
                .expect("git");
            assert!(status.success(), "git {args:?}");
        }
    }

    /// Whether git ignores `path` below `root`, with `root`'s
    /// `.gitignore`.
    fn git_ignores(root: &Path, path: &str) -> bool {
        let output = oracle_git()
            .args(["-c", "core.excludesFile=", "check-ignore", "-q", path])
            .current_dir(root)
            .output()
            .expect("git check-ignore");
        match output.status.code() {
            Some(0) => true,
            Some(1) => false,
            _ => panic!("{output:?}"),
        }
    }

    /// The reader folds case by the repository git discovers for a path:
    /// a `.git` directory that git does not take as a git directory is
    /// walked past to the repository above, and a nested repository's own
    /// root is checked with the rules above it, as git checks it. Each row
    /// is (case, path, git ignores it, the reader ignores it), with the
    /// same patterns in `.gitignore` and `.caliche_ignore`.
    #[test]
    fn the_reader_folds_as_git_discovers_repositories() {
        if rerun_without_git_config(
            "core::ignore::tests::the_reader_folds_as_git_discovers_repositories",
        ) {
            return;
        }
        let tmp = tempfile::tempdir().expect("tmp");
        let top = tmp.path().canonicalize().expect("top");
        let stray = top.join("stray");
        git_repo(&stray, true);
        std::fs::create_dir_all(stray.join("vendor/x/.git")).expect("stray .git");
        for (name, content) in [
            ("vendor/x/.git/stray", "x"),
            ("vendor/x/secret.env", "x"),
            ("vendor/x/Exact.env", "x"),
        ] {
            std::fs::write(stray.join(name), content).expect("file");
        }
        let nested = top.join("nested");
        git_repo(&nested, true);
        git_repo(&nested.join("vendor/x"), false);
        let reverse = top.join("reverse");
        git_repo(&reverse, false);
        git_repo(&reverse.join("vendor/x"), true);
        let cases: [(&str, &Path, &str, &[&str]); 3] = [
            (
                "stray",
                &stray,
                "SECRET.env\nExact.env\n",
                &["vendor/x/secret.env", "vendor/x/Exact.env"],
            ),
            ("nested-root", &nested, "X/\n", &["vendor/x"]),
            ("nested-root-reverse", &reverse, "X/\n", &["vendor/x"]),
        ];
        let mut rows = Vec::new();
        for (case, root, rules, paths) in cases {
            std::fs::write(root.join(".gitignore"), rules).expect(".gitignore");
            std::fs::write(root.join(".caliche_ignore"), rules).expect(".caliche_ignore");
            for path in paths {
                rows.push((
                    case,
                    *path,
                    git_ignores(root, path),
                    should_ignore_file(&root.join(path), root),
                    should_ignore_file(Path::new(path), root),
                ));
            }
        }
        assert_eq!(
            rows,
            [
                ("stray", "vendor/x/secret.env", true, true, true),
                ("stray", "vendor/x/Exact.env", true, true, true),
                ("nested-root", "vendor/x", true, true, true),
                ("nested-root-reverse", "vendor/x", false, false, false),
            ]
        );
    }

    /// Set in the child of [`rerun_without_git_config`].
    const ISOLATED: &str = "CALICHE_IGNORE_TEST_ISOLATED";

    /// Re-runs `test` in a child test process with git's global and system
    /// config turned off, so neither git nor the reader's case folding
    /// depends on a developer's config. True in the parent, which then
    /// returns.
    fn rerun_without_git_config(test: &str) -> bool {
        if std::env::var_os(ISOLATED).is_some() {
            return false;
        }
        let mut command =
            caliche::policy::program_command(std::env::current_exe().expect("test binary"));
        let output = caliche::policy::clear_git_config(&mut command)
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env(ISOLATED, "1")
            .output()
            .expect("re-run test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        true
    }
}
