//! Case folding in the walks against git.
//!
//! git compares ignore patterns without ASCII case when `core.ignorecase`
//! is true, as `git init` sets it on a file system that folds case. Each
//! test sets up real repositories, runs `git ls-files --others
//! --exclude-standard` with a global config file the test writes, and
//! compares the files the walks list.
//!
//! A case-folding file system cannot hold two names that differ only by
//! case in one directory, so each case's names differ from each other in
//! more than case.
//!
//! Known limit: a git build can carry its own system config, such as the
//! `share/git-core/gitconfig` that Xcode's git reads. The walks do not
//! read a config file a git build carries, so they do not see a
//! `core.ignorecase` set only there. The tests run git with no system
//! config.

use std::collections::BTreeSet;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use super::parity_tests::{ReferenceDifference, oracle_git, reference_rows};
use super::{Ignores, WalkOptions, set_test_global_config, set_test_global_excludes, walk_tree};
use caliche_sandbox::EntryKind;

/// Where a case's files live.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    /// A repository's main work tree.
    Repo,
    /// A linked work tree of a repository.
    Linked,
    /// A repository nested in another; the walks start in the outer one.
    Nested,
    /// A directory in a repository with a `.git` directory that git does
    /// not take as a git directory: it holds no `HEAD`, `objects` or
    /// `refs`. The walks start in the repository.
    StrayGit,
    /// A directory in no repository.
    Plain,
}

/// A case's layout below its temporary top.
struct Layout {
    /// Where the walks start.
    walk_root: PathBuf,
    /// The directory that holds the files and the ignore files, where git
    /// runs: `walk_root`, or the nested repository below it.
    root: PathBuf,
    /// `root` relative to `walk_root`, with a trailing `/`, or empty.
    prefix: &'static str,
    /// The common git directory of the repository at `root`.
    common: PathBuf,
    /// The git directory of the work tree at `root`.
    git_dir: PathBuf,
    /// The outer repository's git directory, for [`Kind::Nested`].
    outer: PathBuf,
    /// The global git config file.
    config: PathBuf,
    /// The global excludes file.
    excludes: PathBuf,
}

/// A `git` command with no system config and `layout`'s global config.
fn git(layout: &Layout) -> std::process::Command {
    let mut command = oracle_git();
    command.env(crate::policy::GIT_CONFIG_GLOBAL_VAR, &layout.config);
    command
}

#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn run(command: &mut std::process::Command) {
    let output = command.output().expect("git");
    assert!(output.status.success(), "{output:?}");
}

/// A repository at `dir` with `core.ignorecase` unset, as `git init`
/// leaves it on a file system that does not fold case.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn init(layout: &Layout, dir: &Path) {
    std::fs::create_dir_all(dir).expect("repo dir");
    run(git(layout).args(["init", "-q"]).current_dir(dir));
    run(git(layout)
        .args(["config", "--unset-all", "core.ignorecase"])
        .current_dir(dir));
}

/// The layout of `kind` below `top`: a repository at `top/repo`; for
/// [`Kind::Linked`] the root is its linked work tree `top/wt`, for
/// [`Kind::Nested`] the repository `top/repo/inner`, for
/// [`Kind::StrayGit`] the directory `top/repo/vendor/x` with a stray
/// `.git`; for [`Kind::Plain`] the root is `top/plain`, in no repository.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn layout(top: &Path, kind: Kind) -> Layout {
    let repo = top.join("repo");
    let config = top.join("gitconfig");
    let excludes = top.join("excludes");
    std::fs::create_dir_all(top).expect("top");
    std::fs::write(&config, "").expect("global config");
    std::fs::write(&excludes, "").expect("global excludes");
    let mut layout = Layout {
        walk_root: repo.clone(),
        root: repo.clone(),
        prefix: "",
        common: repo.join(".git"),
        git_dir: repo.join(".git"),
        outer: repo.join(".git"),
        config,
        excludes,
    };
    match kind {
        Kind::Repo => init(&layout, &repo),
        Kind::Linked => {
            init(&layout, &repo);
            run(git(&layout)
                .args(["-c", "user.name=t", "-c", "user.email=t@t"])
                .args(["commit", "-q", "--allow-empty", "-m", "base"])
                .current_dir(&repo));
            run(git(&layout)
                .args(["worktree", "add", "-q", "--detach", "../wt"])
                .current_dir(&repo));
            layout.walk_root = top.join("wt");
            layout.root = top.join("wt");
            layout.git_dir = repo.join(".git/worktrees/wt");
        }
        Kind::Nested => {
            init(&layout, &repo);
            let inner = repo.join("inner");
            init(&layout, &inner);
            layout.root = inner.clone();
            layout.prefix = "inner/";
            layout.common = inner.join(".git");
            layout.git_dir = inner.join(".git");
        }
        Kind::StrayGit => {
            init(&layout, &repo);
            let stray = repo.join("vendor/x");
            std::fs::create_dir_all(stray.join(".git")).expect("stray .git");
            std::fs::write(stray.join(".git/stray"), "x").expect("stray file");
            layout.root = stray;
            layout.prefix = "vendor/x/";
        }
        Kind::Plain => {
            let plain = top.join("plain");
            std::fs::create_dir_all(&plain).expect("plain dir");
            layout.walk_root = plain.clone();
            layout.root = plain;
        }
    }
    layout
}

/// Append `text` to the config file `target` names, with `{top}` replaced
/// by the test's top directory.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn write_config(top: &Path, layout: &Layout, target: &str, text: &str) {
    let path = match target {
        "global" => layout.config.clone(),
        "repo" => layout.common.join("config"),
        "outer" => layout.outer.join("config"),
        "worktree" => layout.git_dir.join("config.worktree"),
        "stray" => layout.root.join(".git/config"),
        _ => top.join(target),
    };
    let text = text.replace("{top}", &top.display().to_string());
    let mut content = std::fs::read_to_string(&path).unwrap_or_default();
    content.push_str(&text);
    std::fs::write(path, content).expect("config");
}

/// The untracked files git lists at `layout.root`, hidden names left out,
/// relative to `layout.walk_root`.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn git_listed(layout: &Layout) -> BTreeSet<String> {
    let output = git(layout)
        .arg("-c")
        .arg(format!("core.excludesFile={}", layout.excludes.display()))
        .args(["ls-files", "--others", "--exclude-standard", "-z"])
        .current_dir(&layout.root)
        .output()
        .expect("git ls-files");
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout)
        .expect("utf-8 names")
        .split('\0')
        .filter(|name| !name.is_empty() && !name.ends_with('/'))
        .filter(|name| !name.split('/').any(|part| part.starts_with('.')))
        .map(|name| format!("{}{name}", layout.prefix))
        .collect()
}

/// The files the walk with `ignores` lists from `layout.walk_root`.
fn walk_listed(layout: &Layout, ignores: Ignores) -> BTreeSet<String> {
    set_test_global_excludes(Some(layout.excludes.clone()));
    set_test_global_config(Some(layout.config.clone()));
    let mut files = BTreeSet::new();
    let options = WalkOptions {
        ignores,
        ..WalkOptions::default()
    };
    let _ = walk_tree(&layout.walk_root, options, &mut |entry| {
        if entry.kind == EntryKind::File {
            files.insert(entry.relative.to_string_lossy().into_owned());
        }
        ControlFlow::Continue(())
    });
    set_test_global_excludes(None);
    set_test_global_config(None);
    files
}

#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn write_files(root: &Path, names: &[&str]) {
    for name in names {
        let path = root.join(name);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("dirs");
        std::fs::write(path, "x").expect("file");
    }
}

/// Where each ignore source lives, and the walks that read it. Outside a
/// repository only the index walk reads git sources, and there is no
/// `info/exclude`.
const SOURCES: [(&str, &[(&str, Ignores)]); 5] = [
    (
        "global",
        &[("tools", Ignores::Tools), ("index", Ignores::Index)],
    ),
    (
        "info/exclude",
        &[("tools", Ignores::Tools), ("index", Ignores::Index)],
    ),
    (
        ".gitignore",
        &[("tools", Ignores::Tools), ("index", Ignores::Index)],
    ),
    (
        ".ignore",
        &[("tools", Ignores::Tools), ("index", Ignores::Index)],
    ),
    (".caliche_ignore", &[("index", Ignores::Index)]),
];

/// The path of `source` in `layout`.
fn source_path(layout: &Layout, source: &str) -> PathBuf {
    match source {
        "global" => layout.excludes.clone(),
        "info/exclude" => layout.common.join("info/exclude"),
        _ => layout.root.join(source),
    }
}

/// One case in one source: (case, walk, files a reference hides that the
/// walk lists, files the walk hides that no reference hides). A file is
/// hidden by the references when git hides it or when the `ignore`
/// crate's own reader of the file hides it. For the git sources git runs
/// in a repository with the same config when the walk's root is in none;
/// git never reads `.ignore` or `.caliche_ignore`, so for them git reads
/// the same content as a `.gitignore` with the same config.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn differences(
    case: &str,
    kind: Kind,
    config: &[(&str, &str)],
    content: &[u8],
    extra: &[&str],
) -> Vec<ReferenceDifference> {
    let mut names = vec!["a.secret", "ok.rs"];
    names.extend(extra);
    let mut rows = Vec::new();
    for (source, walks) in SOURCES {
        if kind == Kind::Plain && source == "info/exclude" {
            continue;
        }
        let tmp = tempfile::tempdir().expect("tmp");
        let top = tmp.path().canonicalize().expect("top");
        let walk = layout(&top.join("walk"), kind);
        let ref_kind = match kind {
            Kind::Plain => Kind::Repo,
            kind => kind,
        };
        let reference = layout(&top.join("ref"), ref_kind);
        for side in [&walk, &reference] {
            for (target, text) in config {
                write_config(&top, side, target, text);
            }
            write_files(&side.root, &names);
        }
        let file = source_path(&walk, source);
        std::fs::create_dir_all(file.parent().expect("parent")).expect("dirs");
        std::fs::write(&file, content).expect("ignore file");
        let caliche_only = matches!(source, ".ignore" | ".caliche_ignore");
        let as_git = match (caliche_only, kind) {
            (true, _) => Some(".gitignore"),
            (false, Kind::Plain) => Some(source),
            (false, _) => None,
        };
        let git_side = match as_git {
            Some(name) => {
                std::fs::write(source_path(&reference, name), content).expect("reference");
                &reference
            }
            None => &walk,
        };
        let git = git_listed(git_side);
        let crate_reader = {
            let mut builder = ignore::gitignore::GitignoreBuilder::new(&walk.root);
            let _ = builder.add(&file);
            builder.build().expect("crate reader")
        };
        let files: Vec<String> = names
            .iter()
            .map(|name| format!("{}{name}", walk.prefix))
            .collect();
        let hidden = |name: &String| {
            !git.contains(name)
                || crate_reader
                    .matched(walk.walk_root.join(name), false)
                    .is_ignore()
        };
        for &(name, ignores) in walks {
            if kind == Kind::Plain && ignores == Ignores::Tools {
                continue;
            }
            let walked = walk_listed(&walk, ignores);
            let leaks: Vec<String> = files
                .iter()
                .filter(|file| walked.contains(*file) && hidden(file))
                .cloned()
                .collect();
            let over: Vec<String> = files
                .iter()
                .filter(|file| !walked.contains(*file) && !hidden(file))
                .cloned()
                .collect();
            if !leaks.is_empty() || !over.is_empty() {
                rows.push(ReferenceDifference {
                    case: format!("{case} {source}"),
                    walk: name,
                    leaks,
                    over,
                });
            }
        }
    }
    rows
}

/// Patterns that letter case can change, and the files each case adds
/// next to `a.secret` and `ok.rs`: literal names in either case, `*`,
/// directory, anchored and `**` patterns, ranges and members in either
/// case, a range that spans the letters' cases, negated classes, the POSIX
/// classes `[:upper:]` and `[:lower:]`, an escaped letter, braces,
/// negations, and non-ASCII letters, which git does not fold.
pub(super) const PATTERNS: [(&str, &[u8], &[&str]); 30] = [
    ("literal-lower", b"secret.env\n", &["SECRET.env"]),
    ("literal-upper", b"SECRET.ENV\n", &["secret.env"]),
    ("star-ext", b"*.ENV\n", &["a.env", "b.Env"]),
    ("dir", b"Build/\n", &["build/x"]),
    ("dir-any", b"build\n", &["BUILD/x"]),
    ("anchored", b"/Docs/a\n", &["docs/a", "sub/docs/a"]),
    ("dstar", b"**/Secret\n", &["a/secret", "b/c/SECRET"]),
    ("dstar-mid", b"A/**/b\n", &["a/x/B"]),
    ("range-upper", b"[A-C]x\n", &["bx", "Dx"]),
    ("range-lower", b"[a-c]x\n", &["Bx", "dx"]),
    ("range-span", b"[Z-a]x\n", &["zx", "Ax", "_x", "bx"]),
    ("member", b"[Q]x\n", &["qx"]),
    ("member-same", b"[Q]x\n", &["Qx"]),
    ("member-lower", b"[q]x\n", &["Qx"]),
    ("class-neg", b"[!a]x\n", &["Ax", "bx"]),
    ("range-neg", b"[!A-C]x\n", &["bx", "dx"]),
    ("posix-upper", b"[[:upper:]]x\n", &["qx", "1x"]),
    ("posix-lower", b"[[:lower:]]x\n", &["Qx", "1x"]),
    ("qmark", b"?X\n", &["ax"]),
    ("escape", b"\\Secret\n", &["secret"]),
    ("escape-lower", b"\\secret\n", &["Secret"]),
    ("brace", b"{A}\n", &["{a}"]),
    ("negation", b"*.env\n!KEEP.env\n", &["keep.env", "x.env"]),
    ("negation-class", b"*.env\n![K]eep.env\n", &["keep.env"]),
    ("negation-dir", b"*\n!Sub/\n!*.rs\n", &["sub/a.rs"]),
    ("e-acute", "\u{e9}.secret\n".as_bytes(), &["\u{c9}.secret"]),
    ("omega", "\u{3c9}\n".as_bytes(), &["\u{3a9}"]),
    ("kelvin", b"k.secret\n", &["\u{212a}.secret"]),
    ("dotless-i", b"I.secret\n", &["\u{131}.secret"]),
    ("sharp-s", b"STRASSE\n", &["stra\u{df}e"]),
];

/// The repository configs the pattern cases run under.
const FOLDS: [(&str, &[(&str, &str)]); 3] = [
    ("unset", &[]),
    ("false", &[("repo", "[core]\n\tignorecase = false\n")]),
    ("true", &[("repo", "[core]\n\tignorecase = true\n")]),
];

fn pattern_differences() -> Vec<ReferenceDifference> {
    let mut rows = Vec::new();
    for (fold, config) in FOLDS {
        for (pattern, content, extra) in PATTERNS {
            rows.extend(differences(
                &format!("{fold} {pattern}"),
                Kind::Repo,
                config,
                content,
                extra,
            ));
        }
    }
    rows
}

/// Where git reads `core.ignorecase`, each as (case, layout, config files
/// and the text each gets): the repository config with each way of
/// writing a true value, a subsection, the last value winning; the global
/// config alone and under the repository's; an included file, also under
/// a condition; a linked work tree, with its own `config.worktree` read
/// only when `extensions.worktreeConfig` is set in the repository's own
/// config, not in an include, a nested include or an `includeIf`; an
/// include under `%(prefix)/`; a nested repository, whose own config
/// counts and not the outer one's; a stray `.git` directory, which git
/// walks past to the repository above; and a directory in no repository,
/// where only the global config counts.
pub(super) const CONFIGS: [(&str, Kind, &[(&str, &str)]); 52] = [
    ("unset", Kind::Repo, &[]),
    (
        "repo-true",
        Kind::Repo,
        &[("repo", "[core]\n\tignorecase = true\n")],
    ),
    (
        "repo-false",
        Kind::Repo,
        &[("repo", "[core]\n\tignorecase = false\n")],
    ),
    (
        "repo-yes",
        Kind::Repo,
        &[("repo", "[core]\n\tignoreCase = yes\n")],
    ),
    (
        "repo-on",
        Kind::Repo,
        &[("repo", "[core]\n\tignorecase = on\n")],
    ),
    (
        "repo-one",
        Kind::Repo,
        &[("repo", "[core]\n\tignorecase = 1\n")],
    ),
    (
        "repo-bare",
        Kind::Repo,
        &[("repo", "[core]\n\tignorecase\n")],
    ),
    (
        "repo-shout",
        Kind::Repo,
        &[("repo", "[CORE]\n\tIGNORECASE = TRUE\n")],
    ),
    (
        "repo-quoted",
        Kind::Repo,
        &[("repo", "[core]\n\tignorecase = \"true\"\n")],
    ),
    (
        "repo-comment",
        Kind::Repo,
        &[(
            "repo",
            "# ignorecase = false\n[core] ; x\n\tignorecase = true ; no\n",
        )],
    ),
    (
        "repo-last-false",
        Kind::Repo,
        &[(
            "repo",
            "[core]\n\tignorecase = true\n[core]\n\tignorecase = false\n",
        )],
    ),
    (
        "repo-subsection",
        Kind::Repo,
        &[("repo", "[core \"x\"]\n\tignorecase = true\n")],
    ),
    (
        "repo-inline",
        Kind::Repo,
        &[("repo", "[core] ignorecase = true\n")],
    ),
    (
        "global-true",
        Kind::Repo,
        &[("global", "[core]\n\tignorecase = true\n")],
    ),
    (
        "global-true-repo-false",
        Kind::Repo,
        &[
            ("global", "[core]\n\tignorecase = true\n"),
            ("repo", "[core]\n\tignorecase = false\n"),
        ],
    ),
    (
        "global-false-repo-true",
        Kind::Repo,
        &[
            ("global", "[core]\n\tignorecase = false\n"),
            ("repo", "[core]\n\tignorecase = true\n"),
        ],
    ),
    (
        "include",
        Kind::Repo,
        &[
            ("inc", "[core]\n\tignorecase = true\n"),
            (
                "repo",
                "[core]\n\tignorecase = false\n[include]\n\tpath = {top}/inc\n",
            ),
        ],
    ),
    (
        "include-if-match",
        Kind::Repo,
        &[
            ("inc", "[core]\n\tignorecase = true\n"),
            (
                "global",
                "[includeIf \"gitdir:{top}/\"]\n\tpath = {top}/inc\n",
            ),
        ],
    ),
    (
        "include-if-other",
        Kind::Repo,
        &[
            ("inc", "[core]\n\tignorecase = true\n"),
            (
                "global",
                "[includeIf \"gitdir:/elsewhere/\"]\n\tpath = {top}/inc\n",
            ),
        ],
    ),
    (
        "linked-common-true",
        Kind::Linked,
        &[("repo", "[core]\n\tignorecase = true\n")],
    ),
    (
        "linked-worktree-true",
        Kind::Linked,
        &[
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n[extensions]\n\tworktreeConfig = true\n",
            ),
            ("worktree", "[core]\n\tignorecase = true\n"),
        ],
    ),
    (
        "linked-worktree-v0",
        Kind::Linked,
        &[
            ("repo", "[extensions]\n\tworktreeConfig = true\n"),
            ("worktree", "[core]\n\tignorecase = true\n"),
        ],
    ),
    (
        "linked-worktree-no-ext",
        Kind::Linked,
        &[("worktree", "[core]\n\tignorecase = true\n")],
    ),
    (
        "linked-worktree-false",
        Kind::Linked,
        &[
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n\tignorecase = true\n[extensions]\n\tworktreeConfig = true\n",
            ),
            ("worktree", "[core]\n\tignorecase = false\n"),
        ],
    ),
    (
        "nested-inner-true",
        Kind::Nested,
        &[("repo", "[core]\n\tignorecase = true\n")],
    ),
    (
        "nested-outer-true",
        Kind::Nested,
        &[("outer", "[core]\n\tignorecase = true\n")],
    ),
    (
        "nested-inner-false",
        Kind::Nested,
        &[
            ("outer", "[core]\n\tignorecase = true\n"),
            ("repo", "[core]\n\tignorecase = false\n"),
        ],
    ),
    (
        "linked-included-ext-false",
        Kind::Linked,
        &[
            ("inc", "[extensions]\n\tworktreeConfig = true\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n\tignorecase = true\n[include]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = false\n"),
        ],
    ),
    (
        "linked-included-ext-true",
        Kind::Linked,
        &[
            ("inc", "[extensions]\n\tworktreeConfig = true\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n[include]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = true\n"),
        ],
    ),
    (
        "repo-included-ext-false",
        Kind::Repo,
        &[
            ("inc", "[extensions]\n\tworktreeConfig = true\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n\tignorecase = true\n[include]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = false\n"),
        ],
    ),
    (
        "repo-included-ext-true",
        Kind::Repo,
        &[
            ("inc", "[extensions]\n\tworktreeConfig = true\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n[include]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = true\n"),
        ],
    ),
    (
        "repo-crlf",
        Kind::Repo,
        &[("repo", "[core]\r\n\tignorecase = true\r\n")],
    ),
    (
        "repo-crlf-bare",
        Kind::Repo,
        &[("repo", "[core]\r\n\tignorecase\r\n")],
    ),
    (
        "repo-crlf-continued",
        Kind::Repo,
        &[("repo", "[core]\r\n\tignorecase = tr\\\r\nue\r\n")],
    ),
    (
        "repo-dash-key",
        Kind::Repo,
        &[("repo", "[core]\n\tfoo-bar = x\n\tignorecase = true\n")],
    ),
    (
        "repo-dash-section",
        Kind::Repo,
        &[("repo", "[my-sec]\n\tx = 1\n[core]\n\tignorecase = true\n")],
    ),
    (
        "repo-hash-in-quotes",
        Kind::Repo,
        &[("repo", "[core]\n\tx = \"a#b\"\n\tignorecase = true\n")],
    ),
    (
        "repo-own-ext-false",
        Kind::Repo,
        &[
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n\tignorecase = true\n[extensions]\n\tworktreeConfig = true\n",
            ),
            ("worktree", "[core]\n\tignorecase = false\n"),
        ],
    ),
    (
        "repo-own-ext-true",
        Kind::Repo,
        &[
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n[extensions]\n\tworktreeConfig = true\n",
            ),
            ("worktree", "[core]\n\tignorecase = true\n"),
        ],
    ),
    (
        "repo-nested-include-ext-false",
        Kind::Repo,
        &[
            ("inc2", "[extensions]\n\tworktreeConfig = true\n"),
            ("inc", "[include]\n\tpath = {top}/inc2\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n\tignorecase = true\n[include]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = false\n"),
        ],
    ),
    (
        "repo-nested-include-ext-true",
        Kind::Repo,
        &[
            ("inc2", "[extensions]\n\tworktreeConfig = true\n"),
            ("inc", "[include]\n\tpath = {top}/inc2\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n[include]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = true\n"),
        ],
    ),
    (
        "repo-include-if-ext-false",
        Kind::Repo,
        &[
            ("inc", "[extensions]\n\tworktreeConfig = true\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n\tignorecase = true\n[includeIf \"gitdir:{top}/\"]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = false\n"),
        ],
    ),
    (
        "repo-include-if-ext-true",
        Kind::Repo,
        &[
            ("inc", "[extensions]\n\tworktreeConfig = true\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n[includeIf \"gitdir:{top}/\"]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = true\n"),
        ],
    ),
    (
        "linked-nested-include-ext-false",
        Kind::Linked,
        &[
            ("inc2", "[extensions]\n\tworktreeConfig = true\n"),
            ("inc", "[include]\n\tpath = {top}/inc2\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n\tignorecase = true\n[include]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = false\n"),
        ],
    ),
    (
        "linked-nested-include-ext-true",
        Kind::Linked,
        &[
            ("inc2", "[extensions]\n\tworktreeConfig = true\n"),
            ("inc", "[include]\n\tpath = {top}/inc2\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n[include]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = true\n"),
        ],
    ),
    (
        "linked-include-if-ext-false",
        Kind::Linked,
        &[
            ("inc", "[extensions]\n\tworktreeConfig = true\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n\tignorecase = true\n[includeIf \"gitdir:{top}/\"]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = false\n"),
        ],
    ),
    (
        "linked-include-if-ext-true",
        Kind::Linked,
        &[
            ("inc", "[extensions]\n\tworktreeConfig = true\n"),
            (
                "repo",
                "[core]\n\trepositoryformatversion = 1\n[includeIf \"gitdir:{top}/\"]\n\tpath = {top}/inc\n",
            ),
            ("worktree", "[core]\n\tignorecase = true\n"),
        ],
    ),
    (
        "include-prefix",
        Kind::Repo,
        &[("repo", "[include]\n\tpath = %(prefix)/inc\n")],
    ),
    (
        "stray-git-outer-true",
        Kind::StrayGit,
        &[("repo", "[core]\n\tignorecase = true\n")],
    ),
    (
        "stray-git-config-false",
        Kind::StrayGit,
        &[
            ("repo", "[core]\n\tignorecase = true\n"),
            ("stray", "[core]\n\tignorecase = false\n"),
        ],
    ),
    ("plain-unset", Kind::Plain, &[]),
    (
        "plain-global-true",
        Kind::Plain,
        &[("global", "[core]\n\tignorecase = true\n")],
    ),
];

fn config_differences() -> Vec<ReferenceDifference> {
    let content = b"SECRET.env\n*.LOG\n!KEEP.log\n";
    let extra: &[&str] = &["secret.env", "a.log", "keep.log"];
    CONFIGS
        .iter()
        .flat_map(|&(case, kind, config)| differences(case, kind, config, content, extra))
        .collect()
}

/// The walks fold case in every ignore source exactly when git does, for
/// every pattern in [`PATTERNS`].
///
/// Known difference, the walk hiding more, in every source: the `ignore`
/// crate's reading, which compares case, hides the directory `sub` for
/// `*`, so `!Sub/` and `!*.rs` cannot bring `sub/a.rs` back; the per-file
/// reference does not see the directory.
#[test]
fn the_walks_fold_case_as_git_does() {
    assert_eq!(
        pattern_differences(),
        reference_rows(&[
            ("true negation-dir global", "tools", &[], &["sub/a.rs"]),
            ("true negation-dir global", "index", &[], &["sub/a.rs"]),
            (
                "true negation-dir info/exclude",
                "tools",
                &[],
                &["sub/a.rs"]
            ),
            (
                "true negation-dir info/exclude",
                "index",
                &[],
                &["sub/a.rs"]
            ),
            ("true negation-dir .gitignore", "tools", &[], &["sub/a.rs"]),
            ("true negation-dir .gitignore", "index", &[], &["sub/a.rs"]),
            ("true negation-dir .ignore", "tools", &[], &["sub/a.rs"]),
            ("true negation-dir .ignore", "index", &[], &["sub/a.rs"]),
            (
                "true negation-dir .caliche_ignore",
                "index",
                &[],
                &["sub/a.rs"]
            ),
        ])
    );
}

/// The walks read `core.ignorecase` from every config in [`CONFIGS`] as
/// git does.
///
/// Known differences, the walk hiding more: an `includeIf` whose file
/// sets `core.ignorecase` makes the value unknown, since the walks do not
/// evaluate its condition, so they lean toward hiding as
/// [`an_unknown_ignorecase_leans_toward_hiding`] describes, whether or not
/// git takes the include. An include under `%(prefix)/` is unknown too,
/// since the walks do not know git's install prefix.
///
/// Known difference, the walk listing more, in the tools walk only: it
/// counts any `.git` as a repository root, as the `ignore` crate does, so
/// the outer `info/exclude` does not reach below a stray `.git`. This
/// does not depend on case folding; the index walk matches git.
#[test]
fn the_walks_read_core_ignorecase_as_git_does() {
    assert_eq!(
        config_differences(),
        reference_rows(&[
            ("include-if-match global", "tools", &[], &["keep.log"]),
            ("include-if-match global", "index", &[], &["keep.log"]),
            ("include-if-match info/exclude", "tools", &[], &["keep.log"]),
            ("include-if-match info/exclude", "index", &[], &["keep.log"]),
            ("include-if-match .gitignore", "tools", &[], &["keep.log"]),
            ("include-if-match .gitignore", "index", &[], &["keep.log"]),
            ("include-if-match .ignore", "tools", &[], &["keep.log"]),
            ("include-if-match .ignore", "index", &[], &["keep.log"]),
            (
                "include-if-match .caliche_ignore",
                "index",
                &[],
                &["keep.log"]
            ),
            (
                "include-if-other global",
                "tools",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-if-other global",
                "index",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-if-other info/exclude",
                "tools",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-if-other info/exclude",
                "index",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-if-other .gitignore",
                "tools",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-if-other .gitignore",
                "index",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-if-other .ignore",
                "tools",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-if-other .ignore",
                "index",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-if-other .caliche_ignore",
                "index",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-prefix global",
                "tools",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-prefix global",
                "index",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-prefix info/exclude",
                "tools",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-prefix info/exclude",
                "index",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-prefix .gitignore",
                "tools",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-prefix .gitignore",
                "index",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-prefix .ignore",
                "tools",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-prefix .ignore",
                "index",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "include-prefix .caliche_ignore",
                "index",
                &[],
                &["secret.env", "a.log", "keep.log"]
            ),
            (
                "stray-git-outer-true info/exclude",
                "tools",
                &["vendor/x/secret.env", "vendor/x/a.log"],
                &[]
            ),
            (
                "stray-git-config-false info/exclude",
                "tools",
                &["vendor/x/secret.env", "vendor/x/a.log"],
                &[]
            ),
        ])
    );
}

/// Configs from which the walks cannot tell whether git folds case, as
/// (case, files): a value, section or quote git cannot read, in the
/// repository, global or included config, an include whose target
/// cannot be read (a directory), and an `includeIf` whose
/// condition the walks do not evaluate, with a target that sets
/// `core.ignorecase`. Each file is (where, text), as in [`CONFIGS`].
pub(super) const UNKNOWN: [(&str, &[(&str, &str)]); 8] = [
    ("bad-value", &[("repo", "[core]\n\tignorecase = maybe\n")]),
    ("bad-section", &[("repo", "[core\n\tignorecase = true\n")]),
    ("bad-quote", &[("repo", "[core]\n\tignorecase = \"true\n")]),
    (
        "global-bad-value",
        &[("global", "[core]\n\tignorecase = maybe\n")],
    ),
    (
        "include-bad-value",
        &[
            ("inc", "[core]\n\tignorecase = maybe\n"),
            ("repo", "[include]\n\tpath = {top}/inc\n"),
        ],
    ),
    (
        "include-unreadable",
        &[("repo", "[include]\n\tpath = {top}\n")],
    ),
    (
        "include-if-onbranch",
        &[
            ("inc", "[core]\n\tignorecase = true\n"),
            (
                "repo",
                "[includeIf \"onbranch:main\"]\n\tpath = {top}/inc\n",
            ),
        ],
    ),
    (
        "include-if-hasconfig",
        &[
            ("inc", "[core]\n\tignorecase = true\n"),
            (
                "repo",
                "[remote \"origin\"]\n\turl = https://example.invalid/r\n\
                 [includeIf \"hasconfig:remote.*.url:https://example.invalid/**\"]\n\
                 \tpath = {top}/inc\n",
            ),
        ],
    ),
];

/// The files each walk lists for each config in [`UNKNOWN`], as (case,
/// walk, files), with `.gitignore` = `SECRET.env`, `*.LOG`, `!KEEP.log`.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn unknown_listed() -> Vec<(&'static str, &'static str, Vec<String>)> {
    let names = ["secret.env", "a.log", "keep.log", "d/KEEP.log", "ok.rs"];
    let mut rows = Vec::new();
    for (case, files) in UNKNOWN {
        let tmp = tempfile::tempdir().expect("tmp");
        let top = tmp.path().canonicalize().expect("top");
        let repo = layout(&top, Kind::Repo);
        for (target, text) in files {
            write_config(&top, &repo, target, text);
        }
        write_files(&repo.root, &names);
        std::fs::write(
            repo.root.join(".gitignore"),
            "SECRET.env\n*.LOG\n!KEEP.log\n",
        )
        .expect(".gitignore");
        for (walk, ignores) in [("tools", Ignores::Tools), ("index", Ignores::Index)] {
            rows.push((
                case,
                walk,
                walk_listed(&repo, ignores).into_iter().collect(),
            ));
        }
    }
    rows
}

/// When the walks cannot tell whether git folds case, they lean toward
/// hiding: a pattern hides the names it matches with or without folding,
/// and a negation un-hides only the names it matches both ways. Leaning
/// that way lists only `d/KEEP.log` and `ok.rs`.
#[test]
fn an_unknown_ignorecase_leans_toward_hiding() {
    let target: Vec<String> = ["d/KEEP.log", "ok.rs"].map(str::to_owned).to_vec();
    let expected: Vec<(&str, &str, Vec<String>)> = [
        "bad-value",
        "bad-section",
        "bad-quote",
        "global-bad-value",
        "include-bad-value",
        "include-unreadable",
        "include-if-onbranch",
        "include-if-hasconfig",
    ]
    .into_iter()
    .flat_map(|case| {
        [
            (case, "tools", target.clone()),
            (case, "index", target.clone()),
        ]
    })
    .collect();
    assert_eq!(unknown_listed(), expected);
}
