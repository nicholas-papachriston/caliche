//! The tools and repository map walks stop the git rules of the
//! directories above a repository root only where git finds one, compared
//! with real git.
//!
//! Each case is a repository whose root `.gitignore` hides `secret.env`
//! and whose `info/exclude` hides `a.log`, with a subtree `vendor/x` that
//! holds one kind of `.git` or `.jj` entry. git lists only `ok.rs` and
//! `vendor/x/ok.rs`; the walks must list the same, from the repository
//! and from the subtree.
//!
//! A directory with a `.jj` and no git repository is a jj workspace: git
//! refuses to list it, and the walks apply its `.gitignore` as for a
//! repository, which hides more than git's rules alone would.

use std::collections::BTreeSet;

use super::Ignores;
use super::parity_tests::{git_listed, git_repo, oracle_git, walk_listed};

/// What git and each walk list, as (walk, root below the repository,
/// files): git from the repository, then each walk from the repository
/// and from `vendor/x`. The repository tracks the paths in `tracked`.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn listed(
    subtree: &[(&str, &str)],
    tracked: &[&str],
) -> Vec<(&'static str, &'static str, Vec<String>)> {
    let tmp = tempfile::tempdir().expect("tmp");
    let top = tmp.path().canonicalize().expect("top");
    let (repo, global) = git_repo(&top);
    let mut files = vec![
        (".gitignore", "secret.env\n"),
        ("ok.rs", "o"),
        ("secret.env", "s"),
        ("a.log", "l"),
        ("vendor/x/ok.rs", "o"),
        ("vendor/x/secret.env", "s"),
        ("vendor/x/a.log", "l"),
    ];
    files.extend_from_slice(subtree);
    for (path, text) in files {
        let path = repo.join(path);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("dirs");
        std::fs::write(path, text).expect("write");
    }
    let exclude = repo.join(".git/info/exclude");
    let mut text = std::fs::read_to_string(&exclude).unwrap_or_default();
    text.push_str("a.log\n");
    std::fs::write(&exclude, text).expect("exclude");
    if !tracked.is_empty() {
        let status = oracle_git()
            .arg("add")
            .args(tracked)
            .current_dir(&repo)
            .status()
            .expect("git add");
        assert!(status.success(), "git add: {status}");
    }
    let sorted = |set: BTreeSet<String>| set.into_iter().collect::<Vec<_>>();
    let mut rows = vec![("git", "", sorted(git_listed(&repo, &global)))];
    for (name, ignores) in [("tools", Ignores::Tools), ("repo-map", Ignores::RepoMap)] {
        for root in ["", "vendor/x"] {
            let files = walk_listed(&repo.join(root), &global, ignores);
            rows.push((name, root, sorted(files)));
        }
    }
    rows
}

/// What git lists in every case, and each walk with it.
fn expected() -> Vec<(&'static str, &'static str, Vec<String>)> {
    let both = || vec!["ok.rs".to_owned(), "vendor/x/ok.rs".to_owned()];
    let sub = || vec!["ok.rs".to_owned()];
    vec![
        ("git", "", both()),
        ("tools", "", both()),
        ("tools", "vendor/x", sub()),
        ("repo-map", "", both()),
        ("repo-map", "vendor/x", sub()),
    ]
}

/// Each case, as (name, the files of the subtree's `.git` or `.jj`
/// entry, the paths the repository tracks).
pub(super) const ROOTS: [(&str, &[(&str, &str)], &[&str]); 3] = [
    // A `.git` directory that is not a git directory: git walks past it,
    // and its own `info/exclude` does not count either.
    (
        "stray-git-dir",
        &[
            ("vendor/x/.git/stray", "x"),
            ("vendor/x/.git/info/exclude", "!a.log\n"),
        ],
        &[],
    ),
    // A `.git` file that names no git directory: git, run from the
    // repository, takes `vendor/x` as a plain directory.
    (
        "invalid-gitfile",
        &[("vendor/x/.git", "gitdir: ../nowhere\n")],
        &[],
    ),
    // A `.jj` directory the repository tracks, as a commit can carry one:
    // git does not take it as a repository root.
    (
        "tracked-jj-dir",
        &[("vendor/x/.jj/repo", "r")],
        &["vendor/x/.jj/repo"],
    ),
];

/// What git and each walk list for the case `name` of [`ROOTS`].
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn root_case(name: &str) -> Vec<(&'static str, &'static str, Vec<String>)> {
    let (_, subtree, tracked) = ROOTS
        .iter()
        .find(|case| case.0 == name)
        .expect("a case of ROOTS");
    listed(subtree, tracked)
}

#[test]
fn the_rules_above_reach_below_a_stray_git_dir() {
    assert_eq!(root_case("stray-git-dir"), expected());
}

#[test]
fn the_rules_above_reach_below_an_invalid_gitfile() {
    assert_eq!(root_case("invalid-gitfile"), expected());
}

#[test]
fn the_rules_above_reach_below_a_tracked_jj_dir() {
    assert_eq!(root_case("tracked-jj-dir"), expected());
}

/// Directories outside any git repository, as (name, whether it holds a
/// `.jj` directory). Each holds a `.gitignore` that hides `secret.env`.
pub(super) const WORKSPACES: [(&str, bool); 2] = [("jj-workspace", true), ("plain-dir", false)];

/// What git says and what each walk lists in the case `name` of
/// [`WORKSPACES`], from the directory and from `sub`.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn workspace_case(name: &str) -> (String, Vec<(&'static str, &'static str, Vec<String>)>) {
    let &(_, jj) = WORKSPACES
        .iter()
        .find(|case| case.0 == name)
        .expect("a case of WORKSPACES");
    let tmp = tempfile::tempdir().expect("tmp");
    let top = tmp.path().canonicalize().expect("top");
    let dir = top.join("ws");
    let global = top.join("global-excludes");
    std::fs::write(&global, "").expect("global");
    let mut files = vec![
        (".gitignore", "secret.env\n"),
        ("ok.rs", "o"),
        ("secret.env", "s"),
        ("sub/ok.rs", "o"),
        ("sub/secret.env", "s"),
    ];
    if jj {
        files.push((".jj/repo/store/type", "git"));
    }
    for (path, text) in files {
        let path = dir.join(path);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("dirs");
        std::fs::write(path, text).expect("write");
    }
    let output = oracle_git()
        .env("GIT_CEILING_DIRECTORIES", &top)
        .args(["ls-files", "--others", "--exclude-standard"])
        .current_dir(&dir)
        .output()
        .expect("git ls-files");
    let git = format!(
        "{:?} {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).trim_end()
    );
    let sorted = |set: BTreeSet<String>| set.into_iter().collect::<Vec<_>>();
    let mut rows = Vec::new();
    for (walk, ignores) in [("tools", Ignores::Tools), ("repo-map", Ignores::RepoMap)] {
        for root in ["", "sub"] {
            rows.push((
                walk,
                root,
                sorted(walk_listed(&dir.join(root), &global, ignores)),
            ));
        }
    }
    (git, rows)
}

/// A jj workspace with no git repository: git refuses it, and the walks
/// apply its `.gitignore`, as jj does. The same tree with no `.jj` is a
/// plain directory, and its `.gitignore` does not count.
#[test]
fn a_jj_workspace_without_git_applies_its_gitignore() {
    let refused =
        "Some(128) fatal: not a git repository (or any of the parent directories): .git".to_owned();
    let names = |names: &[&str]| {
        names
            .iter()
            .map(|&name| name.to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        workspace_case("jj-workspace"),
        (
            refused.clone(),
            vec![
                ("tools", "", names(&["ok.rs", "sub/ok.rs"])),
                ("tools", "sub", names(&["ok.rs"])),
                ("repo-map", "", names(&["ok.rs", "sub/ok.rs"])),
                ("repo-map", "sub", names(&["ok.rs"])),
            ]
        )
    );
    assert_eq!(
        workspace_case("plain-dir"),
        (
            refused,
            vec![
                (
                    "tools",
                    "",
                    names(&["ok.rs", "secret.env", "sub/ok.rs", "sub/secret.env"])
                ),
                ("tools", "sub", names(&["ok.rs", "secret.env"])),
                (
                    "repo-map",
                    "",
                    names(&["ok.rs", "secret.env", "sub/ok.rs", "sub/secret.env"])
                ),
                ("repo-map", "sub", names(&["ok.rs", "secret.env"])),
            ]
        )
    );
}

/// What git and each walk list in a work tree whose `.git` directory
/// holds a `HEAD` and a `commondir` naming the git directory `store`, in
/// the form `kind` picks.
/// `store` folds case and its `info/exclude` hides `a.log`; the `.git`
/// directory's own `info/exclude` hides `b.log`. The work tree's
/// `.gitignore` hides `secret.env`.
#[expect(clippy::expect_used, reason = "test helper panics with context")]
fn common_dir_listed(kind: CommonDirPath) -> Vec<(&'static str, &'static str, Vec<String>)> {
    let tmp = tempfile::tempdir().expect("tmp");
    let top = tmp.path().canonicalize().expect("top");
    let global = top.join("global-excludes");
    std::fs::write(&global, "").expect("global");
    let git = |args: &[&str], dir: &std::path::Path| {
        let status = oracle_git()
            .args(args)
            .current_dir(dir)
            .status()
            .expect("git");
        assert!(status.success(), "{args:?}");
    };
    git(&["init", "-q", "--bare", "store"], &top);
    let store = top.join("store");
    git(&["config", "core.bare", "false"], &store);
    git(&["config", "core.ignorecase", "true"], &store);
    let work = top.join("work");
    let commondir = match kind {
        CommonDirPath::Relative => "../../store\n".to_owned(),
        CommonDirPath::Absolute => format!("{}\n", store.display()),
        CommonDirPath::Linked => {
            std::os::unix::fs::symlink(&store, top.join("store-link")).expect("link");
            "../../store-link\n".to_owned()
        }
    };
    for (path, text) in [
        (".git/HEAD", "ref: refs/heads/main\n"),
        (".git/commondir", commondir.as_str()),
        (".git/info/exclude", "b.log\n"),
        (".gitignore", "secret.env\n"),
        ("ok.rs", "o"),
        ("a.log", "l"),
        ("b.log", "l"),
        ("Secret.env", "s"),
        ("sub/ok.rs", "o"),
        ("sub/a.log", "l"),
        ("sub/b.log", "l"),
        ("sub/Secret.env", "s"),
    ] {
        let path = work.join(path);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("dirs");
        std::fs::write(path, text).expect("write");
    }
    let mut exclude = std::fs::read_to_string(store.join("info/exclude")).unwrap_or_default();
    exclude.push_str("a.log\n");
    std::fs::write(store.join("info/exclude"), exclude).expect("exclude");
    let output = oracle_git()
        .env("GIT_CEILING_DIRECTORIES", &top)
        .arg("-c")
        .arg(format!("core.excludesFile={}", global.display()))
        .args(["ls-files", "--others", "--exclude-standard", "-z"])
        .current_dir(&work)
        .output()
        .expect("git ls-files");
    assert!(output.status.success(), "{output:?}");
    let git_files = String::from_utf8(output.stdout)
        .expect("utf-8 names")
        .split('\0')
        .filter(|name| !name.is_empty() && !name.starts_with('.'))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let sorted = |set: BTreeSet<String>| set.into_iter().collect::<Vec<_>>();
    let mut rows = vec![("git", "", git_files)];
    for (walk, ignores) in [("tools", Ignores::Tools), ("repo-map", Ignores::RepoMap)] {
        for root in ["", "sub"] {
            rows.push((
                walk,
                root,
                sorted(walk_listed(&work.join(root), &global, ignores)),
            ));
        }
    }
    rows
}

/// How a fixture's `commondir` names the common directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CommonDirPath {
    /// Relative to the `.git` directory.
    Relative,
    /// An absolute path.
    Absolute,
    /// Relative, through a symbolic link to the common directory.
    Linked,
}

/// A `.git` directory with a `commondir`: git reads the config and
/// `info/exclude` of the common directory, not of the `.git` directory,
/// whether `commondir` names it relatively, absolutely, or through a link.
#[test]
fn a_git_dir_with_a_commondir_reads_the_common_dir() {
    let names = |names: &[&str]| {
        names
            .iter()
            .map(|&name| name.to_owned())
            .collect::<Vec<_>>()
    };
    let top = || names(&["b.log", "ok.rs", "sub/b.log", "sub/ok.rs"]);
    let sub = || names(&["b.log", "ok.rs"]);
    let kinds = [
        CommonDirPath::Relative,
        CommonDirPath::Absolute,
        CommonDirPath::Linked,
    ];
    let listed = kinds
        .iter()
        .map(|&kind| (kind, common_dir_listed(kind)))
        .collect::<Vec<_>>();
    let expected = kinds
        .iter()
        .map(|&kind| {
            (
                kind,
                vec![
                    ("git", "", top()),
                    ("tools", "", top()),
                    ("tools", "sub", sub()),
                    ("repo-map", "", top()),
                    ("repo-map", "sub", sub()),
                ],
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(listed, expected);
}
