//! Walks that run on every platform, Windows among them, where a walk's
//! root is a `\\?\` path. The other walk tests need Unix links.

use std::ops::ControlFlow;
use std::path::Path;

use super::{Ignores, WalkOptions, walk_tree};

/// The entries a walk of `root` with the search tools' rules visits, with
/// `/` between names.
fn visited(root: &Path) -> Vec<String> {
    let mut names = Vec::new();
    let options = WalkOptions {
        ignores: Ignores::Tools,
        ..WalkOptions::default()
    };
    let errors = walk_tree(root, options, &mut |entry| {
        names.push(entry.relative.to_string_lossy().replace('\\', "/"));
        ControlFlow::Continue(())
    });
    assert_eq!(errors, Vec::<String>::new());
    names
}

/// A walk leaves out what the ignore files hide: those of the root, of a
/// directory below it and of the directories above it, up to the
/// repository. `a[[:alpha:]]b` hides `axb` only as git reads it, and a
/// pattern with a `/` hides only below its own directory, so neither shows
/// a result when a path is not read below the file's directory.
#[test]
fn a_walk_leaves_out_what_the_ignore_files_hide() {
    let tmp = tempfile::tempdir().expect("tmp");
    let repo = tmp.path().canonicalize().expect("repo");
    for dir in [
        ".git/objects",
        ".git/refs",
        "build",
        "src/build",
        "src/deep",
    ] {
        std::fs::create_dir_all(repo.join(dir)).expect("dirs");
    }
    for (name, text) in [
        (".git/HEAD", "ref: refs/heads/main\n"),
        (
            ".gitignore",
            "a[[:alpha:]]b\n/build/\n*.secret\n/src/named.txt\n",
        ),
        ("src/.gitignore", "/deep/inner.txt\n!keep.secret\n"),
        ("a1b", "x"),
        ("axb", "x"),
        ("build/out.txt", "x"),
        ("named.txt", "x"),
        ("top.secret", "x"),
        ("src/axb", "x"),
        ("src/build/out.txt", "x"),
        ("src/deep/inner.txt", "x"),
        ("src/deep/ok.txt", "x"),
        ("src/keep.secret", "x"),
        ("src/lost.secret", "x"),
        ("src/named.txt", "x"),
    ] {
        std::fs::write(repo.join(name), text).expect("file");
    }

    assert_eq!(
        visited(&repo),
        [
            "a1b",
            "named.txt",
            "src",
            "src/build",
            "src/build/out.txt",
            "src/deep",
            "src/deep/ok.txt",
            "src/keep.secret",
        ]
    );
    assert_eq!(
        visited(&repo.join("src")),
        [
            "build",
            "build/out.txt",
            "deep",
            "deep/ok.txt",
            "keep.secret",
        ]
    );
}
