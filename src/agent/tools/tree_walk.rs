//! Walk a directory tree without following a link, honoring ignore files.
//!
//! Every directory is listed with
//! [`list_resolved_dir`](crate::agent::tools::common::path::list_resolved_dir),
//! which reaches it one component at a time from the file system root and
//! refuses a link. A directory swapped for a link while the walk runs is
//! refused instead of listed, so the walk never leaves the tree it started
//! in. Links are never followed or reported. Ignore files in the tree and
//! in the directories above it are read with the same no-link reads. The
//! user's global excludes file and a `.git` file's pointers are git
//! configuration outside the tree: they are read with plain reads, and what
//! they hold only adds ignore patterns.

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use caliche_sandbox::EntryKind;

use crate::agent::tools::common::path::{
    list_resolved_dir, open_resolved_file, read_resolved_bytes, resolved_metadata,
};

mod git_config;
mod ignore_file;
mod ignore_pattern;

pub use ignore_file::{Fold, IgnoreFile};

/// Directory names a walk never enters: version control metadata.
pub const VCS_DIRS: [&str; 4] = [".git", ".hg", ".svn", ".jj"];

/// What a walk visits.
#[derive(Debug, Clone, Copy)]
pub struct WalkOptions {
    /// How many levels below the root to visit; 1 is the root's entries.
    pub max_depth: Option<usize>,
    /// Visit names that start with `.`.
    pub include_hidden: bool,
    /// Which ignore rules apply.
    pub ignores: Ignores,
}

impl Default for WalkOptions {
    fn default() -> Self {
        Self {
            max_depth: None,
            include_hidden: false,
            ignores: Ignores::Index,
        }
    }
}

/// The ignore rules a walk applies, each as the `ignore` crate's walker
/// applied them with its standard filters for the callers this walk
/// replaced.
///
/// The sources are the `.gitignore` and `.ignore` files and the
/// `info/exclude` of a repository rooted there, for every directory walked
/// and every directory above the root, and the user's global git excludes
/// (`core.excludesFile`, else `$XDG_CONFIG_HOME/git/ignore`). A match is
/// decided by source first (`.caliche_ignore`, then `.ignore`, then
/// `.gitignore`, then `info/exclude`, then the global excludes) and, within
/// a source, by the deepest directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ignores {
    /// No ignore rules.
    Off,
    /// The rules the search and listing tools apply: the git sources count
    /// only inside a repository (`require_git`) and stop at the nearest
    /// git repository root going up, a `.git` git takes as one, as in git;
    /// `.caliche_ignore` is not read.
    Tools,
    /// The rules the repository map applies: those of [`Ignores::Tools`]
    /// and `.caliche_ignore`.
    RepoMap,
    /// The rules the indexer applies: the git sources apply everywhere,
    /// through every directory above the root, and `.caliche_ignore` is
    /// read too.
    Index,
}

impl Ignores {
    /// Whether the git sources need a repository, as the `ignore` crate's
    /// `require_git`.
    fn require_git(self) -> bool {
        matches!(self, Self::Tools | Self::RepoMap)
    }

    /// Whether `.caliche_ignore` files are read.
    fn caliche(self) -> bool {
        matches!(self, Self::RepoMap | Self::Index)
    }
}

/// One file or directory the walk found.
#[derive(Debug, Clone)]
pub struct WalkedEntry {
    /// The entry's canonical path.
    pub path: PathBuf,
    /// The path relative to the walk root.
    pub relative: PathBuf,
    /// [`EntryKind::File`] or [`EntryKind::Dir`]; links are never visited.
    pub kind: EntryKind,
    /// The length of a regular file, 0 for a directory.
    pub len: u64,
}

/// Walk `root`, a canonical directory, calling `visit` for each file and
/// directory in sorted order, depth first. `visit` returns
/// [`ControlFlow::Break`] to stop.
///
/// Returns the errors met on the way, such as a directory that turned into a
/// link; the walk skips that directory and goes on.
pub fn walk_tree(
    root: &Path,
    options: WalkOptions,
    visit: &mut dyn FnMut(&WalkedEntry) -> ControlFlow<()>,
) -> Vec<String> {
    walk_tree_pruned(root, options, &|_| false, visit).errors
}

/// What [`walk_tree_pruned`] reports besides the entries it visited.
#[derive(Debug, Default)]
pub struct WalkReport {
    /// The errors met on the way, as [`walk_tree`] returns them.
    pub errors: Vec<String>,
    /// Directories the walk tried to list and could not: one swapped for a
    /// link, or a permission or I/O error, `root` included. Nothing below
    /// them was seen, so a caller must not treat their content as gone.
    #[cfg_attr(
        all(not(feature = "tools-rag"), not(test)),
        expect(dead_code, reason = "only the workspace indexer and the tests read it")
    )]
    pub unlisted: Vec<PathBuf>,
}

/// [`walk_tree`], but a directory for which `prune` returns true is visited
/// and not entered.
pub fn walk_tree_pruned(
    root: &Path,
    options: WalkOptions,
    prune: &dyn Fn(&WalkedEntry) -> bool,
    visit: &mut dyn FnMut(&WalkedEntry) -> ControlFlow<()>,
) -> WalkReport {
    let mut walk = Walk {
        root,
        options,
        ignores: Vec::new(),
        global: None,
        plain_fold: Fold::Off,
        prune,
        visit,
        errors: Vec::new(),
        unlisted: Vec::new(),
    };
    if options.ignores != Ignores::Off {
        walk.global = global_excludes(root, &mut walk.errors);
        walk.plain_fold = git_config::plain_fold();
        walk.ignores = outer_ignores(root, options.ignores, &mut walk.errors);
    }
    let _ = walk.dir(root, 1);
    WalkReport {
        errors: walk.errors,
        unlisted: walk.unlisted,
    }
}

/// The state one [`walk_tree`] threads through its recursion.
struct Walk<'a> {
    root: &'a Path,
    options: WalkOptions,
    /// The ignore rules of the directories above the current one, outermost
    /// first.
    ignores: Vec<DirIgnores>,
    /// The user's global git excludes.
    global: Option<IgnoreFile>,
    /// The case folding of paths in no git repository.
    plain_fold: Fold,
    prune: &'a dyn Fn(&WalkedEntry) -> bool,
    visit: &'a mut dyn FnMut(&WalkedEntry) -> ControlFlow<()>,
    errors: Vec<String>,
    unlisted: Vec<PathBuf>,
}

impl Walk<'_> {
    fn dir(&mut self, dir: &Path, depth: usize) -> ControlFlow<()> {
        let mut entries = match list_resolved_dir(dir) {
            Ok(entries) => entries,
            Err(err) => {
                self.errors.push(format!("{}: {err}", dir.display()));
                self.unlisted.push(dir.to_path_buf());
                return ControlFlow::Continue(());
            }
        };
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        if self.options.ignores == Ignores::Off {
            return self.entries(dir, depth, &entries);
        }
        let listed = |name: &str| {
            entries
                .iter()
                .any(|entry| entry.kind == EntryKind::File && entry.name == name)
        };
        let kind_of = |name: &str| {
            entries
                .iter()
                .find(|entry| entry.name == name)
                .map(|entry| entry.kind)
        };
        let vcs = Vcs::of(dir, kind_of(".git"), kind_of(".jj"));
        let here = dir_ignores(dir, vcs, &listed, self.options.ignores, &mut self.errors);
        self.ignores.push(here);
        let flow = self.entries(dir, depth, &entries);
        self.ignores.pop();
        flow
    }

    fn entries(
        &mut self,
        dir: &Path,
        depth: usize,
        entries: &[caliche_sandbox::DirEntryBeneath],
    ) -> ControlFlow<()> {
        for entry in entries {
            let Some(name) = entry.name.to_str() else {
                continue;
            };
            let is_dir = match entry.kind {
                EntryKind::Dir => true,
                EntryKind::File => false,
                EntryKind::Other => continue,
            };
            if (is_dir && VCS_DIRS.contains(&name))
                || (!self.options.include_hidden && name.starts_with('.'))
            {
                continue;
            }
            let path = dir.join(&entry.name);
            if self.options.ignores != Ignores::Off
                && is_ignored(
                    &self.ignores,
                    self.global.as_ref(),
                    self.options.ignores.require_git(),
                    (&path, is_dir),
                    self.plain_fold,
                )
            {
                continue;
            }
            let walked = WalkedEntry {
                relative: path.strip_prefix(self.root).unwrap_or(&path).to_path_buf(),
                path,
                kind: entry.kind,
                len: entry.len,
            };
            (self.visit)(&walked)?;
            if is_dir
                && self.options.max_depth.is_none_or(|max| depth < max)
                && !(self.prune)(&walked)
            {
                self.dir(&walked.path, depth + 1)?;
            }
        }
        ControlFlow::Continue(())
    }
}

/// The ignore rules of each directory above `root`, outermost first.
///
/// `root` is canonical, so every directory above it is too. The ignore
/// files there are read with no link followed; their `.git` and `.jj`
/// entries are read as in the walk, see [`Vcs::of`].
fn outer_ignores(root: &Path, rules: Ignores, errors: &mut Vec<String>) -> Vec<DirIgnores> {
    let mut above: Vec<&Path> = root.ancestors().skip(1).collect();
    above.reverse();
    above
        .into_iter()
        .map(|dir| {
            let vcs = Vcs::of(dir, kind_of(&dir.join(".git")), kind_of(&dir.join(".jj")));
            dir_ignores(dir, vcs, &|_| true, rules, errors)
        })
        .collect()
}

/// How ignore patterns fold case for paths in `dir`: as the walks fold
/// them, see [`innermost_fold`]. A directory that does not resolve gives
/// [`Fold::Unknown`].
#[cfg_attr(
    tool_file_lint,
    expect(
        clippy::disallowed_methods,
        reason = "the directory is resolved only to find the .git that sets its fold; no file is read through it"
    )
)]
#[must_use]
pub fn ignore_fold(dir: &Path) -> Fold {
    let Ok(dir) = dir.canonicalize() else {
        return Fold::Unknown;
    };
    innermost_fold(
        dir.ancestors()
            .map(|dir| Vcs::of(dir, kind_of(&dir.join(".git")), kind_of(&dir.join(".jj"))).fold),
        git_config::plain_fold,
    )
}

/// The fold of the innermost directory whose `.git` sets one among `folds`, each
/// directory's [`Vcs::fold`] innermost first, else `plain`. The walks and
/// [`ignore_fold`] both decide with it.
fn innermost_fold(
    folds: impl IntoIterator<Item = Option<Fold>>,
    plain: impl FnOnce() -> Fold,
) -> Fold {
    folds.into_iter().flatten().next().unwrap_or_else(plain)
}

/// The kind of the entry at `path`, described with no link followed:
/// `None` when it is missing, [`EntryKind::Other`] for a link or when it
/// cannot be described.
fn kind_of(path: &Path) -> Option<EntryKind> {
    match resolved_metadata(path) {
        Ok(meta) if meta.is_dir() => Some(EntryKind::Dir),
        Ok(_) => Some(EntryKind::File),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(_) => Some(EntryKind::Other),
    }
}

/// What a directory's `.git` and `.jj` entries make it.
struct Vcs {
    /// It is a git repository root as git discovers one: its `.git` is a
    /// git directory, or a gitfile that names one. git walks past a `.git`
    /// directory that is not a git directory, so the rules above it still
    /// count.
    is_git_root: bool,
    /// The git sources count here and below: a `.git` or `.jj` entry
    /// exists after a link is followed, of any type, as the `ignore` crate
    /// counts a repository. Only a git root stops the rules above it. A
    /// jj workspace with no git repository keeps its `.gitignore` files
    /// this way, so the walks hide more there than git, which refuses to
    /// list it.
    is_repo: bool,
    /// The git directory whose `info/exclude` applies here: the common
    /// git dir of a git root.
    git_dir: Option<PathBuf>,
    /// The case folding of the git repository rooted here, from its
    /// config, chosen by git's discovery rule. `None` with no `.git`, a
    /// `.jj` alone among them, or a `.git` directory git does not take as
    /// a git directory, which git walks past. Unknown for any other `.git`
    /// that names no git directory: a gitfile git stops at, or an entry
    /// that cannot be read.
    fold: Option<Fold>,
}

impl Vcs {
    /// Read the `.git` and `.jj` entries of `dir`, of the given kinds.
    ///
    /// A link is followed as git follows it. Any entry that exists after
    /// that makes a repository; a dangling link makes none. A `.git`
    /// directory is the git directory, and a `.git` regular file points to
    /// one; a FIFO or a device names no git directory. A `.git` makes a git
    /// root only when git takes the git directory it names as one.
    fn of(dir: &Path, git: Option<EntryKind>, jj: Option<EntryKind>) -> Self {
        let entry = |name: &str, kind: Option<EntryKind>| match kind? {
            EntryKind::Other => follow_link(&dir.join(name)),
            kind => Some((dir.join(name), Some(kind))),
        };
        let git = entry(".git", git);
        let dirs = match &git {
            Some((path, Some(EntryKind::Dir))) => git_dirs(path.clone()),
            Some((path, Some(_))) => gitfile_dirs(dir, path),
            Some((_, None)) | None => None,
        }
        .filter(|(git_dir, _)| crate::policy::is_git_dir(git_dir));
        let fold = git.as_ref().and_then(|(_, kind)| match (kind, &dirs) {
            (_, Some((git_dir, common))) => Some(git_config::repo_fold(common, git_dir)),
            // git walks past a `.git` directory that is not a git
            // directory, so the repository above decides the fold.
            (Some(EntryKind::Dir), None) => None,
            // git stops at a gitfile that names no git directory.
            _ => Some(Fold::Unknown),
        });
        let is_git_root = dirs.is_some();
        Self {
            is_git_root,
            is_repo: git.is_some() || entry(".jj", jj).is_some(),
            fold,
            git_dir: dirs.map(|(_, common)| common),
        }
    }
}

/// Where `path`, a link or another kind of entry, leads, if anything is
/// there: the target, and `Some(Dir)` for a directory, `Some(File)` for
/// any other entry the no-link describe reads (a FIFO or a device among
/// them; its pointer read then refuses it as not a regular file), or
/// `None` when the describe fails.
#[cfg_attr(
    tool_file_lint,
    expect(
        clippy::disallowed_methods,
        reason = "a .git or .jj link, followed as git follows it; the target is then described with no link followed"
    )
)]
fn follow_link(path: &Path) -> Option<(PathBuf, Option<EntryKind>)> {
    let target = std::fs::canonicalize(path).ok()?;
    let kind = resolved_metadata(&target).ok().map(|meta| {
        if meta.is_dir() {
            EntryKind::Dir
        } else {
            EntryKind::File
        }
    });
    Some((target, kind))
}

/// The ignore rules one directory adds, by source.
struct DirIgnores {
    caliche: Option<IgnoreFile>,
    ignore: Option<IgnoreFile>,
    git: Option<IgnoreFile>,
    /// The `info/exclude` of a repository rooted at this directory.
    exclude: Option<IgnoreFile>,
    /// The case folding of a git repository rooted at this directory.
    fold: Option<Fold>,
    /// This directory is a git repository root, where the git sources of
    /// the directories above stop counting; only with `require_git`.
    has_git: bool,
    /// The git sources count at this directory and below: it has a `.git`
    /// or `.jj` entry; only with `require_git`.
    has_repo: bool,
}

/// Read the ignore rules of `dir`. `listed` says which ignore file names to
/// try; a missing file adds nothing.
fn dir_ignores(
    dir: &Path,
    vcs: Vcs,
    listed: &dyn Fn(&str) -> bool,
    rules: Ignores,
    errors: &mut Vec<String>,
) -> DirIgnores {
    let mut file = |name: &str| {
        listed(name)
            .then(|| read_ignore(dir, &dir.join(name), errors))
            .flatten()
    };
    let caliche = rules.caliche().then(|| file(".caliche_ignore")).flatten();
    let ignore = file(".ignore");
    let git = file(".gitignore");
    let exclude = vcs
        .git_dir
        .and_then(|git_dir| read_ignore(dir, &git_dir.join("info").join("exclude"), errors));
    DirIgnores {
        caliche,
        ignore,
        git,
        exclude,
        fold: vcs.fold,
        has_git: rules.require_git() && vcs.is_git_root,
        has_repo: rules.require_git() && vcs.is_repo,
    }
}

/// The user's global excludes as a matcher rooted at `root`, if the file
/// exists and holds a pattern.
#[cfg_attr(
    tool_file_lint,
    expect(
        clippy::disallowed_methods,
        reason = "git configuration outside the workspace, often a dotfiles link; it only adds ignore patterns"
    )
)]
fn global_excludes(root: &Path, errors: &mut Vec<String>) -> Option<IgnoreFile> {
    let path = global_excludes_path()?;
    if !path.is_file() {
        return None;
    }
    std::fs::read(&path)
        .map_err(|err| errors.push(format!("{}: {err}", path.display())))
        .ok()
        .map(|bytes| IgnoreFile::parse(root, &bytes))
}

/// Where git looks for the user's global excludes file.
#[cfg(not(test))]
fn global_excludes_path() -> Option<PathBuf> {
    ignore::gitignore::gitconfig_excludes_path()
}

#[cfg(test)]
thread_local! {
    /// The global excludes file a test's walks use; none by default, so a
    /// test neither reads nor depends on the developer's own git config.
    static TEST_GLOBAL_EXCLUDES: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Where this test thread's walks look for the global excludes file.
#[cfg(test)]
fn global_excludes_path() -> Option<PathBuf> {
    TEST_GLOBAL_EXCLUDES.with(|path| path.borrow().clone())
}

/// Use `path` as the global excludes file for walks on this test thread.
#[cfg(test)]
pub(crate) fn set_test_global_excludes(path: Option<PathBuf>) {
    TEST_GLOBAL_EXCLUDES.with(|slot| *slot.borrow_mut() = path);
}

#[cfg(test)]
thread_local! {
    /// The global git config file a test sets for its walks; none by
    /// default, so a test never depends on the developer's own git config.
    static TEST_GLOBAL_CONFIG: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Use `path` as the global git config file for walks on this test thread.
#[cfg(test)]
pub(crate) fn set_test_global_config(path: Option<PathBuf>) {
    TEST_GLOBAL_CONFIG.with(|slot| *slot.borrow_mut() = path);
}

/// The global git config file this test thread's walks read.
#[cfg(test)]
fn test_global_config() -> Option<PathBuf> {
    TEST_GLOBAL_CONFIG.with(|path| path.borrow().clone())
}

/// The canonical git directory a `.git` file in `dir` points to, and the
/// canonical common git directory it uses.
fn gitfile_dirs(dir: &Path, dot_git: &Path) -> Option<(PathBuf, PathBuf)> {
    git_dirs(dir.join(crate::policy::gitfile_path(&read_head(dot_git)?)?))
}

/// The git directory `git_dir` and its common directory, which its
/// `commondir` names (relative to it) or which is `git_dir` itself, both
/// resolved. git reads the config and `info/exclude` from the common
/// directory, whether `git_dir` is a `.git` directory or named by a
/// gitfile. `None` when either does not resolve.
#[cfg_attr(
    tool_file_lint,
    expect(
        clippy::disallowed_methods,
        reason = "a git directory pointer, resolved as git resolves it; it only locates the config and info/exclude, both read with no link followed"
    )
)]
fn git_dirs(git_dir: PathBuf) -> Option<(PathBuf, PathBuf)> {
    let common = match read_head(&git_dir.join("commondir")) {
        Some(text) => git_dir.join(crate::policy::common_dir_path(&text)),
        None => git_dir.clone(),
    };
    Some((
        std::fs::canonicalize(git_dir).ok()?,
        std::fs::canonicalize(common).ok()?,
    ))
}

/// The first 4 KiB of a small git pointer file, as text. The pointer is
/// followed as git follows it, then opened without blocking and only as a
/// regular file, so a FIFO or a device there reads as no pointer.
#[cfg_attr(
    tool_file_lint,
    expect(
        clippy::disallowed_methods,
        reason = "a git directory pointer, resolved as git resolves it; it is then opened with no link followed"
    )
)]
fn read_head(path: &Path) -> Option<String> {
    use std::io::Read as _;
    let mut text = String::new();
    open_resolved_file(&std::fs::canonicalize(path).ok()?)
        .ok()?
        .take(4096)
        .read_to_string(&mut text)
        .ok()?;
    Some(text)
}

/// The ignore file `file`, its patterns relative to `root`; `None` when it
/// is missing. Read with no link followed; a link or a read error is
/// reported.
fn read_ignore(root: &Path, file: &Path, errors: &mut Vec<String>) -> Option<IgnoreFile> {
    let bytes = match read_resolved_bytes(file) {
        Ok(bytes) => bytes,
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
            ) =>
        {
            return None;
        }
        Err(err) => {
            errors.push(format!("{}: {err}", file.display()));
            return None;
        }
    };
    Some(IgnoreFile::parse(root, &bytes))
}

/// Whether `path` is ignored, decided as the `ignore` crate decides: the
/// first source with a match wins, in the order `.caliche_ignore`,
/// `.ignore`, `.gitignore`, `info/exclude`, global excludes; within a
/// source, the deepest directory wins. With `require_git`, the git sources
/// count only inside a repository and only up to the nearest git
/// repository root, as git discovers one. Patterns fold
/// case as the config of the innermost git repository holding `path`
/// says, else as `plain_fold`.
fn is_ignored(
    stack: &[DirIgnores],
    global: Option<&IgnoreFile>,
    require_git: bool,
    (path, is_dir): (&Path, bool),
    plain_fold: Fold,
) -> bool {
    let fold = innermost_fold(stack.iter().rev().map(|dir| dir.fold), || plain_fold);
    let decide = |matcher: Option<&IgnoreFile>| matcher?.decide(path, is_dir, fold);
    let any_git = !require_git || stack.iter().any(|dir| dir.has_repo);
    let mut found: [Option<bool>; 4] = [None; 4];
    let mut saw_git = false;
    for dir in stack.iter().rev() {
        let git_counts = any_git && !saw_git;
        let sources = [
            (dir.caliche.as_ref(), true),
            (dir.ignore.as_ref(), true),
            (dir.git.as_ref(), git_counts),
            (dir.exclude.as_ref(), git_counts),
        ];
        for (slot, (matcher, counts)) in found.iter_mut().zip(sources) {
            if slot.is_none() && counts {
                *slot = decide(matcher);
            }
        }
        saw_git = saw_git || dir.has_git;
    }
    let global = if any_git { decide(global) } else { None };
    found
        .into_iter()
        .chain([global])
        .flatten()
        .next()
        .unwrap_or(false)
}

/// A repository with three files a tool walk lists and an index walk
/// leaves out two of: `above.rs` is in a `.gitignore` above the repository
/// root, and `hidden.rs` is in its `.caliche_ignore`. Each holds a `main`
/// with `needle` in it. Returns the canonical repository path.
#[cfg(test)]
pub(crate) fn tool_rules_fixture(top: &Path) -> PathBuf {
    let top = top.canonicalize().expect("top");
    let repo = top.join("repo");
    for dir in ["objects", "refs"] {
        std::fs::create_dir_all(repo.join(".git").join(dir)).expect("git dir");
    }
    std::fs::write(repo.join(".git/HEAD"), "ref: refs/heads/main\n").expect("git head");
    std::fs::write(top.join(".gitignore"), "above.rs\n").expect("outer ignore");
    std::fs::write(repo.join(".caliche_ignore"), "hidden.rs\n").expect("caliche ignore");
    for name in ["a.rs", "above.rs", "hidden.rs"] {
        std::fs::write(repo.join(name), "fn main() {} // needle\n").expect("file");
    }
    repo
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// Make `dir/.git` a git directory git accepts: a `HEAD`, `objects`
    /// and `refs`.
    #[expect(clippy::expect_used, reason = "test helper panics with context")]
    fn git_dir_at(dir: &Path) {
        for sub in ["objects", "refs"] {
            std::fs::create_dir_all(dir.join(".git").join(sub)).expect("git dir");
        }
        std::fs::write(dir.join(".git/HEAD"), "ref: refs/heads/main\n").expect("git head");
    }

    fn walk_names(root: &Path, options: WalkOptions) -> Vec<String> {
        let mut names = Vec::new();
        let errors = walk_tree(root, options, &mut |entry| {
            names.push(entry.relative.to_string_lossy().replace('\\', "/"));
            ControlFlow::Continue(())
        });
        assert!(errors.is_empty(), "{errors:?}");
        names
    }

    #[test]
    fn a_walk_skips_links_ignored_hidden_and_vcs_entries() {
        let tmp = tempfile::tempdir().expect("tmp");
        let root = tmp.path().canonicalize().expect("root");
        let outside = tempfile::tempdir().expect("outside");
        std::fs::write(outside.path().join("secret.txt"), "OUTSIDE").expect("secret");
        std::fs::create_dir_all(root.join("src/deep")).expect("dirs");
        std::fs::create_dir_all(root.join(".git")).expect("git");
        std::fs::create_dir_all(root.join("target")).expect("target");
        std::fs::write(root.join("src/deep/a.rs"), "a").expect("a");
        std::fs::write(root.join("target/out.rs"), "o").expect("o");
        std::fs::write(root.join(".hidden"), "h").expect("h");
        std::fs::write(root.join(".gitignore"), "target/\n").expect("ignore");
        std::os::unix::fs::symlink(outside.path(), root.join("out")).expect("link");

        assert_eq!(
            walk_names(&root, WalkOptions::default()),
            vec!["src", "src/deep", "src/deep/a.rs"]
        );
        assert_eq!(
            walk_names(
                &root,
                WalkOptions {
                    include_hidden: true,
                    ignores: Ignores::Off,
                    max_depth: Some(1),
                }
            ),
            vec![".gitignore", ".hidden", "src", "target"]
        );
    }

    /// A directory swapped for a link after it was listed, and before the
    /// walk enters it, is refused: the walk lists nothing outside.
    #[test]
    fn a_directory_swapped_for_a_link_mid_walk_is_not_entered() {
        let tmp = tempfile::tempdir().expect("tmp");
        let root = tmp.path().canonicalize().expect("root");
        let outside = tempfile::tempdir().expect("outside");
        std::fs::write(outside.path().join("secret.txt"), "OUTSIDE").expect("secret");
        std::fs::create_dir(root.join("sub")).expect("sub");
        std::fs::write(root.join("sub/inside.txt"), "in").expect("inside");

        let mut names = Vec::new();
        let errors = walk_tree(&root, WalkOptions::default(), &mut |entry| {
            names.push(entry.relative.to_string_lossy().replace('\\', "/"));
            if entry.relative == Path::new("sub") {
                std::fs::rename(root.join("sub"), root.join("moved")).expect("move");
                std::os::unix::fs::symlink(outside.path(), root.join("sub")).expect("swap");
            }
            ControlFlow::Continue(())
        });

        assert_eq!(names, vec!["sub"]);
        assert_eq!(errors.len(), 1, "{errors:?}");
    }

    /// A directory swapped for a link mid-walk is reported as unlisted, so a
    /// caller can tell "not seen" from "gone".
    #[test]
    fn a_directory_swapped_mid_walk_is_reported_unlisted() {
        let tmp = tempfile::tempdir().expect("tmp");
        let root = tmp.path().canonicalize().expect("root");
        let outside = tempfile::tempdir().expect("outside");
        std::fs::create_dir(root.join("sub")).expect("sub");

        let report = walk_tree_pruned(&root, WalkOptions::default(), &|_| false, &mut |entry| {
            if entry.relative == Path::new("sub") {
                std::fs::rename(root.join("sub"), root.join("moved")).expect("move");
                std::os::unix::fs::symlink(outside.path(), root.join("sub")).expect("swap");
            }
            ControlFlow::Continue(())
        });

        assert_eq!(report.unlisted, vec![root.join("sub")]);
    }

    /// Write `files` (path, content) below `root`, creating parents.
    #[expect(clippy::expect_used, reason = "test helper panics with context")]
    fn write_all(root: &Path, files: &[(&str, &str)]) {
        for (path, content) in files {
            let path = root.join(path);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("dirs");
            std::fs::write(path, content).expect("write");
        }
    }

    /// The user's global git excludes file applies to every walk.
    #[test]
    fn a_walk_honors_the_global_git_excludes() {
        let tmp = tempfile::tempdir().expect("tmp");
        let root = tmp.path().canonicalize().expect("root");
        write_all(
            &root,
            &[
                ("config/git/ignore", "globalsecret.toml\n"),
                ("ws/globalsecret.toml", "s"),
                ("ws/ok.toml", "o"),
            ],
        );
        set_test_global_excludes(Some(root.join("config/git/ignore")));

        let names = walk_names(&root.join("ws"), WalkOptions::default());
        set_test_global_excludes(None);

        assert_eq!(names, vec!["ok.toml"]);
    }

    /// A brace pattern and a pattern with a trailing tab hide what the
    /// `ignore` crate's reading hides in every git source, as the walks
    /// hid it before, though git reads both literally and lists the files.
    #[test]
    fn git_sources_hide_what_the_crate_reading_hides() {
        let tmp = tempfile::tempdir().expect("tmp");
        let top = tmp.path().canonicalize().expect("top");
        let rules = "*.{env,key}\na.secret\t\n";
        let files = [
            ("secret.env", "s"),
            ("id.key", "k"),
            ("a.secret", "a"),
            ("ok.rs", "o"),
        ];
        let walked = |(index, source): (usize, &str)| {
            let repo = top.join(format!("r{index}"));
            write_all(&repo, &files);
            std::fs::create_dir_all(repo.join(".git/info")).expect("git dir");
            git_dir_at(&repo);
            let global = repo.join(".git/global");
            let file = match source {
                "global" => global.clone(),
                _ => repo.join(source),
            };
            std::fs::write(file, rules).expect("rules");
            set_test_global_excludes(Some(global));
            let names = walk_names(&repo, WalkOptions::default());
            set_test_global_excludes(None);
            names
        };
        assert_eq!(
            [(0, "global"), (1, ".git/info/exclude"), (2, ".gitignore")].map(walked),
            [vec!["ok.rs"], vec!["ok.rs"], vec!["ok.rs"]]
        );
    }

    /// The root's own `.git/info/exclude` applies.
    #[test]
    fn a_walk_honors_the_roots_info_exclude() {
        let tmp = tempfile::tempdir().expect("tmp");
        let root = tmp.path().canonicalize().expect("root");
        write_all(
            &root,
            &[
                (".git/info/exclude", "secret.env\n"),
                ("secret.env", "s"),
                ("ok.rs", "o"),
            ],
        );
        git_dir_at(&root);

        assert_eq!(walk_names(&root, WalkOptions::default()), vec!["ok.rs"]);
    }

    /// A walk of a folder inside a repository applies that repository's
    /// `info/exclude`, as git does.
    #[test]
    fn a_walk_honors_the_enclosing_repos_info_exclude() {
        let tmp = tempfile::tempdir().expect("tmp");
        let repo = tmp.path().canonicalize().expect("repo");
        write_all(
            &repo,
            &[
                (".git/info/exclude", "secret.env\n"),
                ("app/secret.env", "s"),
                ("app/ok.rs", "o"),
            ],
        );
        git_dir_at(&repo);

        assert_eq!(
            walk_names(&repo.join("app"), WalkOptions::default()),
            vec!["ok.rs"]
        );
    }

    /// A linked worktree's `.git` file leads to the shared `info/exclude`.
    #[test]
    fn a_walk_of_a_linked_worktree_honors_the_shared_info_exclude() {
        let tmp = tempfile::tempdir().expect("tmp");
        let top = tmp.path().canonicalize().expect("top");
        write_all(
            &top,
            &[
                ("main/.git/info/exclude", "secret.env\n"),
                ("main/.git/worktrees/wt/commondir", "../..\n"),
                ("main/.git/worktrees/wt/HEAD", "ref: refs/heads/wt\n"),
                ("wt/secret.env", "s"),
                ("wt/ok.rs", "o"),
            ],
        );
        let gitdir = top.join("main/.git/worktrees/wt");
        std::fs::write(
            top.join("wt/.git"),
            format!("gitdir: {}\n", gitdir.display()),
        )
        .expect("gitfile");
        git_dir_at(&top.join("main"));

        assert_eq!(
            walk_names(&top.join("wt"), WalkOptions::default()),
            vec!["ok.rs"]
        );
    }

    /// For the tools, git ignore files above the repository root do not
    /// apply; for the indexer they do.
    #[test]
    fn git_ignore_files_above_the_repo_root_apply_only_to_the_index_walk() {
        let tmp = tempfile::tempdir().expect("tmp");
        let top = tmp.path().canonicalize().expect("top");
        git_dir_at(&top.join("repo"));
        write_all(
            &top,
            &[
                (".gitignore", "result\n"),
                ("repo/result", "r"),
                ("repo/ok.rs", "o"),
            ],
        );
        let tools = WalkOptions {
            ignores: Ignores::Tools,
            ..WalkOptions::default()
        };

        assert_eq!(
            walk_names(&top.join("repo"), tools),
            vec!["ok.rs", "result"]
        );
        assert_eq!(
            walk_names(&top.join("repo"), WalkOptions::default()),
            vec!["ok.rs"]
        );
    }

    /// An ignore file in a directory above the root, inside the repository,
    /// applies; a deeper one wins over a shallower one.
    #[test]
    fn a_walk_honors_ignore_files_above_the_root() {
        let tmp = tempfile::tempdir().expect("tmp");
        let repo = tmp.path().canonicalize().expect("repo");
        std::fs::create_dir_all(repo.join(".git")).expect("git dir");
        write_all(
            &repo,
            &[
                (".gitignore", "*.env\n"),
                ("pkg/.gitignore", "!keep.env\n"),
                ("pkg/app/secret.env", "s"),
                ("pkg/app/keep.env", "k"),
                ("pkg/app/ok.rs", "o"),
            ],
        );

        assert_eq!(
            walk_names(&repo.join("pkg/app"), WalkOptions::default()),
            vec!["keep.env", "ok.rs"]
        );
    }

    /// An ignore file above the root that is a link is not read; the walk
    /// reports it.
    #[test]
    fn a_linked_ignore_file_above_the_root_is_not_read() {
        let tmp = tempfile::tempdir().expect("tmp");
        let repo = tmp.path().canonicalize().expect("repo");
        std::fs::create_dir_all(repo.join(".git")).expect("git dir");
        write_all(
            &repo,
            &[("real-ignore", "secret.env\n"), ("app/secret.env", "s")],
        );
        std::os::unix::fs::symlink(repo.join("real-ignore"), repo.join(".gitignore"))
            .expect("ignore link");
        let mut names = Vec::new();

        let errors = walk_tree(&repo.join("app"), WalkOptions::default(), &mut |entry| {
            names.push(entry.relative.to_string_lossy().into_owned());
            ControlFlow::Continue(())
        });

        let link = repo.join(".gitignore");
        assert_eq!(names, vec!["secret.env"]);
        assert_eq!(
            errors,
            vec![format!(
                "{}: refusing to follow symlink at '.gitignore' in '{}'",
                link.display(),
                link.display()
            )]
        );
    }

    /// The files a walk of `root` with `ignores` finds, relative to it.
    fn walk_files(root: &Path, ignores: Ignores) -> Vec<String> {
        let mut files = Vec::new();
        let options = WalkOptions {
            ignores,
            ..WalkOptions::default()
        };
        let errors = walk_tree(root, options, &mut |entry| {
            if entry.kind == EntryKind::File {
                files.push(entry.relative.to_string_lossy().replace('\\', "/"));
            }
            ControlFlow::Continue(())
        });
        assert!(errors.is_empty(), "{errors:?}");
        files
    }

    /// A `.git` that is a link to a git directory is followed, as git
    /// follows it: the repository's ignore rules and its `info/exclude`
    /// apply, and the global excludes count.
    #[test]
    fn a_linked_git_dir_keeps_the_git_rules() {
        let tmp = tempfile::tempdir().expect("tmp");
        let top = tmp.path().canonicalize().expect("top");
        write_all(
            &top,
            &[
                ("global", "*.secret\n"),
                ("store/HEAD", "ref: refs/heads/main\n"),
                ("store/objects/.keep", ""),
                ("store/refs/.keep", ""),
                ("store/info/exclude", "ex.txt\n"),
                ("repo/.gitignore", "gi.txt\n"),
                ("repo/a.rs", "a"),
                ("repo/ex.txt", "e"),
                ("repo/sub/b.rs", "b"),
                ("repo/sub/ex.txt", "e"),
                ("repo/sub/gi.txt", "g"),
                ("repo/sub/k.secret", "s"),
            ],
        );
        std::os::unix::fs::symlink("../store", top.join("repo/.git")).expect("git link");
        set_test_global_excludes(Some(top.join("global")));

        let tools = walk_files(&top.join("repo/sub"), Ignores::Tools);
        let index = walk_files(&top.join("repo"), Ignores::Index);
        set_test_global_excludes(None);

        assert_eq!(tools, vec!["b.rs"]);
        assert_eq!(index, vec!["a.rs", "sub/b.rs"]);
    }

    /// A dangling `.git` or `.jj` link in a subdirectory makes no
    /// repository, so the parent's `.gitignore` still applies below it.
    #[test]
    fn a_dangling_vcs_link_makes_no_repository() {
        let tmp = tempfile::tempdir().expect("tmp");
        let repo = tmp.path().canonicalize().expect("repo");
        std::fs::create_dir_all(repo.join(".git")).expect("git dir");
        write_all(
            &repo,
            &[
                (".gitignore", "sec.txt\n"),
                ("d/ok.rs", "o"),
                ("d/sec.txt", "s"),
                ("e/sec.txt", "s"),
            ],
        );
        std::os::unix::fs::symlink("nowhere", repo.join("d/.git")).expect("git link");
        std::os::unix::fs::symlink("nowhere", repo.join("e/.jj")).expect("jj link");

        assert_eq!(walk_files(&repo, Ignores::Tools), vec!["d/ok.rs"]);
    }

    /// A `.git` or `.jj` of any kind makes the git rules count, as the old
    /// walker counted one: a FIFO, a link to a device, or a `.git` file
    /// that points at one. The `.gitignore` there then applies, both at the
    /// walk root and above it, and the walk reports no error.
    #[test]
    fn a_vcs_entry_of_any_kind_makes_a_repository() {
        let tmp = tempfile::tempdir().expect("tmp");
        let top = tmp.path().canonicalize().expect("top");
        let cases = ["fifo-git", "null-git", "null-jj", "gitdir-null"];
        for case in cases {
            write_all(
                &top.join(case),
                &[
                    (".gitignore", "sec.txt\n"),
                    ("sec.txt", "s"),
                    ("deep/sec.txt", "s"),
                    ("deep/ok.rs", "o"),
                ],
            );
        }
        let status = crate::policy::program_command("mkfifo")
            .arg(top.join("fifo-git/.git"))
            .status()
            .expect("run mkfifo");
        assert!(status.success());
        std::os::unix::fs::symlink("/dev/null", top.join("null-git/.git")).expect("git link");
        std::os::unix::fs::symlink("/dev/null", top.join("null-jj/.jj")).expect("jj link");
        std::fs::write(top.join("gitdir-null/.git"), "gitdir: /dev/null\n").expect("gitfile");

        let walked: Vec<(Vec<String>, Vec<String>)> = cases
            .iter()
            .map(|case| {
                (
                    walk_files(&top.join(case), Ignores::Tools),
                    walk_files(&top.join(case).join("deep"), Ignores::Tools),
                )
            })
            .collect();

        let expected = (vec!["deep/ok.rs".to_owned()], vec!["ok.rs".to_owned()]);
        assert_eq!(walked, vec![expected; 4]);
    }

    /// A pruned directory is visited and not entered.
    #[test]
    fn a_pruned_directory_is_not_entered() {
        let tmp = tempfile::tempdir().expect("tmp");
        let root = tmp.path().canonicalize().expect("root");
        std::fs::create_dir_all(root.join("skip/inner")).expect("dirs");
        std::fs::write(root.join("skip/inner/a.rs"), "a").expect("a");
        std::fs::write(root.join("b.rs"), "b").expect("b");

        let mut names = Vec::new();
        let report = walk_tree_pruned(
            &root,
            WalkOptions::default(),
            &|entry| entry.relative == Path::new("skip"),
            &mut |entry| {
                names.push(entry.relative.to_string_lossy().replace('\\', "/"));
                ControlFlow::Continue(())
            },
        );

        assert_eq!(names, vec!["b.rs", "skip"]);
        assert!(report.unlisted.is_empty());
    }

    #[test]
    fn entry_kind_does_not_follow_a_link() {
        use crate::agent::tools::common::path::{entry_kind, is_walked_file};
        let tmp = tempfile::tempdir().expect("tmp");
        let root = tmp.path().canonicalize().expect("root");
        std::fs::write(root.join("file"), "f").expect("file");
        std::os::unix::fs::symlink(root.join("file"), root.join("link")).expect("link");

        assert!(is_walked_file(&root.join("file")));
        assert!(!is_walked_file(&root.join("link")));
        assert!(!is_walked_file(&root.join("missing")));
        assert_eq!(entry_kind(&root.join("link")), Some(EntryKind::Other));
    }

    /// Write `files` under a new directory and return it, canonical.
    #[expect(clippy::expect_used, reason = "test helper panics with context")]
    fn tree(files: &[(&str, &[u8])]) -> (tempfile::TempDir, PathBuf) {
        let tmp = tempfile::tempdir().expect("tmp");
        let root = tmp.path().canonicalize().expect("root");
        for (name, content) in files {
            let path = root.join(name);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("dirs");
            std::fs::write(path, content).expect("file");
        }
        (tmp, root)
    }

    const HEAD: (&str, &[u8]) = (".git/HEAD", b"ref: refs/heads/main\n");

    /// The entries that make `.git` a directory git takes as a git
    /// directory: a `HEAD`, `objects` and `refs`.
    const GIT_DIR: [(&str, &[u8]); 3] =
        [HEAD, (".git/objects/.keep", b""), (".git/refs/.keep", b"")];

    /// A negation only one reading of a `.caliche_ignore` sees does not
    /// un-hide a file a `.gitignore` hides: the crate reading stops at the
    /// line that is not UTF-8.
    #[test]
    fn a_negation_one_reading_sees_does_not_unhide() {
        let (_tmp, root) = tree(&[
            HEAD,
            (".gitignore", b"a.secret\n"),
            (".caliche_ignore", b"\xff\n!a.secret\n"),
            ("a.secret", b"x"),
            ("ok.rs", b"x"),
        ]);
        assert_eq!(walk_files(&root, Ignores::Index), vec!["ok.rs"]);
    }

    /// Outside any repository the fold is the global config's.
    #[test]
    fn a_directory_outside_any_repository_folds_as_the_global_config_says() {
        let (_tmp, dir) = tree(&[
            ("plain/ok.rs", b"x"),
            ("gitconfig", b"[core]\n\tignorecase = true\n"),
        ]);
        let unset = ignore_fold(&dir.join("plain"));
        set_test_global_config(Some(dir.join("gitconfig")));
        let set = ignore_fold(&dir.join("plain"));
        set_test_global_config(None);
        assert_eq!((unset, set), (Fold::Off, Fold::On));
    }

    /// A directory that does not resolve folds as unknown, so a pattern
    /// hides what it matches either way.
    #[test]
    fn an_unresolved_directory_folds_as_unknown() {
        let (_tmp, dir) = tree(&[]);
        assert_eq!(ignore_fold(&dir.join("missing")), Fold::Unknown);
    }

    /// The fold of a directory with a `.jj` alone, or with a `.git`
    /// directory git does not take as a git directory, is the outer
    /// repository's, as git walks past it. A gitfile that names no git
    /// directory, missing or not one git takes, gives an unknown fold,
    /// which hides what a pattern matches either way.
    #[test]
    fn folds_come_from_the_innermost_git_entry() {
        let fold: &[u8] = b"[core]\n\tignorecase = true\n";
        let rule: &[u8] = b"SECRET.env\n";
        let (_tmp, top) = tree(&[
            GIT_DIR[0],
            GIT_DIR[1],
            GIT_DIR[2],
            (".git/config", fold),
            ("gitconfig", b""),
            ("jj/.jj/x", b""),
            ("stray/.git/stray", b""),
            ("stray/.caliche_ignore", rule),
            ("stray/secret.env", b"x"),
            ("stray/ok.rs", b"x"),
            ("jj/.caliche_ignore", rule),
            ("jj/secret.env", b"x"),
            ("jj/ok.rs", b"x"),
            ("bad/.git", b"gitdir: /nonexistent\n"),
            ("bad/.caliche_ignore", rule),
            ("bad/secret.env", b"x"),
            ("bad/ok.rs", b"x"),
        ]);
        let (_plain, plain) = tree(&[
            ("bad/.git", b"gitdir: /nonexistent\n"),
            ("bad/.caliche_ignore", rule),
            ("bad/secret.env", b"x"),
            ("bad/ok.rs", b"x"),
            ("named/.git", b"gitdir: ../not-git\n"),
            ("named/.caliche_ignore", rule),
            ("named/secret.env", b"x"),
            ("named/ok.rs", b"x"),
            ("not-git/x", b""),
        ]);
        set_test_global_config(Some(top.join("gitconfig")));
        let found = (
            walk_files(&top.join("jj"), Ignores::Index),
            walk_files(&top.join("stray"), Ignores::Index),
            walk_files(&top.join("bad"), Ignores::Index),
            walk_files(&plain.join("bad"), Ignores::Index),
            walk_files(&plain.join("named"), Ignores::Index),
            ignore_fold(&top.join("jj")),
            ignore_fold(&top.join("stray")),
            ignore_fold(&plain.join("bad")),
            ignore_fold(&plain.join("named")),
        );
        set_test_global_config(None);
        assert_eq!(
            found,
            (
                vec!["ok.rs".to_owned()],
                vec!["ok.rs".to_owned()],
                vec!["ok.rs".to_owned()],
                vec!["ok.rs".to_owned()],
                vec!["ok.rs".to_owned()],
                Fold::On,
                Fold::On,
                Fold::Unknown,
                Fold::Unknown,
            )
        );
    }

    /// A line of a million `**/` does not overflow the stack of a walk.
    #[test]
    fn a_long_double_star_line_does_not_crash_a_walk() {
        let mut line = b"**/".repeat(1 << 20);
        line.extend(b"zz\n");
        let (_tmp, root) = tree(&[HEAD, (".gitignore", &line), ("a.txt", b"x"), ("d/zz", b"x")]);
        let run = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(move || walk_files(&root, Ignores::Index))
            .expect("thread")
            .join()
            .expect("no overflow");
        assert_eq!(run, vec!["a.txt"]);
    }

    /// A walk of a thousand files against a large hostile `.gitignore`
    /// takes a bounded number of match steps, with `core.ignorecase` off
    /// and on, and each file still hides what git hides: the walks no
    /// longer try every token of every pattern over every path.
    #[test]
    fn hostile_ignore_files_keep_matching_cost_bounded() {
        let cases: [(&str, Vec<u8>, &str); 8] = [
            (
                "one long line",
                {
                    let mut line = b"**/".repeat(350_000);
                    line.extend(b"zz*\n");
                    line
                },
                "d3/zz",
            ),
            (
                "many single wildcards",
                {
                    let mut lines = b"zz\na".to_vec();
                    lines.extend(b"?".repeat(350_000));
                    lines.push(b'\n');
                    lines
                },
                "d3/zz",
            ),
            (
                "an early mismatch",
                format!("zz\n?b{}\n", "?".repeat(59)).into_bytes(),
                "d3/zz",
            ),
            (
                "long literals",
                format!("zz\n{}", format!("{}\n", "a".repeat(60)).repeat(100_000)).into_bytes(),
                "d3/zz",
            ),
            (
                "double stars",
                "**/**/**/**/**/**/**/**/q\n".repeat(100_000).into_bytes(),
                "d3/q",
            ),
            (
                "star then text",
                (0..100_000)
                    .map(|index| format!("*{index}x\n"))
                    .collect::<String>()
                    .into_bytes(),
                "d3/a5x",
            ),
            (
                "classes and stars",
                (0..100_000)
                    .map(|index| format!("d{index}/[[:alpha:]]*x?y**\n"))
                    .collect::<String>()
                    .into_bytes(),
                "d7/axzyq",
            ),
            (
                "letters to fold",
                (0..100_000).fold(b"zz\n".to_vec(), |mut lines, index| {
                    lines.extend(format!("A{index}*\n").into_bytes());
                    lines
                }),
                "d3/zz",
            ),
        ];
        let folding: &[u8] = b"[core]\n\tignorecase = true\n";
        for ((case, gitignore, hidden), fold) in
            cases.iter().flat_map(|case| [(case, false), (case, true)])
        {
            let names: Vec<String> = (0..1000)
                .map(|index| format!("d{index}/{}{index}", "a".repeat(60)))
                .collect();
            let mut files: Vec<(&str, &[u8])> = names
                .iter()
                .map(|name| (name.as_str(), &b"x"[..]))
                .collect();
            files.extend(GIT_DIR);
            files.extend([(".gitignore", gitignore.as_slice()), (*hidden, b"x")]);
            if fold {
                files.push((".git/config", folding));
            }
            let (_tmp, root) = tree(&files);
            assert_eq!(ignore_fold(&root), if fold { Fold::On } else { Fold::Off });
            ignore_pattern::set_test_step_budget(Some(STEP_BUDGET));
            let mut listed = walk_files(&root, Ignores::Index);
            ignore_pattern::set_test_step_budget(None);
            listed.sort();
            let mut expected = names.clone();
            expected.sort();
            assert_eq!(listed, expected, "{case}, folding {fold}");
        }
    }

    /// The match steps one walk of the bound test may take.
    const STEP_BUDGET: usize = 2_000_000;

    /// A nested repository whose config includes itself many times does
    /// not stall a walk, and its fold is unknown.
    #[test]
    fn a_self_including_nested_config_does_not_stall_a_walk() {
        let mut config = "[include]\n".to_owned();
        config.push_str(&"\tpath = config\n".repeat(10));
        let (_tmp, root) = tree(&[
            ("vendor/x/.git/HEAD", b"ref: refs/heads/main\n"),
            ("vendor/x/.git/objects/.keep", b""),
            ("vendor/x/.git/refs/.keep", b""),
            ("vendor/x/.git/config", config.as_bytes()),
            ("vendor/x/a.txt", b"x"),
        ]);
        let start = std::time::Instant::now();
        let files = walk_files(&root, Ignores::Index);
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
        assert_eq!(
            (files, ignore_fold(&root.join("vendor/x"))),
            (vec!["vendor/x/a.txt".to_owned()], Fold::Unknown)
        );
    }
}

#[cfg(test)]
mod every_platform_tests;

#[cfg(all(test, unix))]
mod parity_tests;

#[cfg(all(test, unix))]
mod case_fold_tests;

#[cfg(all(test, unix))]
mod rule_tests;

#[cfg(all(test, unix))]
mod root_tests;
