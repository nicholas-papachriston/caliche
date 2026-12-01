//! Each case of the walk matrix and the documented rule it comes from.
//! The CLI reader's own cases in `caliche_cli` are not listed here.
//!
//! The rules paraphrase gitignore(5), git-config(1) and glob(7). Where the
//! documents say nothing or disagree, as for a byte order mark, a NUL, a
//! backslash in brackets or case folding, the rule says so, and the git
//! run in the matrix decides.

use std::collections::BTreeSet;

use super::case_fold_tests::{CONFIGS, PATTERNS, UNKNOWN};
use super::parity_tests::{ENCODINGS, LAYERED, SYNTAX};
use super::root_tests::{ROOTS, WORKSPACES};

const BLANK: &str = "gitignore(5) PATTERN FORMAT: a blank line matches no file.";
const BOM: &str = "gitignore(5) does not cover a byte order mark; the git oracle skips a UTF-8 one at the start of the file.";
const BRACE: &str = "gitignore(5) PATTERN FORMAT: names *, ?, ranges, ** and backslash as special and nothing else, so braces and commas are literal.";
const BYTES: &str = "gitignore(5) does not cover encodings; the git oracle matches bytes, so a line need not be UTF-8.";
const CFG_BOOL: &str = "git-config(1) CONFIGURATION FILE, Values: a boolean is true for yes, on, true or 1 in any case, and a name with no = is true.";
const CFG_FILES: &str = "git-config(1) FILES: the repository config overrides the global config (GIT_CONFIG_GLOBAL, or $XDG_CONFIG_HOME/git/config and ~/.gitconfig).";
const CFG_INCLUDE: &str = "git-config(1) Includes: include.path and includeIf.<condition>.path read another file where they appear.";
const CFG_NESTED: &str = "git-config(1) FILES names the config of the repository git runs in and does not cover a repository nested in another; the git run decides.";
const CFG_PLAIN: &str =
    "git-config(1) FILES: outside a repository only the system and global configs apply.";
const CFG_SUB: &str =
    "git-config(1) CONFIGURATION FILE, Syntax: [core \"x\"] is a subsection, not the core section.";
const CFG_SYNTAX: &str = "git-config(1) CONFIGURATION FILE, Syntax: section and key names ignore case, ; and # start comments, a value may be quoted, and the last value wins.";
const CFG_UNSET: &str = "git-config(1) core.ignorecase: the default is false; git init sets it when the file system folds case.";
const CFG_WT: &str = "git-config(1) FILES: $GIT_DIR/config.worktree is read when extensions.worktreeConfig is set; otherwise a linked work tree reads the common config.";
const COMMENT: &str = "gitignore(5) PATTERN FORMAT: a line starting with # is a comment; a backslash before a leading # makes it a pattern.";
const CRLF: &str = "gitignore(5) does not cover line ends; the git oracle drops one carriage return before each newline.";
const DIR_FILE: &str = "gitignore(5) PATTERN FORMAT: a pattern without a trailing slash matches a file or a directory.";
const DSTAR_LEAD: &str = "gitignore(5) PATTERN FORMAT: a leading **/ matches in all directories.";
const DSTAR_MID: &str = "gitignore(5) PATTERN FORMAT: /**/ matches zero or more directories.";
const DSTAR_OTHER: &str =
    "gitignore(5) PATTERN FORMAT: other consecutive asterisks are regular asterisks.";
const DSTAR_RUN: &str = "gitignore(5) PATTERN FORMAT says other consecutive asterisks are regular asterisks; for a run of three or more that is a whole part of the path, the git run decides, and it reads the run as **.";
const DSTAR_TRAIL: &str = "gitignore(5) PATTERN FORMAT: a trailing /** matches everything inside.";
const ESC: &str = "gitignore(5) PATTERN FORMAT: a backslash escapes the character after it.";
const ESC_END: &str = "gitignore(5) does not cover a backslash at the end of a pattern, with nothing to escape; the git run decides, and the pattern then matches nothing.";
const FOLD: &str = "git-config(1) core.ignoreCase speaks of file names on a file system that folds case, not of ignore patterns; the git run decides, and it folds ASCII letters only.";
const FOLD_QUIRK: &str = "git-config(1) core.ignoreCase says nothing of ignore patterns; the git run decides, and it folds the name and plain pattern letters but compares a bracket member or an escaped letter with the lower-cased name.";
const NEG: &str = "gitignore(5) PATTERN FORMAT: a leading ! negates the pattern and re-includes a file an earlier pattern excluded; a backslash before a leading ! makes it literal.";
const NEG_PARENT: &str = "gitignore(5) PATTERN FORMAT: a file cannot be re-included when a parent directory of it is excluded.";
const NUL: &str = "gitignore(5) does not cover NUL; the git oracle ends the pattern at it.";
const POSIX: &str = "glob(7) Character classes: [:name:] inside brackets names a class, as git's fnmatch(3) reading of gitignore(5) brackets uses it.";
const RANGE: &str = "gitignore(5) PATTERN FORMAT: a range such as [a-zA-Z] matches one character in it; brackets follow fnmatch(3) with FNM_PATHNAME as glob(7) describes: a leading ! negates, a leading ] and an end - are members, a range runs in collating order, and no bracket matches a slash.";
const CARET: &str = "glob(7) leaves a leading ^ in brackets undefined; the git run decides, and it negates the bracket.";
const CLASS_ESC: &str = "gitignore(5) PATTERN FORMAT: a backslash escapes the character after it, while glob(7) says a character in brackets stands for itself; the git run decides, and it reads the backslash as an escape.";
const UNCLOSED: &str = "gitignore(5) and glob(7) do not say what a [ with no closing ] does in a pattern; the git run decides, and the pattern then matches nothing.";
const WS_OTHER: &str = "gitignore(5) PATTERN FORMAT speaks only of trailing spaces; for other whitespace, and for an escape before it, the git run decides, and it keeps them in the pattern.";
const POSIX_EDGE: &str = "glob(7) does not cover an unknown class name, an empty [::] or a class as the end of a range; the git run decides.";
const DSTAR_ONLY: &str = "gitignore(5) PATTERN FORMAT does not cover a pattern of only **; the git run decides, and it matches every path.";
const POSIX_NAME: &str = "glob(7) does not say where a class name ends; the git run decides: the name runs to the first ], and with no : right before that ] the [ is a plain member.";
const POSIX_SPACE: &str = "glob(7) defers [:space:] to isspace(3); git's own reading, as the git run shows, is space, tab, newline and carriage return only.";
const DSTAR_ESC: &str = "gitignore(5) PATTERN FORMAT does not cover ** before an escaped slash; the git run decides: it crosses directories and needs at least one.";
const SPACE_MID: &str = "gitignore(5) PATTERN FORMAT does not cover a space inside a pattern; the git run decides, and it matches a space.";
const CFG_QUOTED: &str =
    "git-config(1) CONFIGURATION FILE, Syntax: a value may be quoted, and the quotes are removed.";
const CFG_WT_V0: &str = "git-config(1) FILES names config.worktree only with extensions.worktreeConfig and does not cover repositoryformatversion 0; the git run decides, and it reads the file.";
const CFG_WT_INCLUDE: &str = "git-config(1) does not say whether extensions.worktreeConfig may come from an included file; git reads the extension only from the repository's own config when it checks the repository format, so an included value does not enable config.worktree. The git run decides.";
const CFG_DISCOVERY: &str = "git-config(1) FILES names the config of the repository git runs in, and git(1) GIT_DIR describes discovery: git walks past a .git directory that is not a git directory (with a HEAD, objects and refs), so the repository above is the one git runs in. The git run decides.";
const CFG_PREFIX: &str = "git-config(1) Includes: a path that starts with %(prefix)/ is relative to the prefix git was installed under. The walks do not know that prefix, so they cannot tell whether git folds case, and they lean toward hiding as CFG_UNKNOWN says; the git run here reads no file there.";
const ROOT_DISCOVERY: &str = "gitignore(5) DESCRIPTION reads the .gitignore files and $GIT_DIR/info/exclude of the repository git runs in, and git(1) GIT_DIR describes discovery: git walks past a .git that is not a git directory (with a HEAD, objects and refs) or that names none, so the rules of the repository above apply below it. The git run decides.";
const ROOT_JJ: &str = "git(1) GIT_DIR: discovery looks for .git only, so to git a .jj directory is a plain directory, and the rules of the repository above apply below it. The git run decides.";
const ROOT_JJ_ALONE: &str = "gitignore(5) covers a repository only, and git refuses to list a directory outside one. A .jj workspace keeps its .gitignore files, and the walks apply the git rules there as in a repository, so they hide more than git's rules alone would; the git run here lists nothing.";
const ROOT_PLAIN: &str = "gitignore(5) covers a repository only, and git refuses to list a directory outside one; with no .git or .jj there, the walks apply no git rules.";
const CFG_UNKNOWN: &str = "git-config(1) does not say what a reader that cannot tell the value should do; when it cannot, a pattern hides what it matches with or without folding, and a negation un-hides only what it matches both ways.";
const SLASH: &str = "gitignore(5) PATTERN FORMAT: a slash at the start or in the middle makes the pattern relative to the directory of its ignore file; otherwise it matches at any level.";
const SOURCES: &str = "gitignore(5) DESCRIPTION: sources by precedence, highest first: .gitignore files, where a deeper file overrides a higher one, then $GIT_DIR/info/exclude, then core.excludesFile; within one source the last matching pattern decides.";
const STAR: &str = "gitignore(5) PATTERN FORMAT: * matches anything but a slash, and ? one character that is not a slash.";
const TRAIL: &str =
    "gitignore(5) PATTERN FORMAT: trailing spaces are ignored unless quoted with a backslash.";
const TRAIL_SLASH: &str = "gitignore(5) PATTERN FORMAT: a trailing slash matches only a directory.";

/// Every case as (table, case, rule).
const RULES: [(&str, &str, &str); 254] = [
    ("encodings", "bom", BOM),
    ("encodings", "bom-brace", BOM),
    ("encodings", "bad-after", BYTES),
    ("encodings", "bad-before", BYTES),
    ("encodings", "crlf", CRLF),
    ("encodings", "bom-crlf", BOM),
    ("encodings", "space-crlf", CRLF),
    ("encodings", "bad-crlf", CRLF),
    ("encodings", "nul", NUL),
    ("encodings", "tab", WS_OTHER),
    ("encodings", "bad-negation", BYTES),
    ("encodings", "tab-only", WS_OTHER),
    ("encodings", "esc-space-space", TRAIL),
    ("encodings", "nbsp", WS_OTHER),
    ("encodings", "negated-tab", WS_OTHER),
    ("encodings", "esc-tab", WS_OTHER),
    ("encodings", "tab-space", WS_OTHER),
    ("encodings", "esc-space-tab", WS_OTHER),
    ("encodings", "dbl-bs-space", TRAIL),
    ("encodings", "ideo-space", WS_OTHER),
    ("encodings", "formfeed", WS_OTHER),
    ("encodings", "cr-cr", CRLF),
    ("encodings", "space-only-esc", TRAIL),
    ("encodings", "dbl-bs-tab", WS_OTHER),
    ("encodings", "trail-spaces", TRAIL),
    ("encodings", "space-esc-space", TRAIL),
    ("encodings", "braces", BRACE),
    ("encodings", "braces-comma", BRACE),
    ("encodings", "brace-tab", BRACE),
    ("encodings", "esc-in-class", CLASS_ESC),
    ("encodings", "posix", POSIX),
    ("encodings", "posix-neg", POSIX),
    ("encodings", "posix-space", POSIX),
    ("encodings", "posix-bad", BYTES),
    ("encodings", "mixed", BYTES),
    ("syntax", "star-ext", STAR),
    ("syntax", "star-mid", STAR),
    ("syntax", "star-under-dir", STAR),
    ("syntax", "star-basename", STAR),
    ("syntax", "star-dir-star", STAR),
    ("syntax", "qmark", STAR),
    ("syntax", "qmark-slash", STAR),
    ("syntax", "dstar-lead", DSTAR_LEAD),
    ("syntax", "dstar-lead-dir", DSTAR_LEAD),
    ("syntax", "dstar-trail", DSTAR_TRAIL),
    ("syntax", "dstar-mid", DSTAR_MID),
    ("syntax", "dstar-inword", DSTAR_OTHER),
    ("syntax", "dstar-after-slash", DSTAR_OTHER),
    ("syntax", "dstar-ext", DSTAR_LEAD),
    ("syntax", "lead-slash", SLASH),
    ("syntax", "lead-slash-star", SLASH),
    ("syntax", "mid-slash", SLASH),
    ("syntax", "trail-slash", TRAIL_SLASH),
    ("syntax", "trail-slash-star", TRAIL_SLASH),
    ("syntax", "range", RANGE),
    ("syntax", "range-bang", RANGE),
    ("syntax", "range-caret", CARET),
    ("syntax", "range-reverse", RANGE),
    ("syntax", "class-close-first", RANGE),
    ("syntax", "class-neg-close", RANGE),
    ("syntax", "class-dash-end", RANGE),
    ("syntax", "class-dash-start", RANGE),
    ("syntax", "class-esc-close", CLASS_ESC),
    ("syntax", "class-esc-dash", CLASS_ESC),
    ("syntax", "class-esc-range", CLASS_ESC),
    ("syntax", "class-slash", RANGE),
    ("syntax", "class-unclosed", UNCLOSED),
    ("syntax", "posix-alnum", POSIX),
    ("syntax", "posix-alpha", POSIX),
    ("syntax", "posix-blank", POSIX),
    ("syntax", "posix-cntrl", POSIX),
    ("syntax", "posix-digit", POSIX),
    ("syntax", "posix-graph", POSIX),
    ("syntax", "posix-lower", POSIX),
    ("syntax", "posix-print", POSIX),
    ("syntax", "posix-punct", POSIX),
    ("syntax", "posix-space-xy", POSIX),
    ("syntax", "posix-upper", POSIX),
    ("syntax", "posix-xdigit", POSIX),
    ("syntax", "posix-two", POSIX),
    ("syntax", "posix-neg-alpha", POSIX),
    ("syntax", "posix-unknown", POSIX_EDGE),
    ("syntax", "esc-at-end", ESC_END),
    ("syntax", "comment-line", COMMENT),
    ("syntax", "posix-first-close", POSIX_NAME),
    ("syntax", "posix-name-unclosed", POSIX_NAME),
    ("syntax", "posix-empty-name", POSIX_NAME),
    ("syntax", "posix-space-git", POSIX_SPACE),
    ("syntax", "qmark-no-slash", STAR),
    ("syntax", "glued-dstar", DSTAR_OTHER),
    ("syntax", "dstar-esc-slash", DSTAR_ESC),
    ("syntax", "esc-star", ESC),
    ("syntax", "esc-qmark", ESC),
    ("syntax", "esc-bracket", ESC),
    ("syntax", "esc-hash", COMMENT),
    ("syntax", "esc-bang", NEG),
    ("syntax", "esc-backslash", ESC),
    ("syntax", "bang-mid", NEG),
    ("syntax", "braces-empty", BRACE),
    ("syntax", "space-mid", SPACE_MID),
    ("syntax", "negation", NEG),
    ("syntax", "negation-in-dir", NEG),
    ("syntax", "negation-under-dir", NEG_PARENT),
    ("syntax", "negation-star", NEG),
    ("syntax", "negation-esc-class", NEG),
    ("syntax", "negation-posix-space", NEG),
    ("syntax", "negation-posix-dash", NEG),
    ("syntax", "negation-brace", NEG),
    ("syntax", "negation-escape", ESC),
    ("syntax", "negation-unclosed", UNCLOSED),
    ("syntax", "dstar-zero", DSTAR_MID),
    ("syntax", "dstar-lead-path", DSTAR_LEAD),
    ("syntax", "dstar-only", DSTAR_ONLY),
    ("syntax", "dstar-triple", DSTAR_RUN),
    ("syntax", "dstar-reinclude", DSTAR_TRAIL),
    ("syntax", "star-slash", STAR),
    ("syntax", "negation-dirs", NEG),
    ("syntax", "dir-and-file", DIR_FILE),
    ("syntax", "blank-lines", BLANK),
    ("syntax", "hash-after-space", COMMENT),
    ("syntax", "esc-space-lead", ESC),
    ("syntax", "posix-alpha-upper", POSIX),
    ("syntax", "posix-alnum-upper", POSIX),
    ("syntax", "posix-xdigit-upper", POSIX),
    ("syntax", "posix-upper-all", POSIX),
    ("syntax", "posix-lower-all", POSIX),
    ("syntax", "posix-empty", POSIX_EDGE),
    ("syntax", "range-to-posix", POSIX_EDGE),
    ("syntax", "range-nonascii", BYTES),
    ("syntax", "posix-dash-end", POSIX),
    ("syntax", "class-esc-dash-mid", CLASS_ESC),
    ("syntax", "negation-posix-space-2", NEG),
    ("syntax", "negation-esc-dash", NEG),
    ("syntax", "negation-posix-unknown", NEG),
    ("syntax", "negation-posix-dash-end", NEG),
    ("syntax", "negation-brace-alt", NEG),
    ("syntax", "negation-brace-comma", NEG),
    ("syntax", "negation-esc-close", NEG),
    ("syntax", "negation-trail-space", NEG),
    ("syntax", "negation-after-tab", NEG),
    ("syntax", "negation-crlf", NEG),
    ("syntax", "negation-esc-space-crlf", TRAIL),
    ("syntax", "negation-nul", NEG),
    ("syntax", "negation-brace-tab", NEG),
    ("syntax", "negation-posix-alpha", NEG),
    ("layered", "nested-anchored", SLASH),
    ("layered", "nested-middle-slash", SLASH),
    ("layered", "nested-basename", SLASH),
    ("layered", "nested-dstar-lead", DSTAR_LEAD),
    ("layered", "nested-dstar-trail", DSTAR_TRAIL),
    ("layered", "nested-dir-only", TRAIL_SLASH),
    ("layered", "nested-negation", SOURCES),
    ("layered", "nested-hides", SOURCES),
    ("layered", "nested-under-excluded", NEG_PARENT),
    ("layered", "gitignore-over-global", SOURCES),
    ("layered", "gitignore-over-exclude", SOURCES),
    ("layered", "exclude-over-global", SOURCES),
    ("layered", "global-negation-loses", SOURCES),
    ("layered", "exclude-negation-loses", SOURCES),
    ("fold", "literal-lower", FOLD),
    ("fold", "literal-upper", FOLD),
    ("fold", "star-ext", FOLD),
    ("fold", "dir", FOLD),
    ("fold", "dir-any", FOLD),
    ("fold", "anchored", FOLD),
    ("fold", "dstar", FOLD),
    ("fold", "dstar-mid", FOLD),
    ("fold", "range-upper", FOLD),
    ("fold", "range-lower", FOLD),
    ("fold", "range-span", FOLD),
    ("fold", "member", FOLD_QUIRK),
    ("fold", "member-same", FOLD_QUIRK),
    ("fold", "member-lower", FOLD_QUIRK),
    ("fold", "class-neg", FOLD_QUIRK),
    ("fold", "range-neg", FOLD),
    ("fold", "posix-upper", FOLD),
    ("fold", "posix-lower", FOLD),
    ("fold", "qmark", FOLD),
    ("fold", "escape", FOLD_QUIRK),
    ("fold", "escape-lower", FOLD_QUIRK),
    ("fold", "brace", FOLD),
    ("fold", "negation", FOLD),
    ("fold", "negation-class", FOLD_QUIRK),
    ("fold", "negation-dir", FOLD),
    ("fold", "e-acute", FOLD),
    ("fold", "omega", FOLD),
    ("fold", "kelvin", FOLD),
    ("fold", "dotless-i", FOLD),
    ("fold", "sharp-s", FOLD),
    ("config", "unset", CFG_UNSET),
    ("config", "repo-true", CFG_BOOL),
    ("config", "repo-false", CFG_BOOL),
    ("config", "repo-yes", CFG_BOOL),
    ("config", "repo-on", CFG_BOOL),
    ("config", "repo-one", CFG_BOOL),
    ("config", "repo-bare", CFG_BOOL),
    ("config", "repo-shout", CFG_SYNTAX),
    ("config", "repo-quoted", CFG_QUOTED),
    ("config", "repo-comment", CFG_SYNTAX),
    ("config", "repo-last-false", CFG_SYNTAX),
    ("config", "repo-subsection", CFG_SUB),
    ("config", "repo-inline", CFG_SYNTAX),
    ("config", "repo-crlf", CFG_SYNTAX),
    ("config", "repo-crlf-bare", CFG_SYNTAX),
    ("config", "repo-crlf-continued", CFG_SYNTAX),
    ("config", "repo-dash-key", CFG_SYNTAX),
    ("config", "repo-dash-section", CFG_SYNTAX),
    ("config", "repo-hash-in-quotes", CFG_SYNTAX),
    ("config", "global-true", CFG_FILES),
    ("config", "global-true-repo-false", CFG_FILES),
    ("config", "global-false-repo-true", CFG_FILES),
    ("config", "include", CFG_INCLUDE),
    ("config", "include-if-match", CFG_INCLUDE),
    ("config", "include-if-other", CFG_INCLUDE),
    ("config", "linked-common-true", CFG_WT),
    ("config", "linked-worktree-true", CFG_WT),
    ("config", "linked-worktree-v0", CFG_WT_V0),
    ("config", "linked-worktree-no-ext", CFG_WT),
    ("config", "linked-worktree-false", CFG_WT),
    ("config", "linked-included-ext-false", CFG_WT_INCLUDE),
    ("config", "linked-included-ext-true", CFG_WT_INCLUDE),
    ("config", "repo-included-ext-false", CFG_WT_INCLUDE),
    ("config", "repo-included-ext-true", CFG_WT_INCLUDE),
    ("config", "nested-inner-true", CFG_NESTED),
    ("config", "nested-outer-true", CFG_NESTED),
    ("config", "nested-inner-false", CFG_NESTED),
    ("config", "repo-own-ext-false", CFG_WT),
    ("config", "repo-own-ext-true", CFG_WT),
    ("config", "repo-nested-include-ext-false", CFG_WT_INCLUDE),
    ("config", "repo-nested-include-ext-true", CFG_WT_INCLUDE),
    ("config", "repo-include-if-ext-false", CFG_WT_INCLUDE),
    ("config", "repo-include-if-ext-true", CFG_WT_INCLUDE),
    ("config", "linked-nested-include-ext-false", CFG_WT_INCLUDE),
    ("config", "linked-nested-include-ext-true", CFG_WT_INCLUDE),
    ("config", "linked-include-if-ext-false", CFG_WT_INCLUDE),
    ("config", "linked-include-if-ext-true", CFG_WT_INCLUDE),
    ("config", "include-prefix", CFG_PREFIX),
    ("config", "stray-git-outer-true", CFG_DISCOVERY),
    ("config", "stray-git-config-false", CFG_DISCOVERY),
    ("config", "plain-unset", CFG_PLAIN),
    ("config", "plain-global-true", CFG_PLAIN),
    ("unknown", "bad-value", CFG_UNKNOWN),
    ("unknown", "bad-section", CFG_UNKNOWN),
    ("unknown", "bad-quote", CFG_UNKNOWN),
    ("unknown", "global-bad-value", CFG_UNKNOWN),
    ("unknown", "include-bad-value", CFG_UNKNOWN),
    ("unknown", "include-if-onbranch", CFG_UNKNOWN),
    ("unknown", "include-if-hasconfig", CFG_UNKNOWN),
    ("unknown", "include-unreadable", CFG_UNKNOWN),
    ("roots", "stray-git-dir", ROOT_DISCOVERY),
    ("roots", "invalid-gitfile", ROOT_DISCOVERY),
    ("roots", "tracked-jj-dir", ROOT_JJ),
    ("workspaces", "jj-workspace", ROOT_JJ_ALONE),
    ("workspaces", "plain-dir", ROOT_PLAIN),
];

/// Every case in the matrix, as (table, case).
fn cases() -> BTreeSet<(&'static str, &'static str)> {
    let mut all = BTreeSet::new();
    all.extend(ENCODINGS.iter().map(|case| ("encodings", case.0)));
    all.extend(SYNTAX.iter().map(|case| ("syntax", case.0)));
    all.extend(LAYERED.iter().map(|case| ("layered", case.0)));
    all.extend(PATTERNS.iter().map(|case| ("fold", case.0)));
    all.extend(CONFIGS.iter().map(|case| ("config", case.0)));
    all.extend(UNKNOWN.iter().map(|case| ("unknown", case.0)));
    all.extend(ROOTS.iter().map(|case| ("roots", case.0)));
    all.extend(WORKSPACES.iter().map(|case| ("workspaces", case.0)));
    all
}

/// Every case in the walk matrix names exactly one documented rule, and
/// every rule entry names a case that exists.
#[test]
fn every_matrix_case_names_its_documented_rule() {
    let named: Vec<(&str, &str)> = RULES
        .iter()
        .map(|&(table, case, _)| (table, case))
        .collect();
    let unique: BTreeSet<(&str, &str)> = named.iter().copied().collect();
    assert_eq!(unique.len(), named.len(), "a case is named twice");
    assert_eq!(unique, cases());
}
