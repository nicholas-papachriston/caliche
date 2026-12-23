//! Which embeddings a saved workspace index holds, and whether this session
//! can go on with it.
//!
//! Vectors from two embedding models cannot be compared, so an index is used
//! again only by the provider, model and dimension that built it. A saved
//! index is never cleared here: building it again can cost money, so that
//! waits for `/reindex`.

use std::path::PathBuf;

use super::manifest::IndexManifest;

/// First field of every identity this version writes. An index without it was
/// saved by an earlier version.
const CURRENT_FORMAT: &str = "v2";

/// Value of a field the provider did not tell.
const UNKNOWN: &str = "unknown";

/// Shown when an earlier version saved the index in use and named its model.
const OLDER_INDEX: &str = "The saved workspace index is from an earlier version and can hold old text of edited files. Run /reindex in the REPL to build it again.";

/// Shown when an earlier version saved the index in use without its model.
const OLDER_INDEX_WITHOUT_MODEL: &str = "The saved workspace index is from an earlier version and can hold old text of edited files. It does not record its embedding model, so Caliche cannot tell whether the model has changed since. Run /reindex in the REPL to build it again.";

/// The saved index was built with other embeddings than this session uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedIndexMismatch {
    /// What built the saved index.
    pub saved: String,
    /// What this session embeds with.
    pub current: String,
}

impl std::fmt::Display for SavedIndexMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Workspace search is off: the saved index was built with {}, not {}. Run /reindex in the REPL to build it again.",
            describe(&self.saved),
            describe(&self.current)
        )
    }
}

impl std::error::Error for SavedIndexMismatch {}

/// How a saved index relates to the embeddings of this session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SavedIndex {
    /// Nothing is saved yet.
    Empty,
    /// The same embeddings built it.
    Current,
    /// An earlier version saved it, and what it recorded does not differ.
    Older,
    /// Other embeddings built it.
    Different,
}

/// The identity saved with an index: the provider, model and dimension.
#[must_use]
pub(crate) fn embedding_identity(
    provider: &str,
    model: Option<&str>,
    dimension: Option<usize>,
    late_interaction: bool,
) -> String {
    let clean = |value: &str| value.replace([';', '='], "_");
    let model = model
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map_or_else(|| UNKNOWN.to_string(), clean);
    let dimension = dimension.map_or_else(|| UNKNOWN.to_string(), |value| value.to_string());
    let late = if late_interaction {
        ";late_interaction=true"
    } else {
        ""
    };
    format!(
        "{CURRENT_FORMAT};provider={};model={model};dimension={dimension}{late}",
        clean(provider)
    )
}

fn field<'a>(identity: &'a str, name: &str) -> Option<&'a str> {
    identity
        .split(';')
        .filter_map(|part| part.split_once('='))
        .find_map(|(key, value)| (key == name).then_some(value))
}

fn is_current_format(identity: &str) -> bool {
    identity.split(';').next() == Some(CURRENT_FORMAT)
}

/// `provider model (dimension)` for a message, without the unknown parts.
fn describe(identity: &str) -> String {
    let Some(provider) = field(identity, "provider") else {
        return format!("\"{identity}\"");
    };
    let mut text = provider.to_string();
    if let Some(model) = field(identity, "model").filter(|model| is_recorded_model(model)) {
        text.push(' ');
        text.push_str(model);
    }
    if let Some(dimension) = known_dimension(identity) {
        text.push_str(&format!(" ({dimension} dimensions)"));
    }
    text
}

/// Earlier versions wrote `deferred` or `manual` when they did not know the model.
fn is_recorded_model(model: &str) -> bool {
    !matches!(model, UNKNOWN | "deferred" | "manual")
}

fn known_dimension(identity: &str) -> Option<&str> {
    field(identity, "dimension").filter(|dimension| *dimension != UNKNOWN)
}

/// Whether both identities know the dimension and it differs. One failed
/// probe leaves it unknown, which says nothing about the saved vectors.
fn dimensions_differ(saved: &str, current: &str) -> bool {
    matches!(
        (known_dimension(saved), known_dimension(current)),
        (Some(saved), Some(current)) if saved != current
    )
}

/// Earlier versions wrote some providers by another spelling (`OpenAI`).
fn provider_key(identity: &str) -> Option<String> {
    field(identity, "provider").map(|provider| {
        provider
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect()
    })
}

/// Compare the identity `saved` with an index against `current`.
#[must_use]
pub(crate) fn compare(saved: Option<&str>, current: &str, has_files: bool) -> SavedIndex {
    let Some(saved) = saved else {
        return if has_files {
            SavedIndex::Older
        } else {
            SavedIndex::Empty
        };
    };
    if saved == current {
        return SavedIndex::Current;
    }
    if !is_current_format(current) {
        // The caller named its own fingerprint: only an equal one matches.
        return SavedIndex::Different;
    }
    if is_current_format(saved) {
        let same = ["provider", "model", "late_interaction"]
            .iter()
            .all(|name| field(saved, name) == field(current, name));
        return if same && !dimensions_differ(saved, current) {
            SavedIndex::Current
        } else {
            SavedIndex::Different
        };
    }
    let models_differ = field(saved, "model")
        .filter(|model| is_recorded_model(model))
        .is_some_and(|model| field(current, "model") != Some(model));
    if provider_key(saved) != provider_key(current)
        || models_differ
        || dimensions_differ(saved, current)
    {
        SavedIndex::Different
    } else if has_files {
        SavedIndex::Older
    } else {
        SavedIndex::Empty
    }
}

/// The line to show for an index an earlier version saved as `saved`.
fn older_index_line(saved: Option<&str>) -> &'static str {
    let model = saved.and_then(|saved| field(saved, "model"));
    if model.is_some_and(is_recorded_model) {
        OLDER_INDEX
    } else {
        OLDER_INDEX_WITHOUT_MODEL
    }
}

/// Check every store in `dirs` against `current` before any of them is used.
///
/// Returns the line to show when an earlier version saved one of them. Reads
/// only the saved identities, and changes none of them.
///
/// # Errors
///
/// Returns [`SavedIndexMismatch`] when other embeddings built a store, or the
/// read error of a store that cannot be opened.
pub(crate) async fn check_saved_index(
    dirs: &[PathBuf],
    current: &str,
) -> anyhow::Result<Option<&'static str>> {
    let mut line = None;
    for dir in dirs {
        let (saved, has_files) = IndexManifest::saved_identity(dir).await?;
        match compare(saved.as_deref(), current, has_files) {
            SavedIndex::Empty | SavedIndex::Current => {}
            SavedIndex::Older => {
                // One store without a model is enough to say so.
                if line != Some(OLDER_INDEX_WITHOUT_MODEL) {
                    line = Some(older_index_line(saved.as_deref()));
                }
            }
            SavedIndex::Different => {
                return Err(SavedIndexMismatch {
                    saved: saved.unwrap_or_default(),
                    current: current.to_string(),
                }
                .into());
            }
        }
    }
    Ok(line)
}

#[cfg(test)]
mod tests {
    use super::{SavedIndex, SavedIndexMismatch, compare, embedding_identity, older_index_line};

    const CURRENT: &str = "v2;provider=openai;model=small;dimension=1536";

    #[test]
    fn the_identity_names_provider_model_and_dimension() {
        assert_eq!(
            embedding_identity("openai", Some("small"), Some(1536), false),
            CURRENT
        );
        assert_eq!(
            embedding_identity("ollama", None, None, true),
            "v2;provider=ollama;model=unknown;dimension=unknown;late_interaction=true"
        );
    }

    #[test]
    fn only_the_same_embeddings_use_a_saved_index() {
        for (saved, expected) in [
            (CURRENT, SavedIndex::Current),
            // One failed probe does not turn search off.
            (
                "v2;provider=openai;model=small;dimension=unknown",
                SavedIndex::Current,
            ),
            (
                "v2;provider=cohere;model=small;dimension=1536",
                SavedIndex::Different,
            ),
            (
                "v2;provider=openai;model=large;dimension=1536",
                SavedIndex::Different,
            ),
            (
                "v2;provider=openai;model=unknown;dimension=1536",
                SavedIndex::Different,
            ),
            (
                "v2;provider=openai;model=small;dimension=512",
                SavedIndex::Different,
            ),
            (
                "v2;provider=openai;model=small;dimension=1536;late_interaction=true",
                SavedIndex::Different,
            ),
            // The two formats earlier versions wrote.
            (
                "provider=openai;model=deferred;line_bm25=false",
                SavedIndex::Older,
            ),
            (
                "provider=OpenAI;model=small;dimension=1536;hashline=true;format=true;line_bm25=false;chunking=AstAware",
                SavedIndex::Older,
            ),
            (
                "provider=OpenAI;model=large;dimension=1536;hashline=true;format=true;line_bm25=false;chunking=AstAware",
                SavedIndex::Different,
            ),
            (
                "provider=ollama;model=deferred;line_bm25=false",
                SavedIndex::Different,
            ),
        ] {
            assert_eq!(compare(Some(saved), CURRENT, true), expected, "{saved}");
        }
    }

    #[test]
    fn an_index_without_an_identity_is_older_only_when_it_has_files() {
        assert_eq!(compare(None, CURRENT, true), SavedIndex::Older);
        assert_eq!(compare(None, CURRENT, false), SavedIndex::Empty);
    }

    #[test]
    fn a_caller_fingerprint_matches_only_itself() {
        assert_eq!(compare(Some("mine"), "mine", true), SavedIndex::Current);
        assert_eq!(compare(Some("other"), "mine", true), SavedIndex::Different);
    }

    #[test]
    fn the_older_index_line_says_when_the_model_is_not_recorded() {
        let recorded = "The saved workspace index is from an earlier version and can hold old text of edited files. Run /reindex in the REPL to build it again.";
        let not_recorded = "The saved workspace index is from an earlier version and can hold old text of edited files. It does not record its embedding model, so Caliche cannot tell whether the model has changed since. Run /reindex in the REPL to build it again.";
        for (saved, line) in [
            (Some("provider=OpenAI;model=small;dimension=1536"), recorded),
            (
                Some("provider=openai;model=deferred;line_bm25=false"),
                not_recorded,
            ),
            (
                Some("provider=openai;model=manual;dimension=unknown"),
                not_recorded,
            ),
            (None, not_recorded),
        ] {
            assert_eq!(older_index_line(saved), line, "{saved:?}");
        }
    }

    #[test]
    fn the_mismatch_line_names_both_and_the_command() {
        let line = SavedIndexMismatch {
            saved: "provider=ollama;model=deferred;line_bm25=false".to_string(),
            current: CURRENT.to_string(),
        }
        .to_string();
        assert_eq!(
            line,
            "Workspace search is off: the saved index was built with ollama, not openai small (1536 dimensions). Run /reindex in the REPL to build it again."
        );
    }
}
