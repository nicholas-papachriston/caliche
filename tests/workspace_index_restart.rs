//! A saved workspace index across starts: what is embedded again, and when
//! the index is not used.

#![cfg(feature = "tools-rag")]

use async_trait::async_trait;
use caliche::RagTool;
use caliche::llm::embedding::{EmbeddingProvider, EmbeddingRequest, EmbeddingResponse};
use caliche::rag::{RagHashlineOptions, WorkspaceContextQuery};
use caliche::traits::credentials::{Credentials, StaticCredentialProvider};
use caliche::workspace::manifest::IndexManifest;
use caliche::workspace::{
    PersistenceConfig, SavedIndexMismatch, WorkspaceIndexer, WorkspaceIndexerConfig,
    build_workspace_backend,
};
use caliche::{AgentService, AgentServiceConfig, ProviderType};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The text the startup probe sends.
const PROBE: &str = "test";

/// Records every text it embeds, and fails for texts that contain `reject`.
#[derive(Debug, Default)]
struct Recorder {
    texts: Mutex<Vec<String>>,
    reject: Option<&'static str>,
}

impl Recorder {
    /// Whether a text that contains `marker` was embedded.
    fn embedded(&self, marker: &str) -> bool {
        self.workspace_texts()
            .iter()
            .any(|text| text.contains(marker))
    }

    fn workspace_texts(&self) -> Vec<String> {
        self.texts
            .lock()
            .expect("texts")
            .iter()
            .filter(|text| text.as_str() != PROBE)
            .cloned()
            .collect()
    }
}

#[async_trait]
impl EmbeddingProvider for Recorder {
    async fn embed(&self, request: EmbeddingRequest) -> anyhow::Result<EmbeddingResponse> {
        if let Some(reject) = self.reject
            && request.texts.iter().any(|text| text.contains(reject))
        {
            anyhow::bail!("the server is busy");
        }
        let embeddings = request.texts.iter().map(|_| vec![0.1_f32; 8]).collect();
        self.texts.lock().expect("texts").extend(request.texts);
        Ok(EmbeddingResponse {
            embeddings,
            usage: None,
            model: "recorder-model".to_string(),
        })
    }

    fn name(&self) -> &str {
        "recorder"
    }
}

struct Workspace {
    dir: tempfile::TempDir,
}

impl Workspace {
    fn new(files: &[(&str, &str)]) -> Self {
        let workspace = Self {
            dir: tempfile::tempdir().expect("temp dir"),
        };
        std::fs::create_dir_all(workspace.root()).expect("workspace");
        for (name, text) in files {
            workspace.write(name, text);
        }
        workspace
    }

    fn root(&self) -> std::path::PathBuf {
        self.dir.path().join("ws")
    }

    fn store(&self) -> std::path::PathBuf {
        self.dir.path().join("catalog").join("top")
    }

    fn write(&self, name: &str, text: &str) {
        let path = self.root().join(name);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("directory");
        std::fs::write(path, text).expect("file");
    }

    fn config(&self, model: &str) -> WorkspaceIndexerConfig {
        WorkspaceIndexerConfig::new(self.root())
            .persistence(PersistenceConfig::Disk { path: self.store() })
            .embedding_model(Some(model.to_string()))
    }

    /// One start of the app: attach the workspace with `embeddings` and wait
    /// until the background run is done.
    async fn start(
        &self,
        model: &str,
        embeddings: &Arc<Recorder>,
    ) -> (AgentService, anyhow::Result<()>) {
        let mut service = service().await;
        let attached = service
            .enable_workspace_embedding(self.config(model), Arc::clone(embeddings) as _)
            .await
            .map(|_| ());
        if attached.is_ok() {
            finished(&service).await;
        }
        (service, attached)
    }

    /// Start with a recorder of its own, and return it with the service.
    async fn start_recorded(&self, model: &str) -> (AgentService, Arc<Recorder>) {
        let embeddings = Arc::new(Recorder::default());
        let (service, attached) = self.start(model, &embeddings).await;
        attached.expect("workspace search starts");
        (service, embeddings)
    }
}

async fn service() -> AgentService {
    AgentService::from_config(
        AgentServiceConfig::new()
            .with_provider(
                Some(ProviderType::Anthropic),
                Some("claude-3-5-sonnet-20241022".to_string()),
            )
            .with_credential_provider(Arc::new(StaticCredentialProvider::new(
                Credentials::ApiKey("test-key".to_string()),
            )))
            .with_tool_names(vec!["calculator".to_string()]),
    )
    .await
    .expect("service")
}

async fn finished(service: &AgentService) {
    let handle = service.workspace_indexing_handle().expect("indexing");
    handle.wait_for_ready(Duration::from_secs(60)).await;
    assert!(handle.is_ready(), "indexing did not finish");
}

/// Whether the workspace context for `marker` holds the file with it.
async fn finds(service: &AgentService, marker: &str) -> bool {
    let (hits, _, _) = service
        .rag_service()
        .expect("workspace search")
        .query_context(
            marker,
            &WorkspaceContextQuery {
                top_k: 10,
                min_similarity: 0.0,
                line_level_bm25: false,
                search_options: None,
            },
        )
        .await
        .expect("query");
    hits.iter().any(|hit| hit.contains(marker))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_start_embeds_only_new_and_changed_files() {
    let workspace = Workspace::new(&[
        ("same.rs", "fn same_marker() {}"),
        ("edited.rs", "fn before_marker() {}"),
    ]);
    let (first, embeddings) = workspace.start_recorded("small").await;
    assert!(embeddings.embedded("same_marker"));
    assert!(embeddings.embedded("before_marker"));
    drop(first);
    workspace.write("edited.rs", "fn after_the_edit_marker() {}");
    workspace.write("added.rs", "fn added_marker() {}");

    let (second, embeddings) = workspace.start_recorded("small").await;

    assert!(!embeddings.embedded("same_marker"));
    assert!(embeddings.embedded("after_the_edit_marker"));
    assert!(embeddings.embedded("added_marker"));
    assert!(finds(&second, "same_marker").await);
    assert!(finds(&second, "after_the_edit_marker").await);
    assert!(!finds(&second, "before_marker").await);
    assert_eq!(second.workspace_index_notice(), None);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_start_without_changes_embeds_nothing() {
    let workspace = Workspace::new(&[("a.rs", "fn a_marker() {}"), ("empty.rs", "")]);
    drop(workspace.start_recorded("small").await);

    let (_service, embeddings) = workspace.start_recorded("small").await;

    assert_eq!(embeddings.workspace_texts(), Vec::<String>::new());
}

#[tokio::test(flavor = "multi_thread")]
async fn reindex_embeds_every_file_again() {
    let workspace = Workspace::new(&[("a.rs", "fn a_marker() {}"), ("b.rs", "fn b_marker() {}")]);
    drop(workspace.start_recorded("small").await);
    let (mut service, embeddings) = workspace.start_recorded("small").await;
    assert_eq!(embeddings.workspace_texts(), Vec::<String>::new());

    service
        .reindex_current_workspace_background()
        .await
        .expect("reindex");
    finished(&service).await;

    assert!(embeddings.embedded("a_marker"));
    assert!(embeddings.embedded("b_marker"));
}

/// A repository below the workspace has a store and a file list of its own.
#[tokio::test(flavor = "multi_thread")]
async fn reindex_embeds_the_files_of_a_nested_repository_again() {
    let workspace = Workspace::new(&[
        (".git/HEAD", ""),
        ("top.rs", "fn top_marker() {}"),
        ("child/.git/HEAD", ""),
        ("child/inner.rs", "fn inner_marker() {}"),
    ]);
    let (mut service, embeddings) = workspace.start_recorded("small").await;
    let count = |marker: &str| {
        embeddings
            .workspace_texts()
            .iter()
            .filter(|text| text.contains(marker))
            .count()
    };
    let before = (count("top_marker"), count("inner_marker"));
    assert!(before.0 > 0 && before.1 > 0, "{before:?}");

    service
        .reindex_current_workspace_background()
        .await
        .expect("reindex");
    finished(&service).await;

    assert!(count("top_marker") > before.0);
    assert!(count("inner_marker") > before.1);
    assert!(finds(&service, "inner_marker").await);
    drop(service);

    let (again, at_restart) = workspace.start_recorded("small").await;

    assert_eq!(at_restart.workspace_texts(), Vec::<String>::new());
    assert!(finds(&again, "inner_marker").await);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_index_of_another_model_is_kept_and_not_used() {
    let workspace = Workspace::new(&[("a.rs", "fn a_marker() {}")]);
    drop(workspace.start_recorded("small").await);

    let embeddings = Arc::new(Recorder::default());
    let (mut service, attached) = workspace.start("large", &embeddings).await;

    let error = attached.expect_err("another model");
    assert!(error.is::<SavedIndexMismatch>(), "{error:#}");
    let line = "Workspace search is off: the saved index was built with recorder small (8 dimensions), not recorder large (8 dimensions). Run /reindex in the REPL to build it again.";
    assert_eq!(service.workspace_index_notice(), Some(line));
    assert!(!service.has_workspace_rag());
    assert_eq!(embeddings.workspace_texts(), Vec::<String>::new());

    // The first model still has its index.
    let (_small, embeddings_small) = workspace.start_recorded("small").await;
    assert_eq!(embeddings_small.workspace_texts(), Vec::<String>::new());

    service
        .reindex_current_workspace_background()
        .await
        .expect("reindex");
    finished(&service).await;
    assert!(embeddings.embedded("a_marker"));
    assert!(finds(&service, "a_marker").await);
    assert_eq!(service.workspace_index_notice(), None);
}

/// A nested repository keeps its own list of files, with the model that built it.
#[tokio::test(flavor = "multi_thread")]
async fn reindex_with_another_model_embeds_a_nested_repository() {
    let workspace = Workspace::new(&[
        (".git/HEAD", ""),
        ("top.rs", "fn top_marker() {}"),
        ("child/.git/HEAD", ""),
        ("child/inner.rs", "fn inner_marker() {}"),
    ]);
    drop(workspace.start_recorded("small").await);
    let embeddings = Arc::new(Recorder::default());
    let (mut service, attached) = workspace.start("large", &embeddings).await;
    attached.expect_err("another model");

    service
        .reindex_current_workspace_background()
        .await
        .expect("reindex");
    finished(&service).await;

    assert!(embeddings.embedded("top_marker"));
    assert!(embeddings.embedded("inner_marker"));
    assert!(finds(&service, "inner_marker").await);
    drop(service);

    let (_again, at_restart) = workspace.start_recorded("large").await;

    assert_eq!(at_restart.workspace_texts(), Vec::<String>::new());
}

/// The file list says the file is indexed, but its text is gone.
#[tokio::test(flavor = "multi_thread")]
async fn a_file_missing_from_the_store_is_embedded_again() {
    let workspace = Workspace::new(&[("a.rs", "fn a_marker() {}")]);
    drop(workspace.start_recorded("small").await);
    remove_vectors(&workspace.store());

    let (service, embeddings) = workspace.start_recorded("small").await;

    assert!(embeddings.embedded("a_marker"));
    assert!(finds(&service, "a_marker").await);
}

fn remove_vectors(store: &Path) {
    std::fs::remove_file(store.join("vectors.db")).expect("vectors.db");
    for file in ["vectors.db-wal", "vectors.db-shm"] {
        // SQLite removes these itself when the last connection closes.
        let _ = std::fs::remove_file(store.join(file));
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_edited_file_that_failed_is_tried_again_at_the_next_start() {
    let workspace = Workspace::new(&[
        ("good.rs", "fn good_marker() {}"),
        ("bad.rs", "fn before_marker() {}"),
    ]);
    drop(workspace.start_recorded("small").await);
    // The store keeps the old text of an edited file that fails.
    workspace.write("bad.rs", "fn bad_marker() {}");
    let busy = Arc::new(Recorder {
        reject: Some("bad_marker"),
        ..Recorder::default()
    });
    let (first, attached) = workspace.start("small", &busy).await;
    attached.expect("workspace search starts");
    assert!(finds(&first, "before_marker").await);
    drop(first);

    let (_service, embeddings) = workspace.start_recorded("small").await;

    assert!(embeddings.embedded("bad_marker"));
    assert!(!embeddings.embedded("good_marker"));
}

#[tokio::test(flavor = "multi_thread")]
async fn an_index_from_an_earlier_version_names_reindex_until_it_is_rebuilt() {
    let workspace = Workspace::new(&[("a.rs", "fn a_marker() {}")]);
    drop(workspace.start_recorded("small").await);
    let mut saved = IndexManifest::load(&workspace.store())
        .await
        .expect("saved index");
    saved.fingerprint = Some("provider=recorder;model=deferred;line_bm25=false".to_string());
    saved.save(&workspace.store()).await.expect("save");
    let line = "The saved workspace index is from an earlier version and can hold old text of edited files. It does not record its embedding model, so Caliche cannot tell whether the model has changed since. Run /reindex in the REPL to build it again.";

    for start in 1..=2 {
        let (service, embeddings) = workspace.start_recorded("small").await;
        assert_eq!(
            service.workspace_index_notice(),
            Some(line),
            "start {start}"
        );
        assert_eq!(embeddings.workspace_texts(), Vec::<String>::new());
    }

    let (mut service, _) = workspace.start_recorded("small").await;
    service
        .reindex_current_workspace_background()
        .await
        .expect("reindex");
    finished(&service).await;
    drop(service);
    let (service, _) = workspace.start_recorded("small").await;
    assert_eq!(service.workspace_index_notice(), None);
}

/// The REPL's embedded server searches the same index and never writes it.
#[tokio::test(flavor = "multi_thread")]
async fn a_second_service_shares_the_index_instead_of_building_it() {
    let workspace = Workspace::new(&[("a.rs", "fn a_marker() {}")]);
    let (repl, embeddings) = workspace.start_recorded("small").await;
    let after_index = embeddings.workspace_texts();
    let mut server = service().await;

    server.share_workspace_rag(&repl);

    assert!(Arc::ptr_eq(
        &repl.rag_service().expect("repl"),
        &server.rag_service().expect("server")
    ));
    assert_eq!(embeddings.workspace_texts(), after_index);
    assert!(finds(&server, "a_marker").await);
}

/// Open the saved index of `workspace` for one RAG namespace.
async fn tool_for(workspace: &Workspace, namespace: &str) -> anyhow::Result<RagTool> {
    let backend = build_workspace_backend(&workspace.config("small"), None).await?;
    Ok(RagTool::with_backend_and_hashline_options(
        Arc::new(Recorder::default()),
        backend,
        Some(namespace),
        false,
        RagHashlineOptions::for_workspace(true, false),
    ))
}

/// A program can index one workspace in a namespace per session.
#[tokio::test]
async fn two_namespaces_of_one_workspace_keep_their_chunks() {
    let workspace = Workspace::new(&[("a.rs", "fn a_marker() {}"), ("b.rs", "fn b_marker() {}")]);
    for namespace in ["one", "two"] {
        let tool = tool_for(&workspace, namespace).await.expect("open");
        WorkspaceIndexer::new(tool.service(), workspace.config("small"))
            .index()
            .await
            .expect("index");
    }

    for namespace in ["one", "two"] {
        let tool = tool_for(&workspace, namespace).await.expect("open again");
        let (chunks, _) = tool.service().stats().await.expect("stats");
        assert_eq!(chunks, 2, "{namespace}");
    }
}
