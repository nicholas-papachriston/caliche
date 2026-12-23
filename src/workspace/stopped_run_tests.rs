//! An index run that stops after it stored the chunks of a file and before
//! it recorded the file.

use super::manifest::IndexManifest;
use super::{
    PersistenceConfig, WorkspaceIndexer, WorkspaceIndexerConfig, WorkspaceWatcher,
    build_workspace_backend,
};
use crate::llm::embedding::{EmbeddingProvider, EmbeddingRequest, EmbeddingResponse};
use crate::rag::RagService;
use async_trait::async_trait;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use tokio::sync::Mutex;

/// A text that is never embedded: the run waits for it until it is stopped.
const STUCK: &str = "stuck";

#[derive(Debug)]
struct Embedding;

#[async_trait]
impl EmbeddingProvider for Embedding {
    async fn embed(&self, request: EmbeddingRequest) -> anyhow::Result<EmbeddingResponse> {
        if request.texts.iter().any(|text| text.contains(STUCK)) {
            std::future::pending::<()>().await;
        }
        Ok(EmbeddingResponse {
            embeddings: request.texts.iter().map(|_| vec![0.1_f32; 8]).collect(),
            usage: None,
            model: "test".to_string(),
        })
    }

    fn name(&self) -> &str {
        "test"
    }
}

/// What indexes the files.
#[derive(Debug, Clone, Copy)]
enum Run {
    Start,
    Watcher,
}

struct Workspace {
    dir: tempfile::TempDir,
    config: WorkspaceIndexerConfig,
}

impl Workspace {
    /// A workspace with an index of `a.md` and `b.md`.
    async fn new() -> Self {
        let dir = tempfile::tempdir().expect("folder");
        let root = dir.path().canonicalize().expect("canonical").join("ws");
        std::fs::create_dir_all(&root).expect("workspace");
        let config = WorkspaceIndexerConfig::new(root)
            .file_extensions(vec!["md".into()])
            .persistence(PersistenceConfig::Disk {
                path: dir.path().join("store"),
            });
        let workspace = Self { dir, config };
        workspace.write("a.md", "first text");
        workspace.write("b.md", "other text");
        workspace.index().await;
        assert_eq!(
            workspace.stored().await,
            ["a.md: first text", "b.md: other text"]
        );
        workspace
    }

    fn path(&self, name: &str) -> PathBuf {
        self.config.root_path.join(name)
    }

    fn write(&self, name: &str, text: &str) {
        std::fs::write(self.path(name), text).expect("file");
    }

    fn modified(&self, name: &str) -> SystemTime {
        let metadata = std::fs::metadata(self.path(name)).expect("metadata");
        metadata.modified().expect("time")
    }

    /// Open the store, like a new start of the app.
    async fn open(&self) -> Arc<RagService> {
        let backend = build_workspace_backend(&self.config, None)
            .await
            .expect("backend");
        Arc::new(RagService::new_with_backend(
            Arc::new(Embedding),
            backend,
            false,
            false,
            false,
        ))
    }

    async fn index(&self) {
        WorkspaceIndexer::new(self.open().await, self.config.clone())
            .index()
            .await
            .expect("index");
    }

    /// The stored files with their texts, as a new start finds them.
    async fn stored(&self) -> Vec<String> {
        let rag = self.open().await;
        Self::texts(&rag).await
    }

    async fn texts(rag: &RagService) -> Vec<String> {
        let chunks = rag.dripstone().backend().list(None, None).await;
        let mut texts: Vec<String> = chunks
            .expect("list")
            .into_iter()
            .map(|chunk| {
                let name = chunk.doc_id.rsplit(['/', '\\']).next().unwrap_or_default();
                format!("{name}: {}", chunk.content)
            })
            .collect();
        texts.sort();
        texts
    }

    /// Index `files`, and stop as soon as `expected` is stored. `b.md` holds
    /// the run up, so that no file is recorded by then.
    async fn stop_when_stored(&self, run: Run, files: &[&str], expected: &str) {
        self.write("b.md", STUCK);
        let rag = self.open().await;
        let index = async {
            match run {
                Run::Start => {
                    let indexer = WorkspaceIndexer::new(Arc::clone(&rag), self.config.clone());
                    indexer.index().await.map(|_| ())
                }
                Run::Watcher => {
                    let store = self.dir.path().join("store");
                    let manifest = IndexManifest::load(&store).await.expect("file list");
                    let files: Vec<PathBuf> = files.iter().map(|name| self.path(name)).collect();
                    WorkspaceWatcher::reindex_file_window(
                        &files,
                        &rag,
                        &self.config,
                        &Arc::new(Mutex::new(manifest)),
                    )
                    .await
                }
            }
        };
        let stored = async {
            while !Self::texts(&rag).await.iter().any(|text| text == expected) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        tokio::select! {
            result = index => panic!("the run was not held up: {result:?}"),
            () = stored => {}
            () = tokio::time::sleep(Duration::from_secs(60)) => panic!("{expected} was not stored"),
        }
    }
}

/// The file gets its earlier text and its earlier time back, for example when
/// a backup is moved into its place.
#[tokio::test]
async fn a_file_put_back_after_a_stop_is_indexed_again() {
    for run in [Run::Start, Run::Watcher] {
        let workspace = Workspace::new().await;
        let before = workspace.modified("a.md");
        workspace.write("a.md", "the second text");
        workspace
            .stop_when_stored(run, &["a.md", "b.md"], "a.md: the second text")
            .await;
        workspace.write("a.md", "first text");
        std::fs::File::options()
            .write(true)
            .open(workspace.path("a.md"))
            .and_then(|file| file.set_modified(before))
            .expect("earlier time");
        workspace.write("b.md", "other text");

        workspace.index().await;

        assert_eq!(
            workspace.stored().await,
            ["a.md: first text", "b.md: other text"],
            "{run:?}"
        );
    }
}

#[tokio::test]
async fn a_new_file_deleted_after_a_stop_leaves_the_index() {
    for run in [Run::Start, Run::Watcher] {
        let workspace = Workspace::new().await;
        workspace.write("a_new.md", "new text");
        workspace
            .stop_when_stored(run, &["a_new.md", "b.md"], "a_new.md: new text")
            .await;
        std::fs::remove_file(workspace.path("a_new.md")).expect("remove");
        workspace.write("b.md", "other text");

        workspace.index().await;

        assert_eq!(
            workspace.stored().await,
            ["a.md: first text", "b.md: other text"],
            "{run:?}"
        );
    }
}
