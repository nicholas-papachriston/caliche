//! `MemoryBackend` and `MmapBackend` compare the stored namespace of a chunk
//! with the one that is asked for. A namespace name can contain any character.

use dripstone::backend::memory::MemoryBackend;
use dripstone::backend::mmap::{MmapBackend, MmapBackendConfig};
use dripstone::{Backend, Chunk, DripstoneError, SearchQuery};
use std::path::Path;

/// The same kind of name with and without a colon.
const NAMESPACES: [&str; 3] = ["team", "team:x", "team:x:y"];

fn chunk(doc_id: &str, namespace: &str) -> Chunk {
    let text = format!("{doc_id} in {namespace}");
    let end = text.len();
    Chunk::new(
        doc_id,
        0,
        text,
        vec![1.0, 0.0],
        0,
        end,
        1,
        serde_json::json!({}),
        Some(namespace.to_string()),
    )
}

/// Store one document per namespace, named after its place in `NAMESPACES`.
async fn fill<B: Backend>(backend: &B) -> Result<(), DripstoneError> {
    for (i, namespace) in NAMESPACES.iter().enumerate() {
        backend
            .upsert(&[chunk(&format!("doc{i}"), namespace)])
            .await?;
    }
    Ok(())
}

/// For each namespace the chunks that are searched, listed, counted and read.
async fn contents<B: Backend>(backend: &B) -> Result<Vec<String>, DripstoneError> {
    let mut lines = Vec::new();
    for namespace in NAMESPACES {
        let query = SearchQuery::new(vec![1.0, 0.0])
            .namespace(namespace)
            .limit(10);
        let mut found: Vec<String> = backend
            .search(&query)
            .await?
            .into_iter()
            .map(|hit| hit.chunk.id)
            .collect();
        found.sort();
        let mut listed: Vec<String> = backend
            .list(Some(namespace), None)
            .await?
            .into_iter()
            .map(|chunk| chunk.id)
            .collect();
        listed.sort();
        let mut read = Vec::new();
        for i in 0..NAMESPACES.len() {
            let chunk = backend.get(&format!("doc{i}#0"), Some(namespace)).await?;
            read.extend(chunk.map(|chunk| chunk.id));
        }
        assert_eq!((&found, &found), (&listed, &read), "{namespace}");
        assert_eq!(backend.count(Some(namespace)).await?, found.len());
        lines.push(format!("{namespace}: {}", found.join(" ")));
    }
    Ok(lines)
}

async fn reads_go_by_the_stored_namespace<B: Backend>(backend: B) -> Result<(), DripstoneError> {
    fill(&backend).await?;
    assert_eq!(
        contents(&backend).await?,
        ["team: doc0#0", "team:x: doc1#0", "team:x:y: doc2#0"]
    );
    assert_eq!(backend.namespaces().await?, NAMESPACES);

    // Both would be `team:x:doc#0` if the two parts were joined.
    backend
        .upsert(&[chunk("x:doc", "team"), chunk("doc", "team:x")])
        .await?;
    let first = backend.get("x:doc#0", Some("team")).await?;
    let second = backend.get("doc#0", Some("team:x")).await?;
    assert_eq!(
        [first, second].map(|chunk| chunk.map(|chunk| chunk.content)),
        ["x:doc in team", "doc in team:x"].map(|text| Some(text.to_string()))
    );
    Ok(())
}

/// Delete the namespace at `place`, and return the lines that should be left.
async fn delete_namespace<B: Backend>(
    backend: &B,
    place: usize,
) -> Result<Vec<String>, DripstoneError> {
    fill(backend).await?;
    backend.delete_namespace(NAMESPACES[place]).await?;
    Ok(NAMESPACES
        .iter()
        .enumerate()
        .map(|(i, namespace)| {
            if i == place {
                format!("{namespace}: ")
            } else {
                format!("{namespace}: doc{i}#0")
            }
        })
        .collect())
}

async fn delete_document<B: Backend>(backend: B) -> Result<(), DripstoneError> {
    fill(&backend).await?;
    // One document in two namespaces.
    backend
        .upsert(&[chunk("shared", "team"), chunk("shared", "team:x")])
        .await?;
    // `team` has no such document, only `team:x` has `shared`.
    assert_eq!(backend.delete_document("x:shared", Some("team")).await?, 0);
    assert_eq!(backend.delete_document("shared", Some("team")).await?, 1);
    let left = backend.get("shared#0", Some("team:x")).await?;
    assert_eq!(left.map(|chunk| chunk.id).as_deref(), Some("shared#0"));
    assert_eq!(backend.delete_document("shared", Some("team:x")).await?, 1);
    assert_eq!(
        contents(&backend).await?,
        ["team: doc0#0", "team:x: doc1#0", "team:x:y: doc2#0"]
    );
    Ok(())
}

fn open_mmap(folder: &Path) -> Result<MmapBackend, DripstoneError> {
    let path = folder.join("chunks.mmap");
    let mut config = MmapBackendConfig::new(path.to_string_lossy(), 2);
    config.read_only = false;
    MmapBackend::new(config)
}

#[tokio::test]
async fn memory_reads_go_by_the_stored_namespace() {
    reads_go_by_the_stored_namespace(MemoryBackend::new())
        .await
        .expect("memory");
}

#[tokio::test]
async fn memory_deletes_only_the_named_namespace() {
    for place in 0..NAMESPACES.len() {
        let backend = MemoryBackend::new();
        let expected = delete_namespace(&backend, place).await.expect("delete");
        assert_eq!(contents(&backend).await.expect("contents"), expected);
    }
}

#[tokio::test]
async fn memory_deletes_a_document_in_the_named_namespace() {
    delete_document(MemoryBackend::new()).await.expect("memory");
}

#[tokio::test]
async fn mmap_reads_go_by_the_stored_namespace() {
    let folder = tempfile::tempdir().expect("folder");
    let backend = open_mmap(folder.path()).expect("open");
    reads_go_by_the_stored_namespace(backend)
        .await
        .expect("mmap");
}

#[tokio::test]
async fn mmap_deletes_only_the_named_namespace() {
    for place in 0..NAMESPACES.len() {
        let folder = tempfile::tempdir().expect("folder");
        let backend = open_mmap(folder.path()).expect("open");
        let expected = delete_namespace(&backend, place).await.expect("delete");
        assert_eq!(contents(&backend).await.expect("contents"), expected);

        backend.flush().await.expect("flush");
        drop(backend);
        let backend = open_mmap(folder.path()).expect("open again");
        assert_eq!(contents(&backend).await.expect("contents"), expected);
    }
}

#[tokio::test]
async fn mmap_deletes_a_document_in_the_named_namespace() {
    let folder = tempfile::tempdir().expect("folder");
    let backend = open_mmap(folder.path()).expect("open");
    delete_document(backend).await.expect("mmap");
}
