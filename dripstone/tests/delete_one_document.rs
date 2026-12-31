//! Deleting the document `a` leaves the document `a#b` and other namespaces.
#![cfg(all(feature = "memory-backend", feature = "local", feature = "hnsw"))]

use dripstone::backend::memory::MemoryBackend;
use dripstone::core::FullTextQuery;
use dripstone::search::multi_vectors_from_owned;
use dripstone::{
    Backend, Chunk, Dripstone, DripstoneError, FullTextIndexedBackend, HnswConfig, HnswIndex,
    IndexedBackend, IndexedBackendConfig, LateInteractionIndexedBackend, LocalEmbedder,
    OpenBackend, PreChunk, SearchQuery,
};

fn chunk(doc_id: &str, namespace: &str) -> Chunk {
    Chunk::new(
        doc_id,
        0,
        doc_id,
        vec![1.0_f32, 0.0],
        0,
        1,
        1,
        serde_json::json!({}),
        Some(namespace.to_string()),
    )
    .with_multi_vectors(multi_vectors_from_owned(vec![vec![1.0, 0.0]]))
}

/// The chunk IDs of a namespace: stored, and found by a search.
async fn ids<B: Backend>(
    backend: &B,
    namespace: &str,
    tokens: bool,
) -> Result<[Vec<String>; 2], DripstoneError> {
    let mut query = SearchQuery::new(vec![1.0_f32, 0.0])
        .limit(20)
        .namespace(namespace);
    if tokens {
        query = query.with_multi_vectors(multi_vectors_from_owned(vec![vec![1.0, 0.0]]));
    }
    let stored = backend.list(Some(namespace), None).await?;
    let hits = backend.search(&query).await?;
    let mut ids = [
        stored.into_iter().map(|chunk| chunk.id).collect::<Vec<_>>(),
        hits.into_iter().map(|hit| hit.chunk.id).collect(),
    ];
    ids.iter_mut().for_each(|ids| ids.sort());
    Ok(ids)
}

/// The IDs of the 13 chunks of the document `a`, sorted.
fn ids_of_a() -> Vec<String> {
    let mut ids: Vec<String> = (0..13).map(|index| format!("a#{index}")).collect();
    ids.sort();
    ids
}

/// The document `a#12` and the last chunk of `a` have the same ID.
async fn keeps_the_chunk_with_the_same_id<B: Backend>(
    backend: B,
    tokens: bool,
) -> Result<(), DripstoneError> {
    let mut chunks = vec![chunk("a#12", "team")];
    for index in 0..13 {
        let mut part = chunk("a", "team");
        part.chunk_index = index;
        part.id = format!("a#{index}");
        chunks.push(part);
    }
    backend.upsert(&chunks).await?;
    ids(&backend, "team", tokens).await?;
    assert_eq!(backend.delete_document("a#12", Some("team")).await?, 1);
    assert_eq!(
        ids(&backend, "team", tokens).await?,
        [ids_of_a(), ids_of_a()]
    );

    backend.upsert(&chunks[..1]).await?;
    assert_eq!(backend.delete_document("a", Some("team")).await?, 13);
    let kept = vec!["a#12#0".to_string()];
    assert_eq!(ids(&backend, "team", tokens).await?, [kept.clone(), kept]);
    Ok(())
}

/// `team` and `team:x` are two namespaces. One chunk has the whole ID `a`.
async fn deletes_one_document<B: Backend>(backend: B, tokens: bool) -> Result<(), DripstoneError> {
    let mut whole_id = chunk("a", "team:x");
    whole_id.id = "a".to_string();
    backend
        .upsert(&[
            chunk("a", "team"),
            chunk("a#b", "team"),
            chunk("a", "team:x"),
            whole_id,
        ])
        .await?;
    // A search builds the late-interaction index.
    ids(&backend, "team", tokens).await?;
    assert_eq!(backend.delete_document("a", Some("team")).await?, 1);
    let team = vec!["a#b#0".to_string()];
    let other = vec!["a".to_string(), "a#0".to_string()];
    assert_eq!(ids(&backend, "team", tokens).await?, [team.clone(), team]);
    let expected = [other.clone(), other];
    assert_eq!(ids(&backend, "team:x", tokens).await?, expected);
    backend.delete_namespace("team").await?;
    assert_eq!(ids(&backend, "team:x", tokens).await?, expected);
    Ok(())
}

#[tokio::test]
async fn in_memory() -> Result<(), DripstoneError> {
    deletes_one_document(MemoryBackend::new(), false).await?;
    keeps_the_chunk_with_the_same_id(MemoryBackend::new(), false).await
}

#[tokio::test]
async fn with_a_vector_index() -> Result<(), DripstoneError> {
    let indexed = || {
        let index = Box::new(HnswIndex::new(HnswConfig::default(), 2));
        let config = IndexedBackendConfig {
            fallback_to_brute_force: false,
            ..IndexedBackendConfig::default()
        };
        IndexedBackend::new(MemoryBackend::new(), index, config)
    };
    deletes_one_document(indexed(), false).await?;
    keeps_the_chunk_with_the_same_id(indexed(), false).await
}

#[tokio::test]
async fn with_a_late_interaction_index() -> Result<(), DripstoneError> {
    let indexed = || LateInteractionIndexedBackend::with_default_index(MemoryBackend::new());
    deletes_one_document(indexed(), true).await?;
    keeps_the_chunk_with_the_same_id(indexed(), true).await
}

/// The one result is the document that stays, not an entry of a deleted chunk.
#[tokio::test]
async fn with_a_full_text_index_and_a_limit_of_one() -> Result<(), DripstoneError> {
    let backend = FullTextIndexedBackend::with_in_memory_index(MemoryBackend::new());
    let mut kept = chunk("a#b", "team");
    kept.content = "word".to_string();
    let mut other = chunk("c", "team");
    other.content = "a word in a longer text than the first one".to_string();
    backend.upsert(&[chunk("a", "team"), kept, other]).await?;
    assert_eq!(backend.delete_document("a", Some("team")).await?, 1);
    let word = FullTextQuery::new("word").namespace("team").limit(1);
    let hits = backend.search_full_text(&word).await?;
    let found: Vec<String> = hits.into_iter().map(|hit| hit.chunk.id).collect();
    assert_eq!(found, ["a#b#0"]);
    Ok(())
}

#[tokio::test]
async fn in_an_opened_store() -> Result<(), DripstoneError> {
    let folder = tempfile::tempdir().expect("temp folder");
    let store = Dripstone::open(folder.path())?;
    store.add("c", "a note on the letter").await?;
    store.add("c#.md", "a note on the language").await?;
    assert_eq!(store.delete_document("c", None).await?, 1);
    drop(store);
    let store = Dripstone::open(folder.path())?;
    let chunk = store.get("c#.md#0", None).await?.expect("kept");
    assert_eq!(chunk.content, "a note on the language");
    assert_eq!(store.count(None).await?, 1);
    Ok(())
}

#[tokio::test]
async fn in_an_opened_store_with_many_chunks() -> Result<(), DripstoneError> {
    let folder = tempfile::tempdir().expect("temp folder");
    let text = "a note on the letter";
    let parts = || {
        (0..13)
            .map(|_| PreChunk::new(text, 0, text.len()))
            .collect()
    };
    let stored = async |store: &Dripstone<OpenBackend, LocalEmbedder>| {
        let chunks = Backend::list(store.backend(), None, None).await?;
        let mut ids: Vec<String> = chunks.into_iter().map(|chunk| chunk.id).collect();
        ids.sort();
        Ok::<_, DripstoneError>(ids)
    };
    let store = Dripstone::open(folder.path())?;
    store.ingest_chunks("a", text, parts()).await?;
    store.add("a#12", text).await?;
    assert_eq!(store.delete_document("a#12", None).await?, 1);
    drop(store);
    let store = Dripstone::open(folder.path())?;
    assert_eq!(stored(&store).await?, ids_of_a());

    store.add("a#12", text).await?;
    assert_eq!(store.delete_document("a", None).await?, 13);
    drop(store);
    let store = Dripstone::open(folder.path())?;
    assert_eq!(stored(&store).await?, ["a#12#0"]);
    Ok(())
}
