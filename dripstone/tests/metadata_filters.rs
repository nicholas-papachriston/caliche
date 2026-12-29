//! A search with a metadata filter returns the nearest chunks that match it,
//! and as many as were asked for if the namespace holds that many.

#[path = "common/filters.rs"]
mod filters;

use dripstone::backend::memory::MemoryBackend;
use dripstone::backend::mmap::{MmapBackend, MmapBackendConfig};
use dripstone::backend::sqlite::{SqliteBackend, SqliteBackendConfig};
use dripstone::search::Filter;
use dripstone::{Backend, Chunk, DripstoneError, SearchQuery};
use filters::check_filters;

fn temp_dir() -> Result<tempfile::TempDir, DripstoneError> {
    tempfile::tempdir().map_err(|error| DripstoneError::storage(error.to_string()))
}

#[tokio::test]
async fn memory() -> Result<(), DripstoneError> {
    check_filters(&MemoryBackend::new(), "filters").await
}

#[tokio::test]
async fn mmap() -> Result<(), DripstoneError> {
    let dir = temp_dir()?;
    let mut config = MmapBackendConfig::new(dir.path().join("store.mmap").to_string_lossy(), 2);
    config.read_only = false;
    check_filters(&MmapBackend::new(config)?, "filters").await
}

#[tokio::test]
async fn sqlite() -> Result<(), DripstoneError> {
    let dir = temp_dir()?;
    let backend = SqliteBackend::new(SqliteBackendConfig {
        db_path: dir.path().join("store.db"),
        ..SqliteBackendConfig::default()
    })
    .await?;
    check_filters(&backend, "filters").await
}

#[cfg(feature = "s3-backend")]
#[tokio::test]
async fn s3_objects() -> Result<(), DripstoneError> {
    use dripstone::backend::s3::{S3Backend, S3BackendConfig};
    use dripstone::storage::MemoryObjectStore;

    let backend = S3Backend::with_object_store(
        MemoryObjectStore::shared(),
        S3BackendConfig {
            bucket: "bucket".to_string(),
            ..S3BackendConfig::default()
        },
    );
    check_filters(&backend, "filters").await
}

#[tokio::test]
async fn late_interaction() -> Result<(), DripstoneError> {
    let backend =
        dripstone::LateInteractionIndexedBackend::with_default_index(MemoryBackend::new());
    assert!(backend.capabilities().native_maxsim);
    check_filters(&backend, "filters").await
}

/// A namespace that no earlier run has used.
#[cfg(any(
    feature = "chroma-backend",
    feature = "milvus-backend",
    feature = "postgres-backend",
    feature = "qdrant-backend",
    feature = "qdrant-grpc-backend"
))]
fn new_namespace() -> String {
    format!(
        "filters-{}",
        time::OffsetDateTime::now_utc().unix_timestamp_nanos()
    )
}

#[cfg(any(
    feature = "chroma-backend",
    feature = "milvus-backend",
    feature = "postgres-backend",
    feature = "qdrant-backend",
    feature = "qdrant-grpc-backend"
))]
fn required_env(name: &str) -> Result<String, DripstoneError> {
    std::env::var(name).map_err(|_| DripstoneError::storage(format!("{name} is required")))
}

#[cfg(feature = "chroma-backend")]
#[ignore = "requires a Chroma server at EMBEDDING_CHROMA_URL; run with --ignored"]
#[tokio::test]
async fn chroma() -> Result<(), DripstoneError> {
    use dripstone::backend::chroma::{ChromaBackend, ChromaBackendOptions};

    let mut options = ChromaBackendOptions::new(required_env("EMBEDDING_CHROMA_URL")?);
    options.api_key = std::env::var("EMBEDDING_CHROMA_API_KEY").ok();
    let backend = ChromaBackend::with_options(options).await?;
    let namespace = new_namespace();
    check_filters(&backend, &namespace).await?;
    backend.delete_namespace(&namespace).await
}

#[cfg(feature = "qdrant-grpc-backend")]
#[ignore = "requires a Qdrant server at QDRANT_GRPC_URL; run with --ignored"]
#[tokio::test]
async fn qdrant_grpc() -> Result<(), DripstoneError> {
    use dripstone::backend::qdrant::{QdrantBackend, QdrantGrpcBackendOptions};

    let mut options = QdrantGrpcBackendOptions::new(required_env("QDRANT_GRPC_URL")?, 2);
    options.api_key = std::env::var("EMBEDDING_QDRANT_API_KEY").ok();
    let backend = QdrantBackend::with_options(options).await?;
    let namespace = new_namespace();
    check_filters(&backend, &namespace).await?;
    backend.delete_namespace(&namespace).await
}

#[cfg(feature = "qdrant-backend")]
#[ignore = "requires a Qdrant server at EMBEDDING_QDRANT_URL; run with --ignored"]
#[tokio::test]
async fn qdrant_http() -> Result<(), DripstoneError> {
    use dripstone::backend::qdrant::{QdrantBackendOptions, QdrantHttpBackend};

    let mut options = QdrantBackendOptions::new(required_env("EMBEDDING_QDRANT_URL")?, 2);
    options.api_key = std::env::var("EMBEDDING_QDRANT_API_KEY").ok();
    let backend = QdrantHttpBackend::with_options(options).await?;
    let namespace = new_namespace();
    check_filters(&backend, &namespace).await?;
    backend.delete_namespace(&namespace).await
}

#[cfg(feature = "postgres-backend")]
#[ignore = "requires PostgreSQL with pgvector at EMBEDDING_POSTGRES_URL; run with --ignored"]
#[tokio::test]
async fn postgres() -> Result<(), DripstoneError> {
    use dripstone::backend::postgres::{PostgresBackend, PostgresBackendOptions};

    let options = PostgresBackendOptions {
        table_name: "filter_check".to_string(),
        vector_dimension: Some(2),
        ..PostgresBackendOptions::default()
    };
    let backend =
        PostgresBackend::with_options(&required_env("EMBEDDING_POSTGRES_URL")?, options).await?;
    let namespace = new_namespace();
    check_filters(&backend, &namespace).await?;
    backend.delete_namespace(&namespace).await
}

#[cfg(feature = "milvus-backend")]
#[ignore = "requires a Milvus server at EMBEDDING_MILVUS_URL; run with --ignored"]
#[tokio::test]
async fn milvus() -> Result<(), DripstoneError> {
    use dripstone::backend::milvus::{MilvusBackend, MilvusBackendOptions};

    let options = MilvusBackendOptions::new(required_env("EMBEDDING_MILVUS_URL")?, 2);
    let backend = MilvusBackend::with_options(options).await?;
    let namespace = new_namespace();
    check_filters(&backend, &namespace).await?;
    backend.delete_namespace(&namespace).await
}
