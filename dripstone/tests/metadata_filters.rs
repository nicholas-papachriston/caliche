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
#[cfg(any(
    feature = "postgres-backend",
    feature = "qdrant-backend",
    feature = "qdrant-grpc-backend"
))]
use serde_json::{Value, json};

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
    check_made_up_filters(&backend, &namespace).await?;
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
    check_made_up_filters(&backend, &namespace).await?;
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
    check_made_up_filters(&backend, &namespace).await?;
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

/// Makes the same choices in every run (SplitMix64).
#[cfg(any(
    feature = "postgres-backend",
    feature = "qdrant-backend",
    feature = "qdrant-grpc-backend"
))]
struct Choices(u64);

#[cfg(any(
    feature = "postgres-backend",
    feature = "qdrant-backend",
    feature = "qdrant-grpc-backend"
))]
impl Choices {
    /// A number below `end`.
    fn below(&mut self, end: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (mixed ^ (mixed >> 31)) % end
    }

    /// Values that services compare in different ways.
    fn value(&mut self) -> Value {
        match self.below(16) {
            0 => json!(0),
            1 | 2 => json!(1),
            3 | 4 => json!(1.0),
            5 => json!(2),
            6 => json!(1.5),
            7 => json!(9_007_199_254_740_993_u64),
            8 => json!(9_007_199_254_740_992.0),
            9 => json!("1"),
            10 => json!("x"),
            11 => json!(true),
            12 => Value::Null,
            13 => json!([1]),
            14 => json!([2, "x"]),
            _ => json!({ "d": 1 }),
        }
    }

    fn metadata(&mut self) -> Value {
        let mut metadata = json!({});
        for field in ["a", "null", "l"] {
            if self.below(4) > 0 {
                metadata[field] = self.value();
            }
        }
        if self.below(4) > 0 {
            metadata["o"] = json!({ "d": self.value(), "0": self.value() });
        }
        metadata
    }

    fn filter(&mut self, depth: u64) -> Filter {
        let fields = ["a", "null", "l", "l.0", "o", "o.d", "o.0", "none"];
        let field = fields[usize::try_from(self.below(8)).unwrap_or(0)].to_string();
        // The first eight cases have no filter inside.
        match self.below(if depth == 0 { 8 } else { 14 }) {
            0 => Filter::Equal {
                field,
                value: self.value(),
            },
            1 => Filter::NotEqual {
                field,
                value: self.value(),
            },
            2 => Filter::In {
                field,
                values: self.values(),
            },
            3 => Filter::NotIn {
                field,
                values: self.values(),
            },
            4 => Filter::GreaterThan {
                field,
                value: self.value(),
            },
            5 => Filter::LessThan {
                field,
                value: self.value(),
            },
            6 => Filter::GreaterThanOrEqual {
                field,
                value: self.value(),
            },
            7 => Filter::LessThanOrEqual {
                field,
                value: self.value(),
            },
            8 | 9 => Filter::And {
                left: Box::new(self.filter(depth - 1)),
                right: Box::new(self.filter(depth - 1)),
            },
            10 | 11 => Filter::Or {
                left: Box::new(self.filter(depth - 1)),
                right: Box::new(self.filter(depth - 1)),
            },
            _ => Filter::Not {
                filter: Box::new(self.filter(depth - 1)),
            },
        }
    }

    fn values(&mut self) -> Vec<Value> {
        (0..self.below(4)).map(|_| self.value()).collect()
    }
}

/// Search 120 chunks with 1500 made-up filters. Each search must find the
/// chunks that [`Filter::matches`] selects.
#[cfg(any(
    feature = "postgres-backend",
    feature = "qdrant-backend",
    feature = "qdrant-grpc-backend"
))]
async fn check_made_up_filters(
    backend: &dyn Backend,
    namespace: &str,
) -> Result<(), DripstoneError> {
    let namespace = format!("{namespace}-made-up");
    let mut choices = Choices(200);
    let chunks: Vec<Chunk> = (0..120)
        .map(|i| {
            let metadata = choices.metadata();
            let vector = vec![1.0, 0.0];
            let namespace = Some(namespace.clone());
            Chunk::new(
                format!("c{i:03}"),
                0,
                "",
                vector,
                0,
                0,
                1,
                metadata,
                namespace,
            )
        })
        .collect();
    backend.upsert(&chunks).await?;
    let mut wrong = Vec::new();
    for _ in 0..1500 {
        let filter = choices.filter(3);
        let query = SearchQuery::new(vec![1.0, 0.0])
            .namespace(&namespace)
            .limit(chunks.len())
            .filter(filter.clone());
        let hits = backend.search(&query).await?;
        let mut found: Vec<&str> = hits.iter().map(|hit| hit.chunk.doc_id.as_str()).collect();
        found.sort_unstable();
        let selected = chunks
            .iter()
            .filter(|chunk| filter.matches(&chunk.metadata));
        let expected: Vec<&str> = selected.map(|chunk| chunk.doc_id.as_str()).collect();
        if found != expected {
            wrong.push(format!("{filter:?}: {found:?}, not {expected:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong, first {}",
        wrong.len(),
        wrong[0]
    );
    backend.delete_namespace(&namespace).await
}
