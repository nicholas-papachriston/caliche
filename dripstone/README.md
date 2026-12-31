# Dripstone

Dripstone stores embeddings, runs vector similarity search, and provides graph backends for RAG and knowledge-graph workloads.

## Quick start

The default build includes `local`: an in-process directory store and a hashing embedder. No model download and no extra feature flags.

`open` searches text with dense vectors plus BM25, fused by reciprocal rank. `.dense_only()` keeps dense ranking for one query. `Dripstone::new` and `Dripstone::builder` stay on dense search.

A second `open` of the same directory fails until the first handle is dropped. A snapshot whose version, embedder, or dimension is not supported is left unchanged. A non-finite dense vector or multi-vector is rejected and does not replace the snapshot.

An unreadable `store.json` is quarantined as `store.json.corrupt-<timestamp>` and is not overwritten. A later `open` refuses while that quarantine file remains and no snapshot was restored.

On Windows the directory is flushed through a write handle opened with backup semantics, and the backup file is flushed through a write handle. A replace or backup copy that hits access denied or a sharing violation is retried. If it still fails, the temporary snapshot is removed and the previous `store.json` stays.

```rust
use dripstone::Dripstone;

#[tokio::main]
async fn main() -> Result<(), dripstone::DripstoneError> {
    let store = Dripstone::open("./store")?;
    store.add("alpha", "penguins swim in cold water").await?;
    let hits = store.search("penguins").limit(1).await?;
    println!("{}", hits[0].chunk.doc_id);
    Ok(())
}
```

```bash
cargo run --example quickstart
```

The hashing embedder is for the zero-config path. It does not replace a neural model. Use `embedding-ort` or `embedding-candle` with `Dripstone::new` when you need one. Those features stay out of the default build so it does not pull ONNX, Candle, tokenizers, or an HTTP client.

## Installation

```toml
[dependencies]
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["backends"] }
```

Enable only the backends you need:

```toml
# Common local and service backends
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["backends"] }

# AWS managed vectors (S3 / ColdForge / DynamoDB SearchVectors)
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["backends-aws"] }

# DynamoDB native vector search only
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["dynamodb-backend"] }

# All backend groups
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["backends-all"] }

# Embeddings, RAG helpers, inference, and backend groups
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["full"] }

# Safe model download + catalog only (no Candle/ORT native deps)
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["model-download"] }

# Lean local generation (prefer a single backend; Hub fetches use curl)
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["inference-candle"] }
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["inference-ort"] }

# Optional ureq-based Hugging Face Hub client (otherwise curl via model-download)
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["inference-candle", "hf-hub"] }

# GGUF via llama.cpp (opt-in; compiles native llama.cpp)
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["inference-llamacpp"] }
```

`model-download` provides resumable curl downloads with lockfiles, size caps, optional
SHA-256 verification, path sanitization, disk free-space preflight
(`DRIPSTONE_DISK_RESERVE_BYTES`), RAM/VRAM budgets
(`DRIPSTONE_RESERVE_RAM_BYTES`), and a small built-in `loader::catalog`
(including a tiny GGUF smoke model). Override the artifact cache with
`DRIPSTONE_CACHE_DIR`.

Use `loader::CapabilityProbe` / `fit_catalog` (re-exported from `runtime` when
`model-download` is enabled) to decide which catalog models fit the host before
download or load. `RuntimeConfig::resolve_auto` only picks a device from `cfg` /
features — it does not measure memory.

Graph backends are feature-gated:

```toml
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["graph-age"] }
dripstone = { git = "https://github.com/nicholas-papachriston/caliche", features = ["graph-neo4j"] }
```

## Explicit backend and embedder

The snippets below need more than the default `core` and `local` features. Ingestion with a
local ONNX embedder needs `memory-backend` and `embedding-ort` (that feature
pulls Tokio). A directory passed to `EmbeddingConfig::with_model_repo` must
contain `model.onnx` (or another ONNX filename the loader accepts) and
`tokenizer.json`.

Use `Dripstone` when you want ingestion and query embedding handled together:

```rust
use serde_json::json;
use dripstone::{EmbeddingConfig, MemoryBackend, OrtEmbedder, Dripstone};

#[tokio::main]
async fn main() -> Result<(), dripstone::DripstoneError> {
    let backend = MemoryBackend::new();
    let embedder = OrtEmbedder::new(
        EmbeddingConfig::new().with_model_repo("./models/minilm"),
    )?;
    let vf = Dripstone::new(backend, embedder);

    vf.ingest("doc:1", "Hello, world!")
        .namespace("knowledge-base")
        .metadata(json!({ "title": "Getting Started" }))
        .await?;

    let results = vf
        .search("greeting")
        .namespace("knowledge-base")
        .limit(5)
        .await?;

    println!("{results:?}");
    Ok(())
}
```

Use `Backend` directly when embeddings are already available. This snippet needs
the `memory-backend` feature:

```rust
use serde_json::json;
use std::sync::Arc;
use dripstone::{Backend, Chunk, MemoryBackend, Metric, SearchQuery};

#[tokio::main]
async fn main() -> Result<(), dripstone::DripstoneError> {
    let backend: Arc<dyn Backend> = Arc::new(MemoryBackend::new());
    let chunk = Chunk::new(
        "doc:1",
        0,
        "Hello, world!",
        vec![0.12, 0.87, 0.44],
        0,
        0,
        1,
        json!({ "title": "Getting Started" }),
        Some("knowledge-base".to_string()),
    );

    backend.upsert(&[chunk]).await?;

    let query = SearchQuery::new(vec![0.1, 0.9, 0.4])
        .metric(Metric::Cosine)
        .limit(5)
        .namespace("knowledge-base");
    let results = backend.search(&query).await?;

    println!("{results:?}");
    Ok(())
}
```

## Incremental indexing

With `HashlineConfig::incremental_indexing` on, an ingest skips a chunk when its hash is known and the backend still holds the chunk with the same text. The check reads each such chunk by its id. A chunk that is missing, that differs, or that cannot be read is embedded and stored again.

Earlier versions skipped on the hash alone. The default hash is one byte, so about 1 edit in 256 kept its hash and the old text stayed in the index. Chunks deleted from the backend were not stored again either. An index that was updated this way needs one repair: ingest every document again with this version.

### Qdrant over gRPC: remove old copies

Earlier versions of `QdrantBackend` did not replace a chunk that was stored again. They added a second copy, so a search can return the old text and the new text. This version replaces the chunk, and removes its older copies when it stores or deletes it. A chunk that is not stored again keeps its copies, and nothing removes them by itself. To repair an index, call `delete_document` for each document and ingest it again.

## Backend Selection

| Use case | Backends |
| -------- | -------- |
| Development and tests | Memory |
| Service-backed search | Redis, PostgreSQL, Qdrant (`backends`); Chroma, Weaviate, Milvus (`backends-http`) |
| Managed vector services | Pinecone (`backends-http`), S3 Vector Buckets, DynamoDB native vectors (`backends-aws`) |
| Object-storage-backed retrieval | S3, ColdForge |
| Local persistent index | Mmap |
| Hot/warm/cold layouts | Tiered chain |
| Large / distributed namespaces | `WalShardedBackend` (single WAL, multi-shard) |
| Object-storage shards at scale | `build_coldforge_wal_sharded` (ColdForge + shared WAL + hot tiers) |
| ANN over any backend | `IndexedBackend` with HNSW or SPFresh |
| Deferred ANN ingest | `IndexUpdateMode::Deferred` on `IndexedBackend` (commit now, index later) |
| Late-interaction MaxSim | `search_with_maxsim_fallback` / `LateInteractionIndexedBackend` (PLAID) |

See [backends](docs/backends.md) and [indexing](docs/indexing.md) for usage details.

### SQLite: one chunk ID in two namespaces

In earlier versions, storing a chunk in a SQLite file replaced the chunk with the same ID in another namespace. The key of the table is now the namespace and the ID.

`SqliteBackend::new` changes an existing file once, with `ensure_schema: true`:

- Every row is kept, and nothing is embedded again. The change is one transaction. After a stop, an error or a full disk the file is as it was, and the next open tries again.
- It needs free disk space of about twice the size of the table. Without that space the store does not open and the error says so, but nothing is lost: free the space and open it again.
- The file stays larger afterwards, and SQLite uses the free part again.
- An earlier version can read a changed file but not write to it, so make a copy of the file first if you may need to go back: that copy is the only way.
- When another table has a foreign key to the chunk ID alone, the store does not open and the file is not changed. The error names that table.

A chunk that was replaced before cannot be brought back. A file is affected when you stored documents with the same ID in two or more namespaces. Then only the namespace that was stored last still has the shared chunks: `count` for the others is lower than expected, or `get` returns nothing. Ingest those documents again in each namespace.

### SQLite: restore chunks of similar documents

In earlier versions, `SqliteBackend::delete_document` also deleted the chunks of documents with a similar ID in the same namespace: `_` stood for any character, `%` for any text, case was ignored, and deleting `a` also deleted `a#b`. To repair an index, ingest again the documents whose IDs are similar to one that was deleted.

### Other stores: restore missing chunks

Deleting a document now deletes only chunks with that document ID, in the in-memory backend, in a store that `Dripstone::open` made and on S3 Vectors. In earlier versions it could also delete chunks of a document with a similar ID. If chunks of a document are missing, ingest the document again.

On S3 Vectors, set `sidecar_s3_bucket`: without it, the list of the keys is lost at a restart, and a delete of a document then finds nothing. A delete also stops with an error at a record of an earlier version that does not say which document it belongs to. This happens only for chunks with an ID that is not `<document>#<number>`. Delete such a chunk by its ID, or store it again with its document ID. A record of an earlier version whose ID ends in `#<number>` counts as a chunk of the text before it.

## Search scores

`SearchResult::score` is always higher-is-better, and results come back in descending score order. For `Metric::Cosine` the score is the cosine similarity, in [-1, 1]. For `Metric::DotProduct` it is the raw dot product. For `Metric::Euclidean` and `Metric::Manhattan` it is `1 / (1 + d)` of the plain distance `d`, so an exact match scores 1.0. `Metric::score` applies this mapping to a raw value from `Metric::compute`.

This is a breaking change for Euclidean and Manhattan search on memory, mmap, sqlite, postgres, redis, `IndexedBackend` (HNSW and SPFresh), sharded, tiered, ColdForge, and `SearchPipeline`. Those searches used to return the raw distance (lower is better) and now return `1 / (1 + d)` (higher is better). To keep a distance radius `r`, keep results with `score >= Metric::Euclidean.score(r)` (or the Manhattan equivalent). The index layer (`VectorIndex`, `SimilarityResult`) returns raw metric values, best first. HNSW already did; SPFresh used to return `1 / (1 + d)` for Euclidean and Manhattan and now returns the raw distance, in ascending order, so direct SPFresh index callers are affected too. `SearchOptions::with_max_distance` still takes a distance.

The service backends follow the same contract. Each maps the value its service reports, and a query metric must match the index metric:

- Qdrant: the `Euclid` distance maps to `1 / (1 + d)` on the HTTP backend, as the gRPC backend already did. Both backends reject a query metric that differs from the configured distance. Collections are created with the configured distance, including `Manhattan`; `SimilarityMetric::Chebyshev` is rejected when the backend is built, because Qdrant has no such distance. Earlier versions created Manhattan and Chebyshev collections with `Euclid`. To keep such a collection, set the backend distance and the query metric to Euclidean: the order and scores stay the same, with no re-ingest. To rank by Manhattan, delete the collection itself in Qdrant, which deletes every point in it, and re-ingest from the source. `delete_namespace` on the gRPC backend is not enough: it deletes the points and keeps the collection with its distance, so the re-ingest is refused. Both backends read a collection's distance before the first search or upsert on it, and reject one that differs from the configured distance. If another client then replaces the collection, searches in a running backend and gRPC upserts do not notice, and can rank by the wrong distance. An HTTP upsert reads the collection again, and a failed check there makes later searches check again too. Rebuild the backend after another client replaces a collection. Each namespace is its own collection, so check every namespace after an upgrade; do not compare scores from a `Euclid` namespace with scores from a `Manhattan` one.
- Milvus: `L2` reports the squared distance, so the score is `1 / (1 + sqrt(d))`, the same as the local backends. `COSINE` and `IP` are the similarity.
- Chroma: new collections are created with `hnsw:space` `cosine`. The backend reads each collection's space (Chroma's default is `l2`) and rejects a query whose metric does not match it: `l2` takes `Metric::Euclidean`, `cosine` takes `Metric::Cosine`, `ip` takes `Metric::DotProduct`. `l2` reports the squared distance, scored `1 / (1 + sqrt(d))`; `cosine` and `ip` report `1 - similarity`, scored `1 - d`.
- Weaviate: classes are created with cosine distance, so only `Metric::Cosine` searches are accepted. The score is `1 - distance`, or `2 * certainty - 1` when only the certainty is returned.
- Pinecone: `PineconeBackendOptions::metric` names the index's metric (`Metric::Cosine`, Pinecone's default, `Metric::Euclidean` or `Metric::DotProduct`), and a search with another metric is rejected. `euclidean` reports the squared distance, scored `1 / (1 + sqrt(d))`; `cosine` and `dotproduct` are the similarity. A `Metric::Manhattan` index is rejected when the backend is built.
- S3 Vectors: a search must use the config's `distance_metric`. A cosine index scores `1 - distance`, a Euclidean index `1 / (1 + d)`. With refinement on, the score is computed from the stored vector.
- DynamoDB: `COSINE` scores `1 - score`, `EUCLIDEAN` `1 / (1 + d)`, `DOT_PRODUCT` the dot product.

S3 Vectors and DynamoDB do not document whether their Euclidean distance is plain or squared, and neither mapping has been checked against a live service. Both are mapped as the plain distance, so treat their exact Euclidean score values as unverified; the order is right either way. Turn on S3 Vectors refinement for exact scores.

Cosine scores are in [-1, 1] and dot product scores are unbounded on every backend; neither is clamped. A hit that comes back without a numeric score or distance is an error, because no score would rank it correctly.

This is a breaking change for these backends. Callers must change:

- Chroma: a collection created before this change has space `l2`, so `Metric::Cosine` searches against it (the `SearchQuery` default) now fail with a misconfiguration error. Search it with `Metric::Euclidean`, or recreate it so it gets the `cosine` space. Chroma scores were `1 - min(d, 1)` and are now the mapping above.
- Weaviate: `Metric::Euclidean`, `Metric::DotProduct` and `Metric::Manhattan` searches now fail; they used to return cosine-ranked results.
- Pinecone: `PineconeBackendOptions` has a new `metric` field; set it to the index's metric. A search with another metric, including the `SearchQuery` default `Metric::Cosine` against a `euclidean` index, now fails. Euclidean scores were the raw squared distance and are now `1 / (1 + sqrt(d))`.
- S3 Vectors: a search whose metric differs from the config's `distance_metric` now fails.
- Milvus: Euclidean scores were `1 / (1 + squared distance)` and are now `1 / (1 + distance)`.
- Qdrant (HTTP), S3 Vectors and DynamoDB: Euclidean scores were the raw distance (lower is better) and are now `1 / (1 + d)`. S3 Vectors cosine scores were clamped to [0, 1] and DynamoDB cosine scores to [-1, 1]; neither is clamped now.
- Any caller that filtered these backends' Euclidean scores by a distance radius `r` keeps results with `score >= Metric::Euclidean.score(r)`.

## Weaviate classes

`WeaviateBackend` keeps each namespace in a class of its own. The name of the class is the class prefix, `_ns_` and the namespace, with every byte except lower-case letters and digits as `_` and two hex digits. A name of more than 255 characters is an error.

Earlier versions used only the letters and digits of a namespace, so `user-1`, `user_1` and `User 1` had the same class. Such a class is handled as follows:

- **It holds the chunks of one namespace:** it stays in use, and nothing has to be moved. The first call for the namespace reads the IDs of all objects in the class.
- **It holds the chunks of several namespaces:** every call for one of them is an error that names the class. Copy the chunks to a class for each namespace, as follows.

Stop every program that uses these namespaces. Then name all of them, after the class prefix (`Dripstone_` if you did not set one) and the vector dimension:

```bash
WEAVIATE_URL=http://127.0.0.1:8080 cargo run -p dripstone --features weaviate-backend \
  --example weaviate_copy_shared_class_example -- Dripstone_ 1536 user-1 user_1 "User 1"
```

The copy keeps the vectors, so nothing is embedded again. It compares the chunks on both sides and prints how many each namespace has. It does not change the shared class. If it fails, run it again: chunks that are already copied stay as they are. If the class holds chunks of a namespace that you did not name, it copies nothing. In Rust, call `WeaviateBackend::copy_shared_class`.

The namespaces work again when you delete the shared class. **This also deletes the only other copy of its chunks**, so check the numbers first:

```bash
curl --fail-with-body -X DELETE http://127.0.0.1:8080/v1/schema/Dripstone_User1
```

Do not let an earlier version write to the same Weaviate at the same time.

## Metadata filters

A search with a filter returns the best results that match it. `NotEqual`, `NotIn` and `Not` also match a chunk that does not have the field.

Earlier versions of five backends did not apply filters correctly: `QdrantBackend` (gRPC), `S3Backend` and `PineconeBackend` ignored every filter, `S3VectorBackend` ignored all but `Equal`, and `ChromaBackend` compared the filter with the wrong fields. They returned chunks that the filter excludes, or left out chunks that it selects. The stored chunks are correct, so there is nothing to ingest again. Search again if a result of an earlier filtered search matters.

These backends now check each hit themselves. If too few hits match, they ask the service for more, until there are as many as `limit` or the namespace has no more.

- A filter that few chunks match makes a search read more chunks and take longer. Keep chunks that are always searched apart in namespaces of their own.
- Pinecone and S3 Vectors return at most 10,000 hits for one search. If too few of these match, the search fails with an error that says so, and does not return a short result.
- S3 Vectors applies the part of a filter that it supports, and Dripstone checks the rest. S3 Vectors refuses a filter on a field that the index declares as non-filterable. On an index in `CLASSIC` mode it can miss matches when few vectors match, and Dripstone cannot see that. This is less likely on an index in `ENHANCED` mode.
- A filter on `ChromaBackend` names a field of the chunk's metadata, as on the other backends. Fields that Dripstone stores next to it, such as `doc_id`, no longer match.
- `search::filter_to_chroma` is gone. It wrote filters for fields that Dripstone does not store in Chroma.

Every search checks the namespace and the filter on every hit. A value must be equal as a whole: a field with the list `["a", "b"]` is not equal to `"a"`, and not to `["a"]`. This holds for every backend and for a search by token vectors. The stored chunks do not change, so there is nothing to ingest again.

- `QdrantHttpBackend` gives Qdrant the part of a filter that narrows the search, and checks each hit. Negations (`NotEqual`, `NotIn`, `Not`) are checked in Dripstone only, so they can read more chunks.
- `search::filter_to_qdrant` now returns a filter that can select more chunks than the original. Check the hits with `Filter::matches`.
- `SearchPostFilter` always checks the namespace. Its field `native_plan` and the functions `native_plan_covers_namespace` and `search_post_filter_passes` are gone.

### Chroma: store lost edits

Earlier versions of `ChromaBackend` did not replace a chunk that was stored again. Chroma kept the old text and the old vector, and the ingest reported success. This version replaces the chunk. The lost edits do not come back by themselves. To repair an index, call `delete_document` for each document and ingest it again.

## Distributed reads and durability

ColdForge search runs against an in-process SPFresh index. `upsert` is not a durability barrier: the WAL buffer reaches object storage on `flush`, on a full batch (`wal_max_batch_size`), or after `wal_batch_interval_ms` (default 1000). A failed flush keeps the buffer and returns the error. `WalCompactor::compact` deletes older segments only when a membership snapshot is a fixed point of the log and every live envelope in the dropped prefix matches a chunk-id body. `ColdForgeBackend::compact_wal` saves that snapshot first. Direct `compact` without a snapshot still refuses and deletes nothing. Split and merge move chunk ids between clusters; body keys stay `{prefix}bodies/{namespace}/{chunk_id}`.

Another `ColdForgeBackend` on the same bucket sees flushed segments on `get`, `search`, `count`, and `list` when a hot tier is set (`refresh_shared_wal` defaults to that) or when refresh is `Some(true)`. `wal_refresh_interval_ms` defaults to 1000. `0` lists the WAL on every refreshing read, and that list runs before the hot tier on `get`. The hot tier is not searched. `get` returns a hot-tier hit only if the namespace index still contains the id, so a delete or an unflushed write does not resurrect from Redis. `refresh_shared_wal(namespace)` forces a reload when the backend was opened as a single writer.

The gated live scene is `coldforge_live_aws_example` ([AWS integration](docs/aws-integration.md)). With `DRIPSTONE_CORPUS` unset it is dimension 128, cosine, namespace `live`, N in {50, 200, 1000}. Set `DRIPSTONE_CORPUS` to ingest a catalog corpus (`nytimes-256-angular`, `sift-128-euclidean`, `gist-960-euclidean`, `cohere-wiki-en`, or `code`) at that corpus's dimension and metric, capped by `DRIPSTONE_CORPUS_TRAIN_MAX` (soak default 10_000). `code` is CoIR CoSQA: tree-sitter function chunks and hashed cosine features. Binary qrels are answer-class judgments; `answer_at_k` and `support_at_k` sit beside brute-force `recall_at_k` (`-` when that class is empty). Cosine corpora drop all-zero and near-zero train and query rows before those vectors are written and upserted; the manifest records the dropped counts. Euclidean, dot, and Manhattan keep zero rows. Cold search is 2 samples on AWS and 50 on MinIO; warm search is 50. Get samples drop the in-process body map so they measure object hydrate or the Redis hot tier. Upsert PUTs chunk bodies with `DRIPSTONE_CORPUS_PUT_CONCURRENCY` (default 32). The scene sets `wal_refresh_interval_ms` to 1000. One binary, `DRIPSTONE_LIVE_BACKEND` of `minio`, `s3`, or `s3-redis`. It prints one table from that process. Use `--release`.

`SearchStrategy::HotThenSourceFallback` stops after a tier only when that tier is a complete copy: no `max_vectors` / `max_bytes` cap, and the write strategy fills it. A capped hot tier cannot hide a nearer cold neighbor. Tiered `background_sync` is off by default because each tick lists every warmer-tier vector.

Redis embedding keys are `{prefix}{namespace}:vec:{id}`. Document sets stay `{prefix}{namespace}:doc:{doc_id}`, so an id such as `doc:1` is not skipped. Listing uses `SCAN`. `delete` also removes the id from the document set. Existing Redis hashes written with the old `{prefix}{namespace}:{id}` layout are not read.

## Documentation

- [Backends](docs/backends.md)
- [Indexing](docs/indexing.md)
- [Graph backends](docs/graph.md)
- [Benchmarks](docs/benchmarks.md)
- [AWS integration benchmarks](docs/aws-integration.md)

## Examples

Examples live in `examples/`.

```bash
cargo run --example quickstart
cargo run --example filter_dsl_example --features memory-backend
cargo run --example hybrid_search_example --features memory-backend
cargo run --example coldforge_example --features coldforge-backend
cargo run --example tiered_redis_example --features "redis-backend,s3-backend"
cargo run --example dynamodb_vector_tiered_example --features "dynamodb-backend,memory-backend"
cargo run --example graph_age_neo4j_example --features "graph-age,graph-neo4j"
```


## Extras kept out of the default build

Default features are `core` and `local`. `cargo tree -p dripstone` and
`cargo tree -p dripstone --no-default-features` must not contain the crates
below. `scripts/check-default-deps.sh` checks both sets and fails if one of
them appears. `local` adds Tokio for the in-process store. It does
not add a remote backend, a model runtime, or an HTTP client.

| Extra | Crates | Feature |
| --- | --- | --- |
| HTTP client | `reqwest`, `hyper`, `http` | `qdrant-backend`, `pinecone-backend`, `chroma-backend`, `weaviate-backend`, `milvus-backend`, `s3-backend`, `dynamodb-backend`, `video-processing` |
| ONNX Runtime | `ort` | `embedding-ort`, `local-ort`, `inference-ort` |
| Candle | `candle-core`, `candle-nn`, `candle-transformers` | `embedding-candle`, `local-candle`, `inference-candle` |
| Tokenizers and model download | `tokenizers`, `hf-hub` | `embedding-ort`, `embedding-candle`, `model-download`, `hf-hub` |
| Remote and service backends | `redis`, `sqlx`, `qdrant-client`, `aws-sdk-s3`, `aws-config`, `pgvector` | `redis-backend`, `postgres-backend`, `sqlite-backend`, `qdrant-grpc-backend`, `s3-backend`, `dynamodb-backend` |
| Other model runtimes | `llama-cpp-2`, `mlx-rs`, `image` | `inference-llamacpp`, `inference-mlx`, `vision-ort`, `vision-candle` |
| Corpus readers | `hdf5-reader`, `parquet` | `corpus` |
| Graph databases | `neo4rs`, `sqlx` | `graph-neo4j`, `graph-age` |

## Feature map

| Goal | Feature |
| --- | --- |
| Zero-config `open` / `add` / `search` | default (`local`) |
| Primary app API | default + choose backends |
| Neural local embeddings | `embedding-ort` / `embedding-candle` / `embedding-mlx` |
| Text generation | `inference-ort` / `inference-candle` / `inference-llamacpp` |
| HTTP vector DBs | `qdrant-backend`, `chroma-backend`, `pinecone-backend`, … |
| gRPC Qdrant | `qdrant-grpc-backend` |
| Object + vector S3 | `s3-backend`, `coldforge-backend` |
| DynamoDB vectors | `dynamodb-backend` |
| ANN on any backend | `tokio` + indexed wrappers (see `backend::indexed`) |

`local-ort` / `local-candle` are lean runtime pieces pulled by `embedding-*`.
Prefer the `embedding-*` / `inference-*` flags in application manifests.

## Development

Toolchain: Rust 1.101.0 (`rust-toolchain.toml`, edition 2024). This repository
is a single package. Build and test it from the repo root; `./caliche` is not
shipped here.

```bash
cargo test --locked --features memory-backend,mmap-backend,sqlite-backend
cargo clippy --locked --features memory-backend --all-targets -- -D warnings
```

`s3-backend` compiles the AWS SDK and does not need live credentials for
`cargo test` of the in-memory paths. Service integration tests are opt-in and
skip when their process is down.

Local backends are in [`docker-compose.example.yml`](docker-compose.example.yml).
Passwords there are development defaults only.

```bash
docker compose -f docker-compose.example.yml up -d
docker compose -f docker-compose.example.yml --profile graph up -d
docker compose -f docker-compose.example.yml --profile search up -d
docker compose -f docker-compose.example.yml --profile milvus up -d
```

Published ports bind to `127.0.0.1` only. Default services: Redis
(`127.0.0.1:6379`), PostgreSQL with pgvector (`127.0.0.1:5433`), MinIO as
`objects` (`127.0.0.1:9000`, digest-pinned Chainguard image), Qdrant (`127.0.0.1:6333`).
`graph` adds Apache AGE (`127.0.0.1:5455`) and Neo4j Bolt (`127.0.0.1:7687`).
`search` adds Valkey (`127.0.0.1:6380`), Chroma (`127.0.0.1:8000`), and
Weaviate (`127.0.0.1:8081`, container port 8080).
`milvus` adds Milvus gRPC and REST v2 (`127.0.0.1:19530`) and metrics
`GET /healthz` (`127.0.0.1:9091`). `GET /healthz` on `:19530` is 404.

The Milvus backend stores each namespace in the collection
`<collection_prefix><namespace>`, with each `_` in the namespace doubled and
each byte other than an ASCII letter or digit written as `_` and two hex
digits (`my-docs` is `dripstone_my_2ddocs`). Earlier versions used the
namespace as it is, so a namespace that contains `_` now maps to a new, empty
collection (`my_docs` was `dripstone_my_docs` and is now
`dripstone_my__docs`). The backend leaves the old collection as it is.

Redis 8.2 opens data that Redis 7.4 wrote. Going back is not supported: a
volume that holds a type or index only Redis 8 has, such as a vector set, a
JSON document or a search index, stops Redis 7.4 at startup. Back up the volume
before the first start on 8.2 if you may need to return.

Redis keeps its keys on the `redis-data` named volume, so they outlive `down`.
Earlier versions of this file ran it as `redis`, with its keys on an unnamed
volume that `down` leaves behind. The service is now `redis-db`, so a plain `up`
on this file leaves the old `redis` container in place as an orphan, with its
keys. Until the move, that `up` cannot start `redis-db`, because the old
container still holds port 6379 (`port is already allocated`), and the old
container keeps serving its keys.

**If you need the existing keys, you must move them once.** If not, remove the
old container with `docker rm -fv` and its ID.

**Before the move, do not run any of these: each deletes the old container, and
its keys then stay only on an unnamed volume that `docker volume prune`
deletes.**

- `up --remove-orphans`, or `down --remove-orphans`. Compose suggests
  `--remove-orphans` when it sees the old container; ignore that until the move
  is done.
- `up` or `down` with `COMPOSE_REMOVE_ORPHANS=1` in the environment or in
  `.env`.
- `down` with the earlier version of this file.
- `docker container prune` or `docker system prune` while the old container is
  stopped. The move stops it.

A plain `up` or `down` with this file keeps the old container.

The move stops the old Redis, which saves its keys, copies the saved file to
`redis-dump.rdb`, which is also the backup, and puts it on the new volume while
the new Redis is stopped. If the new volume already holds keys, it copies
nothing and leaves the new Redis stopped. The old container keeps the old keys
in every case. If the move fails, run it again before any `up`. `docker start`
with the old container brings the old service back ([connect it
first](#old-containers-after-a-down) if you ran `down`).

```bash
(
  set -e
  compose() { COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml "$@"; }
  compose up --no-start redis-db
  new=$(compose ps -aq redis-db)
  project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$new")
  old=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
    --filter label=com.docker.compose.service=redis)
  [ -n "$old" ] || { echo "no old redis container in project $project" >&2; exit 1; }
  volume=$(docker inspect -f '{{range .Mounts}}{{.Name}}{{end}}' "$new")
  image=$(docker inspect -f '{{.Config.Image}}' "$new")
  compose stop redis-db
  docker run --rm -v "$volume":/data --entrypoint sh "$image" -c '
    [ ! -e /data/dump.rdb ] ||
      redis-check-rdb /data/dump.rdb | grep -qxF "[info] 0 keys read"' || {
    echo "the new volume holds keys or cannot be read, so this run moved nothing" >&2; exit 1; }
  docker stop -t 120 "$old"
  [ "$(docker inspect -f '{{.State.ExitCode}}' "$old")" = 0 ] || {
    echo "the old Redis did not save at its last stop: docker start $old, then run this again" >&2
    exit 1; }
  docker cp "$old":/data/dump.rdb redis-dump.rdb
  docker run --rm -i -v "$volume":/data --entrypoint sh "$image" -c '
    set -e
    cat > /data/restore.rdb
    redis-check-rdb /data/restore.rdb
    mv /data/restore.rdb /data/dump.rdb' < redis-dump.rdb
  compose up -d --wait --force-recreate redis-db
  echo "When Redis serves the old keys, remove the old container: docker rm -v $old"
)
```

Once Redis serves the old keys again, remove the old container with the
`docker rm` command that the move prints. `--remove-orphans` would also delete
the old container of any other service that is not moved yet.

**If the move says that the new volume holds keys**, an earlier run may have
finished, or the new Redis was already in use. The old container still has all
the old keys. Start the new Redis and look (`docker ps -a` shows the ID of the
old container):

```bash
docker stop OLD_CONTAINER
COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml up -d --wait --force-recreate redis-db
```

If the old keys are there, the move is done. Otherwise decide which keys to
keep. To go on with the new ones, leave it as it is. To read the old ones, run
`docker compose -f docker-compose.example.yml stop redis-db` and `docker start`
with the old container: it serves them on the same port. **Do not remove the old
container until you have copied what you need.**

Valkey has no named volume, so it starts empty after `down`. Do not keep
anything there that you cannot make again, such as durable event streams; use
`redis-db` for that.

PostgreSQL, Apache AGE and Neo4j keep their data on the `postgres-data`,
`age-data` and `neo4j-data` named volumes. Earlier versions of this file ran
them as `postgres`, `age` and `neo4j`, each on an unnamed volume. The services
are now `postgres-db`, `age-db` and `neo4j-db`, so a plain `up` on this file
leaves the old containers in place as orphans, with their data. Until the move,
that `up` cannot start the new services, because the old containers still hold
their ports (`port is already allocated`).

**Your data may look lost after an earlier `down`. It is not:** `down` keeps the
unnamed volume, but the next `up` starts with a new, empty one.

**Until you have your data, do not delete volumes.** These commands delete
unnamed ones: `docker volume prune`, `docker system prune --volumes`, `down -v`,
and `docker rm -v`.

**You must move existing data once**, one service at a time. Set `service` at
the top of the block to `postgres`, `age` or `neo4j`, and leave `source` empty
to take the data of the old container. The move saves the data to a tar file,
which is also the backup, and puts it on the new volume while the service is
stopped. It only reads the old volume. If the new volume already holds data, it
stops and changes nothing. If the move fails, run it again before any `up`. If
you started the new service after a failed move, copy the data that it stored
since before you run the move again: the move deletes it.

```bash
(
  set -e
  service=postgres
  source=
  compose() { COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml "$@"; }
  case $service in
    postgres | age) data=/var/lib/postgresql/data main=PG_VERSION ;;
    neo4j) data=/data main=databases/system ;;
    *) echo "unknown service $service" >&2; exit 1 ;;
  esac
  volume_at() {
    docker inspect -f "{{range .Mounts}}{{if eq .Destination \"$data\"}}{{.Name}}{{end}}{{end}}" "$1"
  }
  compose up --no-start "$service-db"
  new=$(compose ps -aq "$service-db")
  project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$new")
  old=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
    --filter "label=com.docker.compose.service=$service")
  if [ -z "$source" ]; then
    [ -n "$old" ] || { echo "no old $service container in project $project" >&2; exit 1; }
    source=$(volume_at "$old")
  fi
  docker volume inspect "$source" > /dev/null
  volume=$(volume_at "$new")
  image=$(docker inspect -f '{{.Config.Image}}' "$new")
  check='
    [ -e /new/.moving ] || [ ! -e "/new/$1" ] || {
      echo "the new volume already holds data, so this run moved nothing" >&2; exit 1; }
  '
  docker run --rm -v "$volume":/new --entrypoint sh "$image" -c "$check" sh "$main"
  docker run --rm -v "$source":/old:ro --entrypoint sh "$image" -c '
    [ -e "/old/$1" ] || { echo "the old volume holds no data of this service" >&2; exit 1; }
    [ "$1" != PG_VERSION ] || [ "$(cat /old/PG_VERSION)" = "$PG_MAJOR" ] || {
      echo "the old volume is of PostgreSQL $(cat /old/PG_VERSION), not $PG_MAJOR" >&2; exit 1; }
  ' sh "$main"
  compose stop "$service-db"
  [ -z "$old" ] || docker stop -t 120 "$old"
  [ -z "$(docker ps -q --filter "volume=$source")" ] || {
    echo "a running container still uses $source" >&2; exit 1; }
  docker run --rm -v "$source":/old:ro --entrypoint tar "$image" -C /old -c . > "$service-data.tar"
  docker run --rm -i -v "$volume":/new --entrypoint sh "$image" -c "$check"'
    set -e
    cd /new
    touch .moving
    find . -mindepth 1 -maxdepth 1 ! -name .moving -exec rm -rf {} +
    tar -x -p
    rm .moving' sh "$main" < "$service-data.tar"
  compose up -d --wait --force-recreate "$service-db"
  echo "The old data is still on the volume $source"
  [ -z "$old" ] || echo "When $service serves the old data, remove the old container: docker rm $old"
)
```

Once the service has your data, remove the old container with the `docker rm`
command that the move prints. Without `-v` it keeps the old volume, which you
can delete later by its name. The tar file holds everything in the database, so
delete it when you no longer need it as a backup.

**To find data that an earlier `down` left behind**, list the volumes that no
container uses and that hold a PostgreSQL or Neo4j database. The command only
reads them, and it also lists volumes of other projects:

```bash
for volume in $(docker volume ls -q --filter dangling=true); do
  docker run --rm -v "$volume":/old:ro alpine sh -c '
    if [ -e /old/global/pg_control ]; then
      kind="PostgreSQL $(cat /old/PG_VERSION)"
      for name in embeddings age; do
        if grep -qa "$name" /old/global/1262; then kind="$kind, database $name"; fi
      done
    elif [ -e /old/databases/system ]; then
      kind=Neo4j
    else
      exit 0
    fi
    last=$(find /old -type f -exec stat -c %Y {} + | sort -n | tail -1)
    echo "$1  $kind, $(du -sh /old | cut -f1), last written $(date -d "@$last" "+%F %R")"
  ' sh "$volume"
done
```

`embeddings` is the database of `postgres`, and `age` is the database of `age`.
The size and the time of the last write help to tell your data from a new, empty
database. To take one over, run the move with `source` set to its name. If the
wrong data appears, or if the move says that the new volume already holds data
that you do not need, delete the new volume and run the move with another
`source`: `docker compose -f docker-compose.example.yml rm -sf postgres-db`,
then `docker volume rm` with the name of the `postgres-data` volume from `docker
volume ls`.

If you need both the old and the new data, keep both volumes and start a second
PostgreSQL on the old one. It listens on port 5499, and `pg_dump` can copy from
it. Use the image of the service that wrote the volume:

```bash
docker run -d --name old-postgres -p 127.0.0.1:5499:5432 \
  -v OLD_VOLUME:/var/lib/postgresql/data IMAGE
```

The default `objects` service is MinIO. It keeps its objects on the `objects`
named volume.

Earlier versions of this file ran it as `minio`, with its objects in
`/tmp/data` inside the container and no volume. The service is now `objects`,
so a plain `up` on this file leaves the old `minio` container in place as an
orphan, with its objects. Until the move, that `up` cannot start `objects`,
because the old container still holds port 9000 (`port is already allocated`),
and the old container keeps serving its objects.

**Before the move, do not run any of these: each deletes the old container and
its objects.**

- `up --remove-orphans`, or `down --remove-orphans`. Compose suggests
  `--remove-orphans` when it sees the old container; ignore that until the move
  is done.
- `up` or `down` with `COMPOSE_REMOVE_ORPHANS=1` in the environment or in `.env`.
- `down` with the earlier version of this file.
- `docker container prune` or `docker system prune` while the old container is
  stopped. The move stops it.

A plain `up` or `down` with this file keeps the old container.

**If you already moved with an earlier version of these steps, do not run this
move. Remove the old container with `docker rm` instead.**

The move saves the old objects to a tar file, which is also the backup, and
restores them into the new volume while its MinIO is stopped. If the new volume
already holds objects, it stops and changes nothing. The old container keeps the
old objects in every case. If the move fails, run it again before any `up`.
`docker start` with the old container brings the old service back ([connect it
first](#old-containers-after-a-down) if you ran `down`).

```bash
(
  set -e
  compose() { COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml "$@"; }
  compose up --no-start objects
  new=$(compose ps -aq objects)
  project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$new")
  old=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
    --filter label=com.docker.compose.service=minio)
  [ -n "$old" ] || { echo "no old minio container in project $project" >&2; exit 1; }
  volume=$(docker inspect -f '{{range .Mounts}}{{.Name}}{{end}}' "$new")
  check='
    ! ls -A /data | grep -qvxE "[.]minio[.]sys|[.]restore" || {
      echo "the new volume already holds objects, so this run moved nothing" >&2
      [ ! -e /data/.restore ] || echo "an earlier move stopped halfway: some old objects may be missing" >&2
      exit 1; }
  '
  docker run --rm -v "$volume":/data alpine sh -c "$check"
  compose stop objects
  docker stop "$old"
  docker cp "$old":/tmp/data - > minio-data.tar
  tar -tf minio-data.tar | grep -qv '/$'
  docker run --rm -i -v "$volume":/data alpine sh -c "$check"'
    set -e
    cd /data
    rm -rf .restore
    mkdir .restore
    tar -x -C .restore --strip-components=1
    chown -R 65532:65532 .restore
    rm -rf .minio.sys
    mv .restore/.minio.sys .
    find .restore -mindepth 1 -maxdepth 1 -exec mv {} . \;
    rmdir .restore' < minio-data.tar
  compose up -d --wait --force-recreate objects
  echo "When MinIO serves the old objects, remove the old container: docker rm $old"
)
```

Once MinIO serves the old objects again, remove the old container with the
`docker rm` command that the move prints. `--remove-orphans` would also delete
the old container of any other service that is not moved yet.

**If the move says that the new volume already holds objects**, the old
container still has all the old ones. Stop it with `docker stop`, start the new
service with the first command below, and look at its buckets. If an earlier run
was interrupted at its very end, everything may be there already. If the move
also says that an earlier one stopped halfway, or if objects are missing, serve
the old objects on another port from a copy of the old container
(`docker ps -a` shows its ID), and copy what is missing with an S3 client.
Do not copy over objects that are newer in the new volume. **Do not remove the
old container until every missing object is copied and checked.**

```bash
COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml up -d --wait --force-recreate objects
docker commit OLD_CONTAINER old-minio
docker run -d --name old-minio --label com.docker.compose.project=old-copy \
  -p 127.0.0.1:9100:9000 old-minio

# copy from http://127.0.0.1:9100 to http://127.0.0.1:9000, check the copies, then:
docker rm -f old-minio
docker rmi old-minio
```

Qdrant keeps its collections on the `qdrant-data` named volume. Earlier versions
of this file ran it as `qdrant`, with its collections in `/qdrant/storage`
inside the container and no volume. The service is now `qdrant-db`, so a plain
`up` on this file leaves the old `qdrant` container in place as an orphan, with
its collections. Until the move, that `up` cannot start `qdrant-db`, because
the old container still holds port 6333 (`port is already allocated`), and the
old container keeps serving its collections.

**You must move existing collections once.**

**Before the move, do not run any of these: each deletes the old container and
its collections.**

- `up --remove-orphans`, or `down --remove-orphans`. Compose suggests
  `--remove-orphans` when it sees the old container; ignore that until the move
  is done.
- `up` or `down` with `COMPOSE_REMOVE_ORPHANS=1` in the environment or in `.env`.
- `down` with the earlier version of this file.
- `docker container prune` or `docker system prune` while the old container is
  stopped. The move stops it.

A plain `up` or `down` with this file keeps the old container.

The move saves the old collections to a tar file, which is also the backup, and
restores them into the new volume while Qdrant is stopped. If the new volume
already holds collections, it stops and changes nothing. The old container keeps
the old collections in every case. If the move fails, run it again before any
`up`. `docker start` with the old container brings the old service back
([connect it first](#old-containers-after-a-down) if you ran `down`).

```bash
(
  set -e
  compose() { COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml "$@"; }
  compose up --no-start qdrant-db
  new=$(compose ps -aq qdrant-db)
  project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$new")
  old=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
    --filter label=com.docker.compose.service=qdrant)
  [ -n "$old" ] || { echo "no old qdrant container in project $project" >&2; exit 1; }
  volume=$(docker inspect -f '{{range .Mounts}}{{.Name}}{{end}}' "$new")
  image=$(docker inspect -f '{{.Config.Image}}' "$new")
  check='
    [ -z "$(ls -A /data/collections 2>/dev/null)" ] || {
      echo "the new volume already holds collections, so this run moved nothing" >&2; exit 1; }
  '
  docker run --rm -v "$volume":/data --entrypoint sh "$image" -c "$check"
  compose stop qdrant-db
  docker stop "$old"
  docker cp "$old":/qdrant/storage - > qdrant-data.tar
  tar -tf qdrant-data.tar | grep -qv '/$'
  docker run --rm -i -v "$volume":/data --entrypoint sh "$image" -c "$check"'
    set -e
    cd /data
    rm -rf .restore
    mkdir .restore
    tar -x -C .restore --strip-components=1
    find . -mindepth 1 -maxdepth 1 ! -name .restore -exec rm -rf {} +
    find .restore -mindepth 1 -maxdepth 1 ! -name collections -exec mv {} . \;
    mv .restore/collections .
    rmdir .restore' < qdrant-data.tar
  compose up -d --wait --force-recreate qdrant-db
  echo "When Qdrant serves the old collections, remove the old container: docker rm $old"
)
```

Once Qdrant serves the old collections again, remove the old container with the
`docker rm` command that the move prints. `--remove-orphans` would also delete
the old container of any other service that is not moved yet.

Snapshots that you made yourself are not moved. The old container keeps them in
`/qdrant/snapshots`, and `docker rm` deletes them; copy them out first with
`docker cp` if you need them. Caliche makes none.

**If the move says that the new volume already holds collections**, the old
container still has all the old ones. Stop it with `docker stop`, start the new
service with the first command below, and list its collections. The move puts
all collections in place in one step, so if an earlier run was interrupted after
that step, they are all there and the move is done. Otherwise the volume was
already in use: serve the old collections on another port from a copy of the old
container (`docker ps -a` shows its ID), and copy each one as a snapshot. `KEY`
is the API key from the compose file, and the first `curl` prints the snapshot's
name.

**The upload replaces a collection with the same name.** If the new service does
not have the collection, use its old name as `NEW_NAME`. If both have it, for
example because Caliche created it again, use a name that is not taken, and then
decide which points to keep. **Do not remove the old container until every
collection is copied and checked, and you have decided about each name that both
have.**

```bash
COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml up -d --wait --force-recreate qdrant-db
docker commit OLD_CONTAINER old-qdrant
docker run -d --name old-qdrant --label com.docker.compose.project=old-copy \
  -p 127.0.0.1:6343:6333 old-qdrant

# for each collection:
curl --fail-with-body -H "api-key: $KEY" -X POST \
  http://127.0.0.1:6343/collections/NAME/snapshots
curl --fail-with-body -H "api-key: $KEY" -o NAME.snapshot \
  http://127.0.0.1:6343/collections/NAME/snapshots/SNAPSHOT
curl --fail-with-body -H "api-key: $KEY" -F snapshot=@NAME.snapshot \
  "http://127.0.0.1:6333/collections/NEW_NAME/snapshots/upload?priority=snapshot"

# both counts must be the same:
curl --fail-with-body -H "api-key: $KEY" --json '{"exact": true}' \
  http://127.0.0.1:6343/collections/NAME/points/count
curl --fail-with-body -H "api-key: $KEY" --json '{"exact": true}' \
  http://127.0.0.1:6333/collections/NEW_NAME/points/count

# when every copy is checked:
docker rm -f old-qdrant
docker rmi old-qdrant
```

Qdrant 1.21 opens collections that 1.20.4 wrote and does not rebuild their
indexes when it starts. 1.20.4 also opens collections that 1.21 created or
changed. An index that 1.21 builds later uses its new default method for
segments of 30,000 points or more. To keep the earlier method for a collection,
set `hnsw_config.indexing_algorithm` to `hnsw` on it.

**Chroma: copy your store before the first start of Chroma 1.5. There is no way
back.** Chroma 1.5 changes a store that 1.0.15 wrote when it opens it, and
1.0.15 does not start on the changed store. The move below makes that copy
first, as `chroma-data.tar`. If you keep the store on a volume of your own, copy
it while Chroma is stopped. The vectors stay as they are, so nothing is embedded
again.

Chroma keeps its collections on the `chroma-data` named volume. Earlier versions
of this file ran it as `chroma`, with its collections in `/data` inside the
container and no volume. The service is now `chroma-db`, so a plain `up` on this
file leaves the old `chroma` container in place as an orphan, with its
collections. Until the move, that `up` cannot start `chroma-db`, because the old
container still holds port 8000 (`port is already allocated`), and the old
container keeps serving its collections.

**You must move existing collections once.**

**Before the move, do not run any of these: each deletes the old container and
its collections.**

- `up --remove-orphans`, or `down --remove-orphans`. Compose suggests
  `--remove-orphans` when it sees the old container; ignore that until the move
  is done.
- `up` or `down` with `COMPOSE_REMOVE_ORPHANS=1` in the environment or in
  `.env`.
- `down` with the earlier version of this file.
- `docker container prune` or `docker system prune` while the old container is
  stopped. The move stops it.

A plain `up` or `down` with this file keeps the old container.

The move saves the old store to `chroma-data.tar`, which is also the backup, and
puts it on the new volume while Chroma is stopped. If the new volume already
holds a store, it stops and changes nothing. The old container keeps the old
collections in every case. If the move fails, run it again before any `up`.
`docker start` with the old container brings the old service back ([connect it
first](#old-containers-after-a-down) if you ran `down`).

```bash
(
  set -e
  compose() { COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml "$@"; }
  compose up --no-start chroma-db
  new=$(compose ps -aq chroma-db)
  project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$new")
  old=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
    --filter label=com.docker.compose.service=chroma)
  [ -n "$old" ] || { echo "no old chroma container in project $project" >&2; exit 1; }
  volume=$(docker inspect -f '{{range .Mounts}}{{.Name}}{{end}}' "$new")
  image=$(docker inspect -f '{{.Config.Image}}' "$new")
  check='
    [ ! -e /data/chroma.sqlite3 ] || {
      echo "the new volume already holds a store, so this run moved nothing" >&2; exit 1; }
  '
  docker run --rm -v "$volume":/data --entrypoint sh "$image" -c "$check"
  compose stop chroma-db
  docker stop "$old"
  docker cp "$old":/data - > chroma-data.tar
  tar -tf chroma-data.tar | grep -qxF data/chroma.sqlite3
  docker run --rm -i -v "$volume":/data --entrypoint sh "$image" -c "$check"'
    set -e
    cd /data
    rm -rf .restore
    mkdir .restore
    tar -x -C .restore --strip-components=1
    find . -mindepth 1 -maxdepth 1 ! -name .restore -exec rm -rf {} +
    find .restore -mindepth 1 -maxdepth 1 ! -name chroma.sqlite3 -exec mv {} . \;
    mv .restore/chroma.sqlite3 .
    rmdir .restore' < chroma-data.tar
  compose up -d --wait --force-recreate chroma-db
  echo "When Chroma serves the old collections, remove the old container: docker rm $old"
)
```

Once Chroma serves the old collections again, remove the old container with the
`docker rm` command that the move prints. `--remove-orphans` would also delete
the old container of any other service that is not moved yet.

**If the move says that the new volume already holds a store**, an earlier run
may have finished, or the new Chroma was already in use. The old container still
has all the old collections. Start the new Chroma and list its collections
(`docker ps -a` shows the ID of the old container):

```bash
docker stop OLD_CONTAINER
COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml up -d --wait --force-recreate chroma-db
curl --fail-with-body http://127.0.0.1:8000/api/v2/tenants/default_tenant/databases/default_database/collections
```

If the old collections are there, the move is done. If the list is empty (`[]`),
delete the new, empty volume and run the move again: `docker compose -f
docker-compose.example.yml rm -sf chroma-db`, then `docker volume rm` with the
name of the `chroma-data` volume from `docker volume ls`. Otherwise both hold
collections: keep both, and ingest the documents that are missing in the new one
again. **Do not remove the old container until you have everything you need from
it.**

Weaviate keeps its objects on the `weaviate-data` named volume. Earlier versions
of this file ran it as `weaviate`, with its objects in `/var/lib/weaviate`
inside the container and no volume. The service is now `weaviate-db`, so a plain
`up` on this file leaves the old `weaviate` container in place as an orphan,
with its objects. Until the move, that `up` cannot start `weaviate-db`, because
the old container still holds port 8081 (`port is already allocated`), and the
old container keeps serving its objects.

**You must move existing objects once.**

**Before the move, do not run any of these: each deletes the old container and
its objects.**

- `up --remove-orphans`, or `down --remove-orphans`. Compose suggests
  `--remove-orphans` when it sees the old container; ignore that until the move
  is done.
- `up` or `down` with `COMPOSE_REMOVE_ORPHANS=1` in the environment or in
  `.env`.
- `down` with the earlier version of this file.
- `docker container prune` or `docker system prune` while the old container is
  stopped. The move stops it.

A plain `up` or `down` with this file keeps the old container.

The move saves the old data to `weaviate-data.tar`, which is also the backup,
and puts it on the new volume while Weaviate is stopped. If the new volume
already holds data, it stops and changes nothing. The old container keeps the
old objects in every case. If the move fails, run it again before any `up`.
If you started `weaviate-db` after a failed move, copy the objects that it
stored since before you run the move again: the move deletes them.
`docker start` with the old container brings the old service back ([connect it
first](#old-containers-after-a-down) if you ran `down`).

```bash
(
  set -e
  compose() { COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml "$@"; }
  compose up --no-start weaviate-db
  new=$(compose ps -aq weaviate-db)
  project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$new")
  old=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
    --filter label=com.docker.compose.service=weaviate)
  [ -n "$old" ] || { echo "no old weaviate container in project $project" >&2; exit 1; }
  volume=$(docker inspect -f '{{range .Mounts}}{{.Name}}{{end}}' "$new")
  image=$(docker inspect -f '{{.Config.Image}}' "$new")
  check='
    [ -e /data/.moving ] || [ -z "$(ls -A /data)" ] || {
      echo "the new volume already holds data, so this run moved nothing" >&2; exit 1; }
  '
  docker run --rm -v "$volume":/data --entrypoint sh "$image" -c "$check"
  compose stop weaviate-db
  docker stop "$old"
  docker cp "$old":/var/lib/weaviate - > weaviate-data.tar
  tar -tf weaviate-data.tar | grep -qv '/$'
  docker run --rm -i -v "$volume":/data --entrypoint sh "$image" -c "$check"'
    set -e
    cd /data
    touch .moving
    find . -mindepth 1 -maxdepth 1 ! -name .moving -exec rm -rf {} +
    tar -x --strip-components=1
    rm .moving' < weaviate-data.tar
  compose up -d --wait --force-recreate weaviate-db
  echo "When Weaviate serves the old objects, remove the old container: docker rm $old"
)
```

Once Weaviate serves the old objects again, remove the old container with the
`docker rm` command that the move prints. `--remove-orphans` would also delete
the old container of any other service that is not moved yet.

**If the move says that the new volume already holds data**, an earlier run may
have finished, or the new Weaviate was already in use. The old container still
has all the old objects. Start the new Weaviate and list its classes (`docker ps
-a` shows the ID of the old container):

```bash
docker stop OLD_CONTAINER
COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml up -d --wait --force-recreate weaviate-db
curl --fail-with-body http://127.0.0.1:8081/v1/schema
```

If the old classes are there, the move is done. If the list is empty
(`{"classes":[]}`), delete the new, empty volume and run the move again: `docker
compose -f docker-compose.example.yml rm -sf weaviate-db`, then `docker volume
rm` with the name of the `weaviate-data` volume from `docker volume ls`.
Otherwise both hold objects: keep both, and ingest the documents that are
missing in the new one again. **Do not remove the old container until you have
everything you need from it.**

Milvus keeps its data on three named volumes: `milvus-etcd` (metadata),
`milvus-objects` (segment objects), and `milvus-data`. Back up all three
together.

Earlier versions of this file ran Milvus's MinIO as `milvus-minio`, with its
objects in `/tmp/data` inside the container and no volume. The service is now
`milvus-objects`, so a plain `up` on this file leaves the old `milvus-minio`
container in place as an orphan, with its objects, and starts Milvus against
the new, empty `milvus-objects` volume. Milvus cannot load its collections until
the objects are moved.

**Before the move, do not run any of these: each deletes the old container and
its objects.**

- `up --remove-orphans`, or `down --remove-orphans`. Compose suggests
  `--remove-orphans` when it sees the old container; ignore that until the move
  is done.
- `up` or `down` with `COMPOSE_REMOVE_ORPHANS=1` in the environment or in `.env`.
- `down` with the earlier version of this file.
- `docker container prune` or `docker system prune` while the old container is
  stopped. The move stops it.

A plain `up` or `down` with this file keeps the old container.

**If you already moved with an earlier version of these steps, do not run this
move. Remove the old container with `docker rm` instead.**

The move saves the old objects to a tar file, which is also the backup, and
restores them into the new volume while its MinIO is stopped. A plain `up` may
already have used that volume, so the move adds only files that are missing and
replaces none. If the move fails, run it again before any `up`. `docker start`
with the old container brings the old service back ([connect it
first](#old-containers-after-a-down) if you ran `down`).

```bash
(
  set -e
  compose() { COMPOSE_REMOVE_ORPHANS=0 docker compose -f docker-compose.example.yml --profile milvus "$@"; }
  compose up --no-start milvus-objects
  new=$(compose ps -aq milvus-objects)
  project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$new")
  old=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
    --filter label=com.docker.compose.service=milvus-minio)
  [ -n "$old" ] || { echo "no old milvus-minio container in project $project" >&2; exit 1; }
  volume=$(docker inspect -f '{{range .Mounts}}{{.Name}}{{end}}' "$new")
  check='
    [ ! -e /data/.moved ] || {
      echo "the new volume already has the old objects" >&2; exit 1; }
  '
  docker run --rm -v "$volume":/data alpine sh -c "$check"
  compose stop milvus milvus-objects
  docker stop "$old"
  docker cp "$old":/tmp/data - > milvus-minio-data.tar
  tar -tf milvus-minio-data.tar | grep -qv '/$'
  docker run --rm -i -v "$volume":/data alpine sh -c "$check"'
    set -e
    cd /data
    rm -rf .restore
    mkdir .restore
    tar -x -C .restore --strip-components=1
    cd .restore
    find . -type d -exec mkdir -p /data/{} \;
    find . -type f | while IFS= read -r file; do
      [ -e "/data/$file" ] || mv "$file" "/data/$file" || exit 1
    done
    cd /data
    rm -rf .restore
    chown -R 65532:65532 .
    touch .moved' < milvus-minio-data.tar
  compose up -d --wait milvus
  echo "When Milvus reads its collections, remove the old container: docker rm $old"
)
```

Once Milvus reads its collections again, remove the old container with the
`docker rm` command that the move prints, not with `--remove-orphans`.

If the old stack's Milvus data was written by an older 2.5 release (the earlier
pin was `v2.5.10`), the 2.6 step below applies as well. Run the move before any
plain `up`, with its `compose up -d --wait milvus` line replaced by this
`v2.5.27` start, and then start the pinned image:

```bash
  printf 'services:\n  milvus:\n    image: milvusdb/milvus:v2.5.27\n' | compose -f - up -d --wait milvus
```

```bash
docker compose -f docker-compose.example.yml --profile milvus up -d --wait milvus
```

If a plain `up` has already started `v2.6.28` on that data, do not run the
`v2.5.27` step: run the move unchanged.

Milvus supports moving to 2.6 only from 2.5.16 or later. If the volumes hold
data from an older 2.5 release (the earlier pin was `v2.5.10`), back them up,
then run `v2.5.27` on them once and wait until Milvus is healthy, before the
first start of the pinned image:

```bash
printf 'services:\n  milvus:\n    image: milvusdb/milvus:v2.5.27\n' | docker compose -f docker-compose.example.yml -f - --profile milvus up -d --wait milvus
docker compose -f docker-compose.example.yml --profile milvus up -d --wait milvus
```

`MQ_TYPE: rocksmq` keeps the message queue that 2.5 standalone uses, because
Milvus does not support changing it during an upgrade.

Starting `v2.6.28` first is a one-way step: afterwards `v2.5.27` can no longer
load the data. If `v2.6.28` has already run on older data, do not run the
`v2.5.27` step: keep `v2.6.28`, or restore the backup and take the step above.

`scripts/check-default-deps.sh` reads this crate's dependency tree with
`--no-default-features` and with the default features, prints each dependency
count, and fails if a remote backend, ONNX/model, or HTTP crate appears.
`./caliche rust clippy` runs it. Inside the Caliche workspace the crate is
gated with:

```bash
./caliche rust clippy
./caliche rust test
./caliche rust complexity --gate
```

`./caliche rust complexity --gate` scans `dripstone/src` in that workspace. It does
not run from this repository alone.

Audit McCabe complexity locally if needed:

```bash
uvx lizard src -l rust -C 20 -L 150 -a 8 -w -s cyclomatic_complexity -x '*/tests/*'
```

Build API docs:

```bash
cargo doc --features backends-all --no-deps --open
```

### Old containers after a `down`

`down` deletes the network of the project. After it, `docker start` with an old
container fails with `network ... not found`. The data is still in the
container. These commands make the network again and start the old container in
place of the new service. Set `old` to the ID of the old container, from `docker
ps -a`, and `service` to the new service, for example `qdrant-db`:

```bash
old=
service=
docker compose -f docker-compose.example.yml up --no-start "$service"
docker compose -f docker-compose.example.yml stop "$service"
for network in $(docker inspect -f '{{range $name, $_ := .NetworkSettings.Networks}}{{$name}} {{end}}' "$old"); do
  docker network connect "$network" "$old"
done
docker start "$old"
```

## Security

Report vulnerabilities privately. See [SECURITY.md](SECURITY.md).

## License

Licensed under either of [Apache-2.0](../LICENSE-APACHE) or [MIT](../LICENSE-MIT), at your option.
