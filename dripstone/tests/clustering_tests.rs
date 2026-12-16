//! `dripstone::kmeans` through the public API, on small fixed inputs.

#![expect(
    clippy::expect_used,
    reason = "integration tests use expect for concise failure messages"
)]

use dripstone::embedding::SimilarityMetric;
use dripstone::errors::DripstoneError;
use dripstone::{KMeansConfig, KMeansResult, kmeans};

const SEED: u64 = 7;

/// Two pairs of points far apart on the x axis.
fn two_pairs() -> Vec<Vec<f32>> {
    vec![
        vec![0.0, 0.0],
        vec![0.0, 1.0],
        vec![10.0, 0.0],
        vec![10.0, 1.0],
    ]
}

fn run(vectors: &[Vec<f32>], config: KMeansConfig) -> KMeansResult {
    kmeans(vectors, config).expect("kmeans")
}

fn parts(result: &KMeansResult) -> (Vec<Vec<f32>>, Vec<usize>, usize, bool) {
    (
        result.centroids.clone(),
        result.assignments.clone(),
        result.iterations,
        result.converged,
    )
}

#[test]
fn distance_metrics_find_the_two_pairs() {
    for metric in [
        SimilarityMetric::Euclidean,
        SimilarityMetric::Manhattan,
        SimilarityMetric::Chebyshev,
    ] {
        let result = run(&two_pairs(), KMeansConfig::new(2, metric).with_seed(SEED));
        assert_eq!(
            parts(&result),
            (
                vec![vec![0.0, 0.5], vec![10.0, 0.5]],
                vec![0, 0, 1, 1],
                2,
                true
            ),
            "{metric:?}"
        );
    }
}

#[test]
fn cosine_centroids_are_unit_means_of_each_direction() {
    let vectors = vec![
        vec![1.0, 0.0],
        vec![2.0, 0.0],
        vec![0.0, 1.0],
        vec![0.0, 3.0],
    ];
    let result = run(
        &vectors,
        KMeansConfig::new(2, SimilarityMetric::Cosine).with_seed(SEED),
    );
    assert_eq!(
        parts(&result),
        (
            vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            vec![0, 0, 1, 1],
            1,
            true
        )
    );
}

#[test]
fn dot_centroids_keep_the_raw_mean() {
    let vectors = vec![
        vec![1.0, 0.0],
        vec![2.0, 0.0],
        vec![0.0, 1.0],
        vec![0.0, 2.0],
    ];
    let result = run(
        &vectors,
        KMeansConfig::new(2, SimilarityMetric::Dot).with_seed(SEED),
    );
    assert_eq!(
        parts(&result),
        (
            vec![vec![0.0, 1.5], vec![1.5, 0.0]],
            vec![1, 1, 0, 0],
            1,
            true
        )
    );
}

#[test]
fn k_above_the_vector_count_gives_one_cluster_per_vector() {
    let vectors = vec![vec![0.0, 0.0], vec![4.0, 0.0]];
    let result = run(
        &vectors,
        KMeansConfig::new(5, SimilarityMetric::Euclidean).with_seed(SEED),
    );
    assert_eq!(
        parts(&result),
        (vec![vec![0.0, 0.0], vec![4.0, 0.0]], vec![0, 1], 1, true)
    );
}

#[test]
fn empty_input_gives_empty_clusters() {
    let result = run(&[], KMeansConfig::new(3, SimilarityMetric::Cosine));
    assert_eq!(parts(&result), (Vec::<Vec<f32>>::new(), vec![], 0, true));
}

#[test]
fn an_empty_cluster_keeps_its_seed_centroid() {
    // Every vector ties with both seeds and goes to cluster 0, so cluster 1
    // receives nothing and keeps the vector it was seeded with.
    let vectors = vec![vec![1.0, 1.0], vec![1.0, 1.0], vec![1.0, 1.0]];
    let result = run(
        &vectors,
        KMeansConfig::new(2, SimilarityMetric::Euclidean).with_seed(SEED),
    );
    assert_eq!(
        parts(&result),
        (vec![vec![1.0, 1.0], vec![1.0, 1.0]], vec![0, 0, 0], 1, true)
    );
}

#[test]
fn no_passes_return_the_seeds() {
    let result = run(
        &two_pairs(),
        KMeansConfig::new(2, SimilarityMetric::Euclidean)
            .with_seed(SEED)
            .with_max_iterations(0),
    );
    assert_eq!(
        parts(&result),
        (
            vec![vec![0.0, 0.0], vec![10.0, 1.0]],
            vec![0, 0, 0, 0],
            0,
            false
        )
    );
}

#[test]
fn the_seed_draws_as_the_seeded_global_generator_does() {
    let vectors: Vec<Vec<f32>> = (0..40_u8)
        .map(|i| vec![f32::from(i % 7), f32::from(i / 7)])
        .collect();
    let config = KMeansConfig::new(4, SimilarityMetric::Euclidean).with_max_iterations(0);

    let seeded = run(&vectors, config.with_seed(SEED));
    assert_eq!(seeded, run(&vectors, config.with_seed(SEED)));

    fastrand::seed(SEED);
    assert_eq!(run(&vectors, config), seeded);
}

#[test]
fn k_zero_is_a_configuration_error() {
    let err = kmeans(
        &two_pairs(),
        KMeansConfig::new(0, SimilarityMetric::Euclidean),
    )
    .expect_err("k = 0");
    assert!(
        matches!(&err, DripstoneError::Misconfiguration(message) if message == "k-means needs at least one cluster"),
        "{err:?}"
    );
}

#[test]
fn vectors_of_different_lengths_are_rejected() {
    let vectors = vec![vec![0.0, 0.0], vec![1.0, 1.0, 1.0]];
    let err = kmeans(&vectors, KMeansConfig::new(2, SimilarityMetric::Euclidean))
        .expect_err("ragged input");
    assert!(
        matches!(
            err,
            DripstoneError::InvalidVectorLength {
                expected: 2,
                actual: 3
            }
        ),
        "{err:?}"
    );
}
