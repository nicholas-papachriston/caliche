//! K-means clustering over dense vectors.
//!
//! [`kmeans`] is the one entry point. It seeds with K-means++ under the
//! configured [`SimilarityMetric`], then alternates assignment and centroid
//! updates until the centroids move less than the convergence threshold or
//! the iteration limit is reached.
//!
//! - The first centroid is the first input vector. Each further centroid is
//!   drawn with probability proportional to its squared distance to the
//!   nearest chosen centroid.
//! - `k` larger than the number of vectors is reduced to that number.
//! - A cluster that receives no vectors keeps its previous centroid.
//! - Only [`SimilarityMetric::Cosine`] centroids are re-normalized to unit
//!   length; the other metrics keep the raw mean.

use crate::embedding::SimilarityMetric;
use crate::errors::DripstoneError;
use crate::utils::numeric::usize_to_f32;

/// Settings for [`kmeans`].
///
/// Build it with [`KMeansConfig::new`] and the `with_*` methods. New settings
/// may be added later with defaults that keep current results.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct KMeansConfig {
    /// Number of clusters. Reduced to the number of vectors when larger.
    pub k: usize,
    /// Metric used for seeding, assignment and convergence.
    pub metric: SimilarityMetric,
    /// Maximum number of assign-and-update passes.
    pub max_iterations: usize,
    /// The run stops once every centroid moved less than this, measured
    /// under `metric`.
    pub convergence_threshold: f32,
    /// Seed for the K-means++ draws. `None` draws from the thread's global
    /// `fastrand` generator.
    pub seed: Option<u64>,
}

impl KMeansConfig {
    /// `k` clusters under `metric`, with at most 100 passes, a convergence
    /// threshold of 0.001 and draws from the global generator.
    #[must_use]
    pub const fn new(k: usize, metric: SimilarityMetric) -> Self {
        Self {
            k,
            metric,
            max_iterations: 100,
            convergence_threshold: 0.001,
            seed: None,
        }
    }

    /// Sets the maximum number of passes.
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Sets the convergence threshold.
    #[must_use]
    pub const fn with_convergence_threshold(mut self, convergence_threshold: f32) -> Self {
        self.convergence_threshold = convergence_threshold;
        self
    }

    /// Makes the K-means++ draws reproducible from `seed`.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
}

/// The outcome of [`kmeans`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct KMeansResult {
    /// One centroid per cluster.
    pub centroids: Vec<Vec<f32>>,
    /// The cluster index of each input vector, in input order.
    pub assignments: Vec<usize>,
    /// Assign-and-update passes that ran.
    pub iterations: usize,
    /// Whether the centroids moved less than the threshold before the
    /// iteration limit.
    pub converged: bool,
}

/// Clusters `vectors` into at most `config.k` groups.
///
/// Empty input gives empty centroids and assignments.
///
/// # Errors
///
/// Returns [`DripstoneError::InvalidVectorLength`] when the vectors do not
/// all have the length of the first one, a configuration error when `k` is
/// zero for non-empty input, and any error from preparing a vector under
/// `metric`.
pub fn kmeans(vectors: &[Vec<f32>], config: KMeansConfig) -> Result<KMeansResult, DripstoneError> {
    let Some(first) = vectors.first() else {
        return Ok(KMeansResult {
            centroids: Vec::new(),
            assignments: Vec::new(),
            iterations: 0,
            converged: true,
        });
    };
    if config.k == 0 {
        return Err(DripstoneError::configuration(
            "k-means needs at least one cluster",
        ));
    }
    let dimension = first.len();
    if let Some(other) = vectors.iter().find(|vector| vector.len() != dimension) {
        return Err(DripstoneError::InvalidVectorLength {
            expected: dimension,
            actual: other.len(),
        });
    }

    let metric = config.metric;
    let k = config.k.min(vectors.len());
    let mut draws = Draws::new(config.seed);
    let mut centroids = initial_centroids(vectors, k, metric, &mut draws)?;
    let mut assignments = vec![0; vectors.len()];

    for pass in 0..config.max_iterations {
        let new_assignments = assign(vectors, &centroids, metric)?;
        let new_centroids = update(vectors, &new_assignments, k, dimension, metric, &centroids);

        if converged(
            &centroids,
            &new_centroids,
            metric,
            config.convergence_threshold,
        ) {
            return Ok(KMeansResult {
                centroids: new_centroids,
                assignments: new_assignments,
                iterations: pass + 1,
                converged: true,
            });
        }

        centroids = new_centroids;
        assignments = new_assignments;
    }

    Ok(KMeansResult {
        centroids,
        assignments,
        iterations: config.max_iterations,
        converged: false,
    })
}

/// Converts a raw score from a prepared scorer into a non-negative,
/// monotonic distance (lower is closer).
#[inline]
pub(crate) fn score_to_distance(metric: SimilarityMetric, score: f32) -> f32 {
    match metric {
        SimilarityMetric::Cosine => (1.0 - score).max(0.0),
        SimilarityMetric::Dot => -score,
        SimilarityMetric::Euclidean | SimilarityMetric::Manhattan | SimilarityMetric::Chebyshev => {
            score
        }
    }
}

/// Where the K-means++ draws come from.
enum Draws {
    Global,
    Seeded(fastrand::Rng),
}

impl Draws {
    fn new(seed: Option<u64>) -> Self {
        seed.map_or(Self::Global, |seed| {
            Self::Seeded(fastrand::Rng::with_seed(seed))
        })
    }

    fn f32(&mut self) -> f32 {
        match self {
            Self::Global => fastrand::f32(),
            Self::Seeded(rng) => rng.f32(),
        }
    }
}

/// K-means++ seeding: the first vector, then draws weighted by squared
/// distance to the nearest chosen centroid.
fn initial_centroids(
    vectors: &[Vec<f32>],
    k: usize,
    metric: SimilarityMetric,
    draws: &mut Draws,
) -> Result<Vec<Vec<f32>>, DripstoneError> {
    let mut centroids = Vec::with_capacity(k);
    centroids.push(vectors[0].clone());

    for _ in 1..k {
        let mut distances = Vec::with_capacity(vectors.len());
        for vector in vectors {
            let prepared = metric.prepare(vector)?;
            let mut min_distance = f32::INFINITY;
            for centroid in &centroids {
                let raw = prepared.score_dense(centroid).unwrap_or(f32::INFINITY);
                let d = score_to_distance(metric, raw);
                min_distance = min_distance.min(d * d);
            }
            distances.push(min_distance.max(0.0));
        }

        let sum: f32 = distances.iter().sum();
        if sum > 0.0 {
            for d in &mut distances {
                *d /= sum;
            }
        }

        let mut cumsum = 0.0;
        let random = draws.f32();
        let mut chosen = None;
        for (i, &prob) in distances.iter().enumerate() {
            cumsum += prob;
            if random <= cumsum {
                chosen = Some(i);
                break;
            }
        }
        let chosen = chosen.unwrap_or(vectors.len() - 1);
        centroids.push(vectors[chosen].clone());
    }

    Ok(centroids)
}

/// The nearest centroid of each vector; ties go to the lower index.
fn assign(
    vectors: &[Vec<f32>],
    centroids: &[Vec<f32>],
    metric: SimilarityMetric,
) -> Result<Vec<usize>, DripstoneError> {
    let mut assignments = Vec::with_capacity(vectors.len());
    for vector in vectors {
        let prepared = metric.prepare(vector)?;
        let mut best_idx = 0;
        let mut best_dist = f32::INFINITY;
        for (idx, centroid) in centroids.iter().enumerate() {
            let raw = prepared.score_dense(centroid).unwrap_or(f32::INFINITY);
            let dist = score_to_distance(metric, raw);
            if dist
                .partial_cmp(&best_dist)
                .unwrap_or(std::cmp::Ordering::Greater)
                .is_lt()
            {
                best_dist = dist;
                best_idx = idx;
            }
        }
        assignments.push(best_idx);
    }
    Ok(assignments)
}

/// The mean of each cluster. An empty cluster keeps its previous centroid.
fn update(
    vectors: &[Vec<f32>],
    assignments: &[usize],
    k: usize,
    dimension: usize,
    metric: SimilarityMetric,
    previous: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    let mut centroids = vec![vec![0.0; dimension]; k];
    let mut counts = vec![0_usize; k];

    for (vector, &cluster) in vectors.iter().zip(assignments) {
        for (sum, &value) in centroids[cluster].iter_mut().zip(vector) {
            *sum += value;
        }
        counts[cluster] += 1;
    }

    for (cluster, (centroid, &count)) in centroids.iter_mut().zip(&counts).enumerate() {
        if count == 0 {
            if let Some(kept) = previous.get(cluster) {
                centroid.clone_from(kept);
            }
            continue;
        }
        for value in centroid.iter_mut() {
            *value /= usize_to_f32(count);
        }
        if matches!(metric, SimilarityMetric::Cosine) {
            let norm = centroid
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            if norm > 0.0 {
                for value in centroid.iter_mut() {
                    *value /= norm;
                }
            }
        }
    }

    centroids
}

/// Whether every centroid moved less than `threshold` under `metric`.
fn converged(old: &[Vec<f32>], new: &[Vec<f32>], metric: SimilarityMetric, threshold: f32) -> bool {
    old.iter().zip(new).all(|(old, new)| {
        let Ok(prepared) = metric.prepare(old) else {
            return false;
        };
        let raw = prepared.score_dense(new).unwrap_or(f32::INFINITY);
        let dist = match metric {
            SimilarityMetric::Cosine => 1.0 - raw,
            SimilarityMetric::Dot => -raw,
            SimilarityMetric::Euclidean
            | SimilarityMetric::Manhattan
            | SimilarityMetric::Chebyshev => raw,
        };
        dist < threshold
    })
}
