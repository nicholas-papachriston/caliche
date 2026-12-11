/// Compute cosine similarity between two f32 slices.
///
/// Returns `0.0` when either vector has zero norm, dimensions do not match,
/// or dripstone rejects the input.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(feature = "vector-memory")]
    {
        dripstone::simd::cosine_similarity(a, b).unwrap_or(0.0)
    }

    #[cfg(not(feature = "vector-memory"))]
    {
        cosine_similarity_scalar(a, b)
    }
}

#[cfg(not(feature = "vector-memory"))]
fn cosine_similarity_scalar(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot = x.mul_add(y, dot);
        norm_a = x.mul_add(x, norm_a);
        norm_b = y.mul_add(y, norm_b);
    }

    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0)
    }
}

/// Convert a computed float (a token count, a size, a delay) to a `usize`.
///
/// The value is rounded toward zero. NaN and negative values give 0, and
/// values past `usize::MAX` give `usize::MAX`.
#[expect(
    clippy::cast_sign_loss,
    reason = "a float-to-integer `as` saturates, so NaN and negatives give 0: the clamp every count wants"
)]
pub(crate) fn float_to_usize(value: f64) -> usize {
    value as usize
}

/// Convert a computed float to a `u64`, as [`float_to_usize`] does.
#[expect(
    clippy::cast_sign_loss,
    reason = "a float-to-integer `as` saturates, so NaN and negatives give 0: the clamp every count wants"
)]
pub(crate) fn float_to_u64(value: f64) -> u64 {
    value as u64
}

#[cfg(test)]
mod count_tests {
    use super::{float_to_u64, float_to_usize};

    #[test]
    fn a_float_count_rounds_toward_zero() {
        assert_eq!(float_to_usize(2.9), 2);
        assert_eq!(float_to_u64(2.9), 2);
    }

    #[test]
    fn a_negative_or_nan_count_is_zero() {
        assert_eq!(float_to_usize(-3.5), 0);
        assert_eq!(float_to_usize(f64::NAN), 0);
        assert_eq!(float_to_u64(-3.5), 0);
        assert_eq!(float_to_u64(f64::NAN), 0);
    }

    #[test]
    fn a_count_past_the_maximum_saturates() {
        assert_eq!(float_to_usize(1e30), usize::MAX);
        assert_eq!(float_to_u64(f64::INFINITY), u64::MAX);
    }
}
