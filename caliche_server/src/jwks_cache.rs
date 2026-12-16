//! Shared JWKS fetch/cache for JWT and Bot Framework verification.
//!
//! Re-exports the core implementation from `caliche::security` so API
//! middleware and webhook verification stay on one code path.

pub use caliche::security::JwksCache;
