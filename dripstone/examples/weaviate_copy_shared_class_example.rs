//! Copy the chunks of namespaces that share one Weaviate class to a class each.
//!
//! See "Weaviate classes" in the README. Run with:
//!   cargo run -p dripstone --features weaviate-backend \
//!     --example weaviate_copy_shared_class_example -- PREFIX DIMENSION NAMESPACE...
//!
//! Environment:
//!   WEAVIATE_URL     - default http://127.0.0.1:8080
//!   WEAVIATE_API_KEY - optional

macro_rules! outputln {
    ($($arg:tt)*) => {{
        let mut output = std::io::stdout().lock();
        let _ = std::io::Write::write_fmt(&mut output, format_args!($($arg)*));
        let _ = std::io::Write::write_all(&mut output, b"\n");
    }};
}

use dripstone::DripstoneError;
use dripstone::backend::weaviate::{WeaviateBackend, WeaviateBackendOptions};

#[tokio::main]
async fn main() -> Result<(), DripstoneError> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [prefix, dimension, namespaces @ ..] = arguments.as_slice() else {
        return Err(DripstoneError::configuration(
            "usage: PREFIX DIMENSION NAMESPACE...",
        ));
    };
    let dimension = dimension
        .parse()
        .map_err(|_| DripstoneError::configuration("DIMENSION is not a number"))?;
    let url = std::env::var("WEAVIATE_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".to_string());
    let mut options = WeaviateBackendOptions::new(url, dimension);
    options.class_prefix = Some(prefix.clone());
    options.api_key = std::env::var("WEAVIATE_API_KEY").ok();

    let backend = WeaviateBackend::with_options(options).await?;
    let namespaces: Vec<&str> = namespaces.iter().map(String::as_str).collect();
    for copied in backend.copy_shared_class(&namespaces).await? {
        outputln!(
            "{}: all {} chunks are in {}",
            copied.namespace,
            copied.chunks,
            copied.class
        );
    }
    outputln!("The shared class is unchanged. Delete it when you have checked the copies.");
    Ok(())
}
