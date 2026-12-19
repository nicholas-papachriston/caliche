//! Caliche Cross-Platform Application
//!
//! A Dioxus-based UI for Caliche supporting Desktop, Web, and Mobile.

use dioxus::prelude::*;

mod api;
mod app;
mod catalog_select;
mod commands;
mod components;
mod context;
mod harness;
mod hooks;
mod state;
mod styles;

use app::App;
use styles::base_styles;

fn main() {
    // Platform-specific initialization
    init_tracing();

    // Launch the application
    tracing::info!("Launching Dioxus app...");
    dioxus::launch(AppWithStyles);
}

/// Initialize tracing based on platform
fn init_tracing() {
    #[cfg(target_arch = "wasm32")]
    {
        // Web initialization - set panic hook first
        console_error_panic_hook::set_once();

        // Log INFO and above to the browser console. wasm32 has no system
        // clock, so the lines carry no timestamp.
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .without_time()
            .with_ansi(false)
            .with_writer(console_writer::ConsoleWriter)
            .init();

        tracing::info!("Starting Caliche (Web)");
    }

    #[cfg(all(not(target_arch = "wasm32"), feature = "tracing-subscriber"))]
    {
        // Desktop/Mobile initialization with tracing_subscriber
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .init();

        #[cfg(feature = "desktop")]
        tracing::info!("Starting Caliche (Desktop)");

        #[cfg(feature = "mobile")]
        tracing::info!("Starting Caliche (Mobile)");
    }

    #[cfg(all(not(target_arch = "wasm32"), not(feature = "tracing-subscriber")))]
    {
        // Fallback - no tracing setup
        // Tracing macros will be no-ops
    }
}

/// A `tracing_subscriber` writer that sends each formatted line to
/// `console.log`.
#[cfg(target_arch = "wasm32")]
mod console_writer {
    use std::io;
    use tracing_subscriber::fmt::MakeWriter;

    /// Makes one [`ConsoleLine`] per event.
    pub struct ConsoleWriter;

    impl<'a> MakeWriter<'a> for ConsoleWriter {
        type Writer = ConsoleLine;

        fn make_writer(&'a self) -> Self::Writer {
            ConsoleLine(Vec::new())
        }
    }

    /// Buffers one event and logs it when dropped.
    pub struct ConsoleLine(Vec<u8>);

    impl io::Write for ConsoleLine {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Drop for ConsoleLine {
        fn drop(&mut self) {
            let line = String::from_utf8_lossy(&self.0);
            let line = line.trim_end();
            if !line.is_empty() {
                web_sys::console::log_1(&line.into());
            }
        }
    }
}

/// Wrapper component that includes styles
#[component]
fn AppWithStyles() -> Element {
    rsx! {
        // Inject base styles
        style { "{base_styles()}" }

        // Main app
        App {}
    }
}
