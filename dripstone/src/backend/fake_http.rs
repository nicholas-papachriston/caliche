//! A local HTTP/1.1 server for unit tests of the HTTP backends.
//!
//! Each request is answered with the JSON value that the test's `answer`
//! function returns for its method, path and body, with status 200; a
//! `null` answer is a 404 with an empty JSON object, and [`FORBIDDEN`] is a
//! 403. The server runs on
//! `127.0.0.1` with a thread per connection and keeps connections alive, as
//! the backends' clients expect.

use crate::errors::DripstoneError;
use serde_json::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

/// The answer that makes a request fail with status 403.
pub(crate) const FORBIDDEN: Value = Value::Bool(false);

/// The text of that failure. It names a missing thing, as a refusal can.
const REFUSAL: &str = r#"{"status":{"error":"Not found: 404, the index doesn't exist"}}"#;

/// The function that answers one request: `(method, path, body) -> JSON`.
pub(crate) type Answer = dyn Fn(&str, &str, &str) -> Value + Send + Sync;

/// Start a server and return its base URL, such as `http://127.0.0.1:50123`.
///
/// # Errors
///
/// Returns a storage error when the listener cannot bind.
pub(crate) fn start(answer: Arc<Answer>) -> Result<String, DripstoneError> {
    let io = |error: std::io::Error| DripstoneError::storage(error.to_string());
    let listener = TcpListener::bind("127.0.0.1:0").map_err(io)?;
    let base_url = format!("http://{}", listener.local_addr().map_err(io)?);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let answer = Arc::clone(&answer);
            std::thread::spawn(move || serve(&*answer, stream));
        }
    });
    Ok(base_url)
}

/// One request the server received; `body` is `null` when it is not JSON.
#[derive(Clone, Debug)]
pub(crate) struct Request {
    pub(crate) path: String,
    pub(crate) body: Value,
}

/// The requests a [`start_logged`] server has received, in order.
pub(crate) type Log = Arc<Mutex<Vec<Request>>>;

/// Start a server like [`start`] that also logs every request.
///
/// # Errors
///
/// Returns a storage error when the listener cannot bind.
pub(crate) fn start_logged(answer: Arc<Answer>) -> Result<(String, Log), DripstoneError> {
    let log: Log = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&log);
    let base_url = start(Arc::new(move |method: &str, path: &str, body: &str| {
        if let Ok(mut requests) = sink.lock() {
            requests.push(Request {
                path: path.to_string(),
                body: serde_json::from_str(body).unwrap_or(Value::Null),
            });
        }
        answer(method, path, body)
    }))?;
    Ok((base_url, log))
}

/// The logged requests whose path, without its query string, satisfies `matches`.
pub(crate) fn requests(log: &Log, matches: impl Fn(&str) -> bool) -> Vec<Request> {
    log.lock()
        .map(|requests| {
            requests
                .iter()
                .filter(|request| matches(request.path.split('?').next().unwrap_or("")))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

/// The value at JSON `pointer` in each logged request body whose path
/// satisfies `matches`, in order; a body without it gives `null`.
pub(crate) fn sent(log: &Log, matches: impl Fn(&str) -> bool, pointer: &str) -> Vec<Value> {
    requests(log, matches)
        .iter()
        .map(|request| {
            request
                .body
                .pointer(pointer)
                .cloned()
                .unwrap_or(Value::Null)
        })
        .collect()
}

/// The chunk the read-back tests store: `Chunk::new("item-1", 0, ..)` with a
/// two-dimensional vector and no namespace, so its id is `item-1#0`.
#[cfg(any(
    feature = "qdrant-backend",
    feature = "chroma-backend",
    feature = "pinecone-backend",
    feature = "weaviate-backend",
    feature = "milvus-backend"
))]
pub(crate) fn item_one() -> crate::core::Chunk {
    crate::core::Chunk::new(
        "item-1",
        0,
        "",
        vec![1.0_f32, 0.0],
        0,
        0,
        1,
        serde_json::json!({}),
        None,
    )
}

fn serve(answer: &Answer, stream: TcpStream) -> std::io::Result<()> {
    let mut writer = stream.try_clone()?;
    let mut reader = BufReader::new(stream);
    loop {
        let mut request_line = String::new();
        if reader.read_line(&mut request_line)? == 0 {
            return Ok(());
        }
        let mut parts = request_line.split(' ');
        let method = parts.next().unwrap_or("").to_string();
        let path = parts.next().unwrap_or("").to_string();
        let mut length = 0;
        loop {
            let mut header = String::new();
            reader.read_line(&mut header)?;
            let header = header.trim_end();
            if header.is_empty() {
                break;
            }
            if let Some((name, value)) = header.split_once(':')
                && name.eq_ignore_ascii_case("content-length")
            {
                length = value.trim().parse().unwrap_or(0);
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body)?;
        let reply = answer(&method, &path, &String::from_utf8_lossy(&body));
        let (status, reply) = if reply.is_null() {
            ("404 Not Found", "{}".to_string())
        } else if reply == FORBIDDEN {
            ("403 Forbidden", REFUSAL.to_string())
        } else {
            ("200 OK", reply.to_string())
        };
        write!(
            writer,
            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{reply}",
            reply.len()
        )?;
        writer.flush()?;
    }
}
