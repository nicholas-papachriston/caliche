//! Atomic, owner-only writes for the server's own config files.
//!
//! `mcp.json`, `settings.json` and `endpoints.json` can carry MCP server
//! environment values and provider settings, so they are written readable by
//! the owner only (`0600` on Unix), the same as `tasks.db`.
//!
//! Each write replaces the file with a new one. A symbolic link at the path
//! is replaced by a regular file; the file it pointed to is left as it was.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Tells apart the temporary files of concurrent writes in one process.
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

/// Write `bytes` to `path`, owner-only on Unix.
///
/// The bytes go to a new temporary file beside `path`, created with mode
/// `0600`, which is synced and then renamed over `path`. On Unix the parent
/// directory is synced after the rename, so the new file survives a crash
/// once this returns. A reader sees the old file or the new one, never a
/// partial write, and a file that was wider before ends up `0600`. On
/// failure the temporary file is removed and `path` is unchanged.
///
/// The temporary file's name carries the process id, the time and a
/// counter, so a file left by a crashed earlier run, even one with the same
/// process id, does not block the write.
pub(crate) async fn write(path: &Path, bytes: Vec<u8>) -> std::io::Result<()> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || write_blocking(&path, &bytes))
        .await
        .map_err(std::io::Error::other)?
}

fn write_blocking(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let temp = temp_path(path)?;
    let written = write_new(&temp, bytes).and_then(|()| std::fs::rename(&temp, path));
    if written.is_err() {
        let _removed = std::fs::remove_file(&temp);
    }
    written?;
    sync_parent(path)
}

fn temp_path(path: &Path) -> std::io::Result<PathBuf> {
    let name = path.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{} has no file name", path.display()),
        )
    })?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    let mut temp_name = std::ffi::OsString::from(".");
    temp_name.push(name);
    temp_name.push(format!(
        ".{}.{nanos}.{}.tmp",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    Ok(path.with_file_name(temp_name))
}

fn write_new(temp: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(temp)?;
    file.write_all(bytes)?;
    file.sync_all()
}

/// Sync the directory that holds `path`, so its new entry is on disk.
#[cfg(unix)]
fn sync_parent(path: &Path) -> std::io::Result<()> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    std::fs::File::open(parent)?.sync_all()
}

/// Windows has no directory sync through `std`; the rename is the last step.
#[cfg(not(unix))]
fn sync_parent(path: &Path) -> std::io::Result<()> {
    let _ = path;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::write;

    fn names(dir: &std::path::Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .expect("read dir")
            .map(|entry| {
                entry
                    .expect("entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }

    #[tokio::test]
    async fn replaces_the_file_and_leaves_no_temporary_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("mcp.json");
        std::fs::write(&path, "old").expect("seed");
        write(&path, b"new".to_vec()).await.expect("write");
        assert_eq!(std::fs::read_to_string(&path).expect("read"), "new");
        assert_eq!(names(dir.path()), vec!["mcp.json".to_owned()]);
    }

    #[tokio::test]
    async fn a_failed_write_leaves_the_file_and_no_temporary_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("mcp.json");
        std::fs::create_dir(&path).expect("a directory where the file goes");
        assert!(write(&path, b"new".to_vec()).await.is_err());
        assert!(path.is_dir());
        assert_eq!(names(dir.path()), vec!["mcp.json".to_owned()]);
    }

    #[tokio::test]
    async fn a_temporary_file_left_by_an_earlier_run_does_not_block_the_write() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("mcp.json");
        // Names an earlier run with this process id left behind, as the
        // container server is usually process 1 on every start.
        let next = super::NEXT_TEMP.load(std::sync::atomic::Ordering::Relaxed);
        for counter in next..next + 64 {
            let stale = format!(".mcp.json.{}.{counter}.tmp", std::process::id());
            std::fs::write(dir.path().join(stale), "stale").expect("stale temp");
        }
        write(&path, b"new".to_vec()).await.expect("write");
        assert_eq!(std::fs::read_to_string(&path).expect("read"), "new");
        assert_eq!(names(dir.path()).len(), 65);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn replaces_a_symlink_and_leaves_its_target() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("elsewhere.json");
        std::fs::write(&target, "target").expect("target");
        let path = dir.path().join("settings.json");
        std::os::unix::fs::symlink(&target, &path).expect("symlink");
        write(&path, b"new".to_vec()).await.expect("write");
        assert!(
            !std::fs::symlink_metadata(&path)
                .expect("metadata")
                .file_type()
                .is_symlink()
        );
        assert_eq!(std::fs::read_to_string(&path).expect("read"), "new");
        assert_eq!(
            std::fs::read_to_string(&target).expect("read target"),
            "target"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn narrows_a_wider_file_to_owner_only() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("settings.json");
        std::fs::write(&path, "old").expect("seed");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).expect("chmod");
        write(&path, b"new".to_vec()).await.expect("write");
        let mode = std::fs::metadata(&path)
            .expect("metadata")
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}
