//! Lightweight tracking for processes started by agent tools.
//!
//! The registry is intentionally process-local. It is used to surface long-running
//! or leaked tool processes to CLI users at turn boundaries. Each record also
//! holds a durable task in the task ledger when one is installed.

use crate::data::persistence::task_ledger::{self, TaskGuard, TaskKind, TaskState};
#[cfg(unix)]
use crate::security::SystemBinary;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static NEXT_PROCESS_ID: AtomicU64 = AtomicU64::new(1);
static PROCESS_REGISTRY: OnceLock<Mutex<ProcessRegistry>> = OnceLock::new();

#[derive(Debug, Default)]
struct ProcessRegistry {
    records: HashMap<u64, ProcessRecord>,
}

#[derive(Debug)]
struct ProcessRecord {
    id: u64,
    tool_name: String,
    command: String,
    cwd: Option<PathBuf>,
    pid: Option<u32>,
    process_group_id: Option<u32>,
    started_at: Instant,
    finished_at: Option<Instant>,
    exit_code: Option<i64>,
    task: Option<TaskGuard>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackedProcessState {
    Active,
    Lingering,
}

#[derive(Debug, Clone)]
pub struct TrackedProcessSnapshot {
    pub id: u64,
    pub tool_name: String,
    pub command: String,
    pub cwd: Option<PathBuf>,
    pub pid: Option<u32>,
    pub process_group_id: Option<u32>,
    pub elapsed_secs: u64,
    pub state: TrackedProcessState,
    pub live_pids: Vec<u32>,
}

fn registry() -> &'static Mutex<ProcessRegistry> {
    PROCESS_REGISTRY.get_or_init(|| Mutex::new(ProcessRegistry::default()))
}

pub fn register_process(
    tool_name: impl Into<String>,
    command: impl Into<String>,
    cwd: Option<&Path>,
    pid: Option<u32>,
    process_group_id: Option<u32>,
) -> u64 {
    let id = NEXT_PROCESS_ID.fetch_add(1, Ordering::Relaxed);
    let command = command.into();
    let task = task_ledger::begin(TaskKind::Shell, command.clone());
    let record = ProcessRecord {
        id,
        tool_name: tool_name.into(),
        command,
        cwd: cwd.map(Path::to_path_buf),
        pid,
        process_group_id,
        started_at: Instant::now(),
        finished_at: None,
        exit_code: None,
        task: Some(task),
    };

    if let Ok(mut guard) = registry().lock() {
        guard.records.insert(id, record);
    }
    id
}

/// Wait until the ledger has committed the start of process `id`.
pub async fn process_recorded(id: u64) {
    let pending = registry().lock().ok().and_then(|mut guard| {
        guard
            .records
            .get_mut(&id)
            .and_then(|record| record.task.as_mut())
            .map(TaskGuard::recorded)
    });
    if let Some(pending) = pending
        && let Err(error) = pending.await
    {
        tracing::warn!(error = %format!("{error:#}"), "task ledger: shell start not recorded yet");
    }
}

/// Set the pid and process group once the process has spawned.
pub fn set_process_ids(id: u64, pid: Option<u32>, process_group_id: Option<u32>) {
    if let Ok(mut guard) = registry().lock()
        && let Some(record) = guard.records.get_mut(&id)
    {
        record.pid = pid;
        record.process_group_id = process_group_id;
        if let Some(task) = &record.task {
            task.set_process(pid, process_group_id);
        }
    }
}

pub fn mark_process_finished(id: u64, exit_code: Option<i64>) {
    let (state, reason) = exit_outcome(exit_code);
    close_record(id, exit_code, state, reason.as_deref());
}

pub fn mark_process_timed_out(id: u64) {
    close_record(id, None, TaskState::Failed, Some("timeout"));
}

/// Ledger state for a process exit code.
fn exit_outcome(exit_code: Option<i64>) -> (TaskState, Option<String>) {
    match exit_code {
        Some(0) => (TaskState::Succeeded, None),
        Some(code) => (TaskState::Failed, Some(format!("exit code {code}"))),
        None => (TaskState::Failed, Some("no exit code".to_owned())),
    }
}

/// The first close wins; later calls do nothing.
fn close_record(id: u64, exit_code: Option<i64>, state: TaskState, reason: Option<&str>) {
    let task = registry().lock().ok().and_then(|mut guard| {
        let record = guard.records.get_mut(&id)?;
        if record.finished_at.is_some() {
            return None;
        }
        record.finished_at = Some(Instant::now());
        record.exit_code = exit_code;
        record.task.take()
    });
    if let Some(task) = task {
        task.finish(state, reason);
    }
}

/// Marks the record and its task cancelled when dropped before the process
/// is marked finished, for example when a cancelled turn drops its future.
#[derive(Debug)]
#[must_use = "dropping the guard marks the process cancelled"]
pub struct ProcessCancelGuard(u64);

pub fn cancel_on_drop(id: u64) -> ProcessCancelGuard {
    ProcessCancelGuard(id)
}

impl Drop for ProcessCancelGuard {
    fn drop(&mut self) {
        close_record(self.0, None, TaskState::Cancelled, Some("dropped"));
    }
}

pub fn tracked_processes_for_turn_end() -> Vec<TrackedProcessSnapshot> {
    let Ok(mut guard) = registry().lock() else {
        return Vec::new();
    };

    let mut groups = if guard
        .records
        .values()
        .any(|record| record.process_group_id.is_some())
    {
        live_process_groups()
    } else {
        HashMap::new()
    };
    let mut snapshots = Vec::new();
    let mut removable = Vec::new();

    for (id, record) in &guard.records {
        let live_pids = record
            .process_group_id
            .and_then(|group| groups.remove(&group))
            .unwrap_or_default();

        let state = if record.finished_at.is_none() {
            Some(TrackedProcessState::Active)
        } else if !live_pids.is_empty() {
            Some(TrackedProcessState::Lingering)
        } else {
            None
        };

        let Some(state) = state else {
            removable.push(*id);
            continue;
        };

        snapshots.push(TrackedProcessSnapshot {
            id: record.id,
            tool_name: record.tool_name.clone(),
            command: record.command.clone(),
            cwd: record.cwd.clone(),
            pid: record.pid,
            process_group_id: record.process_group_id,
            elapsed_secs: record.started_at.elapsed().as_secs(),
            state,
            live_pids,
        });
    }

    for id in removable {
        guard.records.remove(&id);
    }

    snapshots.sort_by_key(|snapshot| snapshot.id);
    snapshots
}

/// Arguments for the system `kill` that send SIGTERM to a process group.
/// POSIX asks for `--` before a negative first operand.
///
/// `None` for 0, 1 and a number above `pid_t::MAX`: none of them names the
/// group of a process that a tool started.
#[cfg(unix)]
pub(super) fn terminate_group_args(process_group_id: u32) -> Option<[String; 3]> {
    match i32::try_from(process_group_id) {
        Ok(2..) => Some([
            "-TERM".to_owned(),
            "--".to_owned(),
            format!("-{process_group_id}"),
        ]),
        _ => None,
    }
}

#[cfg(unix)]
pub fn terminate_process_group(process_group_id: u32) {
    let Some(args) = terminate_group_args(process_group_id) else {
        tracing::warn!(
            process_group_id,
            "not a tool's process group; no signal sent"
        );
        return;
    };
    let Some(kill) = SystemBinary::Kill.path() else {
        tracing::warn!(process_group_id, "no system kill; no signal sent");
        return;
    };
    let result = crate::policy::program_command(kill).args(args).output();
    if let Some(problem) = kill_problem(result) {
        tracing::warn!(process_group_id, problem, "kill did not signal the group");
    }
}

/// Why a run of `kill` failed, or `None` when it signalled its target.
#[cfg(unix)]
fn kill_problem(result: std::io::Result<std::process::Output>) -> Option<String> {
    match result {
        Ok(output) if output.status.success() => None,
        Ok(output) => Some(format!(
            "{}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )),
        Err(error) => Some(error.to_string()),
    }
}

#[cfg(not(unix))]
pub fn terminate_process_group(_process_group_id: u32) {}

/// The running processes of every group, from one system `ps`. Its `-g` means
/// the group on macOS but the session on Linux, so the groups are read here.
#[cfg(unix)]
fn live_process_groups() -> HashMap<u32, Vec<u32>> {
    let Some(ps) = SystemBinary::Ps.path() else {
        return HashMap::new();
    };
    let output = crate::policy::program_command(ps)
        .args(["-A", "-o", "pid=", "-o", "pgid=", "-o", "stat="])
        .output();
    match output {
        Ok(output) if output.status.success() => {
            parse_process_groups(&String::from_utf8_lossy(&output.stdout))
        }
        _ => HashMap::new(),
    }
}

/// Lines of `pid pgid stat`. A zombie has ended, so it is left out.
#[cfg(unix)]
fn parse_process_groups(listing: &str) -> HashMap<u32, Vec<u32>> {
    let mut groups: HashMap<u32, Vec<u32>> = HashMap::new();
    for line in listing.lines() {
        let mut fields = line.split_whitespace();
        if let (Some(Ok(pid)), Some(Ok(group)), Some(stat)) = (
            fields.next().map(str::parse),
            fields.next().map(str::parse),
            fields.next(),
        ) && !stat.starts_with('Z')
        {
            groups.entry(group).or_default().push(pid);
        }
    }
    groups
}

#[cfg(not(unix))]
fn live_process_groups() -> HashMap<u32, Vec<u32>> {
    HashMap::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_process_is_reported_until_finished() {
        // The registry is global and other tests share it, so look only at `id`.
        let id = register_process("bash", "sleep 10", None, Some(12_345), None);
        let state_of = |id| {
            tracked_processes_for_turn_end()
                .into_iter()
                .find(|snapshot| snapshot.id == id)
                .map(|snapshot| snapshot.state)
        };

        assert_eq!(state_of(id), Some(TrackedProcessState::Active));

        mark_process_finished(id, Some(0));
        assert_eq!(state_of(id), None);
    }

    #[test]
    fn dropped_cancel_guard_ends_active_process() {
        let id = register_process("bash", "sleep 10", None, Some(12_346), None);
        drop(cancel_on_drop(id));

        let snapshots = tracked_processes_for_turn_end();
        assert!(snapshots.iter().all(|snapshot| snapshot.id != id));
    }

    #[cfg(unix)]
    #[test]
    fn a_process_group_is_passed_to_kill_as_an_operand() {
        assert_eq!(
            terminate_group_args(1_999_999),
            Some(["-TERM".to_owned(), "--".to_owned(), "-1999999".to_owned()])
        );
        assert_eq!(
            terminate_group_args(2),
            Some(["-TERM".to_owned(), "--".to_owned(), "-2".to_owned()])
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_number_that_is_no_tool_process_group_gets_no_kill_arguments() {
        for refused in [0, 1, 2_147_483_648, u32::MAX] {
            assert_eq!(terminate_group_args(refused), None, "{refused}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_process_left_in_the_group_of_a_finished_command_is_reported() {
        use std::os::unix::process::CommandExt;

        // The shell ends at once; its `sleep` stays in the group.
        let output = crate::policy::program_command("/bin/sh")
            .args(["-c", "sleep 30 >/dev/null 2>&1 & echo $$ $!"])
            .process_group(0)
            .output()
            .expect("run sh");
        let ids = String::from_utf8_lossy(&output.stdout)
            .split_whitespace()
            .map(|id| id.parse::<u32>().expect("a process id"))
            .collect::<Vec<_>>();
        let [group, left] = ids[..] else {
            panic!("two process ids: {ids:?}");
        };
        let id = register_process("bash", "leaves a process", None, Some(group), Some(group));
        mark_process_finished(id, Some(0));

        let found = tracked_processes_for_turn_end()
            .into_iter()
            .find(|snapshot| snapshot.id == id)
            .map(|snapshot| (snapshot.state, snapshot.live_pids));
        terminate_process_group(group);

        assert_eq!(found, Some((TrackedProcessState::Lingering, vec![left])));
    }

    #[cfg(unix)]
    #[test]
    fn running_processes_are_listed_by_group() {
        let listing = "    1     1 Ss\n  200   200 Z\n  201   200 S+\n  202   200 R\n 1200  1200 S\nbad line\n";
        assert_eq!(
            parse_process_groups(listing),
            HashMap::from([(1, vec![1]), (200, vec![201, 202]), (1200, vec![1200])])
        );
    }

    #[test]
    fn exit_code_maps_to_task_state() {
        assert_eq!(exit_outcome(Some(0)), (TaskState::Succeeded, None));
        assert_eq!(
            exit_outcome(Some(1)),
            (TaskState::Failed, Some("exit code 1".to_owned()))
        );
        assert_eq!(exit_outcome(None).0, TaskState::Failed);
    }

    /// The tracker's ledger wiring, against a real temp-dir ledger.
    #[cfg(feature = "sqlite-store")]
    mod ledger {
        use super::*;
        use crate::data::persistence::task_ledger::test_support::TestLedger;

        #[tokio::test]
        async fn tracked_processes_land_in_the_ledger() {
            let ledger = TestLedger::open().await;
            ledger
                .run(async {
                    let ok = register_process("bash", "tracker-ok", None, None, None);
                    process_recorded(ok).await;
                    set_process_ids(ok, Some(4001), Some(4001));
                    mark_process_finished(ok, Some(0));

                    let bad = register_process("bash", "tracker-bad", None, None, None);
                    mark_process_finished(bad, Some(2));

                    let slow = register_process("bash", "tracker-timeout", None, None, None);
                    mark_process_timed_out(slow);

                    let cut = register_process("bash", "tracker-cancel", None, None, None);
                    drop(cancel_on_drop(cut));
                })
                .await;

            let ok = ledger.task_named("tracker-ok").await;
            assert_eq!(
                (ok.kind.as_str(), ok.state.as_str()),
                ("shell", "succeeded")
            );
            assert_eq!(ok.child_pid, Some(4001));
            let bad = ledger.task_named("tracker-bad").await;
            assert_eq!(
                (bad.state.as_str(), bad.terminal_reason.as_deref()),
                ("failed", Some("exit code 2"))
            );
            let slow = ledger.task_named("tracker-timeout").await;
            assert_eq!(
                (slow.state.as_str(), slow.terminal_reason.as_deref()),
                ("failed", Some("timeout"))
            );
            let cut = ledger.task_named("tracker-cancel").await;
            assert_eq!(
                (cut.state.as_str(), cut.terminal_reason.as_deref()),
                ("cancelled", Some("dropped"))
            );
        }

        #[tokio::test]
        async fn a_second_close_does_not_change_the_ledger() {
            let ledger = TestLedger::open().await;
            ledger
                .run(async {
                    let id = register_process("bash", "tracker-twice", None, None, None);
                    let guard = cancel_on_drop(id);
                    mark_process_finished(id, Some(0));
                    mark_process_timed_out(id);
                    drop(guard);
                })
                .await;

            let task = ledger.task_named("tracker-twice").await;
            assert_eq!(
                (task.state.as_str(), task.terminal_reason),
                ("succeeded", None)
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_kill_is_described_for_the_log() {
        let run = |script: &str| {
            crate::policy::program_command("/bin/sh")
                .args(["-c", script])
                .output()
        };
        assert_eq!(kill_problem(run("exit 0")), None);
        assert_eq!(
            kill_problem(run("echo 'No such process' >&2; exit 1")),
            Some("exit status: 1: No such process".to_owned())
        );
        assert_eq!(
            kill_problem(Err(std::io::Error::other("cannot start"))),
            Some("cannot start".to_owned())
        );
    }
}
