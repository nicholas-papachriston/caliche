//! Test-only faults for one Landlock exec.
//!
//! `run_exec` calls into this module under `cfg(test)`, so a release build has
//! no fault branch. The environment of a call asks for a fault. Other tests of
//! the same process start programs at the same time, and none of them gets it.

use std::collections::HashMap;
use std::os::fd::RawFd;

pub(super) const FAULT_RULESET_FD: &str = "CALICHE_TEST_FAULT_RULESET_FD";
pub(super) const CLEAR_RULESET_CLOEXEC: &str = "CALICHE_TEST_CLEAR_RULESET_CLOEXEC";

pub(super) fn child_ruleset_fd(fd: RawFd, env: &HashMap<String, String>) -> RawFd {
    if env.contains_key(CLEAR_RULESET_CLOEXEC) {
        // SAFETY: this test fault clears close-on-exec so a child-side check
        // can see the descriptor when the pre-exec hook stops marking it.
        #[expect(unsafe_code, reason = "test-only clear of ruleset CLOEXEC")]
        unsafe {
            libc::fcntl(fd, libc::F_SETFD, 0);
        }
    }
    if env.contains_key(FAULT_RULESET_FD) {
        return -1;
    }
    fd
}

pub(super) fn note_ruleset_fd(
    cmd: &mut std::process::Command,
    ruleset_fd: RawFd,
    env: &HashMap<String, String>,
) {
    if env.contains_key(CLEAR_RULESET_CLOEXEC) {
        cmd.env("CLS_RULESET_FD", ruleset_fd.to_string());
    }
}
