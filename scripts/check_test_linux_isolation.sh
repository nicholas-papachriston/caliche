#!/usr/bin/env bash
# Gate for `./caliche rust test-linux`: it never pulls the image, never lets
# rustup install a toolchain or component, and refuses an image that does not
# run the pinned toolchain. Runs the real command against a fake docker.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

fail() {
  printf 'check_test_linux_isolation: %s\n' "$*" >&2
  exit 1
}

assert_contains() {
  local haystack="$1"
  local needle="$2"
  local label="$3"
  if [[ "$haystack" != *"$needle"* ]]; then
    printf '%s\n' "$haystack" >&2
    fail "${label}: missing [${needle}]"
  fi
}

tmp="$(mktemp -d "${TMPDIR:-/tmp}/caliche-test-linux-check.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "${tmp}/bin"

# Each call writes its arguments, one per line, to calls/<n>. A call that ends
# in `rustc --version` prints FAKE_RUSTC and exits FAKE_RUSTC_STATUS; any
# other call is the test run and exits 0.
cat >"${tmp}/bin/docker" <<'EOF'
#!/usr/bin/env bash
dir="${FAKE_DOCKER_CALLS:?}"
n=$(($(find "$dir" -type f | wc -l) + 1))
printf '%s\n' "$@" >"${dir}/${n}"
if [[ "${*: -2}" == "rustc --version" ]]; then
  printf '%s\n' "${FAKE_RUSTC:?}"
  exit "${FAKE_RUSTC_STATUS:-0}"
fi
exit 0
EOF
chmod +x "${tmp}/bin/docker"

# run_case <name> <rustc output> <rustc status>: runs test-linux, sets
# case_status, case_out and case_calls.
run_case() {
  local name="$1"
  mkdir -p "${tmp}/${name}/calls" "${tmp}/${name}/tmp"
  set +e
  case_out="$(cd "$ROOT" && PATH="${tmp}/bin:${PATH}" TMPDIR="${tmp}/${name}/tmp" \
    CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=line-tables-only CARGO_PROFILE_TEST_DEBUG=line-tables-only \
    FAKE_DOCKER_CALLS="${tmp}/${name}/calls" FAKE_RUSTC="$2" FAKE_RUSTC_STATUS="$3" \
    ./caliche rust test-linux 2>&1)"
  case_status=$?
  set -e
  case_calls="${tmp}/${name}/calls"
}

call_count() {
  find "$1" -type f | wc -l | tr -d ' '
}

assert_isolated() {
  local call="$1"
  local label="$2"
  local flag
  for flag in --pull=never RUSTUP_AUTO_INSTALL=0 RUSTUP_TOOLCHAIN=1.100.1; do
    grep -Fxq -- "$flag" "$call" || fail "${label}: docker run without [${flag}]"
  done
}

run_case other "rustc 1.93.0 (254b59607 2026-01-19)" 0
[[ "$case_status" -eq 1 ]] || fail "other toolchain: status ${case_status}"
[[ "$(call_count "$case_calls")" == "1" ]] || fail "other toolchain: the tests ran"
assert_contains "$case_out" "runs [rustc 1.93.0 (254b59607 2026-01-19)], not Rust 1.100.1" "other toolchain"
assert_contains "$case_out" "installs no toolchain" "other toolchain"

run_case missing "error: toolchain '1.100.1-x86_64-unknown-linux-gnu' is not installed" 1
[[ "$case_status" -eq 1 ]] || fail "missing toolchain: status ${case_status}"
[[ "$(call_count "$case_calls")" == "1" ]] || fail "missing toolchain: the tests ran"
assert_contains "$case_out" "toolchain '1.100.1-x86_64-unknown-linux-gnu' is not installed" "missing toolchain"
assert_contains "$case_out" "cannot run Rust 1.100.1 without pulling or installing" "missing toolchain"

run_case pinned "rustc 1.100.1 (20ddd0171 2026-11-25)" 0
[[ "$case_status" -eq 0 ]] || fail "pinned toolchain: status ${case_status}: ${case_out}"
[[ "$(call_count "$case_calls")" == "2" ]] || fail "pinned toolchain: $(call_count "$case_calls") docker calls, want 2"
[[ "$(tail -n 2 "${case_calls}/1" | tr '\n' ' ')" == "rustc --version " ]] \
  || fail "pinned toolchain: first docker call is not the toolchain check"
grep -Fxq -- --init "${case_calls}/2" || fail "pinned toolchain: second docker call is not the test run"
assert_isolated "${case_calls}/1" "toolchain check"
assert_isolated "${case_calls}/2" "test run"
assert_contains "$case_out" "Linux-only tests complete" "pinned toolchain"
# The test run passes the gate build settings through by name.
for var in CARGO_INCREMENTAL CARGO_PROFILE_DEV_DEBUG CARGO_PROFILE_TEST_DEBUG; do
  grep -Fxq -- "$var" "${case_calls}/2" || fail "test run: docker run does not pass [${var}]"
done

printf 'ok test-linux pulls and installs nothing\n'
