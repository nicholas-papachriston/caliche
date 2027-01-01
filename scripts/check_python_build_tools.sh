#!/usr/bin/env bash
# Gate for the Python build: `./caliche py build-dev`, `build` and
# `build-composable` run maturin only in the version that uv.lock names, and
# stop when that version is not installed.
# Runs the real command in a copy of its files, against a fake uv and maturin.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

fail() {
  printf 'check_python_build_tools: %s\n' "$*" >&2
  exit 1
}

tmp="$(mktemp -d "${TMPDIR:-/tmp}/caliche-python-tools-check.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
tmp="$(cd "$tmp" && pwd)"
checkout="${tmp}/checkout"
mkdir -p "${tmp}/bin" "${checkout}/scripts" "${checkout}/caliche_py/scripts" \
  "${checkout}/caliche_py/packages/runtime" "${checkout}/caliche_py/.venv/bin"
cp "${ROOT}/caliche" "$checkout/"
cp -R "${ROOT}/scripts/caliche" "${checkout}/scripts/"
cp "${ROOT}/caliche_py/pyproject.toml" "${ROOT}/caliche_py/uv.lock" "${checkout}/caliche_py/"
printf '#!/usr/bin/env bash\n' >"${checkout}/caliche_py/scripts/fix_onnx_runtime.sh"

# uv writes each call to a file. uvx must not run at all.
cat >"${tmp}/bin/uv" <<'EOS'
#!/usr/bin/env bash
printf '%s\n' "$*" >>"${FAKE_UV_CALLS:?}"
EOS
cat >"${tmp}/bin/uvx" <<'EOS'
#!/usr/bin/env bash
printf 'uvx %s\n' "$*" >>"${FAKE_UV_CALLS:?}"
EOS
chmod +x "${tmp}/bin/uv" "${tmp}/bin/uvx" "${checkout}/caliche_py/scripts/fix_onnx_runtime.sh"

install_maturin() {
  printf '#!/usr/bin/env bash\necho "maturin %s"\n' "$1" >"${checkout}/caliche_py/.venv/bin/maturin"
  chmod +x "${checkout}/caliche_py/.venv/bin/maturin"
}

# expect <name> <status> <text in the output> <uv calls> [<command>]
expect() {
  local out status calls
  : >"${tmp}/calls"
  set +e
  out="$(cd "$checkout" && PATH="${tmp}/bin:${PATH}" FAKE_UV_CALLS="${tmp}/calls" ./caliche py "${5:-build-dev}" 2>&1)"
  status=$?
  set -e
  calls="$(cat "${tmp}/calls")"
  [[ "$status" == "$2" ]] || fail "$1: status ${status}, expected $2: ${out}"
  [[ "$out" == *"$3"* ]] || fail "$1: missing [$3] in: ${out}"
  [[ "$calls" == "$4" ]] || fail "$1: uv calls [${calls}], expected [$4]"
}

sync="sync --locked --group dev --all-packages"

install_maturin 1.17.0
expect "locked version" 0 "Python dev build complete" \
  "${sync}"$'\n'"run --no-sync maturin develop --profile dev --features panic-probe"

install_maturin 1.17.3
expect "another version" 1 \
  "the build needs maturin 1.17.0 from uv.lock, but found maturin 1.17.3. Run: ./caliche py install" "$sync"

expect "another version, build" 1 "but found maturin 1.17.3" "$sync" build
checks="run python ${checkout}/caliche_py/scripts/check_lockstep_versions.py
run python ${checkout}/caliche_py/scripts/check_runtime_version_sync.py"
expect "another version, build-composable" 1 "but found maturin 1.17.3" "$checks" build-composable

rm "${checkout}/caliche_py/.venv/bin/maturin"
expect "not installed" 1 \
  "the build needs maturin 1.17.0 from uv.lock, but found none. Run: ./caliche py install" "$sync"

install_maturin 1.17.0
sed 's/"maturin==1.17.0"/"maturin==1.16.0"/' "${ROOT}/caliche_py/pyproject.toml" >"${checkout}/caliche_py/pyproject.toml"
expect "two versions" 1 \
  "pyproject.toml builds with maturin 1.16.0, but uv.lock names 1.17.0" "$sync"

printf 'check_python_build_tools: ok\n'
