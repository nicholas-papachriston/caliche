# shellcheck shell=bash
# Build settings for the agent gate (.ci.yml lint, check, test and build).
# Source it before a gate stage: . scripts/caliche/gate-env.sh
#
# The gate builds many feature sets from one target directory, so its size
# is set by debuginfo and incremental caches, which a one-off gate run never
# reuses. On an Apple M4 Max, a full gate from an empty target peaked at
# 96.4 GiB with the profile defaults, and at 55.8 GiB with these settings
# (incremental cache 20.0 GiB -> 0, debug/build 61.4 -> 44.1 GiB), with the
# same steps and 10 % less wall time.
#
# Developer builds keep the profiles in Cargo.toml: incremental, full debuginfo.
export CARGO_INCREMENTAL=0
export CARGO_PROFILE_DEV_DEBUG=line-tables-only
# [profile.test] sets debug itself, so the dev setting does not reach it.
export CARGO_PROFILE_TEST_DEBUG=line-tables-only
