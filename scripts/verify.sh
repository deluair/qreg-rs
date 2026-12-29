#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> [1/4] Verifying zero .github/workflows files exist..."
if [[ -d ".github/workflows" ]]; then
  wf_count="$(find .github/workflows -type f | wc -l | tr -d ' ')"
  if [[ "$wf_count" != "0" ]]; then
    echo "ERROR: Found $wf_count file(s) in .github/workflows (CI must be 100% local)" >&2
    find .github/workflows -type f >&2
    exit 1
  fi
fi
echo "OK: Zero .github/workflows files found."

echo "==> [2/4] Running cargo fmt --all -- --check..."
cargo fmt --all -- --check

echo "==> [3/4] Running cargo clippy --workspace --all-targets -- -D warnings..."
cargo clippy --workspace --all-targets -- -D warnings

echo "==> [4/4] Running cargo test --workspace --release..."
cargo test --workspace --release

echo "All local verification gates passed."
