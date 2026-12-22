#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/.build/$(uname -m)"
EVIDENCE="${1:?Pass a fresh case directory}"
HELPER="${2:-}"
mkdir -p "$OUT/swift-cache"
CORE=()
for file in "$ROOT"/Sources/*.swift; do
  case "$file" in */*Views.swift|*/Views.swift|*/SUCStudioApp.swift) ;; *) CORE+=("$file");; esac
done
xcrun swiftc -swift-version 5 -whole-module-optimization -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/HookCleanupTests.swift" -o "$OUT/hook-cleanup-tests"
if [[ -n "$HELPER" ]]; then
  /usr/bin/python3 "$ROOT/tests/hook_cleanup_driver.py" "$OUT/hook-cleanup-tests" "$ROOT/tests/hook_cleanup_fixture.py" "$EVIDENCE" helper "$HELPER"
else
  /usr/bin/python3 "$ROOT/tests/hook_cleanup_driver.py" "$OUT/hook-cleanup-tests" "$ROOT/tests/hook_cleanup_fixture.py" "$EVIDENCE"
fi
