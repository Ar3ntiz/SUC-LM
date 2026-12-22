#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/.build/$(uname -m)"
EVIDENCE="${1:?Pass a fresh evidence directory}"
mkdir -p "$OUT/swift-cache"
CORE=()
for file in "$ROOT"/Sources/*.swift; do
  case "$file" in */*Views.swift|*/Views.swift|*/SUCStudioApp.swift) ;; *) CORE+=("$file");; esac
done
xcrun swiftc -swift-version 5 -whole-module-optimization -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/HookHelperRequirementTests.swift" -o "$OUT/hook-helper-required-tests"
/usr/bin/python3 "$ROOT/tests/hook_helper_requirement_driver.py" "$OUT/hook-helper-required-tests" "$ROOT/tests/hook_helper_requirement_fixture.py" "$EVIDENCE"
