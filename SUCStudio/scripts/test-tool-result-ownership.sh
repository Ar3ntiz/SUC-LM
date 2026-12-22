#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/.build/$(uname -m)"
mkdir -p "$OUT/swift-cache"
CORE=()
for file in "$ROOT"/Sources/*.swift; do
  case "$file" in */*Views.swift|*/Views.swift|*/SUCStudioApp.swift) ;; *) CORE+=("$file");; esac
done
xcrun swiftc -swift-version 5 -whole-module-optimization -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/ToolResultOwnershipTests.swift" -o "$OUT/tool-result-ownership-tests"
if [[ $# -gt 0 ]]; then
  "$OUT/tool-result-ownership-tests" --fixture "$ROOT/tests/tool_result_fixture.py" --context-fixture "$ROOT/tests/context_fixture.py" "$@"
  exit $?
fi
# The same-process matrix was observed to end before H; the cause was not isolated.
# Compile once; require completion markers and isolate the four quit cases.
COMMON_LOG="$(mktemp "$OUT/ownership-common.XXXXXX")"
"$OUT/tool-result-ownership-tests" --fixture "$ROOT/tests/tool_result_fixture.py" --context-fixture "$ROOT/tests/context_fixture.py" | tee "$COMMON_LOG"
grep -Fq "PASS AL-02 ownership matrix complete" "$COMMON_LOG" || { echo "Missing ownership matrix completion marker" >&2; exit 1; }
for H_MODE in prestart cancel active save-failure; do
  H_LOG="$(mktemp "$OUT/ownership-h-$H_MODE.XXXXXX")"
  "$OUT/tool-result-ownership-tests" --fixture "$ROOT/tests/tool_result_fixture.py" --context-fixture "$ROOT/tests/context_fixture.py" --quit-pending-mode "$H_MODE" | tee "$H_LOG"
  grep -Fq "PASS AL-02 H $H_MODE:" "$H_LOG" || { echo "Missing H $H_MODE completion marker" >&2; exit 1; }
done
