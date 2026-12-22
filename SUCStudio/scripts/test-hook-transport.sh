#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${SDKROOT:-$(xcrun --show-sdk-path)}"
OUT="$ROOT/.build/$(uname -m)"
mkdir -p "$OUT/swift-cache"
AUTO_EVIDENCE=""
if [[ $# -gt 0 ]]; then EVIDENCE="$1"; else
  AUTO_EVIDENCE="$(mktemp -d "$OUT/hook-transport.XXXXXX")"; EVIDENCE="$AUTO_EVIDENCE/runs"
fi
finish() {
  local result=$?
  if [[ $result -eq 0 && -n "$AUTO_EVIDENCE" ]]; then rm -rf "$AUTO_EVIDENCE";
  elif [[ $result -ne 0 ]]; then echo "Hook transport evidence retained: $EVIDENCE" >&2; fi
}
trap finish EXIT
CORE=()
for file in "$ROOT"/Sources/*.swift; do
  case "$file" in */*Views.swift|*/Views.swift|*/SUCStudioApp.swift) ;; *) CORE+=("$file");; esac
done
HELPER="$OUT/hook-transport-command"
xcrun clang++ -std=c++17 -O2 "$ROOT/Engine/studio-command.cpp" -o "$HELPER"
xcrun swiftc -swift-version 5 -whole-module-optimization -sdk "$SDK" -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/HookTransportTests.swift" -o "$OUT/hook-transport-tests"
mkdir "$EVIDENCE"
EVIDENCE="$(cd "$EVIDENCE" && pwd)"
MODES=(slow-read dual-output empty-close status2 exit3 invalid-json timeout-write cancel-write timeout-after-epipe cancel-after-epipe launch-error missing-command)
for MODE in "${MODES[@]}"; do
  RUN_LOG="$EVIDENCE/$MODE.log"
  "$OUT/hook-transport-tests" "$MODE" "$ROOT/tests/hook_transport_fixture.py" "$EVIDENCE/$MODE" "$HELPER" | tee "$RUN_LOG"
  grep -Fq "PASS TE01 transport $MODE:" "$RUN_LOG" || { echo "Missing hook transport completion marker: $MODE" >&2; exit 1; }
done
echo "PASS TE01 hook transport matrix complete"
