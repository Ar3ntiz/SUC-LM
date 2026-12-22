#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${SDKROOT:-$(xcrun --show-sdk-path)}"
if [[ -z "${SDKROOT:-}" && -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ]]; then SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk; fi
OUT="$ROOT/.build/release146-tests"
mkdir -p "$OUT/swift-cache"
CORE=()
for file in "$ROOT"/Sources/*.swift; do
 case "$file" in */*Views.swift|*/Views.swift|*/SUCStudioApp.swift) ;; *) CORE+=("$file");; esac
done
xcrun swiftc -swift-version 5 -whole-module-optimization -O -sdk "$SDK" -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/Release146Tests.swift" -o "$OUT/release146-tests"
RUN_LOG="$(mktemp "$OUT/routine-recovery.XXXXXX")"
if ! SUC_TEST_TE03_RECOVERY_ONLY=1 "$OUT/release146-tests" "$ROOT/tests/release146_fixture.py" 2>&1 | tee "$RUN_LOG" ||
   [[ "$(grep -Fc 'PASS TE03 routine approval recovery:' "$RUN_LOG")" != 1 ]]; then
  echo "Routine approval recovery evidence retained: $RUN_LOG" >&2
  exit 1
fi
rm -f "$RUN_LOG"
if [[ "${SUC_TEST_TE03_RECOVERY_ONLY:-0}" != 1 ]]; then
  "$OUT/release146-tests" "$ROOT/tests/release146_fixture.py"
fi
