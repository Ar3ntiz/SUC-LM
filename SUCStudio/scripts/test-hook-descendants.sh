#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${SDKROOT:-$(xcrun --show-sdk-path)}"
OUT="$ROOT/.build/hook-descendants-$(uname -m)"
EVIDENCE="${1:?Pass a fresh evidence directory}"
mkdir -p "$OUT/swift-cache"
CORE=()
for file in "$ROOT"/Sources/*.swift; do
  case "$file" in */*Views.swift|*/Views.swift|*/SUCStudioApp.swift) ;; *) CORE+=("$file");; esac
done
xcrun clang++ -std=c++17 -O2 -isysroot "$SDK" "$ROOT/Engine/studio-command.cpp" -o "$OUT/suc-studio-command"
xcrun swiftc -swift-version 5 -whole-module-optimization -sdk "$SDK" -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/HookDescendantsTests.swift" -o "$OUT/hook-descendants-tests"
/usr/bin/python3 "$ROOT/tests/hook_descendants_driver.py" "$OUT/hook-descendants-tests" "$ROOT/tests/hook_descendants_fixture.py" "$OUT/suc-studio-command" "$EVIDENCE"
echo "PASS TE04 helper descendants matrix complete"
