#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/.build/$(uname -m)"
mkdir -p "$OUT/swift-cache"
AUTO_EVIDENCE=""
if [[ $# -gt 0 ]]; then EVIDENCE="$1"; else
  EVIDENCE="$(mktemp -d "$OUT/hook-policy.XXXXXX")"; AUTO_EVIDENCE="$EVIDENCE"
fi
finish() {
  local result=$?
  if [[ $result -eq 0 && -n "$AUTO_EVIDENCE" ]]; then rm -rf "$AUTO_EVIDENCE";
  elif [[ $result -ne 0 ]]; then
    echo "Hook policy evidence retained: $EVIDENCE" >&2
    for log in "$EVIDENCE"/*.log; do [[ ! -f "$log" ]] || cat "$log"; done
  fi
}
trap finish EXIT
CORE=()
for file in "$ROOT"/Sources/*.swift; do
  case "$file" in */*Views.swift|*/Views.swift|*/SUCStudioApp.swift) ;; *) CORE+=("$file");; esac
done
HELPER="$OUT/hook-policy-command"
xcrun clang++ -std=c++17 -O2 "$ROOT/Engine/studio-command.cpp" -o "$HELPER"
xcrun swiftc -swift-version 5 -whole-module-optimization -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/HookPolicyTests.swift" -o "$OUT/hook-policy-tests"
/usr/bin/python3 "$ROOT/tests/hook_policy_driver.py" "$OUT/hook-policy-tests" "$ROOT/tests/hook_policy_fixture.py" "$EVIDENCE" "$HELPER"
echo "PASS TE01 hook policy matrix complete"
