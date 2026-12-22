#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${SDKROOT:-$(xcrun --show-sdk-path)}"
OUT="$ROOT/.build/hook-store-denial"
APP="$OUT/HookStoreDenialFixture.app"
mkdir -p "$OUT/swift-cache" "$APP/Contents/MacOS" "$APP/Contents/Helpers" "$APP/Contents/Resources"
CORE=()
for file in "$ROOT"/Sources/*.swift; do
  case "$file" in */*Views.swift|*/Views.swift|*/SUCStudioApp.swift) ;; *) CORE+=("$file");; esac
done
xcrun clang++ -std=c++17 -O2 -isysroot "$SDK" "$ROOT/Engine/studio-command.cpp" -o "$APP/Contents/Helpers/suc-studio-command"
xcrun swiftc -swift-version 5 -whole-module-optimization -O -sdk "$SDK" -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/HookStoreDenialTests.swift" -o "$APP/Contents/MacOS/hook-store-denial-tests"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd"><plist version="1.0"><dict><key>CFBundleExecutable</key><string>hook-store-denial-tests</string><key>CFBundleIdentifier</key><string>local.sucstudio.hook-store-denial-fixture</string><key>CFBundlePackageType</key><string>APPL</string></dict></plist>
PLIST
cp "$ROOT/tests/hook_store_engine_fixture.py" "$APP/Contents/Helpers/suc-studio-engine"
cp "$ROOT/tests/hook_stdin_fixture.py" "$APP/Contents/Resources/hook_stdin_fixture.py"
chmod +x "$APP/Contents/Helpers/suc-studio-engine"
AUTO_EVIDENCE=""
if [[ $# -gt 0 ]]; then
  # Caller-provided evidence root must be fresh; it retains the artificial snapshot.
  mkdir "$1"
  FIXTURE_ROOT="$(cd "$1" && pwd)"
else
  FIXTURE_ROOT="$(mktemp -d "$OUT/run.XXXXXX")"
  AUTO_EVIDENCE="$FIXTURE_ROOT"
fi
finish() {
  local result=$?
  if [[ $result -eq 0 && -n "$AUTO_EVIDENCE" ]]; then rm -rf "$AUTO_EVIDENCE";
  elif [[ $result -ne 0 ]]; then echo "Hook Store evidence retained: $FIXTURE_ROOT" >&2; fi
}
trap finish EXIT
export TE01_HOOK_STORE_ROOT="$FIXTURE_ROOT"
RUN_LOG="$(mktemp "$OUT/store-denial.XXXXXX")"
"$APP/Contents/MacOS/hook-store-denial-tests" | tee "$RUN_LOG"
grep -Eq '^(PASS TE01 Store denial:|SKIP TE01 Store denial:)' "$RUN_LOG" || { echo "Missing Store hook denial completion marker" >&2; exit 1; }
