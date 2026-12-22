#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${SDKROOT:-$(xcrun --show-sdk-path)}"
OUT="$ROOT/.build/store-framing"
APP="$OUT/StoreFramingFixture.app"
mkdir -p "$OUT/swift-cache" "$APP/Contents/MacOS" "$APP/Contents/Helpers"
CORE=()
for file in "$ROOT"/Sources/*.swift; do
  case "$file" in */*Views.swift|*/Views.swift|*/SUCStudioApp.swift) ;; *) CORE+=("$file");; esac
done
xcrun swiftc -swift-version 5 -whole-module-optimization -O -sdk "$SDK" -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/StoreFramingTests.swift" -o "$APP/Contents/MacOS/store-framing-tests"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd"><plist version="1.0"><dict><key>CFBundleExecutable</key><string>store-framing-tests</string><key>CFBundleIdentifier</key><string>local.sucstudio.store-framing-fixture</string><key>CFBundlePackageType</key><string>APPL</string></dict></plist>
PLIST
cp "$ROOT/tests/store_framing_fixture.py" "$APP/Contents/Helpers/suc-studio-engine"
chmod +x "$APP/Contents/Helpers/suc-studio-engine"
FIXTURE_ROOT="$(mktemp -d "$OUT/run.XXXXXX")"
trap 'rm -rf "$FIXTURE_ROOT"' EXIT
export MC01_STORE_FIXTURE_ROOT="$FIXTURE_ROOT"
RUN_LOG="$(mktemp "$OUT/store.XXXXXX")"
"$APP/Contents/MacOS/store-framing-tests" | tee "$RUN_LOG"
grep -Eq '^(PASS MC-01 store:|SKIP MC-01 store framing:)' "$RUN_LOG" || { echo "Missing Store framing completion marker" >&2; exit 1; }
