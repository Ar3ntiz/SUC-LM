#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${SDKROOT:-$(xcrun --show-sdk-path)}"
if [[ -z "${SDKROOT:-}" && -d /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk ]]; then SDK=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk; fi
OUT="$ROOT/.build/steering-tests"
APP="$OUT/SteeringTests.app"
HELPER="$APP/Contents/Helpers/suc-studio-command"
TEST="$APP/Contents/MacOS/steering-tests"
mkdir -p "$OUT/swift-cache" "$APP/Contents/MacOS" "$APP/Contents/Helpers"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd"><plist version="1.0"><dict><key>CFBundleExecutable</key><string>steering-tests</string><key>CFBundleIdentifier</key><string>local.sucstudio.steering-fixture</string><key>CFBundlePackageType</key><string>APPL</string></dict></plist>
PLIST
CORE=()
for file in "$ROOT"/Sources/*.swift; do
 case "$file" in */*Views.swift|*/Views.swift|*/SUCStudioApp.swift) ;; *) CORE+=("$file");; esac
done
xcrun swiftc -swift-version 5 -whole-module-optimization -sdk "$SDK" -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/SteeringTests.swift" -o "$TEST"
xcrun clang++ -std=c++17 -isysroot "$SDK" "$ROOT/Engine/studio-command.cpp" -o "$HELPER"
"$TEST" "$ROOT/tests/steering_fixture.py" "$HELPER"
