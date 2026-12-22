#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="${SDKROOT:-$(xcrun --show-sdk-path)}"
OUT="$ROOT/.build/engine-framing"
APP="$OUT/FramingFixture.app"
mkdir -p "$OUT/swift-cache" "$APP/Contents/MacOS" "$APP/Contents/Helpers"
FILES=()
for name in Models EngineClient Attachments ImageAttachments MCPClient Localization LocalizationCatalog MCPCatalog RemoteInference RemoteTelemetry; do FILES+=("$ROOT/Sources/$name.swift"); done
xcrun swiftc -swift-version 5 -whole-module-optimization -O -sdk "$SDK" -parse-as-library -module-cache-path "$OUT/swift-cache" "${FILES[@]}" "$ROOT/tests/EngineFramingTests.swift" -o "$APP/Contents/MacOS/engine-framing-tests"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd"><plist version="1.0"><dict><key>CFBundleExecutable</key><string>engine-framing-tests</string><key>CFBundleIdentifier</key><string>local.sucstudio.framing-fixture</string><key>CFBundlePackageType</key><string>APPL</string></dict></plist>
PLIST
cp "$ROOT/tests/engine_framing_fixture.py" "$APP/Contents/Helpers/suc-studio-engine"
chmod +x "$APP/Contents/Helpers/suc-studio-engine"
MODES=(stdout stderr normal-exit restart)
if [[ $# -gt 0 ]]; then MODES=("$1"); fi
for MODE in "${MODES[@]}"; do
  RUN_LOG="$(mktemp "$OUT/$MODE.XXXXXX")"
  "$APP/Contents/MacOS/engine-framing-tests" "$MODE" | tee "$RUN_LOG"
  grep -Eq '^(PASS|SKIP) MC-01 ' "$RUN_LOG" || { echo "Missing engine framing completion marker: $MODE" >&2; exit 1; }
done
