#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/.build/$(uname -m)"
mkdir -p "$OUT/swift-cache"
CORE=()
for file in "$ROOT"/Sources/*.swift; do
  case "$file" in */*Views.swift|*/Views.swift|*/SUCStudioApp.swift) ;; *) CORE+=("$file");; esac
done
xcrun swiftc -swift-version 5 -parse-as-library -module-cache-path "$OUT/swift-cache" "$ROOT/Sources/Models.swift" "$ROOT/tests/ArchiveTests.swift" -o "$OUT/archive-tests"
"$OUT/archive-tests"
xcrun swiftc -swift-version 5 -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/SessionRoutingTests.swift" -o "$OUT/session-tests"
"$OUT/session-tests"

xcrun swiftc -swift-version 5 -parse-as-library -module-cache-path "$OUT/swift-cache" "$ROOT/Sources/Models.swift" "$ROOT/Sources/Attachments.swift" "$ROOT/Sources/ImageAttachments.swift" "$ROOT/tests/AttachmentTests.swift" -o "$OUT/attachment-tests"
"$OUT/attachment-tests"

xcrun swiftc -swift-version 5 -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/CustomizationTests.swift" -o "$OUT/customization-tests"
"$OUT/customization-tests" "$ROOT/tests/mcp_fixture.py"

xcrun swiftc -swift-version 5 -parse-as-library -module-cache-path "$OUT/swift-cache" "$ROOT/Sources/Models.swift" "$ROOT/Sources/EngineClient.swift" "$ROOT/Sources/Attachments.swift" "$ROOT/Sources/ImageAttachments.swift" "$ROOT/Sources/MCPClient.swift" "$ROOT/Sources/Localization.swift" "$ROOT/Sources/LocalizationCatalog.swift" "$ROOT/Sources/RemoteInference.swift" "$ROOT/Sources/RemoteTelemetry.swift" "$ROOT/tests/RemoteTests.swift" -o "$OUT/remote-tests"
"$OUT/remote-tests" "$ROOT/tests/remote_fixture.py"

"$ROOT/scripts/test-workspace.sh"
xcrun swiftc -swift-version 5 -parse-as-library -module-cache-path "$OUT/swift-cache" "${CORE[@]}" "$ROOT/tests/PluginRoutineTests.swift" -o "$OUT/plugin-routine-tests"
"$OUT/plugin-routine-tests"
"$ROOT/scripts/test-preferences.sh"

"$ROOT/scripts/test-markdown.sh"

"$ROOT/scripts/test-images.sh"

"$ROOT/scripts/test-telemetry.sh"

"$ROOT/scripts/test-agent-reports.sh"

"$ROOT/scripts/test-scroll-journal.sh"

"$ROOT/scripts/test-terminal-artifacts.sh"

"$ROOT/scripts/test-presentation.sh"

"$ROOT/scripts/test-manual-mcp.sh"

"$ROOT/scripts/test-tool-result-ownership.sh"

# Exercise real bundled engine transport; Intel reports its capability skip.
"$ROOT/scripts/test-engine-framing.sh"
"$ROOT/scripts/test-store-framing.sh"

"$ROOT/scripts/test-hook-stdin.sh"
"$ROOT/scripts/test-hook-policy.sh"
"$ROOT/scripts/test-hook-transport.sh"
"$ROOT/scripts/test-hook-store-denial.sh"

# Keep diagnostics only on failure; all three drivers require observed outcomes.
TE04_EVIDENCE="$(mktemp -d "$OUT/hook-cleanup.XXXXXX")"
if ! (
  mkdir "$TE04_EVIDENCE/required" &&
  "$ROOT/scripts/test-hook-helper-required.sh" "$TE04_EVIDENCE/required" &&
  "$ROOT/scripts/test-hook-descendants.sh" "$TE04_EVIDENCE/descendants" &&
  "$ROOT/scripts/test-hook-cleanup.sh" "$TE04_EVIDENCE/natural" "$ROOT/.build/hook-descendants-$(uname -m)/suc-studio-command"
); then
  echo "TE04 evidence retained: $TE04_EVIDENCE" >&2
  exit 1
fi
echo "PASS TE04 hook launcher qualification complete"
rm -rf "$TE04_EVIDENCE"
