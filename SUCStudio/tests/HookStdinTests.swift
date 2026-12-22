import Foundation
import Darwin

@main struct HookStdinTests {
    static let reason = "TE01_VALID_DENIAL"
    static func quote(_ value: String) -> String { "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'" }
    static func errorDetails(_ error: NSError, depth: Int = 0) -> [String: Any] {
        var value: [String: Any] = ["domain": error.domain, "code": error.code, "description": error.localizedDescription]
        if let underlying = error.userInfo[NSUnderlyingErrorKey] as? NSError {
            if depth < 2 { value["underlying"] = errorDetails(underlying, depth: depth + 1) }
            else { value["underlying_truncated"] = true }
        }
        return value
    }
    @MainActor static func main() async throws {
        let mode = CommandLine.arguments[1]
        let fixture = CommandLine.arguments[2]
        let root = URL(fileURLWithPath: CommandLine.arguments[3], isDirectory: true)
        let helper = URL(fileURLWithPath: CommandLine.arguments[4])
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        let prompt = mode == "direct-small" ? "Small valid prompt" : String(repeating: "x", count: 900_000)
        precondition(prompt.utf8.count < 1_000_000)
        let payload: [String: Any] = ["hook_event_name": "UserPromptSubmit", "prompt": prompt]
        let wire = try JSONSerialization.data(withJSONObject: payload)
        let expected = try HookDefinition.outcome(stdout: "{\"decision\":\"block\",\"reason\":\"\(reason)\"}", stderr: "", status: 0, event: "UserPromptSubmit")
        precondition(expected.deny == reason)
        let command = "exec /usr/bin/python3 " + quote(fixture) + " " + quote(root.path)
        var deny: String?, runError: String?, status: Int32?, observedStdout: String?
        var structuredError: [String: Any]?
        if mode == "invoke" {
            let store = StudioStore(storageURL: root.appendingPathComponent("archive.json"))
            store.schedulingEnabled = false
            store.mutateSelected { $0.workspacePath = root.path }
            let hook = StudioHook(name: "TE01 stdin", event: "UserPromptSubmit", command: command, enabled: true)
            store.archive.settings.hooks = [hook]
            store.reviewHook(hook)
            let result = await store.invokeHooks("UserPromptSubmit", session: store.selected!, extra: ["prompt": prompt], helperURL: helper)
            deny = result.deny
            print("TE01 invoke: trusted=\(HookDefinition.trusted(store.archive.settings.hooks![0])), journal=\(store.operationJournal.entries.last?.state ?? "none"), deny=\(deny ?? "nil")")
        } else {
            let runner = HookCommandRunner()
            do {
                let output = try await runner.run(command, input: wire, root: root, environment: [:], timeout: 3, helper: helper)
                status = output.2; observedStdout = output.0
                deny = try HookDefinition.outcome(stdout: output.0, stderr: output.1, status: output.2, event: "UserPromptSubmit").deny
            } catch {
                runError = error.localizedDescription
                structuredError = errorDetails(error as NSError)
                runner.cancel()
            }
        }
        // Fixture has no descendants. Bound the observation of its exit before any verdict.
        var fixtureExited = false
        if let text = try? String(contentsOf: root.appendingPathComponent("fixture-pid"), encoding: .utf8), let pid = Int32(text) {
            let deadline = Date().addingTimeInterval(2)
            repeat {
                if kill(pid, 0) == -1 && errno == ESRCH { fixtureExited = true; break }
                try await Task.sleep(nanoseconds: 5_000_000)
            } while Date() < deadline
        }
        let emitted = FileManager.default.fileExists(atPath: root.appendingPathComponent("output-emitted").path)
        let closed = FileManager.default.fileExists(atPath: root.appendingPathComponent("stdin-closed").path)
        let observation: [String: Any] = ["mode": mode, "prompt_bytes": prompt.utf8.count, "direct_wire_bytes": wire.count, "emitted": emitted, "stdin_closed": closed, "fixture_exited": fixtureExited, "deny": deny as Any? ?? NSNull(), "runner_error": runError as Any? ?? NSNull(), "runner_nserror": structuredError as Any? ?? NSNull(), "status": status as Any? ?? NSNull(), "stdout": observedStdout as Any? ?? NSNull()]
        let data = try JSONSerialization.data(withJSONObject: observation, options: [.sortedKeys, .prettyPrinted])
        try data.write(to: root.appendingPathComponent("observation.json"))
        print(String(decoding: data, as: UTF8.self)); fflush(stdout)
        guard emitted && closed && fixtureExited else { throw MCPConnection.failure("INCONCLUSIVE TE01: emission/closure/cleanup not proven") }
        guard deny == reason else { throw MCPConnection.failure("TE01 RED: valid emitted denial lost before caller outcome") }
        print("PASS TE01 \(mode): valid emitted denial preserved")
    }
}
