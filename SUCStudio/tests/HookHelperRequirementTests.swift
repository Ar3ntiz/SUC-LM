import Foundation
import Darwin

@main struct HookHelperRequirementTests {
    static func quote(_ value: String) -> String { "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'" }
    static func fields(_ value: HookOutcome) -> [String: Any] {
        ["context": value.context, "deny": value.deny as Any? ?? NSNull(), "permission": value.permission as Any? ?? NSNull(), "updatedInput": value.updatedInput as Any? ?? NSNull(), "replacement": value.replacement as Any? ?? NSNull(), "continuation": value.continuation as Any? ?? NSNull()]
    }
    static func data(_ value: [String: Any]) throws -> Data { try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted]) }
    @MainActor static func main() async throws {
        let mode = CommandLine.arguments[1], fixture = CommandLine.arguments[2]
        let root = URL(fileURLWithPath: CommandLine.arguments[3], isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        guard ["nil-empty", "nil-normal", "missing-path", "non-executable", "invoke"].contains(mode) else { throw MCPConnection.failure("Unknown helper requirement case") }
        let command = "exec /usr/bin/python3 " + quote(fixture) + " " + quote(root.path)
        let input = mode == "nil-empty" ? Data() : Data(#"{"prompt":"synthetic input"}"#.utf8)
        var helper: URL?
        if mode == "missing-path" { helper = root.appendingPathComponent("absent-command-helper") }
        if mode == "non-executable" {
            let file = root.appendingPathComponent("plain-not-executable")
            guard FileManager.default.createFile(atPath: file.path, contents: Data("synthetic non-executable".utf8), attributes: [.posixPermissions: 0o600]), !FileManager.default.isExecutableFile(atPath: file.path) else { throw MCPConnection.failure("INCONCLUSIVE TE04: non-executable setup") }
            helper = file
        }
        let resolved = StudioStore.commandHelper
        var returned = false, status: Int32?, stdoutText: String?, stdinFailure: Int32?, runError: [String: Any]?
        var outcome: [String: Any]?, journal: String?, trusted: Bool?
        let start = Date()
        if mode == "invoke" {
            guard resolved == nil else { throw MCPConnection.failure("INCONCLUSIVE TE04: actual Bundle resolver not nil") }
            let store = StudioStore(storageURL: root.appendingPathComponent("archive.json"))
            store.schedulingEnabled = false; store.mutateSelected { $0.workspacePath = root.path; $0.approvalMode = "manual" }
            var hook = StudioHook(name: "TE04 helper requirement", event: "PermissionRequest", command: command, enabled: true)
            hook.timeout = 2
            store.archive.settings.hooks = [hook]; store.reviewHook(hook)
            trusted = HookDefinition.trusted(store.archive.settings.hooks![0])
            let result = await store.invokeHooks("PermissionRequest", session: store.selected!, action: WorkspaceAction(name: "read_file", arguments: ["path": "synthetic.txt"]))
            outcome = fields(result); journal = store.operationJournal.entries.last?.state
            returned = true
        } else {
            let runner = HookCommandRunner()
            do {
                let output = try await runner.run(command, input: input, root: root, environment: [:], timeout: 2, helper: helper)
                returned = true; status = output.status; stdoutText = output.stdout; stdinFailure = output.stdinFailure?.posixCode
            } catch {
                let value = error as NSError
                runError = ["domain": value.domain, "code": value.code, "description": value.localizedDescription]
                runner.cancel()
            }
        }
        let elapsed = Date().timeIntervalSince(start)
        let ran = FileManager.default.fileExists(atPath: root.appendingPathComponent("command-ran").path)
        let pidPath = root.appendingPathComponent("fixture-pid")
        let fixtureSeen = FileManager.default.fileExists(atPath: pidPath.path)
        var fixtureExited = !fixtureSeen
        if let text = try? String(contentsOf: pidPath, encoding: .utf8), let pid = Int32(text) {
            let deadline = Date().addingTimeInterval(2)
            repeat {
                if kill(pid, 0) == -1 && errno == ESRCH { fixtureExited = true; break }
                try await Task.sleep(nanoseconds: 5_000_000)
            } while Date() < deadline
        }
        let expectedEmpty = try data(fields(HookOutcome()))
        let expected = mode == "invoke" ? (try outcome.map { try data($0) } == expectedEmpty && journal == "Errore" && trusted == true && !ran) : (runError != nil && !returned && !ran)
        let observation: [String: Any] = ["case": mode, "command": command, "helper_argument": helper?.path as Any? ?? NSNull(), "bundle_resolver": resolved?.path as Any? ?? NSNull(), "input_bytes_direct": input.count, "returned": returned, "status": status as Any? ?? NSNull(), "stdout": stdoutText as Any? ?? NSNull(), "stdin_failure_code": stdinFailure as Any? ?? NSNull(), "error": runError as Any? ?? NSNull(), "outcome": outcome as Any? ?? NSNull(), "journal": journal as Any? ?? NSNull(), "trusted": trusted as Any? ?? NSNull(), "command_marker": ran, "fixture_pid_seen": fixtureSeen, "fixture_exited_or_not_started": fixtureExited, "elapsed_seconds": elapsed, "matches_helper_required_contract": expected]
        try data(observation).write(to: root.appendingPathComponent("observation.json"))
        print(String(decoding: try data(observation), as: UTF8.self)); fflush(stdout)
        guard fixtureExited && elapsed < 3 else { throw MCPConnection.failure("INCONCLUSIVE TE04: bounded completion or owned fixture cleanup missing") }
        guard expected else { throw MCPConnection.failure("TE04 HELPER REQUIRED RED: command ran or hook grant applied without helper") }
        print("PASS TE04 helper-required \(mode): bounded error/diagnostic and no command execution")
    }
}
