import Foundation
import AppKit
import CryptoKit
import Darwin

/// Calls sendMessage with the real bundled command helper and a separate engine
/// protocol fixture. Readable dummy model/tokenizer files satisfy the UI
/// guards without performing inference or setting modelState in the test.
@main struct HookStoreDenialTests {
    static let reason = "TE01_VALID_DENIAL"
    static func quote(_ value: String) -> String { "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'" }
    @MainActor static func wait(_ seconds: Double, until condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while !condition() && Date() < deadline { try? await Task.sleep(nanoseconds: 10_000_000) }
        return condition()
    }
    static func fixtureExited(_ root: URL) -> Bool {
        guard let text = try? String(contentsOf: root.appendingPathComponent("fixture-pid"), encoding: .utf8), let pid = Int32(text) else { return false }
        return kill(pid, 0) == -1 && errno == ESRCH
    }
    @MainActor static func main() async throws {
        guard StudioPlatform.localInferenceAvailable else {
            print("SKIP TE01 Store denial: native ARM local inference capability required")
            return
        }
        _ = NSApplication.shared
        guard let rootPath = ProcessInfo.processInfo.environment["TE01_HOOK_STORE_ROOT"] else {
            throw MCPConnection.failure("INCONCLUSIVE TE01 Store: fixture root missing")
        }
        let root = URL(fileURLWithPath: rootPath, isDirectory: true)
        let hookRoot = root.appendingPathComponent("hook", isDirectory: true)
        try FileManager.default.createDirectory(at: hookRoot, withIntermediateDirectories: false)
        let hookFixture = Bundle.main.bundleURL.appendingPathComponent("Contents/Resources/hook_stdin_fixture.py")
        guard FileManager.default.isReadableFile(atPath: hookFixture.path), StudioStore.commandHelper?.path == Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/suc-studio-command").path else {
            throw MCPConnection.failure("INCONCLUSIVE TE01 Store: requires frozen denial fixture and the bundled command helper")
        }
        let model = root.appendingPathComponent("dummy.suc1"), tokenizer = root.appendingPathComponent("dummy-tokenizer.json")
        try Data("TE01 protocol fixture; no weights".utf8).write(to: model)
        try Data("{}".utf8).write(to: tokenizer)
        let store = StudioStore(storageURL: root.appendingPathComponent("sessions.json"))
        store.schedulingEnabled = false
        store.archive.settings.chatBackend = "local"
        store.archive.settings.modelPath = model.path
        store.archive.settings.tokenizerPath = tokenizer.path
        store.archive.settings.context = 10_000_000
        store.archive.settings.hooks = []
        store.archive.settings.mcpServers = []
        store.archive.settings.routines = []
        store.loadModel()
        guard await wait(5, until: { store.modelReady && FileManager.default.fileExists(atPath: root.appendingPathComponent("engine-load-admitted.json").path) }) else {
            store.engine.shutdown(); _ = await wait(8, until: { store.engine.process == nil })
            throw MCPConnection.failure("INCONCLUSIVE TE01 Store: actual helper load event not admitted: \(store.error ?? "no diagnostic")")
        }
        let sessionID = store.selected!.id
        let prompt = String(repeating: "x", count: 900_000)
        let promptHash = SHA256.hash(data: Data(prompt.utf8)).map { String(format: "%02x", $0) }.joined()
        let command = "exec /usr/bin/python3 " + quote(hookFixture.path) + " " + quote(hookRoot.path)
        let hook = StudioHook(name: "TE01 Store stdin denial", event: "UserPromptSubmit", command: command, enabled: true, timeout: 3)
        store.archive.settings.hooks = [hook]
        store.reviewHook(hook)
        let trusted = store.archive.settings.hooks?.first.map { HookDefinition.trusted($0) } == true
        store.mutateSession(sessionID) {
            $0.workspacePath = root.path
            $0.agentEnabled = false
            $0.contextWindow = 10_000_000
            $0.maxTokens = 64
            $0.thinking = false
            $0.autoCompact = false
            $0.draft = prompt
        }
        store.sendMessage(sessionID: sessionID)
        // sendMessage registers both synchronously before the hook Task can run.
        let actualRequestIDs = Array(store.requests.keys)
        let registered = actualRequestIDs.count == 1 && store.requestHookTasks.count == 1
        let emittedURL = hookRoot.appendingPathComponent("output-emitted")
        let settled = await wait(8, until: {
            FileManager.default.fileExists(atPath: emittedURL.path) && store.requests.isEmpty && store.requestHookTasks.isEmpty && !store.agentRuns.contains(sessionID)
        })
        let hookGone = await wait(2, until: { fixtureExited(hookRoot) })
        let session = store.archive.sessions.first { $0.id == sessionID }!
        let assistant = session.messages.filter { $0.role == "assistant" && !$0.isUIReport }
        let denied = assistant.count == 1 && assistant[0].state == "error" && assistant[0].text.contains(reason)
        let promptOnce = session.messages.filter { $0.role == "user" && $0.text == prompt }.count == 1
        let ownerFree = store.agentTurnStarts[sessionID] == nil && !store.agentRuns.contains(sessionID) && store.agentTasks[sessionID] == nil
        let emitted = FileManager.default.fileExists(atPath: emittedURL.path)
        let stdinClosed = FileManager.default.fileExists(atPath: hookRoot.appendingPathComponent("stdin-closed").path)
        let emittedData = (try? Data(contentsOf: hookRoot.appendingPathComponent("produced-stdout.json"))) ?? Data()
        let emittedWire = String(decoding: emittedData, as: UTF8.self)
        let emittedHash = SHA256.hash(data: emittedData).map { String(format: "%02x", $0) }.joined()
        // This checks the meaning of the actually emitted JSON under a successful
        // status. It does not claim to observe the hook process's real exit code.
        let emittedOutcome = try? HookDefinition.outcome(stdout: emittedWire, stderr: "", status: 0, event: "UserPromptSubmit")
        let emittedValidDeny = emittedOutcome?.deny == reason
        let generateData = try? Data(contentsOf: root.appendingPathComponent("engine-generates.json"))
        let generates = generateData.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [[String: Any]] }
        // Freeze all caller observations before shutdown; cleanup cannot create
        // the expected no-dispatch/error outcome on an incorrectly admitted turn.
        let snapshot: [String: Any] = [
            "registered_actual_request": registered, "request_ids": actualRequestIDs,
            "trusted_hook": trusted, "prompt_bytes": prompt.utf8.count, "prompt_sha256": promptHash,
            "settled_before_cleanup": settled, "emitted": emitted, "stdin_closed": stdinClosed,
            "emitted_wire_parses_as_deny_at_status_zero": emittedValidDeny,
            "deny_json_bytes": emittedData.count, "deny_json_sha256": emittedHash,
            "hook_process_exit_status": NSNull(), "hook_exited": hookGone,
            "engine_generates": generates as Any? ?? NSNull(), "denial_applied": denied,
            "assistant_states": assistant.map(\.state), "assistant_text": assistant.map(\.text),
            "prompt_preserved_once": promptOnce, "owner_free": ownerFree,
            "requests_before_cleanup": store.requests.count,
            "hook_tasks_before_cleanup": store.requestHookTasks.count,
            "model_ready_before_cleanup": store.modelReady,
            "hook_journal": store.operationJournal.entries.filter { $0.title == "Hook · " + hook.name }.map(\.state)
        ]
        store.engine.shutdown()
        let cleaned = await wait(8, until: { store.engine.process == nil })
        let data = try JSONSerialization.data(withJSONObject: snapshot, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: root.appendingPathComponent("observation.json"))
        print(String(decoding: data, as: UTF8.self)); fflush(stdout)
        guard cleaned else { throw MCPConnection.failure("INCONCLUSIVE TE01 Store: helper cleanup did not finish") }
        guard registered && trusted && emitted && hookGone && emittedValidDeny && generates != nil else {
            throw MCPConnection.failure("INCONCLUSIVE TE01 Store: hook admission/emission/closure or helper recording not established")
        }
        guard settled && stdinClosed && generates!.isEmpty && denied && promptOnce && ownerFree else {
            throw MCPConnection.failure("TE01 Store RED: valid emitted denial was not applied before engine dispatch")
        }
        print("PASS TE01 Store denial: real sendMessage blocked generation on valid hook denial before any engine generate; prompt preserved once and ownership released")
    }
}
