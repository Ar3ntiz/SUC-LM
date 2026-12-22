import Foundation
import Darwin

@main struct HookPolicyTests {
    static let reason = "TE01_POLICY_DENY"
    static func quote(_ text: String) -> String { "'" + text.replacingOccurrences(of: "'", with: "'\\''") + "'" }
    static func details(_ error: NSError, depth: Int = 0) -> [String: Any] {
        var result: [String: Any] = ["domain": error.domain, "code": error.code]
        if depth < 2, let underlying = error.userInfo[NSUnderlyingErrorKey] as? NSError { result["underlying"] = details(underlying, depth: depth + 1) }
        return result
    }
    static func recognizerTests() {
        let posix = NSError(domain: NSPOSIXErrorDomain, code: Int(EPIPE))
        func wrap(_ error: NSError) -> NSError { NSError(domain: NSCocoaErrorDomain, code: 512, userInfo: [NSUnderlyingErrorKey: error]) }
        precondition(HookStdinFailure.recognizing(posix)?.posixCode == EPIPE)
        precondition(HookStdinFailure.recognizing(wrap(posix))?.posixCode == EPIPE)
        precondition(HookStdinFailure.recognizing(wrap(wrap(posix)))?.posixCode == EPIPE)
        precondition(HookStdinFailure.recognizing(wrap(wrap(wrap(posix)))) == nil)
        precondition(HookStdinFailure.recognizing(NSError(domain: "WrongDomain", code: Int(EPIPE))) == nil)
        precondition(HookStdinFailure.recognizing(NSError(domain: NSCocoaErrorDomain, code: 512)) == nil)
        precondition(HookStdinFailure.recognizing(wrap(NSError(domain: "WrongDomain", code: Int(EPIPE)))) == nil)
        precondition(HookStdinFailure.recognizing(NSError(domain: NSPOSIXErrorDomain, code: Int(EBADF))) == nil)
        print("PASS TE01 production recognizer: strict POSIX domain/code, direct/chain and max-two bound")
    }
    static func fields(_ outcome: HookOutcome) -> [String: Any] {
        ["context": outcome.context, "deny": outcome.deny as Any? ?? NSNull(), "permission": outcome.permission as Any? ?? NSNull(), "updatedInput": outcome.updatedInput as Any? ?? NSNull(), "replacement": outcome.replacement as Any? ?? NSNull(), "continuation": outcome.continuation as Any? ?? NSNull()]
    }
    static func canonical(_ value: [String: Any]) throws -> Data { try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]) }
    @MainActor static func fixtureExited(_ root: URL) async throws -> Bool {
        guard let text = try? String(contentsOf: root.appendingPathComponent("fixture-pid"), encoding: .utf8), let pid = Int32(text) else { return false }
        let deadline = Date().addingTimeInterval(2)
        repeat {
            if kill(pid, 0) == -1 && errno == ESRCH { return true }
            try await Task.sleep(nanoseconds: 5_000_000)
        } while Date() < deadline
        return false
    }
    @MainActor static func main() async throws {
        recognizerTests()
        let kind = CommandLine.arguments[1], mode = CommandLine.arguments[2], fixture = CommandLine.arguments[3]
        let root = URL(fileURLWithPath: CommandLine.arguments[4], isDirectory: true)
        let helper = URL(fileURLWithPath: CommandLine.arguments[5])
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        let event: String
        let response: [String: Any]
        switch kind {
        case "deny-pre":
            event = "PreToolUse"; response = ["hookSpecificOutput": ["hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason, "additionalContext": "ACCESSORY_CONTEXT"]]
        case "deny-user":
            event = "UserPromptSubmit"; response = ["decision": "block", "reason": reason, "systemMessage": "ACCESSORY_CONTEXT"]
        case "deny-permission":
            event = "PermissionRequest"; response = ["hookSpecificOutput": ["hookEventName": "PermissionRequest", "decision": ["behavior": "deny", "message": reason], "additionalContext": "ACCESSORY_CONTEXT"]]
        case "grant":
            event = "PermissionRequest"; response = ["hookSpecificOutput": ["hookEventName": "PermissionRequest", "decision": ["behavior": "allow"]]]
        case "updated-input":
            event = "PreToolUse"; response = ["hookSpecificOutput": ["hookEventName": "PreToolUse", "permissionDecision": "allow", "updatedInput": ["path": "fixture.txt", "content": "UPDATED_CONTENT"]]]
        case "context":
            event = "UserPromptSubmit"; response = ["systemMessage": "USER_CONTEXT"]
        case "replacement":
            event = "PostToolUse"; response = ["decision": "block", "reason": "REPLACEMENT"]
        case "continuation":
            event = "Stop"; response = ["decision": "block", "reason": "CONTINUATION"]
        default: throw MCPConnection.failure("Unknown policy fixture case")
        }
        precondition(["read", "close"].contains(mode))
        let responseData = try canonical(response)
        let full = try HookDefinition.outcome(stdout: String(decoding: responseData, as: UTF8.self), stderr: "", status: 0, event: event)
        var expected = full
        if mode == "close" {
            expected = HookOutcome()
            if let deny = full.deny { expected.deny = deny; expected.permission = full.permission == false ? false : nil }
        }
        var extra = [String: Any](), action: WorkspaceAction?
        let large = String(repeating: "x", count: 900_000)
        if ["PreToolUse", "PermissionRequest"].contains(event) {
            // A valid write_file proposal, below the actual tool's 128 KiB content cap.
            action = WorkspaceAction(name: "write_file", arguments: ["path": "fixture.txt", "content": String(repeating: "x", count: 90_000)])
        } else if event == "UserPromptSubmit" { extra["prompt"] = large }
        else if event == "PostToolUse" { action = WorkspaceAction(name: "read_file", arguments: ["path": "fixture.txt"]); extra["tool_response"] = large }
        else { extra["last_assistant_message"] = large; extra["stop_hook_active"] = false }
        let toolInput = try JSONSerialization.data(withJSONObject: action?.arguments ?? [:])
        // Numeric budget only: never log environment values. Avoid an ARG_MAX startup failure.
        let inheritedBytes = ProcessInfo.processInfo.environment.reduce(0) { $0 + $1.key.utf8.count + $1.value.utf8.count + 2 }
        let execBudget = inheritedBytes + toolInput.count + fixture.utf8.count + root.path.utf8.count + 16_384
        guard execBudget < Int(sysconf(_SC_ARG_MAX)) else { throw MCPConnection.failure("INCONCLUSIVE policy: argv/environment budget") }
        let responseFile = root.appendingPathComponent("response.json"); try responseData.write(to: responseFile)
        func command(_ folder: URL) -> String { "exec /usr/bin/python3 " + quote(fixture) + " " + quote(folder.path) + " " + quote(responseFile.path) + " " + quote(mode) }
        var directError: [String: Any]?, directEPIPE = false
        var directStatus: Int32?, directStdout: String?, directStdoutValid = false
        var directFailure: [String: Any]?
        if mode == "close" {
            let folder = root.appendingPathComponent("direct", isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
            var directInput: [String: Any] = ["hook_event_name": event]; directInput.merge(extra, uniquingKeysWith: { $1 })
            if let action { directInput["tool_input"] = action.arguments }
            let runner = HookCommandRunner()
            do {
                let output = try await runner.run(command(folder), input: canonical(directInput), root: folder, environment: [:], timeout: 3, helper: helper)
                directStatus = output.status; directStdout = output.stdout
                directEPIPE = output.stdinFailure?.posixCode == EPIPE
                if let failure = output.stdinFailure { directFailure = ["posix_code": failure.posixCode, "detail": failure.detail] }
                directStdoutValid = Data(output.stdout.utf8) == responseData
            } catch { directError = details(error as NSError); runner.cancel() }
            let exited = try await fixtureExited(folder)
            let directSnapshot: [String: Any] = ["error": directError as Any? ?? NSNull(), "status": directStatus as Any? ?? NSNull(), "stdout": directStdout as Any? ?? NSNull(), "stdout_matches_response": directStdoutValid, "stdin_failure": directFailure as Any? ?? NSNull(), "fixture_exited": exited]
            try canonical(directSnapshot).write(to: folder.appendingPathComponent("returned.json"))
            guard directEPIPE && directStatus == 0 && directStdoutValid && directError == nil && exited && FileManager.default.fileExists(atPath: folder.appendingPathComponent("output-emitted").path) else { throw MCPConnection.failure("INCONCLUSIVE policy: returned status0/EPIPE metadata/stdout/cleanup not proven") }
        }
        let folder = root.appendingPathComponent("invoke", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        let store = StudioStore(storageURL: folder.appendingPathComponent("archive.json"))
        store.schedulingEnabled = false; store.mutateSelected { $0.workspacePath = folder.path }
        var hook = StudioHook(name: "TE01 policy " + kind, event: event, command: command(folder), enabled: true)
        hook.timeout = 3
        store.archive.settings.hooks = [hook]; store.reviewHook(hook)
        let result = await store.invokeHooks(event, session: store.selected!, action: action, extra: extra, helperURL: helper)
        let exited = try await fixtureExited(folder)
        let emitted = FileManager.default.fileExists(atPath: folder.appendingPathComponent("output-emitted").path)
        let closedMarker = FileManager.default.fileExists(atPath: folder.appendingPathComponent("stdin-closed").path)
        let journal = store.operationJournal.entries.last?.state ?? "none"
        let match = try canonical(fields(result)) == canonical(fields(expected))
        let observation: [String: Any] = ["kind": kind, "mode": mode, "event": event, "direct_epipe": directEPIPE, "direct_error": directError as Any? ?? NSNull(), "direct_status": directStatus as Any? ?? NSNull(), "direct_stdout_matches_response": directStdoutValid, "direct_stdin_failure": directFailure as Any? ?? NSNull(), "actual": fields(result), "expected": fields(expected), "matches": match, "emitted": emitted, "stdin_closed_marker": closedMarker, "fixture_exited": exited, "journal": journal, "stdin_diagnostic_logged": store.logs.contains { $0.contains("stdin non completato (EPIPE)") }, "exec_budget_bytes": execBudget, "arg_max": Int(sysconf(_SC_ARG_MAX))]
        try canonical(observation).write(to: root.appendingPathComponent("observation.json"))
        print(String(decoding: try canonical(observation), as: UTF8.self)); fflush(stdout)
        guard emitted && exited && (mode == "read" ? journal == "Completata" : journal == "Errore" && store.logs.contains { $0.contains("stdin non completato (EPIPE)") }) else { throw MCPConnection.failure("INCONCLUSIVE policy: integrated transport/emission/cleanup not established") }
        guard match else { throw MCPConnection.failure("TE01 POLICY RED: valid denial missing after write EPIPE") }
        print("PASS TE01 policy \(kind) \(mode)")
    }
}
