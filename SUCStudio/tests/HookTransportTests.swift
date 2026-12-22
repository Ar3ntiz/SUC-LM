import Foundation
import CryptoKit
import Darwin

private final class TransportWatchdog: @unchecked Sendable {
    private let lock = NSLock()
    private var armed = true
    func start(runner: HookCommandRunner, mode: String) {
        DispatchQueue.global().asyncAfter(deadline: .now() + 6) { [self] in
            lock.lock(); let fire = armed; lock.unlock()
            guard fire else { return }
            // Only the Process retained by this runner is cancelled. Exit70 is
            // INCONCLUSIVE; it does not certify that cleanup completed.
            runner.cancel()
            fputs("INCONCLUSIVE TE01 transport \(mode): six-second watchdog; owned runner cancelled, cleanup not certified\n", stderr)
            fflush(stderr)
            _exit(70)
        }
    }
    func disarm() { lock.lock(); armed = false; lock.unlock() }
}

@main struct HookTransportTests {
    static let modes = ["slow-read", "dual-output", "empty-close", "status2", "exit3", "invalid-json", "timeout-write", "cancel-write", "timeout-after-epipe", "cancel-after-epipe", "launch-error", "missing-command"]
    static func quote(_ value: String) -> String { "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'" }
    static func hash(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
    static func exited(_ root: URL) -> Bool {
        guard let text = try? String(contentsOf: root.appendingPathComponent("fixture-pid"), encoding: .utf8), let pid = Int32(text) else { return false }
        return kill(pid, 0) == -1 && errno == ESRCH
    }
    static func errorFields(_ error: NSError) -> [String: Any] {
        ["domain": error.domain, "code": error.code, "description": error.localizedDescription]
    }
    @MainActor static func wait(_ seconds: Double, until condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while !condition() && Date() < deadline { try? await Task.sleep(nanoseconds: 5_000_000) }
        return condition()
    }
    @MainActor static func main() async throws {
        let mode = CommandLine.arguments[1], fixture = CommandLine.arguments[2]
        let root = URL(fileURLWithPath: CommandLine.arguments[3], isDirectory: true)
        let helper = URL(fileURLWithPath: CommandLine.arguments[4])
        guard modes.contains(mode) else { throw MCPConnection.failure("Unknown TE01 transport case") }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        let input = mode == "empty-close" ? Data() : Data(repeating: 120, count: 900_000)
        let missingCommand = root.appendingPathComponent("missing-executable-directory/te01-command")
        guard mode != "missing-command" || !FileManager.default.fileExists(atPath: missingCommand.path) else {
            throw MCPConnection.failure("INCONCLUSIVE TE01 transport: missing-command target unexpectedly exists")
        }
        let command = mode == "missing-command" ? "exec " + quote(missingCommand.path) : "exec /usr/bin/python3 " + quote(fixture) + " " + quote(mode) + " " + quote(root.path)
        let runner = HookCommandRunner(), watchdog = TransportWatchdog()
        watchdog.start(runner: runner, mode: mode)
        defer { watchdog.disarm() }
        let timeoutCase = mode.hasPrefix("timeout-")
        let cancellationCase = mode.hasPrefix("cancel-")
        let workingRoot = mode == "launch-error" ? root.appendingPathComponent("not-created", isDirectory: true) : root
        var output: (stdout: String, stderr: String, status: Int32, stdinFailure: HookStdinFailure?)?
        var runError: [String: Any]?, finished = false
        let started = Date()
        let task = Task { @MainActor in
            do { output = try await runner.run(command, input: input, root: workingRoot, environment: [:], timeout: timeoutCase ? 1 : 3, helper: helper) }
            catch { runError = errorFields(error as NSError) }
            finished = true
        }
        let phaseName = mode.hasSuffix("after-epipe") ? "stdin-closed" : "stdin-held-open"
        var phaseAdmitted = true, returnedBeforeCancel = false
        if cancellationCase {
            phaseAdmitted = await wait(2, until: { FileManager.default.fileExists(atPath: root.appendingPathComponent(phaseName).path) || finished })
                && FileManager.default.fileExists(atPath: root.appendingPathComponent(phaseName).path)
            // A bounded scheduling opportunity after the real child marker. We do
            // not claim to observe the internal write-error recognizer on throw.
            try await Task.sleep(nanoseconds: 50_000_000)
            returnedBeforeCancel = finished
            task.cancel()
        }
        await task.value
        let duration = Date().timeIntervalSince(started)
        // Cleanup is attempted before every assertion, including unexpected
        // success. No global signal policy or other process is modified.
        runner.cancel()
        let noFixture = !FileManager.default.fileExists(atPath: root.appendingPathComponent("fixture-pid").path)
        // missing-command launches the shell through the real helper in a valid cwd; its
        // returned status proves shell exit, without inventing a Python PID.
        let noPythonFixture = ["launch-error", "missing-command"].contains(mode)
        let fixtureGone = noPythonFixture ? noFixture : await wait(1, until: { exited(root) })
        let closed = FileManager.default.fileExists(atPath: root.appendingPathComponent("stdin-closed").path)
        let held = FileManager.default.fileExists(atPath: root.appendingPathComponent("stdin-held-open").path)
        let readData = try? Data(contentsOf: root.appendingPathComponent("input.json"))
        let readInfo = readData.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let inputMatches = readInfo?["bytes"] as? Int == input.count && readInfo?["sha256"] as? String == hash(input)
        var parserError: [String: Any]?, deny: String?, permission: Bool?, context = [String]()
        if let output, ["status2", "exit3", "invalid-json", "missing-command"].contains(mode) {
            do {
                let parsed = try HookDefinition.outcome(stdout: output.stdout, stderr: output.stderr, status: output.status, event: "UserPromptSubmit")
                deny = parsed.deny; permission = parsed.permission; context = parsed.context
            } catch { parserError = errorFields(error as NSError) }
        }
        let producedData = try? Data(contentsOf: root.appendingPathComponent("output-produced.json"))
        let produced = producedData.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let observation: [String: Any] = [
            "case": mode, "input_bytes": input.count, "input_sha256": hash(input),
            "duration_seconds": duration, "phase_marker": cancellationCase ? phaseName : "not-required",
            "phase_admitted": phaseAdmitted, "returned_before_cancel": returnedBeforeCancel,
            "fixture_exited": fixtureGone, "python_fixture_not_launched": noPythonFixture && noFixture,
            "stdin_closed_marker": closed, "stdin_held_open_marker": held,
            "input_read": readInfo as Any? ?? NSNull(), "input_read_matches": inputMatches,
            "output_produced": produced as Any? ?? NSNull(),
            "status": output?.status as Any? ?? NSNull(), "stdin_failure_code": output?.stdinFailure?.posixCode as Any? ?? NSNull(),
            "stdout_bytes": output.map { $0.stdout.utf8.count } as Any? ?? NSNull(),
            "stderr_bytes": output.map { $0.stderr.utf8.count } as Any? ?? NSNull(),
            "stdout_sha256": output.map { hash(Data($0.stdout.utf8)) } as Any? ?? NSNull(),
            "stderr_sha256": output.map { hash(Data($0.stderr.utf8)) } as Any? ?? NSNull(),
            "runner_error": runError as Any? ?? NSNull(), "parser_error": parserError as Any? ?? NSNull(),
            "parsed_deny": deny as Any? ?? NSNull(), "parsed_permission": permission as Any? ?? NSNull(), "parsed_context": context
        ]
        let data = try JSONSerialization.data(withJSONObject: observation, options: [.sortedKeys, .prettyPrinted])
        try data.write(to: root.appendingPathComponent("observation.json"))
        print(String(decoding: data, as: UTF8.self)); fflush(stdout)
        guard fixtureGone else { throw MCPConnection.failure("INCONCLUSIVE TE01 transport: own fixture cleanup not proven") }
        if timeoutCase || cancellationCase {
            let expectedMarker = mode.hasSuffix("after-epipe") ? closed : held
            guard expectedMarker && phaseAdmitted && !returnedBeforeCancel else { throw MCPConnection.failure("INCONCLUSIVE TE01 transport: requested stop phase not admitted") }
            guard output == nil && runError != nil else { throw MCPConnection.failure("TE01 transport: stop recovered a result instead of failing") }
        } else if mode == "launch-error" {
            guard output == nil && runError != nil && noFixture else { throw MCPConnection.failure("TE01 transport: missing cwd did not fail before child launch") }
        } else {
            guard let output, runError == nil else { throw MCPConnection.failure("TE01 transport: successful fixture unexpectedly threw") }
            switch mode {
            case "slow-read":
                guard output.status == 0 && output.stdinFailure == nil && inputMatches && output.stdout == "{\"systemMessage\":\"READ_COMPLETE\"}\n" && output.stderr.isEmpty else { throw MCPConnection.failure("TE01 transport: slow complete input changed") }
            case "dual-output":
                guard output.status == 0 && output.stdinFailure == nil && inputMatches && produced?["stdout_bytes"] as? Int == 384 * 1024 && produced?["stderr_bytes"] as? Int == 384 * 1024 && output.stdout == String(repeating: "A", count: 256 * 1024) && output.stderr == String(repeating: "B", count: 256 * 1024) else { throw MCPConnection.failure("TE01 transport: concurrent output drain/caps changed") }
            case "empty-close":
                guard output.status == 0 && output.stdinFailure == nil && closed && output.stdout == "{\"plugins\":[]}\n" && output.stderr.isEmpty else { throw MCPConnection.failure("TE01 transport: empty-input compatibility changed") }
            case "status2":
                guard output.status == 2 && output.stdinFailure?.posixCode == EPIPE && closed && deny == "TE01_TRANSPORT_STDERR_DENY" && permission == false && parserError == nil else { throw MCPConnection.failure("TE01 transport: real status2 denial changed") }
            case "exit3":
                guard output.status == 3 && output.stdinFailure?.posixCode == EPIPE && closed && parserError != nil && deny == nil else { throw MCPConnection.failure("TE01 transport: real exit3 error changed") }
            case "missing-command":
                guard output.status == 127 && !output.stderr.isEmpty && output.stdinFailure?.posixCode == EPIPE && noFixture && parserError != nil && deny == nil && context.isEmpty else { throw MCPConnection.failure("TE01 transport: real missing-command shell failure changed") }
            case "invalid-json":
                // Existing parser contract: successful non-JSON UserPromptSubmit
                // output is plaintext context. executeHook policy is tested elsewhere.
                guard output.status == 0 && output.stdinFailure?.posixCode == EPIPE && closed && parserError == nil && deny == nil && context == ["{invalid-json"] else { throw MCPConnection.failure("TE01 transport: non-JSON parser contract changed") }
            default: throw MCPConnection.failure("Unhandled TE01 transport case")
            }
        }
        print("PASS TE01 transport \(mode): actual transport/parser outcome and own fixture cleanup verified")
    }
}
