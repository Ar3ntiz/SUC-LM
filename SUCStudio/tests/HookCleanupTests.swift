import Foundation
import Darwin

@main struct HookCleanupTests {
    static func quote(_ value: String) -> String { "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'" }
    static func alive(_ pid: Int32) -> Bool { kill(pid, 0) == 0 || errno != ESRCH }
    static func object(_ url: URL) throws -> [String: Any] { try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any] }
    static func save(_ value: [String: Any], _ url: URL) throws { try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted]).write(to: url, options: .atomic) }
    @MainActor static func wait(_ seconds: Double, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while !condition() && Date() < deadline { try? await Task.sleep(nanoseconds: 5_000_000) }
        return condition()
    }
    @MainActor static func main() async throws {
        // The driver already resolved symlinks; keep these exact paths in kernel argv.
        let fixture = CommandLine.arguments[1], rootPath = CommandLine.arguments[2]
        let root = URL(fileURLWithPath: rootPath, isDirectory: true)
        let token = CommandLine.arguments[3]
        let mode = CommandLine.arguments.count > 4 ? CommandLine.arguments[4] : "fallback"
        guard ["fallback", "helper"].contains(mode) else { throw MCPConnection.failure("INCONCLUSIVE TE04: unsupported mode") }
        let resolved = StudioStore.commandHelper
        let helper = mode == "helper" ? URL(fileURLWithPath: CommandLine.arguments[5]) : resolved
        if mode == "fallback" { guard helper == nil else { throw MCPConnection.failure("INCONCLUSIVE TE04: fallback resolver is not nil") } }
        else { guard let helper, FileManager.default.isExecutableFile(atPath: helper.path) else { throw MCPConnection.failure("INCONCLUSIVE TE04: explicit helper not executable") } }
        let base = "/usr/bin/python3 " + quote(fixture)
        // Explicit final exit prevents zsh's last-command exec optimization.
        let command = base + " child " + quote(rootPath) + " " + quote(token) + " &\n" + base + " shell " + quote(rootPath) + " " + quote(token) + " \"$$\" \"$PPID\"\nexit 0"
        try command.write(to: root.appendingPathComponent("shell-command.txt"), atomically: true, encoding: .utf8)
        try save(["mode": mode, "resolver_nil": resolved == nil, "explicit_helper": helper?.path as Any? ?? NSNull(), "bundle": Bundle.main.bundleURL.path, "test_pid": getpid(), "token": token, "fixture": fixture, "root": rootPath, "runner_timeout_seconds": 5, "observation_bound_seconds": 6], root.appendingPathComponent("setup.json"))
        let runner = HookCommandRunner()
        var returned = false, outputStatus: Int32?, outputStdout: String?, outputStderr: String?, runError: String?
        let task = Task { @MainActor in
            do {
                let output = try await runner.run(command, input: Data(), root: root, environment: [:], timeout: 5, helper: helper)
                outputStatus = output.status; outputStdout = output.stdout; outputStderr = output.stderr
            } catch { runError = error.localizedDescription }
            returned = true
        }
        let admitted = await wait(4) { FileManager.default.fileExists(atPath: root.appendingPathComponent("driver-admission-verified").path) }
        guard admitted else {
            try Data().write(to: root.appendingPathComponent("shell-release")); try Data().write(to: root.appendingPathComponent("child-release"))
            throw MCPConnection.failure("INCONCLUSIVE TE04: real topology not admitted before command deadline")
        }
        let shell = try object(root.appendingPathComponent("shell.json")), child = try object(root.appendingPathComponent("child.json")), observer = try object(root.appendingPathComponent("observer.json"))
        guard let shellPID = (shell["pid"] as? NSNumber)?.int32Value, let childPID = (child["pid"] as? NSNumber)?.int32Value, let observerPID = (observer["pid"] as? NSNumber)?.int32Value,
              child["token"] as? String == token, child["fixture"] as? String == fixture,
              child["stdout_fifo"] as? Bool == true, child["stderr_fifo"] as? Bool == true else { throw MCPConnection.failure("INCONCLUSIVE TE04: invalid identity/pipe setup") }
        let childAliveAtAdmission = alive(childPID)
        try Data().write(to: root.appendingPathComponent("shell-release"))
        let parentExited = await wait(2) { !alive(shellPID) }
        let observerExited = !alive(observerPID)
        let beforeBound = Date()
        if mode == "helper" { _ = await wait(6) { returned && !alive(childPID) && !alive(shellPID) && !alive(observerPID) } }
        else { _ = await wait(6) { returned } }
        let childAlive = alive(childPID)
        let snapshot: [String: Any] = ["mode": mode, "explicit_helper": helper?.path as Any? ?? NSNull(), "child_alive_at_admission": childAliveAtAdmission, "runtime_cleanup_before_release": returned && !childAlive && !alive(shellPID) && !alive(observerPID), "admitted": admitted, "resolver_nil": resolved == nil, "shell": shell, "child": child, "observer": observer, "shell_exited": parentExited, "observer_exited": observerExited, "child_alive_before_release": childAlive, "task_returned_before_release": returned, "bound_seconds": 6, "elapsed_after_parent_observation": Date().timeIntervalSince(beforeBound), "error_before_release": runError as Any? ?? NSNull()]
        try save(snapshot, root.appendingPathComponent("snapshot.json"))
        print("TE04 natural snapshot: mode=\(mode), shell_exited=\(parentExited), observer_exited=\(observerExited), child_alive=\(childAlive), task_returned=\(returned), resolver_nil=\(resolved == nil)")
        fflush(stdout)
        // Safety cleanup, never counted as runtime completion/cleanup.
        try Data().write(to: root.appendingPathComponent("child-release"))
        let cleaned = await wait(3) { returned && !alive(childPID) && !alive(shellPID) && !alive(observerPID) }
        if returned { await task.value }
        try save(["cooperative_cleanup": cleaned, "runner_returned_after_release": returned, "shell_exited": !alive(shellPID), "observer_exited": !alive(observerPID), "child_exited": !alive(childPID), "returned_status": outputStatus as Any? ?? NSNull(), "returned_stdout": outputStdout as Any? ?? NSNull(), "returned_stderr": outputStderr as Any? ?? NSNull(), "runner_error": runError as Any? ?? NSNull()], root.appendingPathComponent("cleanup.json"))
        if mode == "helper" {
            guard parentExited && observerExited && childAliveAtAdmission && cleaned else { throw MCPConnection.failure("INCONCLUSIVE TE04 helper: natural admission/owned fixture cleanup not proven") }
            guard snapshot["runtime_cleanup_before_release"] as? Bool == true && outputStatus == 0 && runError == nil && outputStdout == "TE04_CHILD_STDOUT\n" && outputStderr == "TE04_CHILD_STDERR\n" else { throw MCPConnection.failure("TE04 RED helper: runtime did not return and clean owned descendants before external release") }
            print("PASS TE04 helper natural: actual helper cleaned all admitted processes and returned before safety release")
            return
        }
        guard parentExited && observerExited && childAlive && cleaned else { throw MCPConnection.failure("INCONCLUSIVE TE04: natural exit/owned fixture cleanup not proven") }
        guard snapshot["task_returned_before_release"] as? Bool == true else { throw MCPConnection.failure("TE04 RED: fallback task remained pending after direct shell exit while child held pipe writers; unblocked only by fixture release") }
        throw MCPConnection.failure("TE04 RED: runner returned but retained a live child before external release")
    }
}
