import Foundation
import Darwin

@MainActor private final class BeforeRunGate {
    var reached = false
    private var continuation: CheckedContinuation<Void, Never>?
    func wait() async { await withCheckedContinuation { continuation = $0; reached = true } }
    func release() { continuation?.resume(); continuation = nil }
}

@main struct HookDescendantsTests {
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
        let mode = CommandLine.arguments[1]
        // The driver already resolved symlinks; keep these exact paths in kernel argv.
        let fixture = CommandLine.arguments[2], rootPath = CommandLine.arguments[3]
        let root = URL(fileURLWithPath: rootPath, isDirectory: true)
        let token = CommandLine.arguments[4]
        let helper = URL(fileURLWithPath: CommandLine.arguments[5])
        guard ["timeout", "cancel", "pre-cancel"].contains(mode), FileManager.default.isExecutableFile(atPath: helper.path) else { throw MCPConnection.failure("INCONCLUSIVE TE04 descendants: case/helper invalid") }
        let base = "/usr/bin/python3 " + quote(fixture)
        let command = base + " child " + quote(rootPath) + " " + quote(token) + " &\n" + base + " shell " + quote(rootPath) + " " + quote(token) + " \"$$\" \"$PPID\"\nexit 0"
        try command.write(to: root.appendingPathComponent("shell-command.txt"), atomically: true, encoding: .utf8)
        try save(["mode": mode, "helper": helper.path, "resolver_nil": StudioStore.commandHelper == nil, "bundle": Bundle.main.bundleURL.path, "test_pid": getpid(), "fixture": fixture, "root": rootPath, "token": token, "runner_timeout_seconds": 5, "observation_bound_seconds": 6], root.appendingPathComponent("setup.json"))
        guard await wait(2, { FileManager.default.fileExists(atPath: root.appendingPathComponent("driver-start-verified").path) }) else {
            throw MCPConnection.failure("INCONCLUSIVE TE04 descendants: driver identity handshake missing")
        }
        let runner = HookCommandRunner(), gate = BeforeRunGate()
        var returned = false, outputStatus: Int32?, runError: String?
        let task = Task { @MainActor in
            if mode == "pre-cancel" { await gate.wait() }
            do { outputStatus = try await runner.run(command, input: Data(), root: root, environment: [:], timeout: 5, helper: helper).status }
            catch { runError = error.localizedDescription }
            returned = true
        }
        if mode == "pre-cancel" {
            let atGate = await wait(2) { gate.reached }
            task.cancel()
            gate.release()
            _ = await wait(2) { returned }
            let fixtureFiles = ["shell.json", "child.json", "grandchild.json", "observer.json"].filter { FileManager.default.fileExists(atPath: root.appendingPathComponent($0).path) }
            let snapshot: [String: Any] = ["mode": mode, "at_before_run_barrier": atGate, "task_cancelled_before_run": task.isCancelled, "task_returned_before_safety_cleanup": returned, "returned_status": outputStatus as Any? ?? NSNull(), "runner_error": runError as Any? ?? NSNull(), "fixture_records": fixtureFiles]
            try save(snapshot, root.appendingPathComponent("snapshot.json"))
            runner.cancel()
            if returned { await task.value }
            guard atGate && returned && runError != nil && outputStatus == nil && fixtureFiles.isEmpty else { throw MCPConnection.failure("TE04 descendants RED: pre-cancelled task admitted work or failed to finish") }
            print("PASS TE04 descendants pre-cancel: task cancelled before run, no fixture admitted")
            return
        }
        let admitted = await wait(4) { FileManager.default.fileExists(atPath: root.appendingPathComponent("driver-admission-verified").path) }
        guard admitted else {
            for name in ["shell-release", "grandchild-release", "child-release"] { try? Data().write(to: root.appendingPathComponent(name)) }
            runner.cancel(); _ = await wait(2) { returned }
            throw MCPConnection.failure("INCONCLUSIVE TE04 descendants: topology not admitted before runner deadline")
        }
        let roles = ["shell", "child", "grandchild", "observer"]
        var pids = [String: Int32]()
        for role in roles {
            let value = try object(root.appendingPathComponent(role + ".json"))
            guard let pid = (value["pid"] as? NSNumber)?.int32Value else { throw MCPConnection.failure("INCONCLUSIVE TE04 descendants: missing PID") }
            pids[role] = pid
        }
        let allAliveAtAdmission = pids.values.allSatisfy { alive($0) }
        if mode == "cancel" { task.cancel() }
        let completedWithinBound = await wait(6) { returned && pids.values.allSatisfy { !alive($0) } }
        let aliveBeforeCleanup = pids.mapValues { alive($0) }
        let snapshot: [String: Any] = ["mode": mode, "admitted": admitted, "all_alive_at_admission": allAliveAtAdmission, "completed_within_bound": completedWithinBound, "task_returned_before_safety_cleanup": returned, "alive_before_safety_cleanup": aliveBeforeCleanup, "runtime_cleanup_before_safety_release": completedWithinBound && allAliveAtAdmission, "returned_status": outputStatus as Any? ?? NSNull(), "runner_error": runError as Any? ?? NSNull()]
        try save(snapshot, root.appendingPathComponent("snapshot.json"))
        print("TE04 descendants snapshot: mode=\(mode), returned=\(returned), alive=\(aliveBeforeCleanup), completed=\(completedWithinBound)"); fflush(stdout)
        // Cooperative release is a safety mechanism, never a runtime PASS.
        for name in ["shell-release", "grandchild-release", "child-release"] { try Data().write(to: root.appendingPathComponent(name)) }
        runner.cancel()
        let cleaned = await wait(3) { returned && pids.values.allSatisfy { !alive($0) } }
        if returned { await task.value }
        try save(["after_safety_release_all_exited": cleaned, "task_returned": returned, "alive_after_safety_release": pids.mapValues { alive($0) }], root.appendingPathComponent("cleanup.json"))
        guard allAliveAtAdmission && cleaned else { throw MCPConnection.failure("INCONCLUSIVE TE04 descendants: admission or final cleanup not proven") }
        guard completedWithinBound && runError != nil && outputStatus == nil else { throw MCPConnection.failure("TE04 descendants RED: Stop/timeout did not finish and clean all owned descendants before safety release") }
        print("PASS TE04 descendants \(mode): real helper returned failure and cleaned every admitted process before safety release")
    }
}
