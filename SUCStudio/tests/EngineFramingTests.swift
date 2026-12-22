import Foundation

@main struct EngineFramingTests {
    @MainActor static func main() async throws {
        guard StudioPlatform.localInferenceAvailable else {
            print("SKIP MC-01 engine framing: native ARM local inference capability required")
            return
        }
        let mode = CommandLine.arguments.last!
        precondition(["stdout", "stderr", "normal-exit", "restart"].contains(mode))
        if mode == "normal-exit" || mode == "restart" {
            try await normalExit(restart: mode == "restart")
            return
        }
        let helper = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/suc-studio-engine")
        precondition(FileManager.default.isExecutableFile(atPath: helper.path), "INCONCLUSIVE: real bundle helper not resolved")
        let engine = EngineClient()
        var events = [String](), logs = [String](), exits = [Int32]()
        engine.onEvent = { if let name = $0["event"] as? String { events.append(name) } }
        engine.onLog = { logs.append($0) }
        engine.onExit = { exits.append($0) }
        try engine.start()
        engine.send(["command": "framing_fixture", "mode": mode])
        let deadline = Date().addingTimeInterval(4)
        while Date() < deadline && exits.isEmpty && (!events.contains("fixture_recovery") || (mode == "stderr" && logs.count < 2)) {
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        let observedBeforeCleanup = (events, logs, exits)
        engine.shutdown()
        let cleanupDeadline = Date().addingTimeInterval(8)
        while engine.process != nil && Date() < cleanupDeadline { try await Task.sleep(nanoseconds: 10_000_000) }
        precondition(engine.process == nil, "INCONCLUSIVE: fixture did not terminate after shutdown")
        // Drain any main actor deliveries already queued by the actual reader.
        try await Task.sleep(nanoseconds: 100_000_000)
        print("MC-01 engine \(mode): events=\(observedBeforeCleanup.0), logs=\(observedBeforeCleanup.1), exits_before_cleanup=\(observedBeforeCleanup.2), total_exits=\(exits.count)")
        fflush(stdout)
        precondition(exits.count == 1, "Engine must finalize exactly once")
        if mode == "stdout" {
            precondition(observedBeforeCleanup.2.count == 1, "Oversize stdout must close the connection before fixture shutdown")
            precondition(!events.contains("fixture_tail") && !events.contains("fixture_recovery"), "Lost framing must not deliver tail or later protocol events")
            precondition(logs == ["Engine protocol line exceeds 4 MiB; connection closed."], "Framing failure must emit one bounded diagnostic")
        } else {
            precondition(observedBeforeCleanup.2.isEmpty && events == ["fixture_recovery"], "Oversize diagnostic must not kill protocol transport")
            precondition(logs == ["Engine diagnostic line exceeds 4 MiB; discarded.", "fixture_log_recovery"], "Oversize diagnostic must report once, discard the tail and recover at LF")
        }
        print("PASS MC-01 engine \(mode) framing")
    }
    @MainActor static func normalExit(restart: Bool) async throws {
        let engine = EngineClient()
        var events = [String](), exits = 0, observedPending = false, setupError: String?
        engine.onEvent = { if let name = $0["event"] as? String { events.append(name) } }
        engine.onExit = { _ in
            exits += 1
            guard restart && exits == 1 else { return }
            // Read-only observation of a genuinely admitted frame; no injection of
            // engine state and no test-only runtime API. Missing window is not PASS.
            let buffered = Mirror(reflecting: engine).children.first { $0.label == "pendingEvents" }?.value as? [[String: Any]] ?? []
            observedPending = buffered.contains { $0["event"] as? String == "fixture_old" }
            guard observedPending else { setupError = "INCONCLUSIVE: old frame not pending before restart"; return }
            do {
                try engine.start()
                engine.send(["command": "framing_fixture", "mode": "restart-new"])
            } catch { setupError = "INCONCLUSIVE: restart failed: \(error)" }
        }
        try engine.start()
        engine.send(["command": "framing_fixture", "mode": restart ? "restart-old" : "normal-exit"])
        let deadline = Date().addingTimeInterval(5)
        let expected = restart ? "fixture_new" : "fixture_terminal"
        while Date() < deadline && !events.contains(expected) && setupError == nil { try await Task.sleep(nanoseconds: 5_000_000) }
        engine.shutdown()
        let cleanupDeadline = Date().addingTimeInterval(8)
        while engine.process != nil && Date() < cleanupDeadline { try await Task.sleep(nanoseconds: 10_000_000) }
        try await Task.sleep(nanoseconds: 100_000_000)
        print("MC-01 normal EOF: restart=\(restart), old_pending_observed=\(observedPending), events=\(events), exits=\(exits), setup_error=\(String(describing: setupError))")
        fflush(stdout)
        precondition(setupError == nil, setupError ?? "")
        precondition(engine.process == nil && exits == (restart ? 2 : 1), "Fixture lifecycle must close exactly once per actual process")
        precondition(events == [expected], "Normal EOF must flush; restart must deliver new frames without leaking old buffered frames")
        print("PASS MC-01 normal EOF restart=\(restart)")
    }

}
