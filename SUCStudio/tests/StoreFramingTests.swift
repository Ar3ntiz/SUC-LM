import Foundation
import AppKit

/// Exercises StudioStore's installed callbacks through its actual bundled helper.
/// The helper implements the protocol only; the readable model/tokenizer files are
/// dummy guard inputs and never undergo model loading or inference.
@main struct StoreFramingTests {
    @MainActor static func wait(_ seconds: Double, until condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while !condition() && Date() < deadline { try? await Task.sleep(nanoseconds: 10_000_000) }
        return condition()
    }
    @MainActor static func main() async throws {
        guard StudioPlatform.localInferenceAvailable else {
            print("SKIP MC-01 store framing: native ARM local inference capability required")
            return
        }
        _ = NSApplication.shared
        guard let fixturePath = ProcessInfo.processInfo.environment["MC01_STORE_FIXTURE_ROOT"] else {
            throw MCPConnection.failure("INCONCLUSIVE: fixture root missing")
        }
        let root = URL(fileURLWithPath: fixturePath, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let model = root.appendingPathComponent("dummy.suc1"), tokenizer = root.appendingPathComponent("dummy-tokenizer.json")
        try Data("MC01 protocol fixture; no weights".utf8).write(to: model)
        try Data("{}".utf8).write(to: tokenizer)
        let store = StudioStore(storageURL: root.appendingPathComponent("sessions.json"))
        store.archive.settings.chatBackend = "local"
        store.archive.settings.modelPath = model.path
        store.archive.settings.tokenizerPath = tokenizer.path
        store.archive.settings.context = 32768
        store.archive.settings.hooks = []
        store.archive.settings.mcpServers = []
        store.archive.settings.routines = []
        store.loadModel()
        guard await wait(5, until: { store.modelReady }) else {
            store.engine.shutdown()
            _ = await wait(8, until: { store.engine.process == nil })
            throw MCPConnection.failure("INCONCLUSIVE: real helper load event did not establish readiness: \(store.error ?? "no diagnostic")")
        }
        let historyID = store.selected!.id
        store.mutateSession(historyID) { $0.draft = "MC01 seed history through real protocol"; $0.autoCompact = false }
        store.sendMessage(sessionID: historyID)
        guard await wait(5, until: { store.requests.isEmpty && !store.agentRuns.contains(historyID) && store.selected!.messages.contains(where: { $0.text == "Recorded historical fixture response." && $0.state == "complete" }) }) else {
            store.engine.shutdown(); _ = await wait(8, until: { store.engine.process == nil })
            throw MCPConnection.failure("INCONCLUSIVE: seed request did not finish through actual protocol")
        }
        // Establish non-empty memory through a successful REAL compaction, then
        // add new historical material through a second public generation. The
        // failing compaction must preserve both that memory and its boundary.
        store.requestCompaction(historyID, instructions: "Create the initial fixture memory.")
        guard await wait(5, until: {
            store.archive.sessions.first { $0.id == historyID }?.contextSummary == "Established summary before framing failure." && store.compactionTasks.isEmpty
        }) else {
            store.engine.shutdown(); _ = await wait(8, until: { store.engine.process == nil })
            _ = await wait(5, until: { store.compactionTasks.isEmpty })
            throw MCPConnection.failure("INCONCLUSIVE: initial real compaction did not establish prior memory")
        }
        store.mutateSession(historyID) { $0.draft = "MC01 seed history after established memory" }
        store.sendMessage(sessionID: historyID)
        guard await wait(5, until: {
            store.requests.isEmpty && !store.agentRuns.contains(historyID) && store.archive.sessions.first { $0.id == historyID }!.messages.filter { $0.text == "Recorded historical fixture response." && $0.state == "complete" }.count == 2
        }) else {
            store.engine.shutdown(); _ = await wait(8, until: { store.engine.process == nil })
            throw MCPConnection.failure("INCONCLUSIVE: second historical turn did not complete")
        }
        let originalHistory = store.archive.sessions.first { $0.id == historyID }!.messages
        let originalSummary = store.archive.sessions.first { $0.id == historyID }!.contextSummary
        let originalBoundary = store.archive.sessions.first { $0.id == historyID }!.contextThroughID
        guard originalSummary == "Established summary before framing failure.", originalBoundary != nil else {
            store.engine.shutdown(); _ = await wait(8, until: { store.engine.process == nil })
            throw MCPConnection.failure("INCONCLUSIVE: previous summary or boundary missing before framing scenario")
        }
        var chatIDs = [UUID]()
        for index in 0..<2 {
            store.newSession()
            let id = store.selected!.id
            chatIDs.append(id)
            store.mutateSession(id) { $0.draft = "MC01 held chat \(index)"; $0.autoCompact = false }
            store.sendMessage(sessionID: id)
        }
        store.requestCompaction(historyID, instructions: "Preserve original history if protocol fails.")
        let admittedURL = root.appendingPathComponent("admitted.json")
        let allAdmitted = await wait(10, until: {
            guard let data = try? Data(contentsOf: admittedURL), let admitted = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else { return false }
            let actual = Set(admitted.compactMap { $0["id"] as? String })
            return admitted.count == 3 && store.requests.count == 2 && store.summaryWaiters.count == 1 && actual == Set(store.requests.keys).union(store.summaryWaiters.keys)
        })
        guard allAdmitted else {
            store.engine.shutdown(); _ = await wait(8, until: { store.engine.process == nil })
            _ = await wait(5, until: { store.compactionTasks.isEmpty })
            throw MCPConnection.failure("INCONCLUSIVE: two real chat requests and one summary were not admitted by helper")
        }
        let requestTargets = store.requests
        let admittedData = try Data(contentsOf: admittedURL)
        try Data().write(to: root.appendingPathComponent("release"))
        _ = await wait(5, until: { store.engine.process == nil && store.requests.isEmpty && store.summaryWaiters.isEmpty && store.compactionTasks.isEmpty })
        // All verdicts are frozen before explicit shutdown; cleanup cannot turn a
        // stranded baseline continuation into a successful framing result.
        let observedProcessEnded = store.engine.process == nil
        let observedRequests = store.requests.count, observedWaiters = store.summaryWaiters.count
        let observedTasks = store.compactionTasks.count, observedMappings = store.compactionRequestSessions.count
        let observedModel = store.modelState
        let observedStates = requestTargets.values.map { target in
            store.archive.sessions.first { $0.id == target.session }?.messages.first { $0.id == target.message }?.state ?? "missing"
        }
        let summarySession = store.archive.sessions.first { $0.id == historyID }!
        let originalsPreserved = originalHistory.allSatisfy { original in summarySession.messages.filter { $0.id == original.id && $0.text == original.text }.count == 1 }
        let contextPreserved = summarySession.contextSummary == originalSummary && summarySession.contextThroughID == originalBoundary
        let noForgedText = store.archive.sessions.flatMap(\.messages).allSatisfy { !$0.text.contains("FORGED_") }
        let heldPromptsPreserved = chatIDs.allSatisfy { id in store.archive.sessions.first { $0.id == id }!.messages.filter { $0.role == "user" && $0.text.hasPrefix("MC01 held chat") }.count == 1 }
        print("MC-01 store: admitted=\(String(decoding: admittedData, as: UTF8.self)), process_ended=\(observedProcessEnded), requests=\(observedRequests), summary_waiters=\(observedWaiters), summary_tasks=\(observedTasks), summary_mappings=\(observedMappings), model=\(observedModel), states=\(observedStates), originals_preserved=\(originalsPreserved), context_preserved=\(contextPreserved), no_forged_text=\(noForgedText), held_prompts_preserved=\(heldPromptsPreserved)")
        fflush(stdout)
        store.engine.shutdown()
        let cleaned = await wait(8, until: { store.engine.process == nil })
        let compactionCleaned = await wait(5, until: { store.compactionTasks.isEmpty })
        precondition(cleaned && compactionCleaned, "INCONCLUSIVE: fixture cleanup did not complete")
        precondition(observedProcessEnded && observedRequests == 0 && observedWaiters == 0 && observedTasks == 0 && observedMappings == 0 && observedModel == "unloaded", "MC-01: framing loss left live StudioStore requests or summary state")
        precondition(observedStates.count == 2 && observedStates.allSatisfy { $0 == "interrupted" }, "Both actual local requests must end interrupted")
        precondition(originalsPreserved && contextPreserved && noForgedText && heldPromptsPreserved, "MC-01: history or context changed after framing loss")
        print("PASS MC-01 store: actual helper failure finalized two chat requests and one summary; originals preserved")
    }
}
