import Foundation
import AppKit

/// Logical import barrier: the real importer owns this MainActor flag while it
/// awaits detached file decoding. No filesystem timing is used to prove loss.
@MainActor private final class ImportBarrier {
    private var released = false
    private var waiter: CheckedContinuation<Void, Never>?
    func wait() async {
        if released { return }
        await withCheckedContinuation { waiter = $0 }
    }
    func release() {
        released = true
        waiter?.resume(); waiter = nil
    }
}

// Own-process watchdog: never operates another app/window, never confirms deletion.
private final class PendingDeleteWatchdog: @unchecked Sendable {
    private let lock = NSLock()
    private var armed = true
    func start() {
        DispatchQueue.global().asyncAfter(deadline: .now() + 30) { [self] in
            lock.lock(); let fire = armed; lock.unlock()
            if fire { fputs("INCONCLUSIVE G: AppKit/modal watchdog expired\n", stderr); fflush(stderr); _exit(70) }
        }
    }
    func disarm() { lock.lock(); armed = false; lock.unlock() }
}

@MainActor private final class PendingDeleteModalProbe {
    var armed = false
    var seen = false
    var cancelledWithSecondReturn = false
    private var observer: CFRunLoopObserver?
    func install() {
        observer = CFRunLoopObserverCreateWithHandler(kCFAllocatorDefault, CFRunLoopActivity.beforeWaiting.rawValue | CFRunLoopActivity.afterWaiting.rawValue, true, 0) { [weak self] _, _ in
            MainActor.assumeIsolated {
                guard let self, self.armed, let window = NSApp.modalWindow else { return }
                self.seen = true; self.cancelledWithSecondReturn = true; self.armed = false
                NSApp.stopModal(withCode: .alertSecondButtonReturn)
                window.orderOut(nil)
                CFRunLoopWakeUp(CFRunLoopGetMain())
            }
        }
        CFRunLoopAddObserver(CFRunLoopGetMain(), observer, CFRunLoopMode(rawValue: RunLoop.Mode.modalPanel.rawValue as CFString))
    }
    func remove() {
        if let observer { CFRunLoopRemoveObserver(CFRunLoopGetMain(), observer, CFRunLoopMode(rawValue: RunLoop.Mode.modalPanel.rawValue as CFString)) }
        observer = nil; armed = false
    }
}

// Only used around StudioStore.quit of a temporary archive; never armed for delete.
private final class PendingQuitWatchdog: @unchecked Sendable {
    private let lock = NSLock()
    private var armed = true
    func start() {
        DispatchQueue.global().asyncAfter(deadline: .now() + 30) { [self] in
            lock.lock(); let fire = armed; lock.unlock()
            if fire { fputs("INCONCLUSIVE H: own-process quit watchdog expired\n", stderr); fflush(stderr); _exit(70) }
        }
    }
    func disarm() { lock.lock(); armed = false; lock.unlock() }
}

@MainActor private final class PendingQuitModalProbe {
    var armed = false
    var seen = false
    var acceptedQuit = false
    var cancelledQuit = false
    private let confirm: Bool
    init(confirm: Bool = true) { self.confirm = confirm }
    private var observer: CFRunLoopObserver?
    func install() {
        observer = CFRunLoopObserverCreateWithHandler(kCFAllocatorDefault, CFRunLoopActivity.beforeWaiting.rawValue | CFRunLoopActivity.afterWaiting.rawValue, true, 0) { [weak self] _, _ in
            MainActor.assumeIsolated {
                guard let self, self.armed, let window = NSApp.modalWindow else { return }
                self.seen = true; self.acceptedQuit = self.confirm; self.cancelledQuit = !self.confirm; self.armed = false
                NSApp.stopModal(withCode: self.confirm ? .alertFirstButtonReturn : .alertSecondButtonReturn) // QUIT ONLY, never delete.
                window.orderOut(nil); CFRunLoopWakeUp(CFRunLoopGetMain())
            }
        }
        CFRunLoopAddObserver(CFRunLoopGetMain(), observer, CFRunLoopMode(rawValue: RunLoop.Mode.modalPanel.rawValue as CFString))
    }
    func remove() {
        if let observer { CFRunLoopRemoveObserver(CFRunLoopGetMain(), observer, CFRunLoopMode(rawValue: RunLoop.Mode.modalPanel.rawValue as CFString)) }
        observer = nil; armed = false
    }
}

@main struct ToolResultOwnershipTests {
    static let marker = "AL02_REAL_SKILL_RESULT_SENTINEL"
    @MainActor static func fixture(_ root: URL) -> (StudioStore, UUID, ChatMessage) {
        let store = StudioStore(storageURL: root.appendingPathComponent(UUID().uuidString + ".json"))
        store.schedulingEnabled = false
        store.archive.settings.chatBackend = "remote"
        store.archive.settings.remote = RemoteConfiguration(endpoint: "http://127.0.0.1:1/v1", model: "ownership-fixture")
        let skill = StudioSkill(name: "Ownership fixture", instructions: marker, enabled: true)
        store.archive.settings.skills = [skill]
        let text = #"{"suc_action":{"name":"load_skill","arguments":{"id":""# + skill.id.uuidString + #""}}}"#
        let action = ChatMessage(finishReason: "stop", role: "assistant", text: text)
        let id = store.selected!.id
        store.mutateSession(id) {
            $0.allowWeb = false; $0.autoCompact = false; $0.contextWindow = 16384
            $0.messages = [ChatMessage(role: "user", text: "Load the configured fixture skill."), action]
        }
        // Same ownership state as an admitted user turn whose decoder just
        // completed the action envelope. No fake local model readiness on Intel.
        store.agentTurnStarts[id] = 0
        store.hookTurnIDs[id] = UUID().uuidString
        return (store, id, action)
    }

    @MainActor static func blockedImport(_ root: URL) async {
        let (store, id, action) = fixture(root)
        let originals = store.selected!.messages.map(\.text)
        let barrier = ImportBarrier()
        store.attachmentLoads.insert(id)
        let importer = Task { @MainActor in
            await barrier.wait()
            store.attachmentLoads.remove(id)
            store.scheduleChatQueue(id)
        }
        store.handleAgentResponse(sessionID: id, messageID: action.id)
        guard let agent = store.agentTasks[id] else { preconditionFailure("Fixture did not start an agent action") }
        await agent.value
        let records = store.selected!.actions ?? []
        precondition(records.count == 1 && records[0].name == "load_skill" && records[0].state == "completed" && records[0].result.contains(marker), "Real tool execution did not finish as intended")
        precondition(store.selected!.messages.prefix(originals.count).map(\.text) == originals)
        let contextCopies = store.selected!.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count
        let pendingCopies = store.pendingContextTools[id]?.text.contains(marker) == true ? 1 : 0
        let terminal = store.selected!.messages.contains { ["action_report", "action_notice"].contains($0.kind ?? "") }
        let closed = store.agentTurnStarts[id] == nil
        let routedOrExplained = contextCopies + pendingCopies == 1 || (closed && terminal)
        let orphanedOwner = store.agentTurnStarts[id] != nil && !store.agentRuns.contains(id) && store.requests.isEmpty && store.pendingContextTools[id] == nil
        barrier.release(); await importer.value
        // A user follow-up is observably queued behind the stranded owner on
        // the baseline, even though file import has now completed.
        store.mutateSession(id) { $0.draft = "User follow-up after import" }
        store.sendMessage(sessionID: id)
        let queued = store.selected!.queuedMessages?.count ?? 0
        print("AL-02 observed: completed_actions=\(records.count), context_results=\(contextCopies), pending_results=\(pendingCopies), terminal_notice=\(terminal), orphaned_owner=\(orphanedOwner), import_finished=\(!store.attachmentLoads.contains(id)), queued_followups=\(queued)")
        fflush(stdout)
        store.cancelSelected()
        for task in Array(store.remoteTasks.values) { task.cancel(); await task.value }
        store.finishAgentReport(id, reason: "Test fixture cleanup after observing delivery state")
        precondition(contextCopies + pendingCopies <= 1, "Tool result duplicated across context and pending")
        precondition(routedOrExplained && !orphanedOwner, "AL-02: completed tool result lost from continuation with no visible terminal outcome; turn owner strands the follow-up queue")
        print("PASS AL-02: blocked delivery is routed once or preserved with a visible terminal outcome")
    }

    @MainActor static func admission(_ root: URL) async throws {
        let (store, id, action) = fixture(root)
        let file = root.appendingPathComponent("small-import.txt")
        try "Local attachment fixture".write(to: file, atomically: true, encoding: .utf8)
        store.handleAgentResponse(sessionID: id, messageID: action.id)
        let agent = store.agentTasks[id]
        precondition(store.agentRuns.contains(id))
        store.attachFiles([file], to: id)
        // This is checked synchronously BEFORE either task can complete. The
        // defect reproduction above does not depend on how fast this file reads.
        precondition(store.attachmentLoads.contains(id), "Public attachFiles entry no longer admits import during an agent turn")
        await agent?.value
        let deadline = ProcessInfo.processInfo.systemUptime + 5
        while store.attachmentLoads.contains(id) && ProcessInfo.processInfo.systemUptime < deadline { await Task.yield() }
        precondition(!store.attachmentLoads.contains(id), "Fixture import did not complete")
        store.cancelSelected()
        for task in Array(store.remoteTasks.values) { task.cancel(); await task.value }
        store.finishAgentReport(id, reason: "Test fixture cleanup")
        print("PASS AL-02 reachability: real attachFiles admits import during a real agent action; local fixture cleaned up")
    }

    @MainActor static func ordinaryInput(_ root: URL) {
        let (store, id, _) = fixture(root)
        let attachment = ChatAttachment(name: "draft.txt", text: "Draft attachment", originalBytes: 16)
        store.mutateSession(id) { $0.draft = "Do not consume this draft"; $0.draftAttachments = [attachment] }
        let token = store.hookTurnIDs[id]
        store.attachmentLoads.insert(id)
        store.sendMessage(sessionID: id)
        precondition(store.selected!.draft == "Do not consume this draft" && store.selected!.draftAttachments == [attachment])
        precondition(store.requests.isEmpty && store.selected!.queuedMessages?.isEmpty != false)
        precondition(store.hookTurnIDs[id] == token, "Rejected ordinary input changed turn identity")
        store.attachmentLoads.remove(id)
        store.finishAgentReport(id, reason: "Test fixture cleanup")
        print("PASS AL-02 control: ordinary input stays blocked during import; draft, attachments and turn token intact")
    }

    @MainActor static func oversizeBody(_ root: URL) async {
        let (store, id, action) = fixture(root)
        let escaped = String(repeating: "\\", count: 900_000)
        let history = (0..<20).map { _ in ChatMessage(role: "user", text: escaped) }
        store.mutateSession(id) {
            $0.contextWindow = 10_000_000; $0.maxTokens = 128
            $0.messages = history + $0.messages
            $0.queuedMessages = [ChatMessage(role: "user", text: "Paused follow-up")]; $0.queuePaused = true
        }
        store.handleAgentResponse(sessionID: id, messageID: action.id)
        guard let task = store.agentTasks[id] else { preconditionFailure("Oversize fixture did not start action") }
        await task.value
        precondition(store.selected!.actions?.count == 1 && store.selected!.actions?.first?.state == "completed")
        precondition(store.selected!.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count == 1)
        precondition(store.selected!.messages.prefix(history.count).map(\.text) == history.map(\.text))
        precondition(store.pendingContextTools[id] == nil && store.agentTurnStarts[id] == nil && store.requests.isEmpty)
        precondition(store.selected!.queuedMessages?.count == 1 && store.selected!.queuePaused == true)
        precondition(store.error?.contains("Conversazione troppo grande") == true)
        print("PASS AL-02 control: JSON body above 32 MiB preserves one real tool result, originals and paused follow-up; no dispatch")
    }

    @MainActor static func quitPendingDurable(_ root: URL, script: String, mode: String = "prestart") async throws {
        let watchdog = PendingQuitWatchdog(); watchdog.start(); defer { watchdog.disarm() }
        _ = NSApplication.shared; NSApp.setActivationPolicy(.accessory)
        guard NSApp.modalWindow == nil else { throw MCPConnection.failure("INCONCLUSIVE H: unrelated own-process modal already active") }
        let probe = PendingQuitModalProbe(confirm: mode != "cancel"); probe.install(); defer { probe.remove() }
        let server = Process(), pipe = Pipe()
        server.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        server.arguments = [script]; server.standardOutput = pipe
        try server.run(); defer { if server.isRunning { server.terminate() } }
        let port = String(decoding: pipe.fileHandleForReading.availableData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        let base = URL(string: "http://127.0.0.1:\(port)")!
        func control(_ path: String, release: Bool = false) async throws -> [String: Any] {
            var request = URLRequest(url: base.appendingPathComponent(path))
            if release { request.httpMethod = "POST"; request.httpBody = Data("{}".utf8) }
            let (data, _) = try await URLSession.shared.data(for: request)
            return try JSONSerialization.jsonObject(with: data) as! [String: Any]
        }
        let failureParent = root.appendingPathComponent("h-save-failure-only")
        let archiveURL = mode == "save-failure" ? failureParent.appendingPathComponent("archive.json") : root.appendingPathComponent("ordinary-quit-\(mode).json")
        let store = StudioStore(storageURL: archiveURL); store.schedulingEnabled = false
        store.archive.settings.chatBackend = "remote"
        store.archive.settings.remote = RemoteConfiguration(endpoint: base.absoluteString + "/v1", model: "ownership-summary-quit-prestart")
        store.archive.settings.remote?.sendExtensions = true; store.archive.settings.remote?.telemetryProfile = "ds4"
        let skill = StudioSkill(name: "Temporary quit fixture", instructions: marker + String(repeating: " Bounded skill instructions.", count: 400), enabled: true)
        store.archive.settings.skills = [skill]
        let id = store.selected!.id
        store.mutateSession(id) { $0.allowWeb = false; $0.thinking = false; $0.maxTokens = 400; $0.draft = "ORDINARY_QUIT_SKILL:" + skill.id.uuidString }
        precondition(!store.saveError)
        store.sendMessage(sessionID: id)
        let admissionDeadline = Date().addingTimeInterval(10)
        var admitted = false
        while Date() < admissionDeadline {
            if (try await control("stats"))["ownership-final-count"] as? Int == 1 { admitted = true; break }
            await Task.yield()
        }
        guard admitted else { throw MCPConnection.failure("INCONCLUSIVE H: ordinary initial request not admitted") }
        let originalUser = store.selected!.messages.first { $0.role == "user" }!
        store.mutateSession(id) { $0.title = "TEMPORARY H QUIT FIXTURE"; $0.contextWindow = 1024; $0.autoCompact = true }
        let completion = ImportBarrier()
        var captured = false, guardsFree = false, pendingText = "", recordText = ""
        var completionCount = 0, quitSuccess = false, cancelUntouched = false, activeAdmitted = false
        func performQuit() throws {
            guard let pending = store.pendingContextTools[id] else { throw MCPConnection.failure("INCONCLUSIVE H: pending vanished before quit") }
            captured = true; pendingText = pending.text
            recordText = store.archive.sessions.first(where: { $0.id == id })!.actions!.first!.result
            if mode == "save-failure" {
                // Only this fixture's dedicated temporary parent is replaced; never chmod/user data.
                let resolvedParent = failureParent.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath().path
                let resolvedRoot = root.standardizedFileURL.resolvingSymlinksInPath().path
                precondition(resolvedParent == resolvedRoot && failureParent.lastPathComponent == "h-save-failure-only")
                if FileManager.default.fileExists(atPath: failureParent.path) { try FileManager.default.removeItem(at: failureParent) }
                try Data("INTENTIONAL TEMPORARY H SAVE FAILURE".utf8).write(to: failureParent)
                guard !store.saveError else { throw MCPConnection.failure("INCONCLUSIVE H: preexisting archive error flag set before final quit save") }
            }
            probe.armed = true
            store.quit { result in quitSuccess = result; completionCount += 1; completion.release() }
            probe.armed = false
            if mode == "cancel" {
                let session = store.archive.sessions.first { $0.id == id }!
                cancelUntouched = !store.quitting && store.pendingContextTools[id]?.text == pendingText && store.agentTurnStarts[id] != nil && session.compactRequested != nil && !session.messages.contains { $0.kind == "tool_result" }
                store.cancelSelected() // Cleanup only after cancelled-quit snapshot.
            }
        }
        let observer = Task(priority: .high) { @MainActor in
            let deadline = Date().addingTimeInterval(5)
            while !Task.isCancelled && Date() < deadline {
                if mode == "active" {
                    if store.compacting.contains(id), store.compactionClients[id] != nil, store.pendingContextTools[id] != nil {
                        let stats = try await control("stats")
                        if stats["ownership-summary-count"] as? Int == 1 {
                            activeAdmitted = true; try performQuit(); return
                        }
                    }
                } else {
                    guardsFree = !store.mcpJobs.running(id) && !store.commandJobs.running(id) && !store.compacting.contains(id) && store.terminals[id]?.running != true && !store.agentRuns.contains(id) && !store.mcpRuns.contains(id) && !store.requests.values.contains(where: { $0.session == id })
                    if store.pendingContextTools[id] != nil && store.compactionTasks[id] == nil && guardsFree,
                       store.archive.sessions.first(where: { $0.id == id })?.compactRequested != nil { try performQuit(); return }
                }
                await Task.yield()
            }
        }
        _ = try await control("release-final", release: true)
        try await observer.value
        guard captured else {
            store.cancelSelected(); _ = try await control("release-summary", release: true)
            print("INCONCLUSIVE H: real pending window/active summary not observed, mode=\(mode)")
            throw MCPConnection.failure("INCONCLUSIVE H: no quit coverage")
        }
        await completion.wait()
        let firstSeen = probe.seen, firstAccepted = probe.acceptedQuit
        if mode == "cancel" {
            let stats = try await control("stats")
            let value = store.selected!
            if server.isRunning { server.terminate() }
            precondition(completionCount == 1 && !quitSuccess && probe.seen && probe.cancelledQuit && !store.quitting && cancelUntouched)
            precondition(store.pendingContextTools[id] == nil && store.agentTurnStarts[id] == nil && value.messages.filter { $0.kind == "tool_result" && $0.text == pendingText }.count == 1)
            precondition(stats["ownership-final-count"] as? Int == 1 && stats["ownership-summary-count"] == nil)
            print("PASS AL-02 H cancel: quit returned false without consuming pending/owner/compactRequested; subsequent Stop preserved once, no restart")
            return
        }
        var failurePreserved = false, retryExplicit = false
        if mode == "save-failure" {
            let value = store.selected!
            failurePreserved = !quitSuccess && completionCount == 1 && !store.quitting && !store.saveError && store.pendingContextTools[id] == nil && store.agentTurnStarts[id] == nil && value.compactRequested == nil && value.messages.filter { $0.kind == "tool_result" && $0.text == pendingText }.count == 1
            print("AL-02 H save failure: completion_false=\(!quitSuccess), quitting_false=\(!store.quitting), preserved_in_memory=\(failurePreserved), save_error_flag=\(store.saveError), error=\(store.error ?? "none")")
            fflush(stdout)
            precondition(failurePreserved && FileManager.default.fileExists(atPath: failureParent.path), "INCONCLUSIVE H: real final-save failure was not isolated")
            try FileManager.default.removeItem(at: failureParent)
            try FileManager.default.createDirectory(at: failureParent, withIntermediateDirectories: true)
            let retryCompletion = ImportBarrier(); retryExplicit = true
            probe.armed = true
            store.quit { result in quitSuccess = result; completionCount += 1; retryCompletion.release() }
            probe.armed = false
            await retryCompletion.wait()
        }
        guard quitSuccess else { throw MCPConnection.failure("INCONCLUSIVE H: real quit completion failed: " + (store.error ?? "unknown")) }
        if mode == "active" {
            let deadline = Date().addingTimeInterval(5)
            while Date() < deadline && (store.compactionTasks[id] != nil || store.compactionClients[id] != nil || store.compacting.contains(id)) { await Task.yield() }
            guard store.compactionTasks[id] == nil && store.compactionClients[id] == nil && !store.compacting.contains(id) else { throw MCPConnection.failure("INCONCLUSIVE H: cancelled summary did not settle within bound") }
            _ = try await control("release-summary", release: true)
        }
        let bytes = try Data(contentsOf: archiveURL)
        let raw = try JSONDecoder().decode(Archive.self, from: bytes)
        let loaded = try ArchiveDisk.load(archiveURL)
        let rawSession = raw.sessions.first { $0.id == id }!, durable = loaded.sessions.first { $0.id == id }!
        let recordDurable = durable.actions?.filter { $0.name == "load_skill" && $0.state == "completed" && $0.result == recordText && $0.result.contains(marker) }.count == 1
        let rawRecordDurable = rawSession.actions?.filter { $0.state == "completed" && $0.result == recordText }.count == 1
        let historicalCount = durable.messages.filter { $0.kind == "tool_result" && $0.text == pendingText }.count
        let rawHistoricalCount = rawSession.messages.filter { $0.kind == "tool_result" && $0.text == pendingText }.count
        let userDurable = durable.messages.filter { $0.id == originalUser.id && $0.text == originalUser.text }.count == 1
        let pendingCleared = store.pendingContextTools[id] == nil, ownerClosed = store.agentTurnStarts[id] == nil
        let compactCleared = durable.compactRequested == nil
        let stats = try await control("stats")
        let expectedSummary = mode == "active" ? 1 : 0
        let noRestart = stats["ownership-final-count"] as? Int == 1 && ((stats["ownership-summary-count"] as? Int) ?? 0) == expectedSummary && store.requests.isEmpty && store.compacting.isEmpty
        let oneReport = durable.messages.filter { $0.kind == "action_report" }.count == 1
        if let output = ProcessInfo.processInfo.environment["AL02_H_EVIDENCE_DIR"] {
            let directory = URL(fileURLWithPath: output)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try bytes.write(to: directory.appendingPathComponent("saved-\(mode).json"), options: .atomic)
        }
        print("AL-02 H quit durability: mode=\(mode), ordinary_real=true, window_observed=\(captured), prior_work_guards_free=\(guardsFree), active_summary_admitted=\(activeAdmitted), quit_modal_seen=\(firstSeen), quit_autoaccepted=\(firstAccepted), completion_count=\(completionCount), quit_success=\(quitSuccess), quitting=\(store.quitting), raw_record_completed=\(rawRecordDurable), reloaded_record_completed=\(recordDurable), raw_tool_result_count=\(rawHistoricalCount), reloaded_tool_result_count=\(historicalCount), user_durable=\(userDurable), pending_cleared=\(pendingCleared), owner_closed=\(ownerClosed), reloaded_compact_requested_cleared=\(compactCleared), one_report=\(oneReport), no_restart=\(noRestart), save_failure_preserved=\(failurePreserved), explicit_retry=\(retryExplicit), archive_bytes=\(bytes.count)")
        fflush(stdout)
        if server.isRunning { server.terminate() }
        precondition(captured && (mode == "active" ? activeAdmitted : guardsFree) && firstSeen && firstAccepted && completionCount == (mode == "save-failure" ? 2 : 1) && store.quitting && rawRecordDurable && recordDurable && userDurable && noRestart)
        precondition(rawHistoricalCount == 1 && historicalCount == 1 && pendingCleared && ownerClosed && compactCleared && oneReport, "AL-02 H: durable projection/terminal cleanup must be exactly once")
        print("PASS AL-02 H \(mode): completed result/history durable once, terminal state cleared, no resume")
    }

    @MainActor static func deletePendingPrestart(_ root: URL, script: String) async throws {
        let watchdog = PendingDeleteWatchdog(); watchdog.start(); defer { watchdog.disarm() }
        _ = NSApplication.shared; NSApp.setActivationPolicy(.accessory)
        guard NSApp.modalWindow == nil else { throw MCPConnection.failure("INCONCLUSIVE G: unrelated modal already present in test process") }
        let probe = PendingDeleteModalProbe(); probe.install(); defer { probe.remove() }
        let server = Process(), pipe = Pipe()
        server.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        server.arguments = [script]; server.standardOutput = pipe
        try server.run(); defer { server.terminate() }
        let port = String(decoding: pipe.fileHandleForReading.availableData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        let base = URL(string: "http://127.0.0.1:\(port)")!
        func control(_ path: String, release: Bool = false) async throws -> [String: Any] {
            var request = URLRequest(url: base.appendingPathComponent(path))
            if release { request.httpMethod = "POST"; request.httpBody = Data("{}".utf8) }
            let (data, _) = try await URLSession.shared.data(for: request)
            return try JSONSerialization.jsonObject(with: data) as! [String: Any]
        }
        let store = StudioStore(storageURL: root.appendingPathComponent("temporary-delete-prestart.json"))
        store.schedulingEnabled = false
        store.archive.settings.chatBackend = "remote"
        store.archive.settings.remote = RemoteConfiguration(endpoint: base.absoluteString + "/v1", model: "ownership-summary-delete-prestart")
        store.archive.settings.remote?.sendExtensions = true; store.archive.settings.remote?.telemetryProfile = "ds4"
        let skill = StudioSkill(name: "Temporary delete fixture", instructions: marker + String(repeating: " Bounded skill instructions.", count: 400), enabled: true)
        store.archive.settings.skills = [skill]
        let parentID = store.selected!.id
        store.mutateSession(parentID) { $0.allowSubagents = true; $0.allowWeb = false; $0.thinking = false; $0.maxTokens = 400 }
        let parent = store.selected!
        let delegated = Task { @MainActor () -> Result<String, Error> in
            do { return .success(try await store.delegateTask(WorkspaceAction(name: "delegate_task", arguments: ["task": "DELEGATE_DELETE_SKILL:" + skill.id.uuidString]), session: parent)) }
            catch { return .failure(error) }
        }
        let deadline = Date().addingTimeInterval(10)
        var admitted = false
        while Date() < deadline {
            if (try await control("stats"))["ownership-final-count"] as? Int == 1 { admitted = true; break }
            await Task.yield()
        }
        guard admitted, let child = store.archive.sessions.first(where: { $0.parentSessionID == parentID }) else { throw MCPConnection.failure("INCONCLUSIVE G: initial real child not admitted") }
        let id = child.id
        store.archive.selected = id
        store.mutateSession(id) { $0.title = "TEMPORARY G DELETE FIXTURE"; $0.contextWindow = 1024; $0.autoCompact = true }
        var captured = false, guardsFree = false, pendingBefore = false, requestedBefore = false
        var pendingAfter = false, sessionRetained = false, guardRejected = false
        let observer = Task(priority: .high) { @MainActor in
            let deadline = Date().addingTimeInterval(5)
            while !Task.isCancelled && Date() < deadline {
                guardsFree = !store.mcpJobs.running(id) && !store.commandJobs.running(id) && !store.compacting.contains(id) && store.terminals[id]?.running != true && !store.agentRuns.contains(id) && !store.mcpRuns.contains(id) && !store.requests.values.contains(where: { $0.session == id })
                if store.pendingContextTools[id] != nil && store.compactionTasks[id] == nil && guardsFree {
                    captured = true; pendingBefore = true
                    requestedBefore = store.archive.sessions.first(where: { $0.id == id })?.compactRequested != nil
                    guard let target = store.archive.sessions.first(where: { $0.id == id }) else { break }
                    probe.armed = true
                    store.deleteSession(target) // Real public entry: confirmation may ONLY be cancelled.
                    probe.armed = false
                    guardRejected = store.error?.contains("Interrompi la generazione") == true
                    pendingAfter = store.pendingContextTools[id] != nil
                    sessionRetained = store.archive.sessions.contains { $0.id == id }
                    // Same synchronous segment: Stop before the deferred producer resumes.
                    store.cancelSelected()
                    return
                }
                await Task.yield()
            }
        }
        _ = try await control("release-final", release: true)
        await observer.value
        guard captured else {
            store.cancelSelected(); _ = try await control("release-summary", release: true)
            _ = await delegated.value
            print("INCONCLUSIVE G: pending window with all existing delete guards free was not observed")
            throw MCPConnection.failure("INCONCLUSIVE G: no admission coverage")
        }
        let outcome = await delegated.value
        let cleanupFailure: Bool
        if case .failure = outcome { cleanupFailure = true } else { cleanupFailure = false }
        let result = store.archive.sessions.first { $0.id == id }
        let stats = try await control("stats")
        let oneInitial = stats["ownership-final-count"] as? Int == 1
        let zeroSummary = stats["ownership-summary-count"] == nil
        let toolCompleted = result?.actions?.filter { $0.name == "load_skill" && $0.state == "completed" && $0.result.contains(marker) }.count == 1
        let preservedOnce = result?.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count == 1
        print("AL-02 G prestart: window_observed=\(captured), all_existing_guards_free=\(guardsFree), pending_before=\(pendingBefore), compact_requested_before=\(requestedBefore), modal_seen=\(probe.seen), modal_cancel_second=\(probe.cancelledWithSecondReturn), guard_rejected=\(guardRejected), pending_after_delete=\(pendingAfter), session_retained=\(sessionRetained), cleanup_delegate_failure=\(cleanupFailure), one_initial_request=\(oneInitial), zero_summary=\(zeroSummary), real_tool_completed=\(toolCompleted), preserved_once=\(preservedOnce)")
        fflush(stdout)
        precondition(captured && guardsFree && pendingBefore && requestedBefore && sessionRetained && cleanupFailure && oneInitial && zeroSummary && toolCompleted && preservedOnce, "INCONCLUSIVE G: setup/cleanup or modal cancellation did not preserve the isolated fixture")
        precondition(!probe.seen && !probe.cancelledWithSecondReturn && guardRejected && pendingAfter, "AL-02 G: delete confirmation admitted with a real pending tool result; fixture cancelled, no deletion claimed")
        print("PASS AL-02 G prestart: pending delete refused before alert; isolated fixture retained")
    }

    @MainActor static func deletePendingPostsummary(_ root: URL, script: String) async throws {
        let watchdog = PendingDeleteWatchdog(); watchdog.start(); defer { watchdog.disarm() }
        _ = NSApplication.shared; NSApp.setActivationPolicy(.accessory)
        guard NSApp.modalWindow == nil else { throw MCPConnection.failure("INCONCLUSIVE postsummary: unrelated modal already present in test process") }
        let probe = PendingDeleteModalProbe(); probe.install(); defer { probe.remove() }
        let server = Process(), pipe = Pipe()
        server.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        server.arguments = [script]; server.standardOutput = pipe
        try server.run(); defer { if server.isRunning { server.terminate() } }
        let port = String(decoding: pipe.fileHandleForReading.availableData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        let base = URL(string: "http://127.0.0.1:\(port)")!
        func control(_ path: String, release: Bool = false) async throws -> [String: Any] {
            var request = URLRequest(url: base.appendingPathComponent(path))
            if release { request.httpMethod = "POST"; request.httpBody = Data("{}".utf8) }
            let (data, _) = try await URLSession.shared.data(for: request)
            return try JSONSerialization.jsonObject(with: data) as! [String: Any]
        }
        let store = StudioStore(storageURL: root.appendingPathComponent("temporary-delete-postsummary.json"))
        store.schedulingEnabled = false
        store.archive.settings.chatBackend = "remote"
        store.archive.settings.remote = RemoteConfiguration(endpoint: base.absoluteString + "/v1", model: "ownership-summary-delete-postsummary")
        store.archive.settings.remote?.sendExtensions = true; store.archive.settings.remote?.telemetryProfile = "ds4"
        let skill = StudioSkill(name: "Temporary delete fixture", instructions: marker + String(repeating: " Bounded skill instructions.", count: 400), enabled: true)
        store.archive.settings.skills = [skill]
        let parentID = store.selected!.id
        store.mutateSession(parentID) { $0.allowSubagents = true; $0.allowWeb = false; $0.thinking = false; $0.maxTokens = 400 }
        let parent = store.selected!
        precondition(("DELEGATE_POSTSUMMARY_SKILL:" + skill.id.uuidString + "\n" + String(repeating: "Bounded goal history. ", count: 300)).utf8.count <= 16 * 1024)
        let delegated = Task { @MainActor () -> Result<String, Error> in
            do { return .success(try await store.delegateTask(WorkspaceAction(name: "delegate_task", arguments: ["task": "DELEGATE_POSTSUMMARY_SKILL:" + skill.id.uuidString + "\n" + String(repeating: "Bounded goal history. ", count: 300)]), session: parent)) }
            catch { return .failure(error) }
        }
        let deadline = Date().addingTimeInterval(10)
        var admitted = false
        while Date() < deadline {
            if (try await control("stats"))["ownership-final-count"] as? Int == 1 { admitted = true; break }
            await Task.yield()
        }
        guard admitted, let child = store.archive.sessions.first(where: { $0.parentSessionID == parentID }) else { throw MCPConnection.failure("INCONCLUSIVE postsummary: initial real child not admitted") }
        let id = child.id
        store.archive.selected = id
        store.mutateSession(id) { $0.title = "TEMPORARY POSTSUMMARY DELETE FIXTURE"; $0.contextWindow = 4096; $0.autoCompact = true }
        _ = try await control("release-final", release: true)
        var summaryAdmitted = false
        let summaryDeadline = Date().addingTimeInterval(10)
        while Date() < summaryDeadline {
            if (try await control("stats"))["ownership-summary-count"] as? Int ?? 0 > 0 { summaryAdmitted = true; break }
            await Task.yield()
        }
        guard summaryAdmitted, let before = store.archive.sessions.first(where: { $0.id == id }),
              let boundary = before.activeContextMessages.last?.id, let originalPending = store.pendingContextTools[id] else {
            store.cancelSelected(); _ = try await control("release-summary", release: true)
            _ = await delegated.value
            throw MCPConnection.failure("INCONCLUSIVE postsummary: summary/pending not admitted")
        }
        let originals = before.messages.map { ($0.id, $0.text) }
        var captured = false, guardsFree = false, pendingBefore = false, requestedBefore = false
        var pendingAfter = false, sessionRetained = false, guardRejected = false
        let observer = Task(priority: .high) { @MainActor in
            let deadline = Date().addingTimeInterval(5)
            while !Task.isCancelled && Date() < deadline {
                guardsFree = !store.mcpJobs.running(id) && !store.commandJobs.running(id) && !store.compacting.contains(id) && store.terminals[id]?.running != true && !store.agentRuns.contains(id) && !store.mcpRuns.contains(id) && !store.requests.values.contains(where: { $0.session == id })
                let current = store.archive.sessions.first { $0.id == id }
                if current?.contextThroughID == boundary && current?.contextSummary == "MEMORY: historical data preserved." && current?.contextSummary != before.contextSummary && store.pendingContextTools[id] != nil && store.compactionTasks[id] == nil && guardsFree {
                    captured = true; pendingBefore = true
                    requestedBefore = store.archive.sessions.first(where: { $0.id == id })?.compactRequested != nil
                    guard let target = store.archive.sessions.first(where: { $0.id == id }) else { break }
                    probe.armed = true
                    store.deleteSession(target) // Real public entry: confirmation may ONLY be cancelled.
                    probe.armed = false
                    guardRejected = store.error?.contains("Interrompi la generazione") == true
                    pendingAfter = store.pendingContextTools[id]?.text == originalPending.text && store.pendingContextTools[id]?.isTool == originalPending.isTool
                    sessionRetained = store.archive.sessions.contains { $0.id == id }
                    // Same synchronous segment: Stop before the deferred producer resumes.
                    store.cancelSelected()
                    return
                }
                await Task.yield()
            }
        }
        _ = try await control("release-summary", release: true)
        await observer.value
        guard captured else {
            store.cancelSelected(); _ = try await control("release-summary", release: true)
            _ = await delegated.value
            print("INCONCLUSIVE postsummary: pending window with all existing delete guards free was not observed")
            throw MCPConnection.failure("INCONCLUSIVE postsummary: no admission coverage")
        }
        let outcome = await delegated.value
        let cleanupFailure: Bool
        if case .failure = outcome { cleanupFailure = true } else { cleanupFailure = false }
        let result = store.archive.sessions.first { $0.id == id }
        let stats = try await control("stats")
        let oneInitial = stats["ownership-final-count"] as? Int == 1
        let completedSummaryCount = stats["ownership-summary-count"] as? Int ?? 0
        let originalsIntact = originals.allSatisfy { original in result?.messages.filter { $0.id == original.0 && $0.text == original.1 }.count == 1 }
        let parentError = store.archive.sessions.first { $0.id == parentID }?.subtasks?.contains { $0.sessionID == id && $0.state == "error" } == true
        let oneReport = result?.messages.filter { $0.kind == "action_report" }.count == 1
        let toolCompleted = result?.actions?.filter { $0.name == "load_skill" && $0.state == "completed" && $0.result.contains(marker) }.count == 1
        let preservedOnce = result?.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count == 1
        print("AL-02 postsummary: window_observed=\(captured), all_existing_guards_free=\(guardsFree), pending_before=\(pendingBefore), compact_requested_before=\(requestedBefore), modal_seen=\(probe.seen), modal_cancel_second=\(probe.cancelledWithSecondReturn), guard_rejected=\(guardRejected), pending_after_delete=\(pendingAfter), session_retained=\(sessionRetained), cleanup_delegate_failure=\(cleanupFailure), one_initial_request=\(oneInitial), summary_count=\(completedSummaryCount), originals_intact=\(originalsIntact), parent_error=\(parentError), one_report=\(oneReport), real_tool_completed=\(toolCompleted), preserved_once=\(preservedOnce)")
        fflush(stdout)
        if server.isRunning { server.terminate() }
        precondition(captured && guardsFree && pendingBefore && !requestedBefore && sessionRetained && cleanupFailure && oneInitial && completedSummaryCount > 0 && originalsIntact && parentError && oneReport && toolCompleted && preservedOnce, "INCONCLUSIVE postsummary: setup/cleanup or modal cancellation did not preserve the isolated fixture")
        precondition(!probe.seen && !probe.cancelledWithSecondReturn && guardRejected && pendingAfter, "AL-02 postsummary: delete confirmation admitted with a real pending tool result; fixture cancelled, no deletion claimed")
        print("PASS AL-02 postsummary: pending delete refused before alert; isolated fixture retained")
    }

    @MainActor static func deleteIdleControl(_ root: URL) throws {
        let watchdog = PendingDeleteWatchdog(); watchdog.start(); defer { watchdog.disarm() }
        _ = NSApplication.shared; NSApp.setActivationPolicy(.accessory)
        guard NSApp.modalWindow == nil else { throw MCPConnection.failure("INCONCLUSIVE G idle: another modal already present in test process") }
        let probe = PendingDeleteModalProbe(); probe.install(); defer { probe.remove() }
        let store = StudioStore(storageURL: root.appendingPathComponent("temporary-delete-idle.json"))
        store.schedulingEnabled = false
        let session = store.selected!, count = store.archive.sessions.count
        precondition(store.pendingContextTools[session.id] == nil && !store.sessionTurnBusy(session.id))
        probe.armed = true
        store.deleteSession(session)
        probe.armed = false
        let retained = store.archive.sessions.contains { $0.id == session.id }
        print("AL-02 G idle control: no_pending=true, modal_seen=\(probe.seen), modal_cancel_second=\(probe.cancelledWithSecondReturn), session_retained=\(retained), no_guard_error=\(store.error == nil)")
        fflush(stdout)
        precondition(probe.seen && probe.cancelledWithSecondReturn && retained && store.archive.sessions.count == count && store.error == nil, "INCONCLUSIVE G idle: own-process confirmation/cancellation was not observed")
        print("PASS AL-02 G idle: normal confirmation still reachable, automatically cancelled; no fixture deletion")
    }

    @MainActor static func oversizeChild(_ root: URL, script: String) async throws {
        let server = Process(), pipe = Pipe()
        server.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        server.arguments = [script]; server.standardOutput = pipe
        try server.run(); defer { server.terminate() }
        let port = String(decoding: pipe.fileHandleForReading.availableData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        let base = URL(string: "http://127.0.0.1:\(port)")!
        let store = StudioStore(storageURL: root.appendingPathComponent("body-child.json"))
        store.schedulingEnabled = false
        store.archive.settings.chatBackend = "remote"
        store.archive.settings.remote = RemoteConfiguration(endpoint: base.absoluteString + "/v1", model: "ownership-body-child")
        store.archive.settings.remote?.sendExtensions = true; store.archive.settings.remote?.telemetryProfile = "ds4"
        let skill = StudioSkill(name: "Bounded body fixture", instructions: marker + String(repeating: "\\", count: 48_000), enabled: true)
        precondition(skill.instructions.utf8.count <= 64 * 1024)
        store.archive.settings.skills = [skill]
        let parentID = store.selected!.id
        store.mutateSession(parentID) { $0.allowSubagents = true; $0.allowWeb = false; $0.thinking = false; $0.maxTokens = 128 }
        let parent = store.selected!
        let delegated = Task { @MainActor () -> Result<String, Error> in
            do { return .success(try await store.delegateTask(WorkspaceAction(name: "delegate_task", arguments: ["task": "DELEGATE_BODY_SKILL:" + skill.id.uuidString]), session: parent)) }
            catch { return .failure(error) }
        }
        defer {
            if let child = store.archive.sessions.first(where: { $0.parentSessionID == parentID }), store.subagentWaiters[child.id] != nil {
                store.completeSubagent(child.id, result: .failure(MCPConnection.failure("Fixture cleanup after captured body outcome")))
                store.stopAgent(child.id)
            }
        }
        func control(_ path: String, release: Bool = false) async throws -> [String: Any] {
            var request = URLRequest(url: base.appendingPathComponent(path))
            if release { request.httpMethod = "POST"; request.httpBody = Data("{}".utf8) }
            let (data, _) = try await URLSession.shared.data(for: request)
            return try JSONSerialization.jsonObject(with: data) as! [String: Any]
        }
        func awaitCount(_ count: Int) async throws -> [[String: Any]] {
            let deadline = Date().addingTimeInterval(60)
            while Date() < deadline {
                let rows = try await control("body-stats")["requests"] as! [[String: Any]]
                if rows.count == count { return rows }
                if let error = store.error { throw MCPConnection.failure("INCONCLUSIVE F before target admission: " + error) }
                await Task.yield()
            }
            throw MCPConnection.failure("INCONCLUSIVE F: expected real request admission was not observed")
        }
        _ = try await awaitCount(1)
        guard let child = store.archive.sessions.first(where: { $0.parentSessionID == parentID }) else { preconditionFailure("Missing real delegated child") }
        let id = child.id
        store.archive.selected = id
        store.mutateSession(id) { $0.contextWindow = 10_000_000; $0.autoCompact = false }
        let input = String(repeating: "\\", count: 900_000)
        for _ in 0..<18 {
            store.mutateSession(id) { $0.draft = input }
            store.sendMessage(sessionID: id)
        }
        store.mutateSession(id) { $0.draft = "FINAL_BODY_PADDING" }
        store.sendMessage(sessionID: id)
        precondition(store.selected!.queuedMessages?.count == 19)
        // Only real queue boundaries add history. No messages/results/waiters are injected.
        for index in 0..<18 {
            _ = try await control("body-release/\(index)", release: true)
            let rows = try await awaitCount(index + 2)
            print("AL-02 F admitted index=\(index+1) wire_bytes=\(rows.last!["wire_bytes"]!)")
            fflush(stdout)
        }
        let latest = try await control("body-latest")
        precondition(latest["index"] as? Int == 18 && store.selected!.queuedMessages?.count == 1)
        var template = latest["body"] as! [String: Any]
        let proposed = ChatMessage(role: "assistant", text: latest["response_text"] as! String, kind: "superseded_action")
        let messages = template["messages"] as! [[String: Any]]
        let prefix = "CALIBRATED_VALID_USER_INPUT:"
        func forecast(_ padding: Int) throws -> Int {
            template["messages"] = messages + [["role": "assistant", "content": proposed.modelContent], ["role": "user", "content": prefix + String(repeating: "\\", count: padding)]]
            return try JSONSerialization.data(withJSONObject: template).count
        }
        let limit = 32 * 1024 * 1024, margin = 32 * 1024
        let baseBytes = try forecast(0), oneBytes = try forecast(1)
        precondition(oneBytes - baseBytes == 2)
        let padding = (limit - margin - baseBytes) / 2
        guard padding > 0, prefix.utf8.count + padding < 1_000_000 else { throw MCPConnection.failure("INCONCLUSIVE F: legal final input cannot reach chosen body margin") }
        let predicted = try forecast(padding)
        let queued = store.selected!.queuedMessages!.first!
        store.editQueuedMessage(queued.id, sessionID: id)
        store.mutateSession(id) { $0.draft = prefix + String(repeating: "\\", count: padding) }
        store.sendMessage(sessionID: id)
        _ = try await control("body-release/18", release: true)
        let admissions = try await awaitCount(20)
        let lastBytes = (admissions.last!["wire_bytes"] as! NSNumber).intValue
        precondition(admissions.allSatisfy { ($0["wire_bytes"] as! NSNumber).intValue < limit && $0["summary"] as? Bool == false })
        precondition(lastBytes > limit - 64 * 1024 && lastBytes < limit - 16 * 1024)
        // Add preservation controls only AFTER the last accepted request: boundary unchanged.
        let queuedFile = ChatAttachment(name: "queued-f.txt", text: "QUEUED_F_ATTACHMENT", originalBytes: 19)
        let draftFile = ChatAttachment(name: "draft-f.txt", text: "UNSENT_F_ATTACHMENT", originalBytes: 19)
        store.mutateSession(id) { $0.draft = "QUEUED_F_FOLLOWUP"; $0.draftAttachments = [queuedFile] }
        store.sendMessage(sessionID: id)
        store.pauseChatQueue(id)
        store.mutateSession(id) { $0.draft = "UNSENT_F_DRAFT"; $0.draftAttachments = [draftFile] }
        let original = store.selected!.activeContextMessages.map { ($0.id, $0.text) }
        _ = try await control("body-release/19", release: true)
        let deadline = Date().addingTimeInterval(60)
        while Date() < deadline {
            if store.error?.contains("Conversazione troppo grande") == true && !store.agentRuns.contains(id) { break }
            await Task.yield()
        }
        let result = store.archive.sessions.first { $0.id == id }!
        let historical = result.activeContextMessages
        let intendedMessages: [[String: Any]] = [["role": "system", "content": store.contextSystemPrompt(result)]] + historical.map { ["role": $0.role, "content": $0.remoteContent] }
        let sampling = result.sampling ?? SamplingSettings()
        let reconstructedBody: [String: Any] = ["top_p": sampling.topP, "top_k": sampling.topK, "min_p": sampling.minP, "seed": sampling.seed, "model": store.chatModel, "messages": intendedMessages, "max_tokens": store.contextOutputLimit(result, history: intendedMessages), "temperature": result.temperature, "chat_template_kwargs": ["enable_thinking": result.thinking]]
        // This reconstruction is a size witness, not a hook into the rejected runtime body.
        // The exact store.error below independently identifies the real JSON guard.
        let reconstructedBytes = try JSONSerialization.data(withJSONObject: reconstructedBody).count
        let used = store.requestContextUsage(result, messages: intendedMessages)
        let completed = result.actions?.filter { $0.name == "load_skill" && $0.state == "completed" && $0.result.contains(marker) }.count == 1
        let preserved = result.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count == 1
        let originalsIntact = original.allSatisfy { key, text in
            let matches = result.messages.filter { $0.id == key }
            return matches.count == 1 && matches[0].text == text
        }
        let oneRecord = result.actions?.count == 1
        let oneReport = result.messages.filter { $0.kind == "action_report" }.count == 1
        let resolved = store.subagentWaiters[id] == nil
        let parentState = store.archive.sessions.first { $0.id == parentID }!.subtasks?.first?.state ?? "missing"
        let finalRows = try await control("body-stats")["requests"] as! [[String: Any]]
        print("AL-02 F body child: admitted_bytes=\(lastBytes), forecast_bytes=\(predicted), reconstructed_body_bytes=\(reconstructedBytes), context_used=\(used), context_limit=10000000, skill_instruction_bytes=\(skill.instructions.utf8.count), actual_requests=\(finalRows.count), one_record=\(oneRecord), one_report=\(oneReport), zero_summary=\(finalRows.allSatisfy { $0["summary"] as? Bool == false }), tool_completed=\(completed), preserved_once=\(preserved), original_history_intact=\(originalsIntact), owner_closed=\(store.agentTurnStarts[id] == nil), waiter_resolved=\(resolved), parent_state=\(parentState), error=\(store.error ?? "none")")
        fflush(stdout)
        let reached = lastBytes < limit && reconstructedBytes > limit && used < 9_900_000 && completed && preserved && originalsIntact && oneRecord && oneReport && finalRows.allSatisfy { $0["summary"] as? Bool == false } && store.agentTurnStarts[id] == nil && finalRows.count == 20 && store.requests.isEmpty && store.compacting.isEmpty && store.pendingContextTools[id] == nil && store.error?.contains("Conversazione troppo grande") == true
        let draftsIntact = result.draft == "UNSENT_F_DRAFT" && result.draftAttachments == [draftFile]
        let queueIntact = result.queuePaused == true && result.queuedMessages?.count == 1 && result.queuedMessages?.first?.text == "QUEUED_F_FOLLOWUP" && result.queuedMessages?.first?.attachments == [queuedFile]
        var actualFailure = false
        // A green observes the real caller's localized failure before any cleanup.
        if resolved {
            if case .failure(let error) = await delegated.value { actualFailure = error.localizedDescription == L("Contesto insufficiente per il risultato dello strumento.") }
        } else { store.completeSubagent(id, result: .failure(MCPConnection.failure("Fixture cleanup after captured orphan"))); _ = await delegated.value }
        precondition(reached, "INCONCLUSIVE F: public setup did not prove admitted/rejected body boundary")
        precondition(resolved && parentState == "error" && actualFailure && draftsIntact && queueIntact, "AL-02 F: oversized real tool continuation must finalize child and preserve draft/paused queue")
        print("PASS AL-02 F: real delegate failure delivered before cleanup, parent error, same20 requests; record/result/report once; draft/attachments/paused queue preserved")
    }

    @MainActor static func noAutoCompactChild(_ root: URL, script: String) async throws {
        let server = Process(), pipe = Pipe()
        server.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        server.arguments = [script]; server.standardOutput = pipe
        try server.run(); defer { server.terminate() }
        let port = String(decoding: pipe.fileHandleForReading.availableData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        let base = URL(string: "http://127.0.0.1:\(port)")!
        func control(_ path: String, release: Bool = false) async throws -> [String: Any] {
            var request = URLRequest(url: base.appendingPathComponent(path))
            if release { request.httpMethod = "POST"; request.httpBody = Data("{}".utf8) }
            let (data, _) = try await URLSession.shared.data(for: request)
            return try JSONSerialization.jsonObject(with: data) as! [String: Any]
        }
        let store = StudioStore(storageURL: root.appendingPathComponent("no-auto-child.json"))
        store.schedulingEnabled = false
        store.archive.settings.chatBackend = "remote"
        store.archive.settings.remote = RemoteConfiguration(endpoint: base.absoluteString + "/v1", model: "ownership-summary-no-auto")
        store.archive.settings.remote?.sendExtensions = true; store.archive.settings.remote?.telemetryProfile = "ds4"
        let skill = StudioSkill(name: "Real bounded context fixture", instructions: marker + String(repeating: " Skill instructions data.", count: 400), enabled: true)
        store.archive.settings.skills = [skill]
        let parentID = store.selected!.id
        store.mutateSession(parentID) { $0.allowSubagents = true; $0.allowWeb = false; $0.thinking = false; $0.maxTokens = 400 }
        let parent = store.selected!
        let delegated = Task { @MainActor () -> Result<String, Error> in
            do {
                return .success(try await store.delegateTask(WorkspaceAction(name: "delegate_task", arguments: ["task": "DELEGATE_LOAD_SKILL:" + skill.id.uuidString]), session: parent))
            } catch { return .failure(error) }
        }
        let deadline = Date().addingTimeInterval(15)
        var admitted = false
        while Date() < deadline {
            if (try await control("stats"))["ownership-final-count"] as? Int == 1 { admitted = true; break }
            await Task.yield()
        }
        guard admitted, let child = store.archive.sessions.first(where: { $0.parentSessionID == parentID }) else { preconditionFailure("Real delegate did not admit child request") }
        let id = child.id
        precondition(store.subagentWaiters[id] != nil && store.requests.values.contains { $0.session == id })
        let originalUser = child.messages.first { $0.role == "user" }!
        // ContextViews exposes exactly these changes while work is active (no disabled guard).
        let queuedFile = ChatAttachment(name: "queued-e.txt", text: "QUEUED_E_ATTACHMENT", originalBytes: 19)
        let draftFile = ChatAttachment(name: "draft-e.txt", text: "UNSENT_E_ATTACHMENT", originalBytes: 19)
        store.mutateSession(id) {
            $0.autoCompact = false; $0.contextWindow = 1024
            $0.draft = "QUEUED_E_FOLLOWUP"; $0.draftAttachments = [queuedFile]
        }
        store.sendMessage(sessionID: id) // The active decoder admits ordinary input only to the existing queue.
        store.pauseChatQueue(id)
        store.mutateSession(id) { $0.draft = "UNSENT_E_DRAFT"; $0.draftAttachments = [draftFile] }
        _ = try await control("release-final", release: true)
        let finishDeadline = Date().addingTimeInterval(15)
        while Date() < finishDeadline {
            let value = store.archive.sessions.first { $0.id == id }!
            if value.messages.contains(where: { $0.kind == "action_report" && $0.text.contains("Contesto insufficiente") }) && !store.agentRuns.contains(id) { break }
            await Task.yield()
        }
        let result = store.archive.sessions.first { $0.id == id }!
        let completed = result.actions?.filter { $0.name == "load_skill" && $0.state == "completed" && $0.result.contains(marker) }.count == 1
        let preserved = result.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count == 1
        let report = result.messages.filter { $0.kind == "action_report" && $0.text.contains("Contesto insufficiente") }.count == 1
        let resolved = store.subagentWaiters[id] == nil
        let parentState = store.archive.sessions.first { $0.id == parentID }!.subtasks?.first?.state ?? "missing"
        let stats = try await control("stats")
        let noRestart = !store.requests.values.contains { $0.session == id } && store.compacting.isEmpty && store.pendingContextTools[id] == nil && stats["ownership-final-count"] as? Int == 1
        let zeroSummary = stats["ownership-summary-count"] == nil
        let ownerClosed = store.agentTurnStarts[id] == nil
        let userIntact = result.messages.contains { $0.id == originalUser.id && $0.text == originalUser.text }
        print("AL-02 E no-auto child: real_delegate=true, auto_compact=\(result.autoCompact == true), limit=\(result.contextWindow ?? 0), tool_completed=\(completed), preserved_once=\(preserved), terminal_report=\(report), owner_closed=\(ownerClosed), zero_summary=\(zeroSummary), waiter_resolved=\(resolved), parent_state=\(parentState), no_restart=\(noRestart), original_user_intact=\(userIntact)")
        fflush(stdout)
        let draftsIntact = result.draft == "UNSENT_E_DRAFT" && result.draftAttachments == [draftFile]
        let queueIntact = result.queuePaused == true && result.queuedMessages?.count == 1 && result.queuedMessages?.first?.text == "QUEUED_E_FOLLOWUP" && result.queuedMessages?.first?.attachments == [queuedFile]
        var failureDelivered = false
        // A green must observe the real delegate failure before any fixture cleanup.
        if resolved {
            if case .failure(let error) = await delegated.value {
                failureDelivered = error.localizedDescription == L("Contesto insufficiente per il risultato dello strumento.")
            }
        } else {
            store.completeSubagent(id, result: .failure(MCPConnection.failure("Fixture cleanup after observed orphan")))
            _ = await delegated.value
        }
        precondition(result.autoCompact == false && result.contextWindow == 1024 && completed && preserved && report && userIntact && noRestart && zeroSummary && ownerClosed, "Fixture did not reach real no-compaction refusal after completed load_skill")
        precondition(resolved && parentState == "error" && failureDelivered && draftsIntact && queueIntact, "AL-02 E: explicit context refusal preserves tool but leaves real delegate waiter and parent subtask unresolved")
        print("PASS AL-02 E: context refusal finalized real delegate without retry or false tool failure")
    }

    @MainActor static func noAutoCompactControls(_ root: URL) {
        for routine in [false, true] {
            let store = StudioStore(storageURL: root.appendingPathComponent("no-auto-control-\(routine).json"))
            store.schedulingEnabled = false
            store.archive.settings.chatBackend = "remote"
            store.archive.settings.remote = RemoteConfiguration(endpoint: "http://127.0.0.1:1/v1", model: "no-auto-control")
            let file = ChatAttachment(name: "control.txt", text: "CONTROL_ATTACHMENT", originalBytes: 18)
            let history = ChatMessage(role: "user", text: String(repeating: "Bounded historical data. ", count: 400))
            let id = store.selected!.id
            store.mutateSession(id) {
                $0.autoCompact = false; $0.contextWindow = 1024; $0.allowWeb = false
                $0.messages = [history]; $0.draft = "ORDINARY_OR_UNSENT_DRAFT"; $0.draftAttachments = [file]
            }
            if routine { store.sendMessage(sessionID: id, toolResult: "ROUTINE_E_INPUT", isToolResult: false) }
            else { store.sendMessage(sessionID: id) }
            let value = store.selected!
            precondition(store.error?.contains("Contesto insufficiente") == true && store.requests.isEmpty && store.compacting.isEmpty && store.pendingContextTools[id] == nil)
            precondition(value.messages.first?.id == history.id && value.messages.first?.text == history.text)
            precondition(value.messages.allSatisfy { $0.kind != "tool_result" } && (value.actions ?? []).isEmpty && store.subagentWaiters.isEmpty)
            precondition(value.draft == "ORDINARY_OR_UNSENT_DRAFT" && value.draftAttachments == [file])
            if routine { precondition(value.messages.filter { $0.text == "ROUTINE_E_INPUT" && $0.kind == nil }.count == 1) }
            else { precondition(value.messages.count == 1) }
        }
        print("PASS AL-02 E controls: ordinary refusal unchanged; routine preserved as non-tool; draft/attachments intact; no dispatch")
    }

    @MainActor static func compactionChildFailure(_ root: URL, script: String, mode: String = "failure") async throws {
        let server = Process(), pipe = Pipe()
        server.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        server.arguments = [script]; server.standardOutput = pipe
        try server.run(); defer { server.terminate() }
        let port = String(decoding: pipe.fileHandleForReading.availableData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        let (store, id, action) = fixture(root)
        store.archive.settings.remote = RemoteConfiguration(endpoint: "http://127.0.0.1:\(port)/v1", model: mode == "failure" ? "summary-error" : "ownership-summary-" + mode)
        store.archive.settings.remote?.sendExtensions = true
        store.archive.settings.remote?.telemetryProfile = "ds4"
        let parent = ChatSession()
        store.archive.sessions.append(parent)
        store.mutateSession(parent.id) { $0.subtasks = [SubtaskRecord(title: "Compaction child", sessionID: id)] }
        store.mutateSession(id) {
            $0.parentSessionID = parent.id; $0.autoCompact = true; $0.contextWindow = 4096; $0.maxTokens = 400
            $0.messages.insert(ChatMessage(role: "user", text: String(repeating: "Historical data. ", count: 1800)), at: 0)
        }
        let originals = store.selected!.messages
        let originalTurn = store.hookTurnIDs[id]
        let registered = ImportBarrier()
        let waiting = Task { @MainActor () -> Result<String, Error> in
            do {
                let value: String = try await withCheckedThrowingContinuation { continuation in
                    store.subagentWaiters[id] = continuation; registered.release()
                }
                return .success(value)
            } catch { return .failure(error) }
        }
        await registered.wait()
        var prestartObserved = false
        let observer: Task<Void, Never>? = mode == "prestart" ? Task(priority: .high) { @MainActor in
            let deadline = Date().addingTimeInterval(5)
            while !Task.isCancelled && Date() < deadline {
                if store.pendingContextTools[id] != nil && store.compactionTasks[id] == nil {
                    prestartObserved = true
                    store.cancelSelected()
                    return
                }
                await Task.yield()
            }
        } : nil
        store.handleAgentResponse(sessionID: id, messageID: action.id)
        guard let tool = store.agentTasks[id] else { preconditionFailure("Missing real load_skill task") }
        await tool.value
        let base = URL(string: "http://127.0.0.1:\(port)")!
        func control(_ path: String, release: Bool = false) async throws -> [String: Any] {
            var request = URLRequest(url: base.appendingPathComponent(path))
            if release { request.httpMethod = "POST"; request.httpBody = Data("{}".utf8) }
            let (data, _) = try await URLSession.shared.data(for: request)
            return (try JSONSerialization.jsonObject(with: data)) as! [String: Any]
        }
        if mode == "prestart" {
            await observer?.value
            guard prestartObserved else {
                store.cancelSelected()
                _ = try await control("release-summary", release: true)
                if store.subagentWaiters[id] != nil { store.completeSubagent(id, result: .failure(CancellationError())) }
                _ = await waiting.value
                print("INCONCLUSIVE AL-02 Stop prestart: real pending/no-task window not observed; no coverage claimed")
                throw MCPConnection.failure("INCONCLUSIVE AL-02 Stop prestart: window not observed; qualification not accepted")
            }
            let deadline = Date().addingTimeInterval(5)
            var restarted = false
            while Date() < deadline {
                if (try await control("stats"))["ownership-summary-count"] as? Int ?? 0 > 0 { restarted = true; break }
                await Task.yield()
            }
            let resolved = store.subagentWaiters[id] == nil
            let parentError = store.archive.sessions.first(where: { $0.id == parent.id })?.subtasks?.first?.state == "error"
            let session = store.selected!
            let preserved = session.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count == 1
            let ownerClosed = store.agentTurnStarts[id] == nil
            print("AL-02 Stop prestart: observed_pending_without_task=\(prestartObserved), summary_after_stop=\(restarted), pending_nil=\(store.pendingContextTools[id] == nil), tool_completed=\(session.actions?.first?.state == "completed"), waiter_resolved=\(resolved), parent_error=\(parentError), preserved_once=\(preserved), owner_closed=\(ownerClosed)")
            fflush(stdout)
            _ = try await control("release-summary", release: true)
            if !resolved { store.completeSubagent(id, result: .failure(CancellationError())) }
            let outcome = await waiting.value
            let failed: Bool
            if case .failure = outcome { failed = true } else { failed = false }
            precondition(!restarted, "AL-02: deferred compaction starts a summary after Stop removed pending input")
            precondition(resolved && parentError && failed && preserved && ownerClosed && store.pendingContextTools[id] == nil && store.compacting.isEmpty && store.requests.isEmpty)
            precondition(session.actions?.first?.state == "completed" && session.actions?.first?.result.contains(marker) == true)
            print("PASS AL-02 Stop prestart: real window observed, child failure delivered, no summary admitted within 5s (bounded negative check)")
            return
        }
        if mode != "failure" {
            let deadline = Date().addingTimeInterval(15)
            var admitted = false
            while Date() < deadline {
                if (try await control("stats"))["ownership-summary-count"] as? Int ?? 0 > 0 { admitted = true; break }
                await Task.yield()
            }
            precondition(admitted && store.compacting.contains(id) && store.subagentWaiters[id] != nil)
            if mode == "delete" {
                store.deleteSession(store.selected!)
                precondition(store.archive.sessions.contains { $0.id == id } && store.error != nil)
                store.error = nil
            }
            if mode == "followup" {
                store.mutateSession(id) {
                    $0.draft = "FOLLOWUP_DURING_SUMMARY"
                    $0.draftAttachments = [ChatAttachment(name: "followup.txt", text: "FOLLOWUP_ATTACHMENT", originalBytes: 19)]
                }
                store.sendMessage(sessionID: id)
                precondition(store.selected!.queuedMessages?.count == 1 && store.selected!.draft.isEmpty)
                precondition(store.hookTurnIDs[id] == originalTurn && store.subagentWaiters[id] != nil)
                store.mutateSession(id) { $0.draft = "UNSENT_NEW_DRAFT" }
            }
            if mode == "stop" {
                store.cancelSelected()
                _ = try await control("release-summary", release: true)
            } else {
                _ = try await control("release-summary", release: true)
                let deadline = Date().addingTimeInterval(15)
                var resumed = false
                while Date() < deadline {
                    if (try await control("stats"))["ownership-final-count"] as? Int ?? 0 > 0 { resumed = true; break }
                    await Task.yield()
                }
                precondition(resumed && store.subagentWaiters[id] != nil, "Child waiter resolved before final response")
                precondition(!store.compacting.contains(id) && store.pendingContextTools[id] == nil)
                if mode == "delete" {
                    store.deleteSession(store.selected!)
                    precondition(store.archive.sessions.contains { $0.id == id } && store.error != nil)
                    store.error = nil
                }
                if mode == "stop-after" {
                    store.cancelSelected()
                    _ = try await control("release-final", release: true)
                    let outcome = await waiting.value
                    guard case .failure = outcome else { preconditionFailure("Stop after resume must fail child") }
                    let deadline = Date().addingTimeInterval(15)
                    while Date() < deadline && !store.requests.isEmpty { await Task.yield() }
                    let session = store.selected!
                    precondition(store.agentTurnStarts[id] == nil && store.pendingContextTools[id] == nil && store.compacting.isEmpty && store.requests.isEmpty)
                    precondition(session.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count == 1)
                    precondition(session.actions?.first?.state == "completed" && session.actions?.first?.result.contains(marker) == true)
                    precondition(store.archive.sessions.first(where: { $0.id == parent.id })?.subtasks?.first?.state == "error")
                    let stats = try await control("stats")
                    precondition(stats["ownership-final-count"] as? Int == 1)
                    print("PASS AL-02 Stop after resume: child failure, owner closed, real tool once, no restart")
                    return
                }
                if mode == "followup" {
                    let received = try await control("ownership-bodies")
                    let bodies = received["bodies"] as! [[String: Any]]
                    precondition(bodies.count == 1)
                    let messages = bodies[0]["messages"] as! [[String: Any]]
                    let matching = messages.filter { String(describing: $0["content"] ?? "").contains("FOLLOWUP_DURING_SUMMARY") }
                    precondition(matching.count == 1 && String(describing: matching[0]).contains("FOLLOWUP_ATTACHMENT"))
                    precondition(!String(describing: bodies).contains("UNSENT_NEW_DRAFT"))
                    precondition(store.hookTurnIDs[id] == originalTurn && store.selected!.queuedMessages?.isEmpty == true)
                }
                _ = try await control("release-final", release: true)
                let outcome = await waiting.value
                guard case .success(let text) = outcome else { preconditionFailure("Successful continuation failed child") }
                precondition(text == "OWNERSHIP_COMPACTION_FINAL")
                precondition(store.archive.sessions.first(where: { $0.id == parent.id })?.subtasks?.first?.state == "completed")
                let finalStats = try await control("stats")
                precondition(finalStats["ownership-final-count"] as? Int == 1)
                let session = store.selected!
                precondition(session.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count == 1)
                precondition(session.actions?.first?.state == "completed" && session.actions?.first?.result.contains(marker) == true && store.agentTurnStarts[id] == nil)
                let prefix = Array(session.messages.prefix(originals.count))
                precondition(prefix.count == originals.count && zip(prefix, originals).allSatisfy { a, b in a.id == b.id && a.text == b.text })
                if mode == "followup" {
                    precondition(store.selected!.draft == "UNSENT_NEW_DRAFT")
                    precondition(store.selected!.messages.filter { $0.text == "FOLLOWUP_DURING_SUMMARY" }.count == 1)
                    store.sendMessage(sessionID: id)
                    precondition(store.hookTurnIDs[id] != originalTurn)
                    let deadline = Date().addingTimeInterval(15)
                    while Date() < deadline && !store.requests.isEmpty { await Task.yield() }
                    let stats = try await control("stats")
                    precondition(stats["ownership-final-count"] as? Int == 2 && store.selected!.draft.isEmpty)
                    print("PASS AL-02 follow-up: input/attachment once, queued turn identity retained, independent next turn")
                }
                if mode == "delete" { print("PASS AL-02 delete rejected during summary and resumed request without opening confirmation") }
                print("PASS AL-02 compaction success: child pending until final, one continuation and preserved tool, parent completed")
                return
            }
        }
        let deadline = Date().addingTimeInterval(15)
        while Date() < deadline && !store.selected!.messages.contains(where: { $0.kind == "action_notice" && $0.text.contains("Compattazione non completata") }) { await Task.yield() }
        while Date() < deadline && store.compactionTasks[id] != nil { await Task.yield() }
        if mode == "stop" {
            let stoppedStats = try await control("stats")
            precondition(stoppedStats["ownership-final-count"] == nil, "Stop dispatched an unwanted continuation")
        }
        let session = store.selected!
        let summaryFailed = session.messages.contains { $0.kind == "action_notice" && $0.text.contains("Compattazione non completata") }
        let completed = session.actions?.filter { $0.name == "load_skill" && $0.state == "completed" && $0.result.contains(marker) }.count == 1
        let preserved = session.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count == 1
        let historicalPrefix = Array(session.messages.prefix(originals.count))
        let originalsIntact = historicalPrefix.count == originals.count && zip(historicalPrefix, originals).allSatisfy { current, original in current.id == original.id && current.text == original.text }
        let ownerClosed = store.agentTurnStarts[id] == nil
        let resolved = store.subagentWaiters[id] == nil
        let parentError = store.archive.sessions.first(where: { $0.id == parent.id })?.subtasks?.first?.state == "error"
        print("AL-02 compaction \(mode): summary_failed=\(summaryFailed), real_tool_completed=\(completed), preserved_once=\(preserved), originals_intact=\(originalsIntact), owner_closed=\(ownerClosed), waiter_resolved=\(resolved), parent_error=\(parentError)")
        fflush(stdout)
        // Cleanup only after capturing the observable orphan, never masks its state.
        if !resolved { store.completeSubagent(id, result: .failure(MCPConnection.failure("Fixture cleanup after captured orphan"))) }
        let outcome = await waiting.value
        let failed: Bool
        if case .failure = outcome { failed = true } else { failed = false }
        let released = !store.compacting.contains(id) && store.pendingContextTools[id] == nil && store.requests.isEmpty
        precondition(failed && released, "Compaction terminal must deliver failure and release busy/pending without restart")
        precondition(summaryFailed && completed && preserved && originalsIntact && ownerClosed, "Fixture did not reach real failed summary after tool completion")
        precondition(resolved && parentError, "AL-02: summary failure preserves tool but strands child waiter and parent task")
        print("PASS AL-02 compaction \(mode): real tool preserved, child failure delivered, parent error, busy released, no restart")
    }

    @MainActor static func unavailableControls(_ root: URL) {
        for matching in [false, true] {
            let (store, id, _) = fixture(root)
            store.archive.settings.remote?.model = ""
            let result = "Actual completed result " + marker
            store.pendingContextTools[id] = (matching ? result : "Different pending result", true)
            store.sendMessage(sessionID: id, toolResult: result)
            let session = store.selected!
            precondition(session.messages.filter { $0.kind == "tool_result" && $0.text == result }.count == 1)
            precondition(matching ? store.pendingContextTools[id] == nil : store.pendingContextTools[id]?.text == "Different pending result")
            precondition(store.agentTurnStarts[id] == nil && store.requests.isEmpty)
        }
        let (store, id, _) = fixture(root)
        store.archive.settings.remote?.model = ""
        let before = store.selected!.messages.count
        store.sendMessage(sessionID: id, toolResult: "Routine prompt", isToolResult: false)
        precondition(store.selected!.messages.count == before && store.agentTurnStarts[id] != nil && store.requests.isEmpty)
        store.finishAgentReport(id, reason: "Fixture cleanup")
        print("PASS AL-02 unavailable controls: matching pending consumed once, different pending preserved, routine not fabricated as tool")
    }

    @MainActor static func engineExit(_ root: URL, child: Bool) async {
        guard StudioPlatform.localInferenceAvailable else {
            print("SKIP AL-02 engine-exit: native local-inference capability unavailable; do not fake readiness on Intel")
            return
        }
        let (store, id, action) = fixture(root)
        store.archive.settings.chatBackend = "local"
        // Unit fixture of a previously ready ARM engine. Invoke the REAL callback
        // installed by StudioStore; no engine process/model is started by this test.
        store.modelState = "ready"; store.loadedModel = "ownership-fixture"
        var waiting: Task<Result<String, Error>, Never>?
        var parentID: UUID?
        if child {
            let parent = ChatSession()
            parentID = parent.id
            store.archive.sessions.append(parent)
            store.mutateSession(id) { $0.parentSessionID = parent.id }
            store.mutateSession(parent.id) { $0.subtasks = [SubtaskRecord(title: "Ownership child fixture", sessionID: id)] }
            let registered = ImportBarrier()
            waiting = Task { @MainActor () -> Result<String, Error> in
                do {
                    let value: String = try await withCheckedThrowingContinuation { continuation in
                        store.subagentWaiters[id] = continuation; registered.release()
                    }
                    return .success(value)
                } catch { return .failure(error) }
            }
            await registered.wait()
        }
        store.handleAgentResponse(sessionID: id, messageID: action.id)
        guard let task = store.agentTasks[id] else { preconditionFailure("Engine fixture did not start action") }
        store.engine.onExit?(17)
        precondition(!store.chatReady && store.requests.isEmpty)
        await task.value
        let record = store.selected!.actions!.first!
        precondition(record.name == "load_skill" && record.state == "completed" && record.result.contains(marker), "Engine failure changed the truth of the completed tool")
        let closed = store.agentTurnStarts[id] == nil
        let terminal = store.selected!.messages.contains { ["action_report", "action_notice"].contains($0.kind ?? "") }
        let waiterResolved = !child || store.subagentWaiters[id] == nil
        let noRestart = store.requests.isEmpty && store.pendingContextTools[id] == nil
        let preserved = store.selected!.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count == 1
        let parentError = !child || store.archive.sessions.first(where: { $0.id == parentID })?.subtasks?.first?.state == "error"
        print("AL-02 engine exit: child=\(child), tool_state=\(record.state), owner_closed=\(closed), terminal_notice=\(terminal), waiter_resolved=\(waiterResolved), no_restart=\(noRestart)")
        fflush(stdout)
        if store.subagentWaiters[id] != nil { store.completeSubagent(id, result: .failure(MCPConnection.failure("Test fixture cleanup after observing unresolved waiter"))) }
        let outcome = await waiting?.value
        let failed: Bool
        if case .failure = outcome { failed = true } else { failed = !child }
        precondition(preserved && parentError && failed, "Result must be preserved once and child must deliver a real parent failure")
        precondition(closed && terminal && waiterResolved && noRestart, "AL-02: completed tool survives in record but engine exit strands continuation/child waiter without terminal outcome")
        print("PASS AL-02 engine exit: completed tool retained, turn and optional child waiter finalized, no automatic generation")
    }

    @MainActor static func fixtureRequest(_ base: URL, release: Bool = false) async throws -> [String: Any] {
        var request = URLRequest(url: base.appendingPathComponent(release ? "release" : "state"))
        if release {
            request.httpMethod = "POST"; request.httpBody = Data("{}".utf8)
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let (data, response) = try await URLSession.shared.data(for: request)
        precondition((response as? HTTPURLResponse)?.statusCode == 200, "Fixture HTTP control failed")
        return try JSONSerialization.jsonObject(with: data) as! [String: Any]
    }

    @MainActor static func positiveImport(_ root: URL, script: String) async throws {
        let server = Process(), output = Pipe()
        server.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        server.arguments = [script]; server.standardOutput = output
        try server.run(); defer { if server.isRunning { server.terminate() } }
        guard let port = Int(String(decoding: output.fileHandleForReading.availableData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)) else {
            throw MCPConnection.failure("Local tool-result fixture did not start")
        }
        let base = URL(string: "http://127.0.0.1:\(port)")!
        let (store, id, action) = fixture(root)
        store.archive.settings.remote?.endpoint = base.absoluteString + "/v1"
        let draft = ChatAttachment(name: "draft.txt", text: "DRAFT_ATTACHMENT_MUST_NOT_BE_SENT", originalBytes: 33)
        let imported = ChatAttachment(name: "imported.txt", text: "IMPORTED_ATTACHMENT_MUST_NOT_BE_SENT", originalBytes: 36)
        store.mutateSession(id) { $0.draft = "UNSENT_DRAFT_MUST_NOT_BE_SENT"; $0.draftAttachments = [draft] }
        let originals = store.selected!.messages.map(\.text)
        let barrier = ImportBarrier()
        store.attachmentLoads.insert(id)
        let importer = Task { @MainActor in
            await barrier.wait()
            store.mutateSession(id) { $0.draftAttachments = ($0.draftAttachments ?? []) + [imported] }
            store.attachmentLoads.remove(id); store.scheduleChatQueue(id)
        }
        store.handleAgentResponse(sessionID: id, messageID: action.id)
        guard let task = store.agentTasks[id] else { preconditionFailure("Positive fixture did not start action") }
        await task.value
        var bodies = [[String: Any]]()
        let deadline = ProcessInfo.processInfo.systemUptime + 5
        repeat {
            bodies = try await fixtureRequest(base)["bodies"] as? [[String: Any]] ?? []
            if !bodies.isEmpty { break }
            if store.requests.isEmpty {
                let detail = store.selected!.messages.last(where: { $0.state == "error" })?.text ?? store.error ?? "no explicit error"
                throw MCPConnection.failure("Positive delivery did not reach fixture: " + detail)
            }
        } while ProcessInfo.processInfo.systemUptime < deadline
        precondition(bodies.count == 1 && store.attachmentLoads.contains(id), "Expected exactly one body while import is held")
        let messages = bodies[0]["messages"] as! [[String: Any]]
        let resultMessages = messages.filter { ($0["role"] as? String) == "user" && ($0["content"] as? String)?.contains("Risultato reale dello strumento load_skill") == true }
        precondition(resultMessages.count == 1 && (resultMessages[0]["content"] as! String).contains(marker))
        let encoded = String(decoding: try JSONSerialization.data(withJSONObject: bodies[0]), as: UTF8.self)
        precondition(!encoded.contains("UNSENT_DRAFT") && !encoded.contains("DRAFT_ATTACHMENT") && !encoded.contains("IMPORTED_ATTACHMENT"))
        precondition(store.selected!.draft == "UNSENT_DRAFT_MUST_NOT_BE_SENT" && store.selected!.draftAttachments == [draft])
        barrier.release(); await importer.value
        precondition(store.selected!.draftAttachments == [draft, imported])
        _ = try await fixtureRequest(base, release: true)
        let completed = ProcessInfo.processInfo.systemUptime + 5
        while (!store.requests.isEmpty || store.agentTurnStarts[id] != nil) && ProcessInfo.processInfo.systemUptime < completed { await Task.yield() }
        precondition(store.requests.isEmpty && store.agentTurnStarts[id] == nil && !store.agentRuns.contains(id))
        precondition(store.selected!.messages.prefix(originals.count).map(\.text) == originals)
        precondition(store.selected!.messages.filter { $0.kind == "tool_result" && $0.text.contains(marker) }.count == 1)
        precondition(store.selected!.messages.filter { $0.kind == "action_report" }.count == 1)
        precondition(store.selected!.draft == "UNSENT_DRAFT_MUST_NOT_BE_SENT" && store.selected!.draftAttachments == [draft, imported])
        precondition(store.selected!.actions?.count == 1 && store.selected!.actions?.first?.state == "completed")
        let finalBodies = try await fixtureRequest(base)["bodies"] as! [[String: Any]]
        precondition(finalBodies.count == 1, "Import completion restarted the model")
        print("PASS AL-02 positive: real load_skill body reached local backend once during import; draft/attachments preserved, one terminal owner, no restart")
    }

    @MainActor static func main() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("al02-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        if CommandLine.arguments.contains("--quit-pending-durable") {
            let index = CommandLine.arguments.firstIndex(of: "--context-fixture")!
            try await quitPendingDurable(root, script: CommandLine.arguments[index + 1])
        }
        else if let modeIndex = CommandLine.arguments.firstIndex(of: "--quit-pending-mode") {
            let index = CommandLine.arguments.firstIndex(of: "--context-fixture")!
            try await quitPendingDurable(root, script: CommandLine.arguments[index + 1], mode: CommandLine.arguments[modeIndex + 1])
        }
        else if CommandLine.arguments.contains("--delete-pending-postsummary") {
            let index = CommandLine.arguments.firstIndex(of: "--context-fixture")!
            try await deletePendingPostsummary(root, script: CommandLine.arguments[index + 1])
        }
        else if CommandLine.arguments.contains("--delete-pending-prestart") {
            let index = CommandLine.arguments.firstIndex(of: "--context-fixture")!
            try await deletePendingPrestart(root, script: CommandLine.arguments[index + 1])
        }
        else if CommandLine.arguments.contains("--delete-idle-control") { try deleteIdleControl(root) }
        else if CommandLine.arguments.contains("--oversize-child") {
            let index = CommandLine.arguments.firstIndex(of: "--context-fixture")!
            try await oversizeChild(root, script: CommandLine.arguments[index + 1])
        }
        else if CommandLine.arguments.contains("--no-auto-child") {
            let index = CommandLine.arguments.firstIndex(of: "--context-fixture")!
            try await noAutoCompactChild(root, script: CommandLine.arguments[index + 1])
        }
        else if CommandLine.arguments.contains("--no-auto-controls") { noAutoCompactControls(root) }
        else if let index = CommandLine.arguments.firstIndex(of: "--lifecycle"), CommandLine.arguments.indices.contains(index + 1) {
            let contextIndex = CommandLine.arguments.firstIndex(of: "--context-fixture")!
            try await compactionChildFailure(root, script: CommandLine.arguments[contextIndex + 1], mode: CommandLine.arguments[index + 1])
        }
        else if CommandLine.arguments.contains("--compaction-child-failure") || CommandLine.arguments.contains("--compaction-child-stop") || CommandLine.arguments.contains("--compaction-child-success") {
            guard let index = CommandLine.arguments.firstIndex(of: "--context-fixture"), CommandLine.arguments.indices.contains(index + 1) else { preconditionFailure("Missing --context-fixture") }
            try await compactionChildFailure(root, script: CommandLine.arguments[index + 1], mode: CommandLine.arguments.contains("--compaction-child-stop") ? "stop" : CommandLine.arguments.contains("--compaction-child-success") ? "success" : "failure")
        }
        else if CommandLine.arguments.contains("--positive") {
            guard let index = CommandLine.arguments.firstIndex(of: "--fixture"), CommandLine.arguments.indices.contains(index + 1) else { preconditionFailure("Missing --fixture path") }
            try await positiveImport(root, script: CommandLine.arguments[index + 1])
        }
        else if CommandLine.arguments.contains("--admission") { try await admission(root) }
        else if CommandLine.arguments.contains("--ordinary-input") { ordinaryInput(root) }
        else if CommandLine.arguments.contains("--oversize") { await oversizeBody(root) }
        else if CommandLine.arguments.contains("--engine-exit-child") { await engineExit(root, child: true) }
        else if CommandLine.arguments.contains("--engine-exit") { await engineExit(root, child: false) }
        else if CommandLine.arguments.contains("--import-blocked") { await blockedImport(root) }
        else {
            guard let index = CommandLine.arguments.firstIndex(of: "--fixture"), CommandLine.arguments.indices.contains(index + 1) else { preconditionFailure("Missing --fixture path") }
            try await admission(root)
            ordinaryInput(root)
            await oversizeBody(root)
            await blockedImport(root)
            try await positiveImport(root, script: CommandLine.arguments[index + 1])
            unavailableControls(root)
            await engineExit(root, child: false)
            await engineExit(root, child: true)
            guard let contextIndex = CommandLine.arguments.firstIndex(of: "--context-fixture"), CommandLine.arguments.indices.contains(contextIndex + 1) else { preconditionFailure("Missing --context-fixture") }
            noAutoCompactControls(root)
            try await noAutoCompactChild(root, script: CommandLine.arguments[contextIndex + 1])
            try await oversizeChild(root, script: CommandLine.arguments[contextIndex + 1])
            for mode in ["failure", "stop", "success", "stop-after", "followup", "delete", "prestart"] {
                try await compactionChildFailure(root, script: CommandLine.arguments[contextIndex + 1], mode: mode)
            }
            try await deletePendingPrestart(root, script: CommandLine.arguments[contextIndex + 1])
            try await deletePendingPostsummary(root, script: CommandLine.arguments[contextIndex + 1])
            try deleteIdleControl(root)
            // No further await after the root-task idle modal: H runs in isolated CLI invocations.
            print("PASS AL-02 ownership matrix complete")
        }
    }
}
