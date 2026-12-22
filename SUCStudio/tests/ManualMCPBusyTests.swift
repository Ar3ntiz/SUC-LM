import Foundation

@main struct ManualMCPBusyTests {
    @MainActor static func main() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = StudioStore(storageURL: root.appendingPathComponent("archive.json"))
        let configuration = MCPConfiguration(name: "Busy fixture", executable: "/usr/bin/python3", arguments: [CommandLine.arguments[1]], enabled: true)
        let client = MCPConnection(configuration, credentials: [:])
        defer { client.stop() }
        let tools = try await client.start()
        store.archive.settings.mcpServers = [configuration]
        store.mcpConnections[configuration.id] = client
        store.mcpTools = tools
        let origin = store.selected!.id
        let other = ChatSession()
        store.archive.sessions.append(other)
        let tool = tools.first { $0.name == "echo" }!

        func rejected(_ label: String) async throws {
            let count = store.mcpJobs.jobs.count
            do {
                try await store.runMCP(tool, argumentsJSON: #"{"text":"must not execute"}"#, sessionID: origin)
                preconditionFailure("Manual MCP accepted busy session: \(label)")
            } catch {
                precondition(error.localizedDescription.contains("turno"), "Expected busy-turn rejection for \(label), got \(error)")
            }
            precondition(store.mcpJobs.jobs.count == count, "Rejection started a job")
            precondition(store.archive.sessions.first { $0.id == origin }!.draftAttachments?.isEmpty != false)
        }

        // Set each state synchronously: no timing-dependent race or external inference.
        store.agentRuns.insert(origin)
        try await rejected("agent tool")
        precondition(store.agentRuns.contains(origin), "Manual rejection stopped the agent")
        // An occupied session must not prevent a manual call in another session.
        try await store.runMCP(tool, argumentsJSON: #"{"text":"other-session-result"}"#, sessionID: other.id)
        precondition(store.archive.sessions.first { $0.id == other.id }!.draftAttachments!.last!.text.contains("other-session-result"))
        precondition(store.agentRuns.contains(origin))
        store.agentRuns.remove(origin)

        store.pendingContextTools[origin] = ("agent-result-sentinel", true)
        try await rejected("pending result")
        precondition(store.pendingContextTools[origin]?.text == "agent-result-sentinel")
        store.pendingContextTools.removeValue(forKey: origin)
        store.compacting.insert(origin)
        try await rejected("compaction")
        precondition(store.compacting.contains(origin))
        store.compacting.remove(origin)
        store.agentTurnStarts[origin] = 0
        try await rejected("turn ownership")
        store.agentTurnStarts.removeValue(forKey: origin)
        store.editingSessions.insert(origin)
        try await rejected("editing")
        store.editingSessions.remove(origin)

        let record = ActionRecord(name: "mcp_call", details: "agent fixture", state: "running", result: "")
        store.recordAction(origin, record)
        let agentJob = try store.mcpJobs.start(client: client, tool: tool, input: ["text": "agent-result-sentinel"], session: origin, record: record.id, timeout: nil)
        try await rejected("running MCP agent job")
        await agentJob.task?.value
        precondition(agentJob.state == "completed" && agentJob.result?.contains("agent-result-sentinel") == true)
        precondition(!agentJob.delivered, "Manual rejection consumed the agent result")
        precondition(store.archive.sessions.first { $0.id == origin }!.actions!.first { $0.id == record.id }!.result.contains("agent-result-sentinel"))
        _ = store.mcpJobs.read(agentJob)
        precondition(agentJob.delivered)

        store.archive.settings.chatBackend = "remote"
        var remote = RemoteConfiguration()
        remote.model = "fixture"; remote.endpoint = "http://127.0.0.1:1/v1"
        store.archive.settings.remote = remote
        // Hold dispatch in the existing pre-generation hook task. This avoids
        // Keychain/network access while exercising a real owned request on Intel.
        store.archive.settings.hooks = [StudioHook(name: "Request gate", event: "UserPromptSubmit", command: "/usr/bin/true", enabled: true)]
        store.mutateSession(origin) { $0.draft = "generation fixture" }
        store.sendMessage(sessionID: origin)
        precondition(store.requests.values.contains { $0.session == origin })
        try await rejected("generation")
        let dispatchTasks = Array(store.requestHookTasks.values)
        for task in dispatchTasks { task.cancel() }
        store.archive.settings.hooks = []
        for task in dispatchTasks { await task.value }
        precondition(store.requests.isEmpty)
        store.agentTurnStarts.removeValue(forKey: origin)
        precondition(!store.sessionTurnBusy(origin))
        try await store.runMCP(tool, argumentsJSON: #"{"text":"free-session-result"}"#, sessionID: origin)
        precondition(store.archive.sessions.first { $0.id == origin }!.draftAttachments!.last!.text.contains("free-session-result"))
        precondition(store.mcpRuns.isEmpty && !store.mcpJobs.running())
        print("PASS MC-03: busy generation/tool/pending/compaction/turn/edit rejected without dispatch; independent and released sessions succeed")
    }
}
