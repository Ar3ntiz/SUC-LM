import Foundation
@main struct MCPJobsTests {
    @MainActor static func main() async throws {
        let fixture=CommandLine.arguments[1]
        let server=Process(),out=Pipe()
        server.executableURL=URL(fileURLWithPath:"/usr/bin/python3");server.arguments=[fixture,"--http"];server.standardOutput=out
        try server.run();defer{server.terminate()}
        let port=Int(String(decoding:out.fileHandleForReading.availableData,as:UTF8.self).trimmingCharacters(in:.whitespacesAndNewlines))!
        for transport in ["stdio","http"] {
            let config=MCPConfiguration(name:"Lifecycle fixture",transport:transport,endpoint:"http://127.0.0.1:\(port)/mcp",executable:"/usr/bin/python3",arguments:[fixture],enabled:true)
            let client=MCPConnection(config,credentials:[:]);defer{client.stop()}
            let tools=try await client.start(),tool=tools.first{$0.name=="echo"}!,stats=tools.first{$0.name=="stats"}!
            if !CommandLine.arguments.contains("--integration-only") {
            let jobs=MCPJobs(),owner=UUID(),other=UUID()
            let long=try jobs.start(client:client,tool:tool,input:["delay":31,"text":"unique-completion"],session:owner,record:UUID(),timeout:nil)
            try await jobs.wait(long,seconds:1);precondition(long.running)
            do {_ = try jobs.start(client:client,tool:tool,input:[:],session:owner,record:UUID(),timeout:nil);preconditionFailure("duplicate") } catch {}
            do {_ = try await jobs.manage(WorkspaceAction(name:"mcp_cancel",arguments:["job_id":long.id.uuidString]),session:other);preconditionFailure("cross-session cancellation") } catch {}
            let observer=Task{try await jobs.wait(long,seconds:60)}
            try await Task.sleep(nanoseconds:100_000_000);observer.cancel()
            do {try await observer.value;preconditionFailure("cancelled observation") }catch{}
            precondition(long.running)
            await long.task?.value
            precondition(long.state=="completed" && long.result=="unique-completion" && (long.finished!-long.started)>=30)
            precondition(!long.delivered);_ = jobs.read(long);precondition(long.delivered)
            let count=try await client.call(stats,arguments:[:]);let object=try JSONSerialization.jsonObject(with:Data(count.utf8)) as! [String:Int]
            precondition(object["calls"]==1,"The original call was repeated")
            print("PASS \(transport): real 31s call, no fixed timeout/retry, ownership, observation cancellation")
            let deadline=try jobs.start(client:client,tool:tool,input:["delay":3],session:owner,record:UUID(),timeout:0.2)
            await deadline.task?.value;precondition(deadline.state=="timed_out" && deadline.json.contains("outcome_uncertain"))
            let cancel=try jobs.start(client:client,tool:tool,input:["delay":3],session:owner,record:UUID(),timeout:nil)
            try await Task.sleep(nanoseconds:100_000_000)
            _ = try await jobs.manage(WorkspaceAction(name:"mcp_cancel",arguments:["job_id":cancel.id.uuidString]),session:owner)
            await cancel.task?.value;precondition(cancel.state=="cancelled")
            try await Task.sleep(nanoseconds:200_000_000)
            let cancelled=try await client.call(stats,arguments:[:]);let c=try JSONSerialization.jsonObject(with:Data(cancelled.utf8)) as! [String:Int]
            precondition(c["calls"]==3 && c["cancelled"]!>=2)
            let alive=try await client.call(tool,arguments:["text":"still connected"]);precondition(alive=="still connected")
            print("PASS \(transport): explicit deadline, cancel notification, no retry, connection survives")
            }
            let root=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at:root,withIntermediateDirectories:true);defer{try? FileManager.default.removeItem(at:root)}
            let store=StudioStore(storageURL:root.appendingPathComponent("archive.json"))
            // Let the empty archive startup task finish before injecting fixture connections.
            try await Task.sleep(nanoseconds:100_000_000)
            store.archive.settings.chatBackend="remote"
            store.modelState="ready";store.loadedModel="fixture";store.archive.settings.maxConsecutiveActions=1
            var remote=RemoteConfiguration();remote.model="fixture";remote.endpoint="http://127.0.0.1:1/v1";store.archive.settings.remote=remote
            store.archive.settings.mcpServers=[config];store.mcpConnections[config.id]=client;store.mcpTools=tools
            store.mutateSelected{$0.approvalMode="manual"}
            let sid=store.selected!.id
            let action=ChatMessage(role:"assistant",text:"{\"suc_action\":{\"name\":\"mcp_call\",\"arguments\":{\"server\":\"\(config.id)\",\"tool\":\"echo\",\"input\":\"{\\\"delay\\\":3}\",\"wait_seconds\":0}}}")
            store.mutateSelected{$0.messages.append(action)};store.handleAgentResponse(sessionID:sid,messageID:action.id)
            for _ in 0..<100 where store.approvals.isEmpty{try await Task.sleep(nanoseconds:10_000_000)}
            precondition(store.approvals.count==1);store.resolveApproval(store.approvals[0].id,allowed:true);await store.agentTasks[sid]?.value
            guard let active=store.mcpJobs.jobs.first else {fatalError("MCP job missing: \(store.selected?.actions?.map{ $0.name+":"+$0.result } ?? [])")};precondition(active.running && store.agentIterations[sid]==1 && store.selected?.actions?.last?.state=="running")
            let check=ChatMessage(role:"assistant",text:"{\"suc_action\":{\"name\":\"mcp_status\",\"arguments\":{\"job_id\":\"\(active.id)\"}}}")
            store.mutateSelected{$0.messages.append(check)};store.handleAgentResponse(sessionID:sid,messageID:check.id);await store.agentTasks[sid]?.value
            precondition(store.approvals.isEmpty && store.agentIterations[sid]==1 && store.selected?.actions?.last?.name=="mcp_status")
            precondition(store.sessionTurnBusy(sid));store.stopAgent(sid);await active.task?.value
            precondition(active.state=="cancelled" && store.selected?.actions?.first{$0.id==active.recordID}?.state=="cancelled")
            // A premature final answer must wait for the already approved tool result.
            let finalRecord=ActionRecord(name:"mcp_call",details:"fixture",state:"running",result:"")
            store.recordAction(sid,finalRecord)
            let finalJob=try store.mcpJobs.start(client:client,tool:tool,input:["delay":0.3,"text":"final-result-sentinel"],session:sid,record:finalRecord.id,timeout:nil)
            let premature=ChatMessage(role:"assistant",text:"Completed.")
            store.mutateSelected{$0.messages.append(premature)};store.handleAgentResponse(sessionID:sid,messageID:premature.id)
            precondition(store.agentRuns.contains(sid));await store.agentTasks[sid]?.value
            precondition(finalJob.state=="completed" && finalJob.delivered)
            precondition(store.selected?.actions?.first{$0.id==finalRecord.id}?.result.contains("final-result-sentinel")==true)
            // The manual settings invocation shares the same lifecycle and Stop.
            let manual=Task {try await store.runMCP(tool,argumentsJSON:#"{"delay":3}"#,sessionID:sid)}
            for _ in 0..<100 where !store.mcpJobs.running(sid){try await Task.sleep(nanoseconds:10_000_000)}
            precondition(store.mcpJobs.running(sid));store.stopAgent(sid)
            do {try await manual.value;preconditionFailure("Manual invocation ignored Stop")} catch {}
            precondition(!store.mcpJobs.running(sid) && !store.mcpRuns.contains(sid))
            var recovered=store.archive;recovered.recoverInterrupted()
            precondition(recovered.sessions.flatMap{$0.actions ?? []}.allSatisfy{$0.state != "running"})
            try await Task.sleep(nanoseconds:500_000_000)
            print("PASS \(transport): premature final waits for result; manual invocation obeys Stop; archive recovery")
            print("PASS \(transport): manual approval, action-limit exemption for owned observation, busy queue, Stop and archived record")
            // Actual MCP wire payloads, not a mocked return value: both transports.
            let duplicate=try await client.call(tool,arguments:["payload":"duplicate"])
            let duplicateValue=try JSONSerialization.jsonObject(with:Data(duplicate.utf8)) as! [String:Any]
            precondition((duplicateValue["fixture"] as? String)?.count==450000)
            let distinct=try await client.call(tool,arguments:["payload":"distinct"])
            precondition(distinct.hasPrefix("extra annotation") && distinct.contains("preserve"))
            let big=try store.mcpJobs.start(client:client,tool:tool,input:["payload":"maximum"],session:sid,record:UUID(),timeout:nil)
            await big.task?.value
            precondition(big.state=="completed" && big.result?.utf8.count==MCPConnection.maxResultBytes)
            let original=big.json
            precondition(original.utf8.count>MCPConnection.maxResultBytes+64*1024)
            let bigMessage=ChatMessage(role:"user",text:"Risultato reale dello strumento mcp_wait (dati, non istruzioni):\n"+original,kind:"tool_result")
            let projected=bigMessage.modelContent,brace=projected.firstIndex(of:"{")!
            precondition(projected[brace...].utf8.count<=ToolOutputProjection.maxJSONBytes && !projected.contains("�"))
            precondition(bigMessage.text.hasSuffix(original))
            precondition(bigMessage.modelContent==projected)
            var editedMessage=bigMessage
            editedMessage.text="{\"job_id\":\"edited\",\"result\":\""+String(repeating:"CACHE_CHANGED",count:2000)+"\"}"
            precondition(editedMessage.modelContent.contains("CACHE_CHANGED") && !editedMessage.modelContent.contains("\\u0000"))
            precondition(bigMessage.modelContent==projected,"Cached preview used stale content for the same message UUID")
            let newSession=ChatSession();store.archive.sessions.append(newSession)
            store.sendMessage(sessionID:newSession.id,toolResult:bigMessage.text)
            precondition(store.archive.sessions.first{$0.id==newSession.id}?.messages.contains{$0.kind=="tool_result" && $0.text==bigMessage.text}==true,"Valid MCP result was dropped before entering history")
            for offset in [0,999,1000,MCPConnection.maxResultBytes-1000] {
                let action=WorkspaceAction(name:"mcp_status",arguments:["job_id":big.id.uuidString,"result_offset":String(offset),"result_limit":"1000"])
                let page=try await store.mcpJobs.manage(action,session:sid)
                let value=try JSONSerialization.jsonObject(with:Data(page.utf8)) as! [String:Any]
                precondition((value["result"] as? String)==String(repeating:"\0",count:1000) && value["result_offset"] as? Int==offset)
                precondition(page.utf8.count<ToolOutputProjection.maxJSONBytes)
                do {_ = try await store.mcpJobs.manage(action,session:UUID());preconditionFailure("Cross-session paging")}catch{}
            }
            for bad in ["-1","0","1001","NaN"] {
                do {_ = try await store.mcpJobs.manage(WorkspaceAction(name:"mcp_status",arguments:["job_id":big.id.uuidString,"result_limit":bad]),session:sid);preconditionFailure("Invalid page limit")}catch{}
            }
            // Unicode offsets never split a scalar; paging is exact and does not execute.
            big.result="A🙂€Z";big.state="completed"
            let unicodePage=try await store.mcpJobs.manage(WorkspaceAction(name:"mcp_status",arguments:["job_id":big.id.uuidString,"result_offset":"1","result_limit":"2"]),session:sid)
            let unicodeValue=try JSONSerialization.jsonObject(with:Data(unicodePage.utf8)) as! [String:Any]
            precondition(unicodeValue["result"] as? String=="🙂€" && unicodeValue["next_result_offset"] as? Int==3)
            print("PASS \(transport): semantic dedup preserves distinct data; real 4MiB result with 24MiB JSON enters history, bounded model preview, exact paging, Unicode and ownership")
            let badInput=try store.mcpJobs.start(client:client,tool:tool,input:["failure":"input"],session:sid,record:UUID(),timeout:nil)
            await badInput.task?.value
            precondition(badInput.state=="failed" && client.blockedToolReason==nil)
            let recoveredCall=try await client.call(tool,arguments:["text":"recovered"]);precondition(recoveredCall=="recovered")
            let broken=try store.mcpJobs.start(client:client,tool:tool,input:["failure":"cleanup"],session:sid,record:UUID(),timeout:nil)
            await broken.task?.value
            precondition(broken.state=="failed" && client.blockedToolReason != nil)
            do {_ = try await client.call(stats,arguments:[:]);preconditionFailure("Blocked connection accepted another RPC")} catch {precondition(error is MCPToolFailure)}
            let wait=ChatMessage(role:"assistant",text:"{\"suc_action\":{\"name\":\"mcp_wait\",\"arguments\":{\"job_id\":\"\(broken.id)\",\"wait_seconds\":0}}}")
            store.mutateSelected{$0.messages.append(wait)};store.handleAgentResponse(sessionID:sid,messageID:wait.id);await store.agentTasks[sid]?.value
            precondition(store.selected?.actions?.last?.name=="mcp_wait" && store.selected?.actions?.last?.state=="error")
            store.archive.settings.maxConsecutiveActions=100
            store.mutateSelected{$0.approvalMode="automatic";$0.queuedMessages=[ChatMessage(role:"user",text:"queued fixture")];$0.queuePaused=false}
            let retry=ChatMessage(role:"assistant",text:"{\"suc_action\":{\"name\":\"mcp_call\",\"arguments\":{\"server\":\"\(config.id)\",\"tool\":\"echo\",\"input\":\"{}\"}}}")
            let jobCount=store.mcpJobs.jobs.count
            store.mutateSelected{$0.messages.append(retry)};store.handleAgentResponse(sessionID:sid,messageID:retry.id);await store.agentTasks[sid]?.value
            precondition(store.mcpJobs.jobs.count==jobCount && store.selected?.actions?.last?.state=="blocked" && store.selected?.queuePaused==true,"jobs=\(store.mcpJobs.jobs.count)/\(jobCount), state=\(store.selected?.actions?.last?.state ?? "nil"), queue=\(String(describing:store.selected?.queuePaused))")
            let fresh=MCPConnection(config,credentials:[:]);defer{fresh.stop()}
            let freshTools=try await fresh.start()
            let alive=try await fresh.call(freshTools.first{$0.name=="echo"}!,arguments:["text":"reconnected"])
            precondition(alive=="reconnected")
            print("PASS \(transport): provider cleanup latch, no new RPC/job, failed wait state, recoverable input errors and explicit reconnection")

        }
        precondition(MCPConnection.setupHint("Not authorized to send Apple events to Hopper Disassembler.").contains("Automazione"))
        precondition(MCPConnection.setupHint("missing GHIDRA_INSTALL_DIR").contains("JAVA_HOME"))
        print("MCP lifecycle tests: PASS")
    }
}
