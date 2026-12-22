import Foundation
@main struct MCPSchemaTests {
    static func readerFramingRed() {
        let valid = LineReader(maxBytes: 32)
        var accepted = [Data]()
        valid.consume(Data(repeating: 97, count: 32)) { accepted.append($0) }
        precondition(accepted.isEmpty, "A frame must wait for its newline")
        valid.consume(Data([10])) { accepted.append($0) }
        precondition(accepted == [Data(repeating: 97, count: 32)], "A frame exactly at the limit must survive fragmentation")
        // A complete oversized frame must not consume the next independent line.
        let recovery = LineReader(maxBytes: 32)
        var recovered = [Data]()
        recovery.consume(Data((String(repeating: "x", count: 33) + "\nvalid\n").utf8)) { recovered.append($0) }
        precondition(recovered == [Data("valid".utf8)])
        print("PASS MC-01 controls: exact-limit fragmented frame and recovery after complete oversized frame")
        let reader = LineReader(maxBytes: 32)
        var received = [Data]()
        reader.consume(Data(repeating: 120, count: 33)) { received.append($0) }
        precondition(received.isEmpty)
        let tail = Data("{\"id\":\"tail\"}\n".utf8)
        reader.consume(tail) { received.append($0) }
        print("MC-01 reader: max_bytes=32, prefix_bytes=33, prefix_has_newline=false, tail_bytes=\(tail.count), delivered_count=\(received.count), delivered=\(received.map { String(decoding: $0, as: UTF8.self) })")
        fflush(stdout)
        precondition(received.isEmpty, "MC-01: oversized frame tail was reinterpreted as a new valid JSON frame")
        print("PASS MC-01 reader: oversized tail discarded through newline")
    }
    static func readerFramingMatrix() {
        func check(_ chunks: [Data], lines expected: [Data], oversizes: Int, recover: Bool = true) {
            let reader = LineReader(maxBytes: 32, recoverAfterOversize: recover)
            var lines = [Data](), lost = 0
            for chunk in chunks {
                reader.consumeEvents(chunk) { event in
                    switch event { case .line(let line): lines.append(line); case .oversize: lost += 1 }
                }
            }
            precondition(lines == expected && lost == oversizes, "Reader framing matrix mismatch")
        }
        let exact = Data(repeating: 97, count: 32)
        check([exact, Data([10])], lines: [exact], oversizes: 0)
        check([Data("\n \t\r\nvalid\r\n".utf8)], lines: [Data(), Data(" \t\r".utf8), Data("valid\r".utf8)], oversizes: 0)
        // CR is a raw byte before LF: 31 + CR fits, 32 + CR exceeds the cap.
        check([Data(repeating: 97, count: 31) + Data([13, 10])], lines: [Data(repeating: 97, count: 31) + Data([13])], oversizes: 0)
        check([exact + Data([13, 10])], lines: [], oversizes: 1)
        let wire = Data((String(repeating: "x", count: 33) + "{\"id\":1}\nvalid\n").utf8)
        for split in 0...wire.count {
            check([Data(wire.prefix(split)), Data(wire.dropFirst(split))], lines: [Data("valid".utf8)], oversizes: 1)
            check([Data(wire.prefix(split)), Data(wire.dropFirst(split))], lines: [], oversizes: 1, recover: false)
        }
        check(wire.map { Data([$0]) }, lines: [Data("valid".utf8)], oversizes: 1)
        check(wire.map { Data([$0]) }, lines: [], oversizes: 1, recover: false)
        // No LF: oversize is delivered immediately and once, not deferred to EOF.
        check([Data(repeating: 120, count: 33)], lines: [], oversizes: 1)
        check([Data(repeating: 120, count: 33), Data(repeating: 120, count: 100), Data("\nvalid\n".utf8)], lines: [Data("valid".utf8)], oversizes: 1)
        print("PASS MC-01 reader matrix: raw cap/CRLF/blank/all split points/byte fragments/immediate single oversize/EOF discard/recovery and sticky protocol discard")
    }
    @MainActor static func mcpFramingTests(fixture: String, mode: String) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("mc01-mcp-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let config = MCPConfiguration(name: "Framing fixture", transport: "stdio", executable: "/usr/bin/python3", arguments: [fixture, root.path, mode], enabled: true)
        let client = MCPConnection(config, credentials: [:])
        var disconnected = 0
        client.onDisconnect = { disconnected += 1 }
        defer { client.stop() }
        let tools = try await client.start()
        precondition(tools.count == 1)
        var completions = [0, 0], failures = [false, false], results = [String?](repeating: nil, count: 2)
        let tasks = (0..<2).map { index in Task { @MainActor in
            do { results[index] = try await client.call(tools[0], arguments: ["index": index], timeout: nil) }
            catch { failures[index] = true }
            completions[index] += 1
        } }
        let admissionDeadline = Date().addingTimeInterval(15)
        while !FileManager.default.fileExists(atPath: root.appendingPathComponent("calls-admitted").path) && Date() < admissionDeadline { try await Task.sleep(nanoseconds: 5_000_000) }
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("calls-admitted").path) else {
            client.stop(); for task in tasks { await task.value }
            throw MCPConnection.failure("INCONCLUSIVE MC-01 MCP: two real calls not admitted")
        }
        try Data().write(to: root.appendingPathComponent("release-tail"))
        let deadline = Date().addingTimeInterval(5)
        while (completions.reduce(0, +) < 2 || (mode != "valid" && disconnected == 0)) && Date() < deadline { try await Task.sleep(nanoseconds: 5_000_000) }
        // Snapshot before cleanup: explicit stop must not manufacture the expected verdict.
        let observedCompletions = completions, observedFailures = failures, observedResults = results, observedDisconnects = disconnected
        let prefixWritten = FileManager.default.fileExists(atPath: root.appendingPathComponent("prefix-written").path)
        let tailWritten = FileManager.default.fileExists(atPath: root.appendingPathComponent("tail-written").path)
        print("MC-01 MCP \(mode): calls_admitted=true, prefix_written=\(prefixWritten), tail_written=\(tailWritten), completions_before_cleanup=\(observedCompletions), failures_before_cleanup=\(observedFailures), results_before_cleanup=\(observedResults), disconnects_before_cleanup=\(observedDisconnects)")
        fflush(stdout)
        client.stop(); for task in tasks { await task.value }
        precondition(completions == [1, 1] && disconnected == 1, "MCP calls/disconnect must each complete exactly once")
        if mode == "valid" {
            precondition(observedCompletions == [1, 1] && observedFailures == [false, false] && observedResults == ["VALID_0", "VALID_1"] && observedDisconnects == 0, "Valid blank/CRLF/fragmented MCP responses must survive")
        } else {
            precondition(observedCompletions == [1, 1] && observedFailures == [true, true] && observedResults.allSatisfy { $0 == nil } && observedDisconnects == 1, "MC-01 MCP: framing/EOF did not fail both timeout:nil calls before cleanup")
        }
        print("PASS MC-01 MCP \(mode): two real calls finalized once, no forged tail success")
    }
    @MainActor static func main() async throws {
        if let index = CommandLine.arguments.firstIndex(of: "--mcp-framing-fixture") {
            let modes = CommandLine.arguments.firstIndex(of: "--mcp-framing-case").map { [CommandLine.arguments[$0 + 1]] } ?? ["oversize", "valid", "eof-normal", "eof-discard", "invalid-blank"]
            for mode in modes { try await mcpFramingTests(fixture: CommandLine.arguments[index + 1], mode: mode) }
            return
        }
        if CommandLine.arguments.contains("--reader-framing-red") {
            readerFramingMatrix()
            readerFramingRed()
            return
        }
        readerFramingMatrix()
        let reader=LineReader(maxBytes:32),expected=["alpha","beta","gamma"]
        var received=[String]()
        for chunk in ["al","pha\nbeta\ngam","ma\n"] {reader.consume(Data(chunk.utf8)){received.append(String(decoding:$0,as:UTF8.self))}}
        precondition(received==expected)
        let reaID=UUID(),otherID=UUID()
        let rea=MCPTool(serverID:reaID,serverName:"REA mcp",name:"echo",description:"Fixture only",schema:"{\"type\":\"object\"}")
        for name in ["rea","REA"," REA MCP ","rea-mcp",reaID.uuidString.lowercased()] {
            let resolved=try MCPCatalog.serverID(name,tools:[rea]);precondition(resolved==reaID)
            let page=try MCPCatalog.read(WorkspaceAction(name:"mcp_list",arguments:["server":name]),tools:[rea]);precondition(page.contains("REA mcp"))
            let schema=try MCPCatalog.read(WorkspaceAction(name:"mcp_schema",arguments:["server":name,"tool":"echo"]),tools:[rea]);precondition(schema.contains("object"))
        }
        let other=MCPTool(serverID:otherID,serverName:"REA-MCP",name:"echo",description:"",schema:"{}")
        do{_=try MCPCatalog.serverID("rea",tools:[rea,other]);preconditionFailure("Ambiguous alias accepted")}catch{precondition(error.localizedDescription.contains("ambiguo"))}
        let exact=try MCPCatalog.serverID("REA mcp",tools:[rea,other]);precondition(exact==reaID)
        do{_=try MCPCatalog.serverID("missing",tools:[rea]);preconditionFailure("Unknown name accepted")}catch{precondition(error.localizedDescription.contains("disponibili") && !error.localizedDescription.contains("non connesso"))}
        do{_=try MCPCatalog.serverID("rea",tools:[]);preconditionFailure("Disconnected server accepted")}catch{}
        print("MCP server identity PASS: canonical names, unique aliases, UUID, ambiguity rejection and accurate diagnostics.")
        let fixture=CommandLine.arguments[1]
        let framingFixture = URL(fileURLWithPath: fixture).deletingLastPathComponent().appendingPathComponent("mcp_framing_fixture.py").path
        for mode in ["oversize", "valid", "eof-normal", "eof-discard", "invalid-blank"] {
            try await mcpFramingTests(fixture: framingFixture, mode: mode)
        }
        for transport in ["stdio","http"] {
            for oversized in [false,true] {
                let flag=oversized ? "--oversized-schema":"--large-schema"
                var config=MCPConfiguration(name:"Schema fixture",transport:transport,executable:"/usr/bin/python3",arguments:[fixture,flag],enabled:true)
                var process:Process?
                if transport=="http" {
                    let server=Process(),output=Pipe();server.executableURL=URL(fileURLWithPath:"/usr/bin/python3");server.arguments=[fixture,"--http",flag];server.standardOutput=output
                    try server.run();process=server
                    let data=output.fileHandleForReading.availableData
                    let port=Int(String(decoding:data,as:UTF8.self).trimmingCharacters(in:.whitespacesAndNewlines))!
                    config.endpoint="http://127.0.0.1:\(port)/mcp";config.headers=["Authorization":"Bearer fixture"]
                }
                defer{process?.terminate()}
                let client=MCPConnection(config,credentials:[:]);defer{client.stop()}
                do {
                    let tools=try await client.start()
                    precondition(!oversized && tools.count==1)
                    let schema=tools[0].schema
                    precondition(schema.utf8.count>1024*1024 && schema.utf8.count<MCPConnection.maxSchemaBytes)
                    precondition(!schema.contains("\n"))
                    let decoded=try JSONSerialization.jsonObject(with:Data(schema.utf8)) as! [String:Any]
                    let properties=decoded["properties"] as! [String:Any]
                    let payload=properties["payload"] as! [String:Any]
                    precondition((payload["description"] as! String).count==2*1024*1024)
                } catch {
                    guard oversized else{throw error}
                    precondition(error.localizedDescription.contains("large_schema") && error.localizedDescription.contains("3 MiB"))
                }
            }
        }
        for transport in ["stdio","http"] {
            var config=MCPConfiguration(name:"Result fixture",transport:transport,executable:"/usr/bin/python3",arguments:[fixture],enabled:true)
            var process:Process?
            if transport=="http" {
                let server=Process(),output=Pipe();server.executableURL=URL(fileURLWithPath:"/usr/bin/python3");server.arguments=[fixture,"--http"];server.standardOutput=output
                try server.run();process=server
                let port=String(decoding:output.fileHandleForReading.availableData,as:UTF8.self).trimmingCharacters(in:.whitespacesAndNewlines)
                config.endpoint="http://127.0.0.1:\(port)/mcp";config.headers=["Authorization":"Bearer fixture"]
            }
            defer{process?.terminate()}
            let client=MCPConnection(config,credentials:[:]);defer{client.stop()}
            let tools=try await client.start();let tool=tools.first{$0.name=="echo"}!
            // ASCII, Unicode and worst-case JSON escaping, including the exact boundary.
            for unit in ["x","é","\u{0001}"] {
                let result=try await client.call(tool,arguments:["result_bytes":MCPConnection.maxResultBytes,"unit":unit],timeout:120)
                precondition(result.utf8.count==MCPConnection.maxResultBytes)
                precondition(result==String(repeating:unit,count:MCPConnection.maxResultBytes/unit.utf8.count))
            }
            do {
                _=try await client.call(tool,arguments:["result_bytes":MCPConnection.maxResultBytes+1],timeout:120)
                preconditionFailure("Oversized MCP result accepted")
            } catch {precondition(error.localizedDescription.contains("oltre 4 MiB"))}
            print("MCP results \(transport): intact 4 MiB ASCII/Unicode/escaped text accepted; 4 MiB + 1 rejected.")
        }
        let serverID=UUID()
        let tools=(0..<27).map{MCPTool(serverID:serverID,serverName:"fixture",name:String(format:"tool_%02d",$0),description:"Fixture searchable",schema:"{\"type\":\"object\"}")}
        let first=try MCPCatalog.read(WorkspaceAction(name:"mcp_list",arguments:["server":"fixture"]),tools:tools)
        let page=try JSONSerialization.jsonObject(with:Data(first.utf8)) as! [String:Any]
        precondition(page["next_offset"] as? Int==10 && (page["tools"] as? [[String:Any]])?.count==10)
        let largeSchema:[String:Any]=["type":"object","properties":["large":["type":"string","description":String(repeating:"x",count:20_000)],"a/b~c":["type":"integer"]]]
        let largeTool=MCPTool(serverID:serverID,serverName:"fixture",name:"large",description:"",schema:String(decoding:try JSONSerialization.data(withJSONObject:largeSchema),as:UTF8.self))
        let fragment=try MCPCatalog.read(WorkspaceAction(name:"mcp_schema",arguments:["server":"fixture","tool":"large"]),tools:[largeTool])
        precondition(fragment.utf8.count<4096 && fragment.contains("fragmented"))
        let leaf=try MCPCatalog.read(WorkspaceAction(name:"mcp_schema",arguments:["server":"fixture","tool":"large","path":"/properties/a~1b~0c"]),tools:[largeTool])
        precondition(leaf.contains("integer"))
        precondition(MCPCatalog.prompt(tools+[largeTool]).utf8.count<4096)
        if let executable=ProcessInfo.processInfo.environment["SUC_TEST_REA_EXECUTABLE"] {
            let config=MCPConfiguration(name:"REA catalog check",transport:"stdio",executable:executable,arguments:["mcp"],enabled:true)
            let directory=URL(fileURLWithPath:executable).deletingLastPathComponent().path
            let client=MCPConnection(config,credentials:["PATH":directory+":/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"])
            defer{client.stop()}
            let tools=try await client.start()
            precondition(tools.contains{$0.name=="compare_web_captures"})
            precondition(tools.contains{$0.schema.utf8.count>128*1024})
            precondition(MCPCatalog.prompt(tools).utf8.count<4096)
            print("Actual REA catalog: \(tools.count) tools connected; largest compact schema \(tools.map{$0.schema.utf8.count}.max() ?? 0) bytes; no tools called.")
        }
        print("MCP schema tests PASS: stdio/HTTP accept intact compact schemas above 1 MiB, reject schemas above 3 MiB with tool-specific diagnostics.")
    }
}
