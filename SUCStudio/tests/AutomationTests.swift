import Foundation
@main struct AutomationTests {
 @MainActor static func main() async throws {
  let root=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString);try FileManager.default.createDirectory(at:root,withIntermediateDirectories:true);defer{try? FileManager.default.removeItem(at:root)}
  let store=StudioStore(storageURL:root.appendingPathComponent("archive.json"));store.modelState="ready";store.loadedModel="fixture"
  store.mutateSelected{$0.workspacePath=root.path;$0.agentEnabled=true;$0.allowSubagents=true;$0.approvalMode="automatic"}
  let parent=store.selected!
  let task=Task{try await store.delegateTask(WorkspaceAction(name:"delegate_task",arguments:["task":"Explain the project"]),session:parent)}
  await Task.yield()
  guard let child=store.archive.sessions.first(where:{$0.parentSessionID==parent.id}),let request=store.requests.first(where:{$0.value.session==child.id})?.key else{preconditionFailure("Child request missing")}
  precondition(child.allowSubagents==false && child.workspacePath==parent.workspacePath && child.approvalMode==parent.approvalMode && store.selected!.id==parent.id)
  store.receive(["event":"delta","id":request,"payload":["text":"Subtask complete"]]);store.receive(["event":"finished","id":request,"payload":[:]])
  let result=try await task.value;precondition(result=="Subtask complete" && store.selected!.subtasks!.last!.state=="completed")
  do{_ = try await store.delegateTask(WorkspaceAction(name:"delegate_task",arguments:["task":"nested"]),session:child);preconditionFailure("Nested delegate")}catch{}
  store.subtaskCounts[parent.id]=4
  do{_ = try await store.delegateTask(WorkspaceAction(name:"delegate_task",arguments:["task":"excess"]),session:parent);preconditionFailure("Delegate limit")}catch{}
  let helper=URL(fileURLWithPath:CommandLine.arguments[1])
  let action=WorkspaceAction(name:"read_file",arguments:["path":"x"])
  // Imported hooks require explicit review before they can execute.
  let untrusted=StudioHook(name:"Untrusted",event:"before_tool",command:"touch untrusted-ran",enabled:true)
  store.archive.settings.hooks=[untrusted]
  try await store.runHooks("before_tool",session:parent,action:action,helperURL:helper)
  precondition(!FileManager.default.fileExists(atPath:root.appendingPathComponent("untrusted-ran").path))
  precondition(!store.operationJournal.entries.contains{$0.title=="Hook · Untrusted"})
  let environment=StudioHook(name:"Environment",event:"before_tool",command:#"cat >/dev/null; printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","additionalContext":"%s:%s"}}' "$SUC_HOOK_EVENT" "$SUC_TOOL_NAME""#,enabled:true)
  store.archive.settings.hooks=[environment];store.reviewHook(environment)
  try await store.runHooks("before_tool",session:parent,action:action,helperURL:helper)
  precondition(store.hookContexts[parent.id]?.contains("before_tool:read_file")==true)
  precondition(store.operationJournal.entries.last?.title=="Hook · Environment" && store.operationJournal.entries.last?.state=="Completata")
  // Exit 2 is a valid explicit denial; other failures are journaled diagnostics.
  let deny=StudioHook(name:"Block",event:"before_tool",command:"cat >/dev/null; printf blocked-fixture >&2; exit 2",enabled:true)
  store.archive.settings.hooks=[deny];store.reviewHook(deny)
  do{try await store.runHooks("before_tool",session:parent,helperURL:helper);preconditionFailure("Hook denial expected")}catch{precondition(error.localizedDescription.contains("blocked-fixture"))}
  precondition(store.operationJournal.entries.last?.state=="Completata")
  let failed=StudioHook(name:"Failed",event:"before_tool",command:"cat >/dev/null; exit 3",enabled:true)
  store.archive.settings.hooks=[failed];store.reviewHook(failed)
  try await store.runHooks("before_tool",session:parent,helperURL:helper)
  precondition(store.operationJournal.entries.last?.title=="Hook · Failed" && store.operationJournal.entries.last?.state=="Errore")
  let journalCount=store.operationJournal.entries.count
  store.archive.settings.hooks?[0].enabled=false;try await store.runHooks("before_tool",session:parent,helperURL:helper)
  precondition(store.operationJournal.entries.count==journalCount)
  print("AutomationTests: isolated subagent, inherited permissions, results, nesting/count limits, hook trust/environment/explicit denial/error/disable passed")
 }
}
