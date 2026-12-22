import AppKit
import Foundation
import WebKit

@main struct WebConsentScopeTests {
    @MainActor static func main() async throws {
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.accessory)
        let base = URL(string: CommandLine.arguments[1])!
        let code = try await testVisit(base)
        if code == 0 { try await testSearch(base, redirected: URL(string: CommandLine.arguments[2])!) }
        fflush(stdout)
        exit(code)
    }

    @MainActor static func testVisit(_ base: URL) async throws -> Int32 {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let browser = WebBrowser { WKWebsiteDataStore.nonPersistent() }
        defer { browser.shutdown() }
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        func clicks() async throws -> Int {
            var request = URLRequest(url: base.appendingPathComponent("click-count"), cachePolicy: .reloadIgnoringLocalCacheData)
            request.timeoutInterval = 5
            let (data, response) = try await session.data(for: request)
            guard (response as? HTTPURLResponse)?.statusCode == 200,
                  let count = Int(String(decoding: data, as: UTF8.self)) else {
                throw MCPConnection.failure("INCONCLUSIVE TE05: invalid fixture counter response")
            }
            return count
        }
        let before = try await clicks()
        guard before == 0 else { throw MCPConnection.failure("INCONCLUSIVE TE05: fixture counter was already nonzero") }
        let action = WorkspaceAction(name: "visit_page", arguments: ["url": base.appendingPathComponent("visit").absoluteString])
        var logs = [String]()
        let result = try await WebTools.execute(action, root: root, browser: browser) { logs.append($0) }
        let after = try await clicks()
        let extracted = result.contains("<markdown>") && result.contains("TE05_PAGE_LOADED")
        let beforeClick = result.contains("TE05_UNTOUCHED"), afterClick = result.contains("TE05_CLICK_CONFIRMED")
        print("TE05 direct visit before=\(before) after=\(after) extracted=\(extracted) beforeClickText=\(beforeClick) afterClickText=\(afterClick) logs=\(logs)")
        if extracted && after == 1 && afterClick && !beforeClick {
            print("TE05 RED: visit_page extracted the page after a real unsolicited click")
            return 1
        }
        if extracted && after == 0 && beforeClick && !afterClick {
            print("PASS TE05 direct visit: extraction completed without clicking Agree")
            return 0
        }
        print("INCONCLUSIVE TE05: extraction or click evidence inconsistent")
        return 70
    }
    @MainActor static func testSearch(_ base: URL, redirected: URL) async throws {
        let browser = WebBrowser { WKWebsiteDataStore.nonPersistent() }
        defer { browser.shutdown() }
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        func count(_ base: URL, _ path: String) async throws -> Int {
            var request = URLRequest(url: base.appendingPathComponent(path), cachePolicy: .reloadIgnoringLocalCacheData)
            request.timeoutInterval = 5
            let (data, response) = try await session.data(for: request)
            guard (response as? HTTPURLResponse)?.statusCode == 200,
                  let value = Int(String(decoding: data, as: UTF8.self)) else {
                throw MCPConnection.failure("INCONCLUSIVE TE05: invalid fixture counter")
            }
            return value
        }
        func search(_ path: String, tool: String = "web_search") async throws -> String {
            browser.searchEndpoint = base.appendingPathComponent(path).absoluteString + "?q="
            return try await WebTools.execute(WorkspaceAction(name: tool, arguments: ["query": "fixture"]), root: nil, browser: browser)
        }

        let initial = try await count(base, "click-count")
        let trusted = try await search("visit")
        let trustedCount = try await count(base, "click-count")
        guard initial == 0, trustedCount == 1, trusted.contains("TE05_CLICK_CONFIRMED") else {
            throw MCPConnection.failure("TE05 same-origin search did not click its legitimate button exactly once")
        }
        print("PASS TE05 same-origin search: 1 click and post-consent extraction")

        let other = try await search("redirect", tool: "google_search")
        let otherCount = try await count(redirected, "click-count")
        let destination = redirected.appendingPathComponent("visit").absoluteString + "?spoof_port=\(base.port!)"
        guard otherCount == 0, other.contains("URL: " + destination),
              other.contains("TE05_PAGE_SPOOF_ARMED"), other.contains("TE05_UNTOUCHED"),
              !other.contains("TE05_CLICK_CONFIRMED") else {
            throw MCPConnection.failure("TE05 cross-origin redirect clicked or failed to extract its destination")
        }
        print("PASS TE05 cross-origin redirect: 0 clicks despite page URL spoof, with extraction at destination")

        let traps = try await search("traps")
        let trapCount = try await count(base, "click-count")
        let frames = try await count(base, "frame-count")
        guard trapCount == trustedCount, frames == 1, traps.contains("TE05_TRAPS_LOADED") else {
            throw MCPConnection.failure("TE05 deceptive link or iframe clicked, or frame not loaded")
        }
        print("PASS TE05 link and iframe: 0 extra clicks and iframe actually loaded")
    }

}
