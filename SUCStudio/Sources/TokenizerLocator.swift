import Foundation

/// Finds the tokenizer stored next to a SUC1 file. Same order as `sibling_tokenizer` in cpp/src/tokenizer.cpp:
/// `tokenizer.json`, then `<model name>-tokenizer.json`, then the folder's only `*tokenizer*.json` (configs excluded).
/// With several other candidates it returns nil: the user picks, nothing is guessed.
enum TokenizerLocator {
    static func sibling(of model: URL) -> URL? {
        let folder = model.deletingLastPathComponent()
        let names = ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).filter {
            let n = $0.lowercased()
            var directory: ObjCBool = false
            return !n.hasPrefix(".") && n.hasSuffix(".json") && n.contains("tokenizer") && !n.contains("config")
                && FileManager.default.fileExists(atPath: folder.appendingPathComponent($0).path, isDirectory: &directory) && !directory.boolValue
        }
        let own = model.deletingPathExtension().lastPathComponent.lowercased() + "-tokenizer.json"
        let pick = names.first { $0.lowercased() == "tokenizer.json" } ?? names.first { $0.lowercased() == own } ?? (names.count == 1 ? names[0] : nil)
        return pick.map { folder.appendingPathComponent($0) }
    }
}
