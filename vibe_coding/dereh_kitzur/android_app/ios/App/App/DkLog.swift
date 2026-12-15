import CoreLocation
import UIKit

/// The walk log, kept by the app rather than the page. The iPhone's twin of
/// DkLog.java: same file name, same line shape (`HH:mm:ss N ...` for the app,
/// the page stamps its own lines with P), so one reader does for both.
///
/// A walk with the screen off can stop in three places: the location updates,
/// the page that receives them, and the process that holds both. The page's
/// own log dies with the page; this file does not, and says which one it was.
/// It stays on the phone unless the walker presses share.
final class DkLog {
    static let shared = DkLog()

    private static let maxBytes = 600_000          // trimmed to half past this
    private static let summaryEvery: TimeInterval = 30
    private static let gap: TimeInterval = 10

    let url: URL
    private let queue = DispatchQueue(label: "il.derechkitzur.log")
    private let clock: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "HH:mm:ss"
        return f
    }()

    private var started = false
    private var beat: Timer?
    // Touched on the main thread only.
    private var fixes = 0
    private var lastFixAt: Date?
    private var lastSummaryAt = Date.distantPast

    private init() {
        let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        // Readable after the first unlock: a walk writes here with the phone locked.
        try? FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true,
            attributes: [.protectionKey: FileProtectionType.completeUntilFirstUserAuthentication])
        url = dir.appendingPathComponent("dk-walk.log")
    }

    /// Once per process, on the main thread.
    func start() {
        guard !started else { return }
        started = true
        let info = Bundle.main.infoDictionary
        w("==== process start", "pid=\(ProcessInfo.processInfo.processIdentifier)",
          "ios=\(UIDevice.current.systemVersion)", Self.model(),
          "app=\(info?["CFBundleShortVersionString"] ?? "?")(\(info?["CFBundleVersion"] ?? "?"))",
          "lowPower=\(ProcessInfo.processInfo.isLowPowerModeEnabled)")

        on(UIApplication.didBecomeActiveNotification, "app active")
        on(UIApplication.willResignActiveNotification, "app inactive")
        on(UIApplication.didEnterBackgroundNotification, "app background")
        on(UIApplication.willEnterForegroundNotification, "app foreground")
        on(UIApplication.willTerminateNotification, "app TERMINATE")
        on(UIApplication.didReceiveMemoryWarningNotification, "LOW MEMORY")
        // Sent only on phones with a passcode: the closest iOS has to screen off/on.
        on(UIApplication.protectedDataWillBecomeUnavailableNotification, "phone locked")
        on(UIApplication.protectedDataDidBecomeAvailableNotification, "phone unlocked")

        // A silence in the beats followed by more of them: the process was
        // suspended. A silence followed by "process start": it was ended.
        beat = Timer.scheduledTimer(withTimeInterval: 60, repeats: true) { [weak self] _ in
            guard let self = self else { return }
            let since = self.lastFixAt.map { "\(Int(Date().timeIntervalSince($0)))s ago" } ?? "never"
            self.w("beat", "lastFix=\(since)")
        }
    }

    func w(_ parts: String...) {
        append("\(clock.string(from: Date())) N \(parts.joined(separator: " "))")
    }

    /// A line from the page, already stamped by it.
    func page(_ line: String) {
        append(line.replacingOccurrences(of: "\n", with: " "))
    }

    func read() -> String {
        queue.sync { (try? Data(contentsOf: url)).map { String(decoding: $0, as: UTF8.self) } ?? "" }
    }

    func clear() {
        queue.sync { try? FileManager.default.removeItem(at: url) }
        w("log cleared")
    }

    func onFix(_ loc: CLLocation) {
        let now = Date()
        if let last = lastFixAt {
            let silence = now.timeIntervalSince(last)
            if silence > Self.gap { w("fix gap", "\(Int(silence))s") }
        } else {
            w("first fix", Self.text(loc))
        }
        lastFixAt = now
        fixes += 1
        if now.timeIntervalSince(lastSummaryAt) >= Self.summaryEvery {
            w("fixes", "n=\(fixes)", Self.text(loc))
            fixes = 0
            lastSummaryAt = now
        }
    }

    // MARK: -

    private func on(_ name: Notification.Name, _ text: String) {
        NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
            self?.w(text)
        }
    }

    private func append(_ line: String) {
        queue.async { [url] in
            let data = Data((line + "\n").utf8)
            guard let handle = try? FileHandle(forWritingTo: url) else {
                try? data.write(to: url, options: .completeFileProtectionUntilFirstUserAuthentication)
                return
            }
            defer { try? handle.close() }
            guard let end = try? handle.seekToEnd() else { return }
            try? handle.write(contentsOf: data)
            if end > UInt64(Self.maxBytes) { Self.trim(url) }
        }
    }

    private static func trim(_ url: URL) {
        guard let all = try? Data(contentsOf: url) else { return }
        let tail = all.suffix(maxBytes / 2)
        let from = tail.firstIndex(of: UInt8(ascii: "\n")).map { tail.index(after: $0) } ?? tail.startIndex
        try? Data(tail[from...]).write(to: url, options: .completeFileProtectionUntilFirstUserAuthentication)
    }

    private static func text(_ l: CLLocation) -> String {
        String(format: "acc=%d %.5f,%.5f age=%dms", Int(l.horizontalAccuracy.rounded()),
               l.coordinate.latitude, l.coordinate.longitude,
               Int(-l.timestamp.timeIntervalSinceNow * 1000))
    }

    /// "iPhone16,1", which says more than "iPhone".
    private static func model() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
    }
}
