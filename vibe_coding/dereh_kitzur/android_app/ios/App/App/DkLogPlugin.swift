import Capacitor
import UIKit

/// The page's way into DkLog: add a line, read the file, share it, clear it.
@objc(DkLogPlugin)
class DkLogPlugin: CAPPlugin, CAPBridgedPlugin {
    let identifier = "DkLogPlugin"
    let jsName = "DkLog"
    let pluginMethods: [CAPPluginMethod] = [
        CAPPluginMethod(name: "log", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "read", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "share", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "clear", returnType: CAPPluginReturnPromise)
    ]

    @objc func log(_ call: CAPPluginCall) {
        DkLog.shared.page(call.getString("line") ?? "")
        call.resolve()
    }

    @objc func read(_ call: CAPPluginCall) {
        call.resolve(["text": DkLog.shared.read()])
    }

    @objc func clear(_ call: CAPPluginCall) {
        DkLog.shared.clear()
        call.resolve()
    }

    /// The share sheet with the log as a text file.
    @objc func share(_ call: CAPPluginCall) {
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("dk-walk-log.txt")
        do {
            try Data(DkLog.shared.read().utf8).write(to: out)
        } catch {
            DkLog.shared.w("log share failed", "\(error)")
            call.reject(error.localizedDescription)
            return
        }
        DispatchQueue.main.async {
            guard let host = self.bridge?.viewController else {
                call.reject("no screen to share from")
                return
            }
            let sheet = UIActivityViewController(activityItems: [out], applicationActivities: nil)
            self.setCenteredPopover(sheet)              // an iPad needs to know where from
            host.present(sheet, animated: true)
            DkLog.shared.w("log shared")
            call.resolve()
        }
    }
}
