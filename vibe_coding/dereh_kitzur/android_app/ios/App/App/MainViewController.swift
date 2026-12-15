import UIKit
import Capacitor

/// Capacitor's screen, plus the three plugins that live in this app and not in
/// a package. The page reaches them by the same names as in the Android app.
class MainViewController: CAPBridgeViewController {

    override func capacitorDidLoad() {
        bridge?.registerPluginInstance(WalkLocationPlugin())
        bridge?.registerPluginInstance(DkLogPlugin())
        #if DEBUG
        if ProcessInfo.processInfo.arguments.contains("-DkSelfTest") { selfTest() }
        #endif
    }

    #if DEBUG
    /// Run by the build server (dereh-kitzur-ios.yml): starts a watcher from
    /// the page, as a walk does, and has the page write every fix to the log.
    /// The lines are written by JavaScript, so lines that keep coming after the
    /// app went to the background show that the page goes on hearing the GPS.
    private func selfTest() {
        DispatchQueue.main.asyncAfter(deadline: .now() + 25) { [weak self] in
            let js = """
            (async () => {
              const geo = Capacitor.Plugins.BackgroundGeolocation;
              const say = (t) => Native.log('SELFTEST ' + t);
              try {
                say('isApp=' + Native.isApp + ' perm=' + JSON.stringify(await geo.checkPermissions()));
                const id = await geo.addWatcher({ backgroundMessage: 'x', distanceFilter: 0 }, (loc, err) => {
                  say(err ? 'error ' + (err.code || err.message)
                    : 'fix ' + loc.latitude.toFixed(5) + ',' + loc.longitude.toFixed(5)
                      + ' acc=' + loc.accuracy + ' ' + document.visibilityState);
                });
                say('watcher ' + id);
              } catch (e) { say('threw ' + e); }
            })(); true
            """
            self?.webView?.evaluateJavaScript(js) { _, error in
                if let error = error { DkLog.shared.w("SELFTEST js failed", "\(error)") }
            }
        }
    }
    #endif
}
