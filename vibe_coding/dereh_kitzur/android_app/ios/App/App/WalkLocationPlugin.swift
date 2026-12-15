import Capacitor
import CoreLocation
import UIKit

/// The GPS for a walk, going on with the screen off and the phone in a pocket.
///
/// It answers to the name and the calls of the plugin the Android app uses
/// (@capacitor-community/background-geolocation), so web/native.js does not
/// need to know which phone it is on. That plugin is not used here because on
/// iOS it (1.2.26) asks for Capacitor 7 and does not build next to 8, and it
/// answers checkPermissions with nothing, which the page reads as a refusal.
///
/// "While using the app" is all the permission this needs: updates that start
/// with the app on screen go on in the background, and iOS shows its blue
/// location mark for as long as they do.
@objc(WalkLocationPlugin)
class WalkLocationPlugin: CAPPlugin, CAPBridgedPlugin, CLLocationManagerDelegate {
    let identifier = "WalkLocationPlugin"
    let jsName = "BackgroundGeolocation"
    let pluginMethods: [CAPPluginMethod] = [
        // Every plugin has these two, but the page sees them only if listed.
        CAPPluginMethod(name: "checkPermissions", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "requestPermissions", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "addWatcher", returnType: CAPPluginReturnCallback),
        CAPPluginMethod(name: "removeWatcher", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "openSettings", returnType: CAPPluginReturnPromise)
    ]

    // One GPS for however many watchers the page has (a walk and the audio
    // guide can run together). Everything below is on the main thread.
    private let manager = CLLocationManager()
    private let still = StillAlarm()
    private var watchers: [String: Date] = [:]          // callback id, when it was added
    private var asking: [CAPPluginCall] = []
    private var orphanedAt: Date?

    /// How long to go on without a page to hear us. iOS may end the page's
    /// process and Capacitor then reloads it; the updates are what keeps the
    /// app awake while it comes back and asks for a watcher again.
    private static let orphanGrace: TimeInterval = 120

    override func load() {
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyBest
        manager.distanceFilter = kCLDistanceFilterNone
        manager.activityType = .fitness
        manager.pausesLocationUpdatesAutomatically = false
    }

    // MARK: - Permission

    private func permission() -> [String: Any] {
        let state: String
        switch manager.authorizationStatus {
        case .authorizedAlways, .authorizedWhenInUse: state = "granted"
        case .notDetermined: state = "prompt"
        default: state = "denied"
        }
        return ["location": state]
    }

    @objc override func checkPermissions(_ call: CAPPluginCall) {
        DispatchQueue.main.async { call.resolve(self.permission()) }
    }

    @objc override func requestPermissions(_ call: CAPPluginCall) {
        DispatchQueue.main.async {
            guard self.manager.authorizationStatus == .notDetermined else {
                call.resolve(self.permission())
                return
            }
            self.asking.append(call)
            self.manager.requestWhenInUseAuthorization()
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        let status = manager.authorizationStatus
        guard status != .notDetermined else { return }  // also sent before the question is answered
        DkLog.shared.w("location permission", "\(permission()["location"] ?? "?")",
                       manager.accuracyAuthorization == .fullAccuracy ? "precise" : "approximate")
        asking.forEach { $0.resolve(permission()) }
        asking = []
    }

    // MARK: - Watchers

    @objc func addWatcher(_ call: CAPPluginCall) {
        call.keepAlive = true
        guard let id = call.callbackId else { return }
        DispatchQueue.main.async {
            self.watchers[id] = Date()
            self.orphanedAt = nil
            if self.watchers.count == 1 { self.still.reset() }
            // With "Precise Location" off a fix can be kilometres away; ask for
            // precise for this walk. If refused, the page explains what to do.
            if self.manager.accuracyAuthorization == .reducedAccuracy {
                self.manager.requestTemporaryFullAccuracyAuthorization(withPurposeKey: "WalkRecording")
            }
            self.manager.allowsBackgroundLocationUpdates = true
            self.manager.showsBackgroundLocationIndicator = true
            self.manager.startUpdatingLocation()
            DkLog.shared.w("watcher on", "id=\(id)", "count=\(self.watchers.count)")
        }
    }

    @objc func removeWatcher(_ call: CAPPluginCall) {
        guard let id = call.getString("id") else {
            call.reject("No callback ID")
            return
        }
        DispatchQueue.main.async {
            self.drop(id)
            if self.watchers.isEmpty { self.stop("last watcher removed") }
            call.resolve()
        }
    }

    private func drop(_ id: String) {
        watchers[id] = nil
        if let saved = bridge?.savedCall(withID: id) { bridge?.releaseCall(saved) }
    }

    private func stop(_ why: String) {
        manager.stopUpdatingLocation()
        manager.allowsBackgroundLocationUpdates = false
        orphanedAt = nil
        still.reset()
        DkLog.shared.w("location off", why)
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        for location in locations {
            DkLog.shared.onFix(location)
            still.onFix(location)
            for (id, since) in watchers {
                // The first one is often an old fix the phone had lying around.
                guard location.timestamp >= since else { continue }
                if let call = bridge?.savedCall(withID: id) {
                    call.resolve(Self.shape(location))
                } else {
                    watchers[id] = nil                  // its page was reloaded
                    DkLog.shared.w("watcher lost its page", "id=\(id)")
                }
            }
        }
        guard watchers.isEmpty else { return }
        let since = orphanedAt ?? Date()
        orphanedAt = since
        if Date().timeIntervalSince(since) > Self.orphanGrace { stop("no page came back") }
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        let code = (error as? CLError)?.code
        if code == .locationUnknown { return }          // no fix just now; it keeps looking
        DkLog.shared.w("location error", "\(error)")
        let denied = code == .denied
        for id in watchers.keys {
            bridge?.savedCall(withID: id)?.reject(
                denied ? "Permission denied." : error.localizedDescription,
                denied ? "NOT_AUTHORIZED" : nil, error)
            if denied { drop(id) }
        }
        if denied { stop("permission denied") }
    }

    private static func shape(_ l: CLLocation) -> [String: Any] {
        return [
            "latitude": l.coordinate.latitude,
            "longitude": l.coordinate.longitude,
            "accuracy": l.horizontalAccuracy,
            "altitude": l.altitude,
            "altitudeAccuracy": l.verticalAccuracy,
            "speed": l.speed < 0 ? NSNull() : l.speed as Any,
            "bearing": l.course < 0 ? NSNull() : l.course as Any,
            "time": Int(l.timestamp.timeIntervalSince1970 * 1000)
        ]
    }

    // MARK: -

    /// The app's own page in Settings, with its location permission and the
    /// "Precise Location" switch.
    @objc func openSettings(_ call: CAPPluginCall) {
        DispatchQueue.main.async {
            guard let url = URL(string: UIApplication.openSettingsURLString) else {
                call.reject("No link to settings available")
                return
            }
            UIApplication.shared.open(url) { ok in
                if ok { call.resolve() } else { call.reject("Failed to open settings") }
            }
        }
    }
}
