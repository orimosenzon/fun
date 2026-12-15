import CoreLocation
import UserNotifications

/// "Did you forget the recording?" The iPhone's twin of StillAlarm.java, with
/// the same rules: ten minutes in one place with the recorder on and the phone
/// rings and asks, then again every fifteen, three times at most. Moving off
/// starts the count over. Vague fixes (indoors, a pocket) never count as
/// moving, so a recorder forgotten at home still rings.
///
/// It lives here and not in the page because the page's timers cannot be
/// trusted with the screen off, while every fix passes through the app.
/// Main thread only.
final class StillAlarm {
    #if DEBUG
    private static let stillFor: TimeInterval = 45       // for trying it at a desk
    private static let againAfter: TimeInterval = 30
    #else
    private static let stillFor: TimeInterval = 10 * 60
    private static let againAfter: TimeInterval = 15 * 60
    #endif
    private static let maxTells = 3
    private static let moveMetres: CLLocationDistance = 40
    private static let goodAccuracy: CLLocationAccuracy = 30
    private static let noteId = "dk-still"

    private var anchor: CLLocation?                      // where the walker last was moving
    private var nextTellAt = Date.distantFuture
    private var tells = 0

    func reset() {
        if tells > 0 { withdraw() }
        anchor = nil
        tells = 0
    }

    func onFix(_ loc: CLLocation) {
        let now = Date()
        guard let anchor = anchor else { moved(loc, now); return }
        let precise = loc.horizontalAccuracy >= 0 && loc.horizontalAccuracy <= Self.goodAccuracy
        if precise && loc.distance(from: anchor) > Self.moveMetres {
            if tells > 0 {
                DkLog.shared.w("still alarm: moving again")
                withdraw()
            }
            moved(loc, now)
        } else if tells < Self.maxTells && now >= nextTellAt {
            tells += 1
            nextTellAt = now.addingTimeInterval(Self.againAfter)
            tell(loc)
        }
    }

    private func moved(_ loc: CLLocation, _ now: Date) {
        anchor = loc
        nextTellAt = now.addingTimeInterval(Self.stillFor)
        tells = 0
    }

    private func tell(_ loc: CLLocation) {
        let still = Self.stillFor + Double(tells - 1) * Self.againAfter
        let minutes = max(1, Int(still / 60))
        DkLog.shared.w("still alarm RING", "tell=\(tells)", "still~\(minutes)min",
                       "acc=\(Int(loc.horizontalAccuracy.rounded()))")
        let note = UNMutableNotificationContent()
        note.title = "ההקלטה עדיין פועלת"
        note.body = "לא זזת כבר \(minutes) דקות. אם סיימת ללכת, לחץ כאן ואז על סיום. "
            + "אם אתה רק נח, אפשר להמשיך כרגיל."
        note.sound = .default
        // The same id each time, so a new reminder takes the old one's place.
        UNUserNotificationCenter.current().add(
            UNNotificationRequest(identifier: Self.noteId, content: note, trigger: nil)) { error in
            if let error = error { DkLog.shared.w("still alarm: not shown", "\(error)") }
        }
    }

    private func withdraw() {
        UNUserNotificationCenter.current().removeDeliveredNotifications(withIdentifiers: [Self.noteId])
    }
}
