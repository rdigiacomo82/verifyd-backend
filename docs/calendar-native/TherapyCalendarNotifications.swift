import Foundation
import UIKit
import UserNotifications

/// Candidate normal APNs adapter for the existing Therapy app. Do not replace
/// the app's notification delegate, call delegate, or PushKit registration.
@MainActor
final class TherapyCalendarNotifications {
    static let shared = TherapyCalendarNotifications()
    private let key = "verifyd.therapy.calendar.installation"
    private var normalToken: String?
    private init() {}

    private var installation: String {
        let defaults = UserDefaults.standard
        if let old = defaults.string(forKey: key), UUID(uuidString: old) != nil { return old }
        let v = UUID().uuidString
        defaults.set(v, forKey: key)
        return v
    }

    /// Invoke only from the existing trusted Therapy UI after explicit opt-in.
    func requestPermission() async throws -> Bool {
        guard Bundle.main.bundleIdentifier == "com.verifyd.therapy" else { return false }
        let allowed = try await UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound, .badge])
        if allowed { UIApplication.shared.registerForRemoteNotifications() }
        return allowed
    }

    /// Forward AppDelegate didRegisterForRemoteNotificationsWithDeviceToken.
    /// This must be the normal APNs token, never a PKPushRegistry VoIP token.
    func receivedNormalToken(_ token: Data) {
        normalToken = token.map { String(format: "%02x", $0) }.joined()
    }

    /// Origin and environment supplied by the existing trusted build configuration.
    /// The session stays in memory; caller must serialize with logout/account switch.
    func enroll(origin: URL, environment: String, session: String, identity: String) async throws {
        guard Bundle.main.bundleIdentifier == "com.verifyd.therapy",
              ["apns-sandbox", "apns-production"].contains(environment),
              let token = normalToken, !token.isEmpty,
              !identity.isEmpty, !session.isEmpty else { throw Failure.unavailable }
        let settings = await UNUserNotificationCenter.current().notificationSettings()
        guard settings.authorizationStatus == .authorized || settings.authorizationStatus == .provisional,
              settings.alertSetting == .enabled else { throw Failure.unavailable }
        let payload: [String: Any] = ["installation": installation, "transport": environment,
            "app_id": "com.verifyd.therapy", "token": token, "opted_in": true]
        let result = try await send(origin: origin, suffix: "", verb: "PUT", session: session, payload: payload)
        guard result["registered"] as? Bool == true, result["identity_id"] as? String == identity else {
            _ = try? await send(origin: origin, suffix: "/" + installation, verb: "DELETE", session: session, payload: nil)
            throw Failure.unavailable
        }
    }

    /// Call while valid session still exists. If unavailable, do not claim remote
    /// unlink succeeded. Do not silently switch accounts with a pending unlink.
    func disconnect(origin: URL, session: String) async throws {
        let center = UNUserNotificationCenter.current()
        let notices = await center.deliveredNotifications()
        center.removeDeliveredNotifications(withIdentifiers: notices.filter {
            $0.request.content.userInfo["type"] as? String == "therapy_calendar_notice"
        }.map { $0.request.identifier })
        _ = try await send(origin: origin, suffix: "/" + installation, verb: "DELETE", session: session, payload: nil)
    }

    /// Forward from the existing notification delegate's willPresent method.
    /// Return nil for non-calendar content so existing calling behavior prevails.
    func foregroundOptions(_ notification: UNNotification) -> UNNotificationPresentationOptions? {
        let info = notification.request.content.userInfo
        guard info["type"] as? String == "therapy_calendar_notice" else { return nil }
        guard let kind = info["notice"] as? String, ["assignment","appointment"].contains(kind),
              let expiry = info["expires_at"] as? String, let end = TimeInterval(expiry),
              end > Date().timeIntervalSince1970 else { return [] }
        if #available(iOS 14.0, *) { return [.banner, .list, .sound] }
        return [.alert, .sound]
    }

    private enum Failure: Error { case unavailable }
    private func send(origin: URL, suffix: String, verb: String, session: String,
                      payload: [String: Any]?) async throws -> [String: Any] {
        guard origin.scheme == "https", let host = origin.host, !host.isEmpty,
              origin.user == nil, origin.password == nil, origin.query == nil,
              origin.fragment == nil, origin.port == nil, ["","/"].contains(origin.path),
              let url = URL(string: "/trust-voice/therapy/calendar-native/devices" + suffix, relativeTo: origin)?.absoluteURL
        else { throw Failure.unavailable }
        var req = URLRequest(url: url, timeoutInterval: 8)
        req.httpMethod = verb
        req.setValue("Bearer " + session, forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        if let payload {
            req.httpBody = try JSONSerialization.data(withJSONObject: payload)
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let config = URLSessionConfiguration.ephemeral
        config.urlCache = nil
        let client = URLSession(configuration: config, delegate: CalendarNoRedirect(), delegateQueue: nil)
        defer { client.finishTasksAndInvalidate() }
        let (data, response) = try await client.data(for: req)
        guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode),
              data.count <= 8192, let result = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { throw Failure.unavailable }
        return result
    }
}

private final class CalendarNoRedirect: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}
