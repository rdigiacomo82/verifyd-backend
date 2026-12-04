import SwiftUI

@main
struct HandleApp: App {
    var body: some Scene { WindowGroup { HandleHome() } }
}

private enum Audience: String { case unknown, underage, teen, adult }

struct HandleHome: View {
    @AppStorage("registryAudienceV2") private var experience = Audience.unknown
    @AppStorage("favorites") private var storedNames = Data()
    private struct FormRequest: Identifiable { let id = UUID(); let handle: String? }
    @State private var registration: FormRequest?
    @State private var name = ""
    @State private var checkedName: String?
    @State private var message = ""
    @State private var checking = false
    @State private var lookup: Task<Void, Never>?
    @State private var requestID = UUID()
    private let first = ["Cedar", "Maple", "Amber", "Indigo", "Coral", "Lunar", "Aspen", "River"]
    private let last = ["Wren", "Wave", "Finch", "Sky", "Lark", "Vale", "Lake", "Orbit"]
    private let accent = Color(red: 0.62, green: 0.95, blue: 1)
    private var favorites: [String] {
        (try? JSONDecoder().decode([String].self, from: storedNames)) ?? []
    }
    private var clean: String {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.hasPrefix("@") ? String(trimmed.dropFirst()) : trimmed
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Image(systemName: "at").font(.largeTitle.bold()).foregroundStyle(accent)
                    .accessibilityHidden(true)
                Text("VeriFYD Handle").font(.largeTitle.bold())
                if experience == .unknown {
                    Text("Choose your age group").font(.title2)
                    ForEach(["Under 13", "13–17", "18 or older"], id: \.self) { band in
                        Button(band) { experience = band == "18 or older" ? .adult : (band == "13–17" ? .teen : .underage) }
                    }
                } else if experience == .underage {
                    Text("Independent registration is available from age 13.").font(.title2)
                } else {
                    Text("Choose a handle idea").font(.title2.bold())
                    TextField("@yourname", text: $name).textFieldStyle(.roundedBorder)
                        .autocorrectionDisabled().textInputAutocapitalization(.never)
                        .accessibilityLabel("Handle to check")
                        .onChange(of: name) { _ in invalidate() }
                    Button("Generate a suggestion") {
                        invalidate()
                        name = first.randomElement()! + last.randomElement()! + String(Int.random(in: 1000...9999))
                    }
                    Button(checking ? "Checking…" : "Check availability") { check() }
                        .disabled(checking || clean.isEmpty)
                    if !message.isEmpty { Text(message) }
                    if let checkedName, checkedName == clean {
                        Button("Register @" + checkedName) { registration = FormRequest(handle: checkedName) }
                    }
                    Button("Manage reservation") {
                        invalidate()
                        registration = FormRequest(handle: nil)
                    }
                    if valid(clean) && !favorites.contains(clean) && favorites.count < 20 {
                        Button("Save idea on this device") { persist(favorites + [clean]) }
                    }
                    if !favorites.isEmpty {
                        Text("Saved ideas").font(.headline)
                        ForEach(favorites, id: \.self) { item in
                            HStack {
                                Button("@"+item) { invalidate(); name = item }
                                Spacer()
                                Button { persist(favorites.filter { $0 != item }) } label: {
                                    Image(systemName: "trash")
                                }.accessibilityLabel("Remove @" + item)
                            }
                        }
                    }
                    Text("Saved ideas stay on this device until you remove them.").font(.footnote)
                }
            }.padding(24).frame(maxWidth: 560, alignment: .leading).frame(maxWidth: .infinity)
        }.frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(red: 0.03, green: 0.08, blue: 0.14).ignoresSafeArea())
            .preferredColorScheme(.dark).tint(accent).buttonStyle(.bordered)
            .sheet(item: $registration) { request in
                ReservationForm(handle: request.handle, ageBand: experience == .teen ? "13–17" : "18+")
            }
            .onDisappear { invalidate() }
    }

    private func valid(_ value: String) -> Bool {
        value.range(of: #"^[A-Za-z][A-Za-z0-9_]{2,23}$"#, options: .regularExpression) != nil
    }
    private func persist(_ values: [String]) {
        if let encoded = try? JSONEncoder().encode(values) { storedNames = encoded }
    }
    private func invalidate() {
        requestID = UUID(); lookup?.cancel(); checking = false; checkedName = nil; message = ""
    }
    private struct Availability: Decodable { let available: Bool }
    private func check() {
        guard experience == .adult || experience == .teen else { return }
        invalidate()
        let candidate = clean
        guard valid(candidate) else {
            message = "Start with a letter. Use 3–24 letters, numbers or underscores."; return
        }
        checking = true
        let ticket = requestID
        lookup = Task { @MainActor in
            defer { if requestID == ticket { checking = false } }
            do {
                let base = URL(string: "https://verifyd-backend.onrender.com/trust-voice/handle-availability/")!
                var request = URLRequest(url: base.appendingPathComponent(candidate))
                request.timeoutInterval = 15; request.cachePolicy = .reloadIgnoringLocalCacheData
                let (data, response) = try await URLSession.shared.data(for: request)
                guard requestID == ticket, !Task.isCancelled else { return }
                guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw URLError(.badServerResponse) }
                let available = try JSONDecoder().decode(Availability.self, from: data).available
                checkedName = available ? candidate : nil
                message = available ? "@\(candidate) is available." : "@\(candidate) is already registered."
            } catch {
                if requestID == ticket { message = "Could not check availability. Please try again." }
            }
        }
    }
}

private struct ReservationForm: View {
    let handle: String?
    let ageBand: String
    @Environment(\.dismiss) private var dismiss
    @State private var action = "retrieve"
    @State private var email = ""
    @State private var code = ""
    @State private var agreed = false
    @State private var sent = false
    @State private var busy = false
    @State private var message = ""
    @State private var confirmingDelete = false
    private let base = URL(string: "https://verifyd-backend.onrender.com/trust-voice/handle-app/registration/")!

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    if let handle { Text("Register @" + handle) }
                    else {
                        Picker("Action", selection: $action) {
                            Text("Retrieve my handle").tag("retrieve")
                            Text("Delete my reservation").tag("delete")
                        }
                    }
                    Text("You must be at least 13 and eligible to register independently where you live. This reserves a name for your email. Other services have separate eligibility requirements.")
                    Link("Handle terms and privacy notice", destination: base.appendingPathComponent("terms"))
                    Toggle("I meet these requirements and accept the Handle terms.", isOn: $agreed)
                    if agreed {
                        TextField("Email", text: $email)
                            .textContentType(.emailAddress).keyboardType(.emailAddress)
                            .textInputAutocapitalization(.never).autocorrectionDisabled()
                    }
                }.disabled(sent || busy)
                if sent {
                    SecureField("Six-digit email code", text: $code)
                        .keyboardType(.numberPad).textContentType(.oneTimeCode)
                    Button(action == "delete" && handle == nil ? "Delete my reservation" : "Verify code") {
                        if action == "delete" && handle == nil { confirmingDelete = true }
                        else { Task { await submit(verify: true) } }
                    }.disabled(busy || code.count != 6)
                    Button("Start again") { sent = false; code = ""; message = "" }.disabled(busy)
                } else {
                    Button("Email a verification code") { Task { await submit(verify: false) } }
                        .disabled(busy || !agreed || email.isEmpty)
                }
                if busy { ProgressView() }
                if !message.isEmpty { Text(message) }
            }
            .navigationTitle("Handle registration")
            .toolbar { Button("Done") { dismiss() } }
            .confirmationDialog("Release your registered handle?", isPresented: $confirmingDelete) {
                Button("Delete and release handle", role: .destructive) { Task { await submit(verify: true) } }
            } message: { Text("Someone else can register it afterward.") }
        }
    }

    @MainActor private func submit(verify: Bool) async {
        guard !busy, agreed else { return }
        busy = true
        defer { busy = false }
        var fields = ["email": email, "age_band": ageBand, "terms": "handle-13-v1",
                      "action": handle == nil ? action : "claim", "handle": handle ?? ""]
        if verify { fields["code"] = code }
        do {
            var request = URLRequest(url: base.appendingPathComponent(verify ? "verify" : "code"))
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONEncoder().encode(fields)
            let (data, response) = try await URLSession.shared.data(for: request)
            let body = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            guard (response as? HTTPURLResponse)?.statusCode == 200 else {
                message = body?["detail"] as? String ?? "Registration is unavailable. Check your details and try again."
                return
            }
            if verify {
                code = ""
                sent = false
                message = body?["message"] as? String ?? "Verification completed."
            } else {
                sent = true
                message = "Enter the code sent to your email."
            }
        } catch {
            message = "Could not reach VeriFYD. Try again when connected."
        }
    }
}
