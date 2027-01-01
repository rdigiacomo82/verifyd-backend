(() => {
  // routes.mjs
  var names = Object.freeze({
    circle: "Circle",
    therapy: "Therapy",
    safety: "Safety",
    classroom: "Classroom",
    docs: "Docs",
    video: "Video & file verification",
    "group-video": "Group video calls",
    lens: "Lens",
    "trust-mail": "Trust Mail",
    "trust-message": "Trust Message",
    "trust-desk": "Trust Desk",
    "mail-shield": "Mail Shield",
    "trust-tools": "Trust Tools"
  });
  var aliases = new Map(Object.entries({
    voice: "circle",
    trustvoice: "circle",
    "trust-voice": "circle",
    "trust-voice-beta": "circle",
    crisis: "safety",
    "safety-button": "safety",
    safetybutton: "safety",
    groupvideo: "group-video",
    upload: "video",
    app: "video",
    verification: "video",
    vault: "video",
    trustmail: "trust-mail",
    trustmessage: "trust-message",
    trustdesk: "trust-desk",
    mailshield: "mail-shield",
    trusttools: "trust-tools"
  }));
  var routeTable = [
    ["classroom", /^\/(?:voice\/)?classroom$/],
    ["circle", /^\/(?:circle|trust-voice-beta|voice(?:\/(?:access|help|install|social-compose))?)$/],
    ["safety", /^\/(?:crisis|safety-?button|safety(?:\/(?:student|district(?:\/setup)?))?)$/],
    ["therapy", /^\/therapy(?:\/(?:login|sign-in))?$/],
    ["docs", /^\/docs(?:\/(?:certify|bulk|verify|documents|certificate\/[^/]+))?$/],
    ["video", /^\/(?:app|upload|verify|verify-video|certification|evidence|scoring-explainer|verify-certificate(?:\/[^/]+)?|vault|tools(?:\/(?:ai-video-detector|ai-image-detector|audio-deepfake-detector|sha256-file-checker|c2pa-checker))?)$/],
    ["group-video", /^\/video$/],
    ["lens", /^\/lens(?:\/(?:checkout|success|support))?$/],
    ["trust-mail", /^\/(?:(?:trust-tools\/)?trust-mail(?:\/simple)?|trustmail)$/],
    ["trust-message", /^\/(?:trust-tools\/)?trust-message(?:\/simple)?$/],
    ["trust-desk", /^\/trust-desk(?:\/intake)?$/],
    ["mail-shield", /^\/mail-shield(?:-help|-support)?$/],
    ["trust-tools", /^\/trust-tools$/]
  ];
  function appForPath(pathname) {
    if (typeof pathname !== "string") return null;
    let path;
    try {
      path = decodeURIComponent(pathname).toLowerCase().replace(/\/+$/, "");
    } catch {
      return null;
    }
    if (path.split("/").some((p) => [".", "..", "handle"].includes(p)) || /[%\\?#]/.test(path)) return null;
    const product = path.match(/^\/apps\/(circle|therapy|classroom|safety|docs|video)$/);
    if (product) return product[1];
    return routeTable.find(([, pattern]) => pattern.test(path))?.[0] ?? null;
  }
  function resolveApp(location2, hint) {
    const app = appForPath(location2.pathname);
    const requested = typeof hint === "string" ? hint.trim().toLowerCase().replace(/^verifyd[ -]/, "").replaceAll(" ", "-") : "";
    const key = aliases.get(requested) ?? (requested.startsWith("/") ? appForPath(requested) : requested);
    if (app && (!requested || key === app || app === "group-video" && key === "video")) return app;
    if (!app && (location2.pathname === "/" || location2.pathname === "/index.html") && location2.hostname === "localhost" && Object.hasOwnProperty.call(names, key)) return key;
    return null;
  }

  // knowledge.mjs
  var topic = (title, phrases, ...steps) => ({ title, phrases, steps });
  var signIn = topic(
    "How do I sign in and stay signed in?",
    "login log in sign in sign out reopen remember session logged out setup trusted device email code expired",
    "Use the email connected to your VeriFYD account. Enter the newest sign-in code in the app. Check spam and confirm the address if it has not arrived.",
    "On your own device, select Stay signed in if offered. Reopen in the same app or browser profile and allow time for session restoration.",
    "Private browsing, clearing site data or an expired session may require sign-in again. Sign out on a shared device. Never send a code to support."
  );
  var gaze = topic(
    "Can I use Eye Gaze to sign in?",
    "gaze login eye scan face retina biometric fingerprint passkey unlock setup enrollment",
    "Sign in with your regular account first. Where available, open Eye Gaze sign-in settings on your own device and complete enrollment. Confirm the account before saving a passkey.",
    "Eye Gaze helps you select a control. Your device verifies the passkey. Looking at the camera alone cannot establish your identity.",
    "In the Therapy app, Eye Gaze sign-in may open a separate browser. Check which session you are using when you return. Use regular sign-in if a passkey or enrollment is unavailable."
  );
  var adaptive = topic(
    "How do I use the adaptive keyboard or Eye Gaze?",
    "eye tracking calibration gaze switches scan assist accessibility typing hands free dwell camera blocked permission keyboard",
    "Open Adaptive Assist or accessibility controls where available. Choose the keyboard, switch scanning or Eye Gaze and try a non-sensitive field first.",
    "For Eye Gaze, start the camera, allow access, steady the device at eye level and follow any calibration targets. If there is no picture, check device and browser camera permissions and close other camera apps.",
    "For other websites or apps, use the accessibility tools supported by your device. An in-page keyboard cannot control every external app."
  );
  var voice = topic(
    "How do I make a hands-free call with VERA?",
    "vera voice calling listen speech request speakerphone confirm cancel command",
    "Where supported, close this guide, choose “Listen for VERA, please call” and allow microphone access. Listening lasts up to three minutes while the app stays open and can stop sooner with inactivity.",
    "Say “VERA, please call Alice” using the full saved contact label or handle. Wait for the readback. If the contact is right, say “VERA confirm”. Otherwise say “cancel”.",
    "Speaker output can only be requested on supported devices. Check the actual audio route. This calls a saved contact and cannot reach emergency services."
  );
  var media = topic(
    "Why can’t I hear someone or use my camera?",
    "audio microphone hearing mic muted camera video black picture silent bluetooth permission broken echo speaker call",
    "Check mute, the in-call camera control and speaker or Bluetooth output. Select Restore audio or Retry microphone if offered.",
    "Allow the app or website to use the microphone and camera in device settings and browser site settings. Close other apps using the camera.",
    "With the other caller’s agreement, reconnect if needed. Try audio only if video still cannot start."
  );
  var privacy = topic(
    "How do I contact support or track a case?",
    "support human agent email issue report bug ticket track case status case id delete account privacy",
    "Choose Contact support if available, or write to support@vfvid.com. Include the app, device, screen and a brief description of what happened.",
    "Keep codes, passwords, private messages, student details, health information and files out of the report. Save the case ID for Track case if the form provides one."
  );
  var evidence = topic(
    "What does a SHA-256 file hash match mean?",
    "fingerprint integrity hash difference tamper mismatch changed original certified match same file",
    "Compare the same version to a trusted reference. The original, certified copy and evidence package can each have different fingerprints.",
    "A matching fingerprint supports a byte-for-byte match. A new export, edit, compression or metadata change can produce a different result.",
    "A mismatch alone does not explain why a file changed. Preserve both copies and check their source."
  );
  var score = topic(
    "What do the AI and authenticity results mean?",
    "deepfake real fake accurate score confidence risk score manipulated synthetic AI detection reliability analysis indicators proof undetermined",
    "Read the individual findings and analysis status. Missing or inconclusive evidence leaves the question open.",
    "An AI estimate cannot prove authenticity, authorship or intent. Check the original source, date and corroborating material before making a consequential decision."
  );
  var sender = topic(
    "How do I verify the sender email?",
    "sign in verification code sender email expired mailbox login",
    "Enter your own Sender Email and select Verify Sender Email First. Use the newest code from that inbox in the verification window.",
    "Check spelling and spam before trying again. If you change the sender, verify the new address before continuing."
  );
  var library = {
    circle: [
      signIn,
      topic(
        "How do I add someone to my Trust Circle?",
        "friend contact person add handle username find relationship invite remove block privacy",
        "Open Trust Circle contacts in Circle. In the add-contact form, enter the exact VeriFYD handle and choose Find.",
        "Verify the contact preview with the person, choose the relationship if prompted and confirm the addition. An empty result may mean the handle is wrong or access is restricted.",
        "To remove a contact choose Remove from Trust Circle and review the confirmation. Review incoming communication permissions separately."
      ),
      topic(
        "How do I start a voice or video call?",
        "make phone call quick call dial ring talk video voicemail",
        "Open Circle and select Call. Pick a Trust Circle contact or enter their exact @handle in Quick Call.",
        "Choose voice or video and allow the requested microphone or camera access. A ringing invitation still requires the other person to answer.",
        "If the call fails, check the handle and the other person’s contact permissions. Try a message if available."
      ),
      topic(
        "Where do I read or send a message?",
        "chat text inbox reply new message recipient conversation send unread",
        "Open Messages and select a conversation. To start one, choose New message, then a Trust Circle contact or an exact @handle.",
        "Verify the recipient, review what you wrote and send. Use Back to Messages inbox to change conversations. Check the message order when looking for the newest reply."
      ),
      topic(
        "Where do I change my profile and devices?",
        "settings edit display name avatar caller id emoji photo device list session remove",
        "Select Settings. Review your display name, profile image and caller ID options, then save any edits offered.",
        "Open Manage devices to review active devices. Use the available sign-out controls for devices you no longer use. Contact support about unfamiliar sessions."
      ),
      topic(
        "How do I join a group video meeting?",
        "meeting link invitation calendar join group video recording",
        "Open Calendar to review a meeting invitation or open the group invitation from a trusted sender. Confirm the group before joining.",
        "Sign in with the invited account. If the meeting ended or the link expired, ask for a current invitation. Review any recording request before consenting."
      ),
      topic(
        "Why am I missing incoming calls or notifications?",
        "incoming no ring ringtone push alerts background lock screen missed notifications android",
        "Confirm you are signed in on this device. Review incoming call permissions, app or site notifications, sound, Focus and Do Not Disturb.",
        "Keep Circle open for browser calls. Ask a trusted contact to call you. A call that rings while Circle is open cannot confirm delivery on a locked screen."
      ),
      topic(
        "How do I configure Circle distress alerts?",
        "safety distress pin forgot reset trusted contacts sos location",
        "In Circle Safety & Distress, review eligible contacts, the Send distress alerts preference and the PIN setup. Alerts may share your location with trusted members.",
        "For a forgotten PIN, choose Forgot PIN? when no alert is active. Complete recovery with the code sent to your verified email.",
        "Use only designated training tools for drills. VERA cannot send alerts. Circle cannot confirm contact with emergency services or guarantee delivery."
      ),
      topic(
        "How do range alerts and location sharing work?",
        "location geofence monitor tracking precise permission range sharing",
        "Open Circle Safety & Distress and review Range alerts. The person sharing must allow range alerts and the required location sharing.",
        "Choose everyone in your Trust Circle or select specific contacts if offered. Refresh after changing permissions. A listed contact may still be ineligible."
      ),
      topic(
        "Where are homework and Trust Rank points?",
        "activities homework games progress points rank earned trust cards score assignments",
        "Open Circle Activities, choose Homework if available, and filter by learning level or subject. Review completed work in My Progress.",
        "Check My Rank for recorded milestones. Previewing or repeating an activity may earn no points. Rank does not certify identity or school performance."
      ),
      topic(
        "How do I write a post for social media?",
        "social compose facebook instagram external sites draft browser write post",
        "Use the Adaptive Social Workspace while signed in. Compose and review text with the available keyboard or eye controls.",
        "Use the offered copy or share option, then review the destination account and audience before posting. Reopen a locally saved draft with the same account and device."
      ),
      topic(
        "How do I get from the Circle plan page to my workspace?",
        "subscribe subscription membership plan billing open app circle landing access",
        "Use Open Circle when offered, or open /voice on vfvid.com. Sign in with the account associated with your plan.",
        "Check your account and plan before buying again. Contact support with the purchase channel and date, without payment details."
      ),
      voice,
      adaptive,
      gaze,
      media,
      privacy
    ],
    therapy: [
      signIn,
      topic(
        "How do I start an activity?",
        "studio exercise start activities home dashboard untimed training game practice",
        "From your dashboard, choose a Studio exercise or a resource that fits your goal.",
        "Read its instructions and use the available controls to respond, skip or pause. Games opens the arcade separately.",
        "Use these tools for guided exercises. Ask a qualified professional about treatment or changes to an exercise plan."
      ),
      topic(
        "Where are my assignments and invitations?",
        "assignment homework assigned exercises therapy invitations join groups missing due date",
        "Open My Assigned Therapy and check Groups and invitations. Confirm the organizer before accepting a private invitation.",
        "Open the group and choose an assigned activity. Read the instructions and any due date.",
        "If nothing appears, confirm the invited account and ask the organizer to check your membership and that they selected you as a recipient."
      ),
      topic(
        "How do I respond to an assignment and see feedback?",
        "submit assignment response phrases accessible switch feedback review private",
        "Open the assigned activity and choose the response option. Select accessible response phrases using touch, switch scanning or eye controls where available.",
        "Add optional text if needed. Review your response before confirming. Avoid diagnoses, identifying details and clinical notes.",
        "Return to the assignment to check for private feedback. Completing a local exercise alone may leave the assignment unanswered."
      ),
      topic(
        "How can I message or call my contacts?",
        "communication trust circle contacts allow authorize revoke call video chat message search refresh",
        "Open Calls or Communication. Select Authorize contact access if you want Therapy to display your authorized Trust Circle contacts.",
        "Select Refresh, search by name or handle, then choose the contact’s call, Video or Chat option.",
        "To remove access on this device, open Call settings and select Revoke access."
      ),
      topic(
        "How do I set up incoming calls?",
        "incoming ringtone sound notifications android background alerts missed ring full screen",
        "Open Account and check Incoming calls. In Communication, open Call settings and play your ringtone. Enable ringtone sound if prompted.",
        "Check device notification permissions and Android full-screen call settings when available. For browser calls keep the page open and screen awake.",
        "Ask a trusted contact to call while you can see the screen. Verify locked-screen behavior separately."
      ),
      topic(
        "How do I create a group?",
        "create group organizer invite professional educational provider manage approval",
        "Open group management and choose the option to create a group. Check account eligibility and review the adult-use terms.",
        "Select the appropriate educational or approved professional role. Enter a group name and the skills you want to work on. Invite eligible contacts from your Trust Circle.",
        "An educational role is self-reported. Professional access requires separate approval."
      ),
      topic(
        "How do I assign an activity to group members?",
        "send assignment organizer choose recipients publish resources due date group roster",
        "Open the group you manage. Enter the title, instructions and activity type. Choose an interactive resource if needed.",
        "Select intended recipients and set the optional due date. Review before publishing. Avoid identifiable patient details.",
        "Review submitted responses to give private feedback."
      ),
      topic(
        "How do I apply for professional access?",
        "clinician therapist license credential verification npi provider pending reviewer",
        "In group management, open professional credential review. Use your verified email and your own license details in the application.",
        "An independent reviewer must decide the application. Select Refresh after review. If declined, check the reason before correcting the application.",
        "A provider directory lookup by itself does not grant professional privileges."
      ),
      topic(
        "Where is my progress saved?",
        "history result progress saved lost participation points rank device sessions",
        "Open Progress to review available results. For an interactive library activity, complete the rounds and choose Save participation on this device when offered.",
        "Look for saved sessions in the same account and browser on this device. Reading a document alone does not add an activity.",
        "Clearing site data may delete local history. Local exercises, submitted group responses and optional rank checkpoints are separate."
      ),
      topic(
        "How do I find a resource or game?",
        "search filters profession age subcategory professional resource library library arcade game challenge",
        "Open the Professional Resource Library where available. Search by topic and use profession, age group or resource type filters.",
        "Choose Start activity for an interactive exercise or Copy instructions for text. Clear filters if the list is empty. For the arcade, use Games."
      ),
      topic(
        "Where can I manage my plan or sign out?",
        "account plan subscription billing access sign out logout log out shared session cancel",
        "Open Account and review Subscription access. Manage subscription opens the Circle plan associated with your identity.",
        "Check the account before changing a plan. Signing out of Therapy can end the shared VeriFYD session on this device."
      ),
      voice,
      adaptive,
      gaze,
      media,
      privacy
    ],
    safety: [
      topic(
        "How do I reopen the correct Safety dashboard?",
        "workspace login sign in reopen setup remembers wrong school role switch sign out account session access",
        "Sign in with your own account. Wait for the school access check. On Safety Home, choose your approved school and role. If you see Safety account setup, choose Apply for Principal authorization or Parent / Guardian setup as appropriate.",
        "A remembered workspace only restores a preference. If a role is missing, ask the school to verify membership before repeating setup."
      ),
      topic(
        "How does a student sign in?",
        "student safety button login school device principal code email separate install",
        "Choose Student sign in or open the Safety Button from Safety Home. The student route is /Safety/student.",
        "Use the approved student email or Principal-issued code. Contact the school privately for an expired code. Guardians and staff must use their own approved accounts from Safety Home."
      ),
      topic(
        "How do I link my child as a guardian?",
        "parent guardian family child children student enrollment invitation link missing approval custody primary",
        "Use the school’s private invitation if you have one. Otherwise, sign in with your own verified email and choose Parent / Guardian setup. On the guardian dashboard, choose Open family tools, then My children.",
        "Expand Additional enrollment tools, then Register a child or check earlier requests. Check the school before submitting. The school must verify each relationship. Contact the school privately about missing links."
      ),
      topic(
        "How do I register a school as Principal?",
        "principal application apply register school administration owner pending approval reference setup",
        "Sign in or choose Create a new account. Under Safety account setup, choose Apply for Principal authorization, then Open Principal application form. Apply only if authorized.",
        "Already applied? Choose Refresh my pending applications and check your verified inbox before submitting again. School access requires approval. Emergency delivery requires separate readiness checks."
      ),
      topic(
        "How do I add students or staff?",
        "principal roster teacher staff invitations bulk csv spreadsheet import students roles approval",
        "As an authorized administrator, verify the school and role. For Bulk add students, use the requested column of existing VeriFYD handles and review entries before confirming.",
        "For staff, confirm the role before inviting. Have each person verify their account and accept privately. Check the roster and outstanding approvals."
      ),
      topic(
        "How do I set up district access?",
        "district connect dashboard setup administrator invite school contact approvals personnel",
        "Choose District representative / Superintendent, then District setup. Sign in with the invited email and review My district invitations. Choose Return to Safety to go back to the school app.",
        "Check name, role and VeriFYD identity before approving. District membership alone grants no automatic access to school records, media or alerts."
      ),
      topic(
        "How do I use Response Radio?",
        "response radio hold to talk chirp transmit hear restore speaker microphone quick connect communications",
        "In the authorized dashboard, open Quick Connect and select the assigned channel. Enable communications audio and check the selected speaker.",
        "For push-to-talk, hold until the chirp, speak, then release to listen. Use Restore speaker if silent. Check microphone permission if others cannot hear you. Follow the school’s backup plan if needed."
      ),
      topic(
        "How do I check notification and audio readiness?",
        "push notification permission alert sound silent ring missed lock screen android iphone background audio readiness bluetooth",
        "Check dashboard readiness. Allow notifications for this app or site. Check media volume, Bluetooth, Focus and Do Not Disturb. Use the local sound check only with authorization.",
        "Hearing a sound with the app open does not confirm lock-screen delivery. Arrange a device check with your school. Never send a live alert to check delivery."
      ),
      topic(
        "What does a student report confirm?",
        "practice test report safety button hold send drill concern distress disabled record confirmed",
        "Check the school, required approvals and recipients. For an approved drill, use only the designated drill screen and fictional details. Never send a live report for a drill.",
        "Follow the hold or accessible confirmation shown on screen. A saved report does not mean anyone has read it. Follow your school’s emergency procedures."
      ),
      topic(
        "What do alert acknowledgments and all-clear mean?",
        "alert delivery provider sent acknowledge received active close record all clear status confirmed dispatch",
        "Recorded means the service has a record. Provider acceptance cannot confirm device delivery. Acknowledgment is a separate response from a recipient.",
        "Closing a record and issuing an all-clear are separate actions for authorized personnel following school procedures. Use the approved backup channel if delivery is uncertain."
      ),
      topic(
        "Which staff have not acknowledged an alert?",
        "staff awaiting acknowledgment missing receipts outstanding who has responded response lead follow up follow-up waiting list",
        "On the active alert, choose Show staff awaiting acknowledgment. School administrators and the current response lead can see eligible staff who have not yet acknowledged. The list hides after one minute.",
        "A missing receipt cannot confirm a person’s safety or whether the device received the alert. Use your school’s check-in procedure. This list excludes students and guardians."
      ),
      topic(
        "How can a backup take over for an unavailable lead?",
        "backup handoff unavailable lead offline takeover responsibility transfer coordination response team",
        "An administrator must enable the backup in the broadcast response team. A designated backup who received the original alert can choose Take over if lead is unavailable on that active incident.",
        "Check the school, alert and current lead. Confirm the lead is unavailable, then choose Take responsibility. This changes the lead for this incident only. It sends no alert or All Clear. Use the school’s handoff procedure if the option is missing."
      ),
      topic(
        "How do I join a field trip channel?",
        "field trip assigned trip audio microphone muted speaker reconnect two way",
        "Open the assigned trip, enable dashboard audio and use Join trip audio to listen first. Check written instructions and the channel end time.",
        "Choose the microphone option and allow access to speak. Check the rejoin preference and Restore trip speaker audio. Use the trip leader’s backup channel if needed."
      ),
      topic(
        "How do attendance and location check-ins differ?",
        "attendance accountability present follow up missing unconfirmed gps location tracking share withdraw",
        "In Student accountability, mark Present only for students physically accounted for. Use the follow-up status for unresolved entries and refresh attendance.",
        "Attendance is separate from GPS. Review accuracy and expiry on an adult location check-in. Use Withdraw my shared location to stop sharing where offered."
      ),
      topic(
        "How do I install the Safety shortcut?",
        "install home screen browser iphone ipad android desktop shortcut",
        "Open Safety and choose Install if offered. On iPhone or iPad Safari use Share, then Add to Home Screen. In Android Chrome use the browser menu and Install app or Add to Home screen.",
        "The shared installation includes the restricted student screen. Installation alone neither assigns roles nor verifies emergency delivery."
      ),
      privacy
    ],
    classroom: [
      topic(
        "How do I join a classroom?",
        "student join invitation code sign in login request access teacher approval pending",
        "Sign in to Circle with the invited account and return to Classroom. Under My class invitations confirm the teacher’s identity independently.",
        "For a direct invitation choose Accept and join classroom after reviewing requirements. For a private class code, enter it in the form and choose Request class access if eligible.",
        "If waiting for teacher permission, the teacher must save permission under Pending invitations. Select Check invitations, then look in My joined classes."
      ),
      topic(
        "How do I submit homework and read feedback?",
        "student classwork assignment work answer submit due draft feedback late turn in",
        "In My joined classes, choose the class and assignment. Check filters and release time if missing.",
        "Save and review your draft. Choose submission when ready. A draft stays unfinished until submitted. Check status and return for private teacher feedback."
      ),
      topic(
        "How do I create a class as an educator?",
        "teacher register adult credential educator new classroom create school",
        "If eligible, select Register as educator. Check the audience permitted for your workspace.",
        "In Prepare an assignment choose Create a new classroom. Enter the name, subject and learning level, then save a private draft. Check My teaching classes. Educator registration alone does not authorize access to minors or school records."
      ),
      topic(
        "How do I invite students or replace a class code?",
        "teacher invite students pending roster generate lost regenerate access private class code permission",
        "In My teaching classes, choose Invite students. Use a private Trust Circle invitation or a class code where offered.",
        "Review Pending invitations and save permission. Ask the student to check invitations and accept. Verify the roster. A replacement code invalidates the earlier code and keeps enrolled students."
      ),
      topic(
        "How do I build or import a worksheet?",
        "teacher lesson create assignment worksheet upload import pdf docx text csv file library template",
        "In Prepare an assignment choose a VeriFYD lesson or Write my own assignment. Review goals and questions in the editor.",
        "Use selectable PDF, DOCX, TXT, Markdown or CSV within the import limits. Review page order, missing images and scanned content. Save a private draft to the chosen classroom."
      ),
      topic(
        "How do I schedule or publish to selected students?",
        "schedule date time due release publish lesson recipients selected students draft locked edit",
        "For a subset of students, save a private draft. In Classwork, open it and confirm recipients before scheduling.",
        "Select Schedule for later. Choose the local release time, press Apply and confirm. A due date is separate. Scheduling can lock a draft and its recipients."
      ),
      topic(
        "How do I assign or play a classroom game?",
        "game challenge assign difficulty ranked points play complete",
        "In Games & Challenges, educators choose an activity, difficulty and enrolled students. Review then Confirm & assign.",
        "Students choose Open assigned game. Check for confirmation. Repeating a game does not repeatedly award the same points."
      ),
      topic(
        "Do personal assignments count toward Trust Rank?",
        "points rank private assignment mark complete grade repeat credit",
        "Under My private assignment save a draft or choose Mark complete. These notes are separate from teacher-assigned work.",
        "Personal completion does not automatically award points. For classwork, check submission and teacher review status."
      ),
      topic(
        "How should I interpret a writing check?",
        "ai writing authorship english pattern plagiarism grading review",
        "Check the amount of original English text after unchanged worksheet lines are removed. Repeated language can have many explanations.",
        "Ask about examples, revisions or sources. A pattern check alone cannot establish authorship and should never determine a grade or disciplinary action."
      ),
      topic(
        "How do I share a lesson with other educators?",
        "community library publish shared materials moderation approved lesson",
        "Use Optional community sharing if available. Remove identifying details, review subject and skills, then submit for review.",
        "A review request leaves a lesson pending moderation. Private classroom assignments and community publication are separate."
      ),
      privacy
    ],
    docs: [
      topic(
        "How do I certify a document?",
        "start certify upload pdf word document create email verification code",
        "In Docs, select Certify, choose an authorized document and check the filename. Confirm your email in the verification window.",
        "Start certification and wait for Document certified. Save the Certificate ID and any available downloads. Keep the original unchanged."
      ),
      topic(
        "How do I verify a file against a certificate?",
        "verify certificate lookup id search file compare record found match status",
        "In Verify, enter the Certificate ID and select Verify Certificate to retrieve the record.",
        "To check a particular copy, use Upload Document to Verify, select the file and choose Verify Document. Review the file result, record source and integrity fields. A record lookup alone does not compare your copy."
      ),
      topic(
        "How do I certify several files or a ZIP?",
        "bulk batch multiple documents package archive zip failed files errors",
        "Open Bulk intake, verify your email and choose individual documents or one ZIP archive within the displayed limits.",
        "Review queued files and remove unintended entries. Keep the page open through processing. Check each item’s Certified, Failed or skipped status before retrying.",
        "Save the individual IDs and any package reference. A successful package does not guarantee every file succeeded."
      ),
      topic(
        "How do I retrieve a package or document?",
        "lost download records history find recovery mailbox package missing expired",
        "Open Certified Documents and enter a Certificate ID for an individual record. Use Certified Packages for ZIP submissions and confirm access to the original mailbox.",
        "Retrieve any available package before its displayed recovery window ends. Keep your own secure copy. If a download is unavailable, check the record for the files actually offered."
      ),
      topic(
        "Which version should I download?",
        "original certified evidence package report download certificate details",
        "Open Certificate Details. Look for the original filename, certification time, available certified copy and evidence package.",
        "Use the copy appropriate to the recipient’s request and keep the corresponding fingerprint. Some records only offer a verification report."
      ),
      topic(
        "How do I share a verified record?",
        "send share trust mail email message text recipient link copy",
        "On the certification result, use the available verification link or Certificate ID. Check that sharing the associated record is authorized.",
        "Select Trust Mail for email or Trust Message for text when offered. Verify the recipient before sending."
      ),
      evidence,
      score,
      privacy
    ],
    video: [
      topic(
        "How do I analyze a video, photo or audio file?",
        "start upload file analyze check media picture image photo audio video format size",
        "Open Upload on vfvid.com. Choose Upload Video, Upload Photo or Upload Audio. Verify your email if prompted.",
        "Choose a file you have permission to submit. Review the type, size limits and privacy notice before using Analyze.",
        "Keep the page open until the analysis finishes. Save the available result or reference and preserve the original."
      ),
      topic(
        "Can I check a video link?",
        "paste url link tiktok youtube instagram social media website public private failed",
        "Choose Paste a Link or Analyze Video Link. Check the supported platforms and enter a public URL that you are authorized to analyze.",
        "Links can fail if access requires a login, the post is private or the platform restricts retrieval. Never supply login credentials. Use an authorized original file instead if available."
      ),
      score,
      evidence,
      topic(
        "How do I find a certificate or Vault record?",
        "retrieve vault key certificate id verify lookup download report lost",
        "Use Verify Certificate for a known certificate. In Vault, enter the authorized Vault Key or Certificate ID and review the confirmed record.",
        "Check the file type and available downloads before saving any copy. Keep keys private. For a new document certification use Docs."
      ),
      topic(
        "How do I troubleshoot an upload failure?",
        "upload failed stuck expired email code rejected wrong type connection retry size",
        "Check the email verification state, the selected media tab and the size and format listed for that tab. Preserve the original file.",
        "Check your connection and existing result before submitting again. Use Try Again if available. Report persistent errors with the file type and screen name only."
      ),
      topic(
        "What are Content Credentials?",
        "c2pa provenance metadata history credentials missing origin",
        "Open the C2PA guidance under Tools and review any available provenance information about the file and its edits.",
        "A missing credential can mean that none was included or that a transfer removed metadata. Compare it with source information and the original file."
      ),
      topic(
        "How do I handle several evidence files?",
        "zip evidence package bulk batch multiple trust desk document case",
        "Use Docs Bulk for document certification. For an authorized case intake, open Trust Desk and review the ZIP requirements.",
        "Record each item’s status and retain the returned package securely. Confirm permission before sending anything to a recipient."
      ),
      privacy
    ],
    "group-video": [
      topic(
        "How do I join a group call?",
        "joining connect room invitation group link error expired",
        "Use a current invitation for the correct Circle account and group. Select Join. An invitation alone leaves you outside the call.",
        "If the room is unavailable, check whether the meeting ended, confirm group membership and ask the organizer to check the link."
      ),
      media,
      topic(
        "How do I share my screen or change camera?",
        "screen share switch camera controls missing audio only",
        "Review the video controls. Audio-only calls omit camera and screen controls. Camera switching depends on device support.",
        "When sharing is offered, choose the intended window or screen, hide private material and confirm the system prompt. Stop sharing when finished."
      ),
      topic(
        "What does a recording request mean?",
        "record consent allow permission decline privacy late join waiting",
        "Read who is asking to record and review the choices before allowing or declining. A request in progress is different from the active recording banner.",
        "For an already recorded session, the join screen may require consent. Cancel if you do not agree and ask for an unrecorded alternative."
      ),
      topic(
        "Where are the other participants?",
        "waiting people online unanswered invited unavailable participant list",
        "Review Connected group call members. The availability notice distinguishes invited and unavailable contacts. An invited contact must still choose Join.",
        "If the intended participants are missing, confirm the meeting and time with the organizer through a trusted channel."
      ),
      topic(
        "How do I invite someone or leave?",
        "copy meeting link share leave end group",
        "Use Copy Link if offered and share it only with authorized participants. The recipient still needs access.",
        "Choose Leave to exit your session. Check any End group confirmation carefully because it may affect other participants."
      ),
      privacy
    ],
    lens: [
      topic(
        "How do I set up Lens?",
        "install setup extension companion agent windows browser mobile download",
        "Use the official Lens page to check current platform support and availability. The Windows workflow uses the browser extension and the local companion app.",
        "Start the companion, then check the connection in the extension before relying on download analysis. Use Lens Support for the official setup instructions."
      ),
      topic(
        "How do I activate my entitlement?",
        "activation purchase token entitlement email expired",
        "Use the email connected to your purchase and the entitlement token only in the official activation prompt.",
        "Check the account before purchasing again. If the entitlement is missing, contact support without including the token."
      ),
      topic(
        "Why was a download skipped?",
        "automatic protection scan manual pause off skipped supported download not working",
        "Check Automatic Protection in the extension and confirm the local Lens Agent is running. Review whether the HTTP or HTTPS download is supported.",
        "Use the manual scan option if offered. A skipped or unfinished scan gives no assurance that the file is safe."
      ),
      topic(
        "How do I read a quarantine result?",
        "risk red orange green quarantine save protected copy delete review",
        "Wait for analysis to finish. Review the security, authenticity and trust findings separately. Keep suspicious files unopened.",
        "Check the sender independently before acting. If unsure, leave the item isolated and ask your security team to review it."
      ),
      score,
      privacy
    ],
    "trust-tools": [
      topic(
        "Should I use Trust Mail or Trust Message?",
        "email text sms choose send record certified share",
        "Choose Trust Mail to send a certified email record to a recipient address. Choose Trust Message to send a verification reference by text with the recipient’s consent.",
        "Have the correct Certificate ID available and verify the sender mailbox. Check the recipient and permissions before sending."
      ),
      topic(
        "How do I install Trust Tools?",
        "install shortcut browser ios iphone android",
        "Open Trust Tools and use Install App if offered. In Safari on iPhone use Share and Add to Home Screen. In Android Chrome check the browser menu for installation.",
        "Open the shortcut and confirm the selected tool before entering private information."
      ),
      sender,
      privacy
    ],
    "trust-mail": [
      topic(
        "How do I send a certified email record?",
        "send trust mail email record certificate id recipient file",
        "Verify Sender Email. Enter the correct Certificate ID and attach the matching email file when requested.",
        "Review Recipient Email, the optional name and message, then confirm sending. Retain the Trust Mail ID from the result."
      ),
      topic(
        "What file types can I send?",
        "eml msg invalid attachment document pdf word email upload file type",
        "The email-file field accepts .eml or .msg exports. Use the original exported message. Changing a filename extension will not convert a file.",
        "For a PDF or other document use Docs. If Trust Mail already shows a Certified Document, check the ID before continuing."
      ),
      sender,
      topic(
        "Did the recipient receive my email?",
        "delivery sent status id inbox spam resend tracking failed",
        "Check for the sent result and keep the Trust Mail ID separate from the Certificate ID. A sent status cannot establish receipt or reading.",
        "Confirm the recipient address and ask them to check spam through an independent channel. Check the existing result before resending."
      ),
      privacy
    ],
    "trust-message": [
      topic(
        "How do I send a verified text?",
        "sms send text verification link certificate id mobile recipient phone",
        "Verify Sender Email and enter the Certificate ID. If the field allows a verification link, check the full destination before using it.",
        "Review sender and recipient phone numbers, the optional note and SMS Preview. Confirm actual recipient consent before sending. Keep the Trust Message ID."
      ),
      topic(
        "Why is the send action unavailable?",
        "disabled consent required missing error number invalid",
        "Check sender verification, the required certificate reference and both phone numbers. Correct any validation warning.",
        "Only confirm consent when the recipient has agreed. If they have not agreed, stop here."
      ),
      sender,
      topic(
        "How do I check whether a text arrived?",
        "delivery sent status failed id preview receipt",
        "Check for Trust Message Sent and the Trust Message ID. An SMS Preview is only a draft. A sent result does not establish delivery or reading.",
        "Confirm the destination privately before retrying. Use the reference ID with support if delivery remains unclear."
      ),
      privacy
    ],
    "trust-desk": [
      topic(
        "How do I submit an evidence package?",
        "intake upload start organization zip case claim evidence package",
        "Open Trust Desk Intake. Enter the organization, submitter and verified submitter email. Add a case reference only if appropriate.",
        "Review the contents and submit one authorized ZIP within the displayed limits. Keep the page open during transfer and processing."
      ),
      topic(
        "How do I know processing finished?",
        "stuck failure status inventory certification processing completed failed missing count",
        "Check progress from ZIP received through inventory, certification and assembly. Wait for Trust Desk Package Ready.",
        "Compare Total Files, Completed and Failed with the original inventory. Investigate skipped or failed files before treating the package as complete."
      ),
      topic(
        "How do I save or send the return package?",
        "save vault trust mail send return zip inventory manifest verification link",
        "Review the returned package and hash. Save an authorized copy using the available download or Vault control and verify that it succeeded.",
        "For Trust Mail, confirm the recipient. Review the return package, hash inventory and verification link options separately before sending."
      ),
      evidence,
      score,
      privacy
    ],
    "mail-shield": [
      topic(
        "How do I scan an email in Outlook?",
        "scan outlook add in launch manual open sender subject",
        "Select the message. Open Apps or More apps and choose Mail Shield. Confirm the sender and subject shown in the pane.",
        "Review the information being analyzed and choose Scan Email Opened in Mail Shield. Read the risk label and individual findings."
      ),
      topic(
        "What should I enter in the manual scan form?",
        "simulate metadata reply to body links attachment filenames manual form",
        "Check that you are using the intended scan form. For a simulation, use fictional sender and reply-to details, subject and message text.",
        "Enter one URL or attachment filename per line where requested. A filename check alone cannot establish whether a file is safe."
      ),
      topic(
        "What do Low Risk, Review and High Risk mean?",
        "score phishing risky danger spam low high risk review suspicious result",
        "Low Risk means the scan found no obvious warning signals. Review calls for closer inspection. High Risk flags stronger warning signs.",
        "Compare the reply address and sender through an independent channel. Avoid suspicious links or attachments and follow your organization’s reporting process."
      ),
      privacy
    ]
  };

  // search.mjs
  var stop = new Set("a are am and at can do does did for from get have how hey i in is it me my of on or please the this to use verifyd was were what when where which who why will with would you your about help find need want".split(" "));
  function words(text) {
    return [...new Set((text.toLowerCase().replace(/log(?:ged)?\s*in/g, "login").match(/[a-z0-9]+/g) || []).filter((t) => t.length > 1 && !stop.has(t)).map((t) => t.replace(/(.{3,})s$/, "$1")))];
  }
  function search(app, question) {
    const topics = library[app];
    const query = question.slice(0, 300).trim();
    if (/\b(911|112|999|emergency|immediate danger|in danger|urgent help|fire|weapon|shoot\w*|gun|suicid\w*|overdose|self.?harm|kill\w*|hurt myself|help me now|can.t breathe)\b/i.test(query))
      return [{ title: "For immediate danger", steps: ["Contact local emergency services directly now. In the US, call 911. Follow your school or organization’s emergency plan where applicable.", "VERA cannot see your location, send alerts or dispatch help. Do not wait here for a response."] }];
    if (/@|https?:|(?:\d[\s()-]*){6,}|\b(my (pin|password|code) is|date of birth|patient name|student name)\b/i.test(query))
      return [{ title: "Ask without personal details", steps: ["Leave out names, codes, addresses and private records. Ask about a feature or choose a topic below."] }];
    const terms = words(query);
    if (/vera/i.test(query) && /call|listen|voice|confirm|cancel|speaker/i.test(query)) terms.push("vera");
    if (/sign\s*in|log\s*in/i.test(query)) terms.push("login");
    return topics.map((topic2) => {
      const label = words(topic2.title), tags = words(topic2.phrases);
      let score2 = 0;
      for (const term of terms) {
        const frequency = topics.filter((other) => words(other.title + " " + other.phrases).includes(term)).length;
        const weight = 1 + Math.log((1 + topics.length) / (1 + frequency));
        if (label.includes(term)) score2 += weight * 1.4;
        else if (tags.includes(term)) score2 += weight;
        else if (term.length >= 4 && [...tags, ...label].some((t) => t.startsWith(term))) score2 += weight * 0.44;
      }
      return { topic: topic2, score: score2 };
    }).filter((v) => v.score > 0).sort((a, b) => b.score - a.score).map((v) => v.topic);
  }

  // vera.css
  var vera_default = ":host {all:initial;color-scheme:dark}\n* {box-sizing:border-box}\nsection {position:fixed;z-index:85;top:max(.5rem,env(safe-area-inset-top));right:max(.5rem,env(safe-area-inset-right));width:min(27rem,calc(100vw - 1rem));max-height:min(76vh,42rem);max-height:min(76dvh,42rem);display:flex;flex-direction:column;background:#101932;color:#f5f7ff;border:1px solid #6e7da9;border-radius:18px;box-shadow:0 9px 36px #0006;font:normal 1rem/1.45 system-ui,sans-serif;overflow-wrap:anywhere}\nheader,form,footer {display:flex;align-items:center;gap:.6rem}\nheader {justify-content:space-between;padding:.7rem 1rem;background:#202950;border-radius:17px 17px 0 0}\nh2,h3,p {margin:0}\nh2 {font-size:1.12rem}\nh3 {font-size:1.05rem}\nsmall {font-size:.88rem;color:#d5dcff}\ndiv {padding:.95rem;overflow:auto;overscroll-behavior:contain}\nbutton,input,a {font:inherit;min-height:44px;padding:.55rem .7rem;border-radius:10px;border:1px solid #687ca7;color:inherit;background:#233156}\nbutton,a {cursor:pointer;text-align:left}\nbutton:hover,a:hover {background:#394e7d}\nbutton:focus-visible,a:focus-visible,input:focus-visible {outline:3px solid #72f6dc;outline-offset:2px}\nform {margin:.65rem 0}\ninput {flex:1;min-width:0;font-size:max(16px,1rem);background:#0a1227}\ninput::placeholder {color:#c4cfe6}\nform button {background:#a0f4df;color:#112b3b;font-weight:700}\nform button:hover {background:#d4fff7}\narticle {margin:1rem 0}\nol {margin:.6rem 0 0;padding-left:1.5rem}\nli {margin-bottom:.5rem}\nli::marker {color:#97f7da;font-weight:700}\nnav button {display:block;margin:.5rem 0;width:100%}\nfooter {border-top:1px solid #4d5f82;margin-top:1rem;padding-top:.7rem;flex-wrap:wrap;font-size:.9rem}\nfooter a {color:#c6ffef}\n@media(max-height:450px) {section{max-height:86vh;max-height:86dvh}header{padding:.25rem .8rem}}\n@media(forced-colors:active) {button,input,a,section {border:1px solid ButtonText}}\n";

  // index.mjs
  var localSheet = new URL("./vera.css", document.currentScript?.src || location.href).href;
  var element = (tag, text, attributes = {}) => {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
    return el;
  };
  var button = (label, fn) => {
    const b = element("button", label, { type: "button" });
    b.addEventListener("click", fn);
    return b;
  };
  var current;
  function close() {
    current?.dispose();
  }
  function open(options = {}) {
    const { signal, onSupport } = options;
    const app = resolveApp(location, options.app);
    if (!app || signal?.aborted || !document.body) return false;
    window.dispatchEvent(new Event("verifyd:stop-listening"));
    if (current?.app === app) {
      current.focus();
      return true;
    }
    close();
    const path = location.pathname;
    const trigger = document.activeElement;
    const host = element("div", null, { "data-verifyd-help": app });
    const root = host.attachShadow({ mode: "open" });
    const panel = element("section", null, { role: "dialog", "aria-labelledby": "vera-name", "aria-modal": "false" });
    const heading = element("header");
    const title = element("h2", "Ask VERA", { id: "vera-name", tabindex: "-1" });
    title.append(element("br"), element("small", names[app]));
    const quit = button("Close", () => dispose());
    heading.append(title, quit);
    const content = element("div");
    panel.append(heading, content);
    const notice = element("small", "Ask about a feature. This guide works on your device. Leave out names, codes and private information.", { id: "notice" });
    if (app === "safety" || app === "circle") content.append(element("p", "VERA cannot send alerts or contact emergency services."));
    const form = element("form", null, { role: "search", autocomplete: "off" });
    const field = element("input", null, { placeholder: "Ask a question", type: "search", maxlength: "300", required: "", autocomplete: "off", spellcheck: "false", "aria-label": "Ask about " + names[app], "aria-describedby": "notice" });
    const submit = element("button", "Ask", { type: "submit" });
    form.append(field, submit);
    const results = element("article", null, { "aria-live": "polite", "aria-atomic": "true" });
    const topics = element("nav", null, { "aria-label": "Help topics" });
    const footer = element("footer");
    content.append(notice, form, results, topics, footer);
    function contact() {
      footer.replaceChildren(element("a", "Contact support", { href: "mailto:support@vfvid.com" }));
    }
    if (typeof onSupport === "function") {
      for (const [tab, label] of [["support", "Contact support"], ["track", "Track case"], ["guide", "Site assistant"]]) {
        footer.append(button(label, () => {
          if (location.pathname !== path) return dispose(false);
          try {
            onSupport(tab);
            dispose(false);
          } catch {
            contact();
          }
        }));
      }
    } else contact();
    const all = library[app];
    function browse(list = all.slice(0, 4), label = "Common questions") {
      topics.replaceChildren(element("h3", label));
      for (const t of list) topics.append(button(t.title, () => answer(t)));
      if (list !== all) topics.append(button("Browse all topics", () => {
        results.replaceChildren();
        browse(all, "All topics");
        field.value = "";
        content.scrollTop = 0;
        topics.querySelector("button")?.focus({ preventScroll: true });
      }));
    }
    function answer(item, related = []) {
      field.value = "";
      const head = element("h3", item?.title || "Try a feature name or choose a topic", { tabindex: "-1" });
      results.replaceChildren(head);
      if (item) {
        const steps = element("ol");
        for (const step of item.steps) steps.append(element("li", step));
        results.append(steps);
      } else results.append(element("p", "I couldn’t match that question in " + names[app] + ". You can also contact support below."));
      if (related.length) browse(related.slice(0, 2), "Related questions");
      else browse(all.filter((t) => t !== item).slice(0, 3));
      content.scrollTop = 0;
      head.focus();
    }
    browse();
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      if (location.pathname !== path) return dispose(false);
      const [match, ...related] = search(app, field.value);
      answer(match, related);
    });
    panel.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        dispose();
      }
    });
    const leave = () => dispose(false);
    function dispose(restore = true) {
      if (current?.host !== host) return;
      const focused = document.activeElement === host;
      current = null;
      field.value = "";
      clearInterval(watch);
      window.removeEventListener("pagehide", leave);
      window.removeEventListener("popstate", leave);
      signal?.removeEventListener("abort", leave);
      host.remove();
      if (restore && focused && trigger?.isConnected) trigger.focus?.({ preventScroll: true });
    }
    const focus = () => title.focus({ preventScroll: true });
    const watch = setInterval(() => {
      if (location.pathname !== path || !host.isConnected) leave();
    }, 250);
    current = { host, app, dispose, focus, trigger };
    if (app === "docs" && location.hostname === "localhost") {
      const sheet = element("link", null, { rel: "stylesheet", href: localSheet });
      sheet.onload = () => {
        if (current?.host === host) {
          root.append(panel);
          focus();
        }
      };
      sheet.onerror = () => {
        if (current?.host === host) {
          dispose();
          options.onError?.();
        }
      };
      root.append(sheet);
    } else root.append(element("style", vera_default), panel);
    window.addEventListener("pagehide", leave);
    window.addEventListener("popstate", leave);
    signal?.addEventListener("abort", leave, { once: true });
    document.body.append(host);
    focus();
    return true;
  }
  function mount(options = {}) {
    const { container, signal } = options;
    if (!container?.append || !resolveApp(location, options.app) || signal?.aborted) return () => {
    };
    const b = button("Ask VERA", () => open(options));
    b.setAttribute("aria-haspopup", "dialog");
    container.append(b);
    function remove() {
      if (current?.trigger === b) close();
      b.remove();
      signal?.removeEventListener("abort", remove);
    }
    signal?.addEventListener("abort", remove, { once: true });
    return remove;
  }
  window.VeriFYDHelper = Object.freeze({ open, mount, close, appForPath, version: 1 });
})();
