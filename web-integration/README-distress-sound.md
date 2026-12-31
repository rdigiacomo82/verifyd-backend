# Safety sound settings integration (draft, no native build)

The backend draft #451 defines the server-authoritative school preference:
GET or PUT /trust-voice/school-safety/schools/{school_id}/distress-sound.
PUT accepts exactly {"sound_id":"..."}; server administrator role checks remain authoritative.
These files implement a browser-side mount and bounded local-only test pattern, not a replacement for existing emergency notification code.

## Integration in the existing Horizons Safety app

Mount only inside the current **verified principal** settings for the currently selected school. Use the current session's existing authenticated JSON helper (accepts method, JSON body, AbortSignal; reject non-2xx); never copy or store tokens. Example:

```js
const settings = mountDistressSoundSettings(container, {
  schoolId: verifiedSchoolId, requestJson: existingAuthenticatedJson,
  originalPreview: existingSafeLocalDistressPreview
});
return () => settings.destroy();
```

Use the existing true *local-only* original sound preview function with an immediate stop callback and bounded duration; if it does not have that contract, adapt it first. Do NOT use a live alert procedure as the callback. The original default is not synthesized or changed; the preview control is disabled until the original local routine is wired.

The four alternate patterns are Web Audio local synthesis, initiated by a user button. They make no network request. Save is separate and writes only the preference endpoint. Do not automatically save selections. If a save response is uncertain, reload before any further write. Stop audio on unmount or school/session change. No native notification/audio routes or APNs/FCM identifiers change.

For the approved foreground *real* distress sound integration only, existing authenticated authorized emergency playback may read the saved server choice and use the corresponding pattern through the existing sound renderer, preserving its lifecycle, deduplication, duration, stop/all-clear behavior and original route. **Do not** use settings preview as an alert sender or call it on an actual event before the existing renderer integration is verified. Preserve the default original sound and native locked-screen sound. If the original is not available locally, fail closed rather than inventing it.

## Release gate

- Run the isolated browser fixture; then verify the actual paired Horizons build and backend contract on a fictional verified principal account in a sandbox, including read-only staff and cross-school denial.
- Inspect network during every preview: no alert, dispatch, push, message or call request; exactly one preference PUT only when explicitly saved. Check save/reopen, two schools, stale responses, session change and mobile audio gesture behavior. No real recipient or live distress.
- Coordinate exclusive scoped publication with other pending shared website changes. Do not publish draft or enable actual school alerts until review passes. Native iOS/Android builds unchanged.

## Current evidence (Dec 31, 2026)
Run `node --test web-integration/test_distress_sound_settings.mjs` (12 simulated DOM/WebAudio contract cases passed; no network), plus the existing backend tests (18 passed). The optional real-browser fixture `python web-integration/test_distress_sound_browser.py` requires Playwright and an installed Chromium browser (`CHROMIUM_EXECUTABLE` optional). The local runtime lacked a Chromium executable, so this browser fixture was **not executed successfully**. No physical device or production browser test, actual preview sound audibility, or production integration is claimed.
