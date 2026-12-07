# Opt-in web active-call recovery

**Disabled by default.** Do not enable VERIFYD_TRUST_VOICE_CALL_RESUME_ENABLED until both web client integration and regression review are complete. Existing native Android/iOS call transports are not enrolled.

Requires shared Redis signaling, persistent server-revocable session tokens, and the verifyd-auth-v1 WebSocket subprotocol. Existing 30-second ringing rules are unchanged.

Client contract:
- Only if session_ready.call_resume is session_bound_web_v1, generate a cryptographically random 32-byte secret per call leg. Send its hexadecimal form as resume_key in call_invite (caller) and call_answer (callee). Keep it in call-scoped memory, never in URLs, logs or persistent browser storage. A reload loses this proof by design.
- Start a five-second heartbeat only after call_answered.resume_enabled is true. Send call_resume_heartbeat with call_id. A call_resume_alive response confirms the server lease; this is not proof of media connectivity.
- On temporary signaling loss preserve media tracks and show reconnecting. Restore the authenticated socket with the same session, then send call_resume with call_id and original resume_key. Do not send SDP/ICE before call_resumed. A peer may be disconnected; wait for call_peer_resumed or peer_connected before renegotiating. Caller leads ICE restart. Bound the local recovery window to 20 seconds; stop and release media on rejection/expiry, explicit hangup or revocation. Never auto-redial.
- On explicit hangup send call_end if possible; if transport is unavailable, release local media immediately and do not resume. Peer lease expiry provides bounded cleanup once Redis is available.
- The server stores only a hash of the secret and the original session/connection bindings. A new verified resume fences the old socket. Other sessions and unrelated users cannot resume this call. Both opted-in legs must continue heartbeats. Current blocking and revocation are checked on recovery/heartbeat.

Limitations: Redis state loss cannot recreate an answered call. Redis and PostgreSQL are separate systems, so failure after a terminal claim but before durable history finalization needs reconciliation. Media signaling is best effort, not a replay log. An established peer-to-peer stream may continue during network or signaling failure until the client stops it; the backend cannot directly stop device tracks. Native media sockets, TURN/network migration, background/lock-screen behavior and physical device recovery are not covered by this web protocol.
