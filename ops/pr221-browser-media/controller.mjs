// VeriFYD PR #221: opt-in browser-only call signaling recovery.
// No secret is persisted; no new call is created on recovery.
export function createTrustVoiceCallResume({send, currentCall, eligible, onWaiting, onRestored, onEnded,
  now = () => Date.now(), random = () => globalThis.crypto.getRandomValues(new Uint8Array(32)),
  setTimer = setTimeout, clearTimer = clearTimeout}) {
  let capability = false, ready = false, leg = null, timer = null;
  const clear = () => { if (timer !== null) clearTimer(timer); timer = null; };
  const reset = () => { clear(); leg = null; };
  const same = (id) => Boolean(leg?.id && id && String(leg.id) === String(id));
  const active = () => Boolean(leg?.enrolled && same(currentCall()?.callId));
  const raw = (payload) => { try { return send(payload) === true; } catch { return false; } };
  function end(reason) {
    const id = leg?.id;
    reset();
    if (id && String(currentCall()?.callId) === String(id)) onEnded(id, reason);
  }
  function tick() {
    clear();
    if (!leg?.enrolled) return;
    if (!active()) { reset(); return; }
    const t = now();
    if (t >= leg.ackDeadline || (leg.recoveryDeadline && t >= leg.recoveryDeadline)) { end('timeout'); return; }
    if (ready && leg.bound && t >= leg.nextHeartbeat) {
      leg.nextHeartbeat = t + 5000;
      if (!raw({type:'call_resume_heartbeat', call_id:leg.id})) { lose(); return; }
    }
    if (leg?.enrolled) timer = setTimer(tick, Math.min(500, Math.max(1, leg.ackDeadline - now())));
  }
  function wait() {
    if (!leg?.enrolled) return;
    if (!leg.recoveryDeadline) {
      leg.recoveryDeadline = Math.min(now() + 20000, leg.ackDeadline);
      onWaiting(leg.id);
    }
  }
  function lose() {
    ready = false; capability = false;
    if (!active()) return false;
    leg.bound = false; leg.peer = false; wait(); tick(); return true;
  }
  function ack(peer) {
    if (!active()) return;
    const t = now();
    if (t >= leg.ackDeadline || (leg.recoveryDeadline && t >= leg.recoveryDeadline)) { end('timeout'); return; }
    leg.ackDeadline = t + 20000; leg.bound = true; leg.peer = peer === true;
    if (leg.peer) {
      const wasWaiting = Boolean(leg.recoveryDeadline);
      leg.recoveryDeadline = 0;
      if (wasWaiting) onRestored(leg.id);
    } else wait();
    tick();
  }
  function message(msg) {
    const id = msg.call_id || msg.callId;
    if (msg.type === 'session_ready') {
      ready = true; capability = msg.call_resume === 'session_bound_web_v1';
      if (active() && !leg.bound) {
        if (!capability || !eligible()) end('unavailable');
        else if (now() >= leg.ackDeadline || now() >= leg.recoveryDeadline) end('timeout');
        else if (!raw({type:'call_resume',call_id:leg.id,resume_key:leg.key})) lose();
      }
      return false;
    }
    if (msg.type === 'call_ringing' && leg && !leg.id && id) leg.id = String(id);
    if (msg.type === 'call_answered' && same(id)) {
      if (msg.resume_enabled !== true) { reset(); return false; }
      if (!leg.enrolled) {
        leg.enrolled = true; leg.bound = true; leg.peer = true;
        leg.ackDeadline = now() + 20000; leg.nextHeartbeat = now() + 5000;
        // Delay until React has committed the active call ID.
        timer = setTimer(tick, 500);
      }
      return false;
    }
    if (['call_resumed','call_resume_alive','call_peer_resumed'].includes(msg.type)) {
      if (active() && same(id)) {
        if (msg.type === 'call_resumed' && ready && !leg.bound) { leg.nextHeartbeat = now(); ack(msg.peer_connected); }
        else if (msg.type === 'call_resume_alive' && ready && leg.bound) ack(msg.peer_connected);
        else if (msg.type === 'call_peer_resumed' && ready && leg.bound) {
          // Peer notification is not our own heartbeat ACK; do not extend lease.
          if (leg.recoveryDeadline && now() >= leg.recoveryDeadline) end('timeout');
          else { leg.peer = true; leg.recoveryDeadline = 0; onRestored(leg.id); }
        }
      }
      return true;
    }
    if (msg.type === 'error' && active()) {
      if (id && !same(id)) return ['call_resume_disabled','call_resume_rejected','call_resume_required','webrtc_peer_reconnecting'].includes(msg.error);
      if (['call_resume_disabled','call_resume_rejected','call_resume_required'].includes(msg.error)) { end('rejected'); return true; }
      if (msg.error === 'webrtc_peer_reconnecting') { leg.peer = false; wait(); return true; }
    }
    if (['call_ended','call_declined','call_missed','call_no_answer','session_revoked'].includes(msg.type) && (same(id) || msg.type === 'session_revoked')) reset();
    return false;
  }
  function outgoing(payload) {
    if (['call_invite','call_answer'].includes(payload.type) && ready && capability && eligible()) {
      const id = payload.type === 'call_answer' ? String(payload.call_id || '') : null;
      if (payload.type === 'call_answer' && !id) return raw(payload);
      if (!leg || leg.id !== id || payload.type === 'call_invite') {
        reset();
        try {
          const bytes = random();
          if (bytes.length !== 32) throw new Error('invalid randomness');
          leg = {id,key:Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join(''),enrolled:false};
        } catch { return raw(payload); }
      }
      const sent = raw({...payload,resume_key:leg.key});
      if (!sent) reset();
      return sent;
    }
    if (active() && same(payload.call_id) && ['webrtc_offer','webrtc_answer','webrtc_ice','call_media_state','recording_request','recording_response','recording_started','recording_stop','recording_stopped'].includes(payload.type) && !canMedia()) return false;
    return raw(payload);
  }
  function canMedia() { return !active() || (ready && leg.bound && leg.peer && now() < leg.ackDeadline && !leg.recoveryDeadline); }
  function preserve() { return active() && now() < leg.ackDeadline && (!leg.recoveryDeadline || now() < leg.recoveryDeadline); }
  return {message, outgoing, lose, reset, canMedia, preserve, isEnrolled:active,
    disconnected:() => {ready=false;capability=false;reset();}};
}