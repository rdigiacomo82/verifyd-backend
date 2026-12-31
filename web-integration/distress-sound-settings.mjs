// VeriFYD Safety: isolated local preview and principal preference bridge.
// Host integration supplies existing authenticated request helper and original
// *local-only* preview. Do not wire this module to dispatch or push paths.
export const CHOICES = Object.freeze([
  ["original", "Current distress alert (default)"],
  ["double_pulse", "Double pulse"],
  ["rising_sweep", "Rising sweep"],
  ["triple_pulse", "Triple pulse"],
  ["alternating_tone", "Alternating tone"],
].map(([id,label])=>Object.freeze({id,label})));
const IDS = new Set(CHOICES.map(c=>c.id));
const PATTERNS = Object.freeze({
  double_pulse: [[0,.25,740,740],[.44,.25,740,740]],
  rising_sweep: [[0,.85,460,930]],
  triple_pulse: [[0,.15,790,790],[.30,.15,790,790],[.60,.15,790,790]],
  alternating_tone: [[0,.23,520,520],[.28,.23,830,830],[.56,.23,520,520],[.84,.23,830,830]],
});

export function preferencePath(schoolId) {
  if (typeof schoolId !== "string" || !schoolId.trim() || schoolId.length > 160 || /[\/\\?#]/.test(schoolId)) {
    throw new Error("Verified school context is required.");
  }
  return "/trust-voice/school-safety/schools/" + encodeURIComponent(schoolId) + "/distress-sound";
}

function validPreference(data) {
  if (!data || data.scope !== "foreground_web_only" || !IDS.has(data.sound_id) ||
      typeof data.can_change !== "boolean" || !Array.isArray(data.choices) ||
      data.choices.length !== CHOICES.length ||
      new Set(data.choices.map(c=>c?.id)).size !== CHOICES.length ||
      !data.choices.every(c=>IDS.has(c?.id))) {
    throw new Error("Sound settings are not available.");
  }
  return {soundId:data.sound_id, canChange:data.can_change};
}

// Only user-initiated playback. The original sound is delegated to the existing
// local-only preview routine, with no synthesized substitute.
export function createLocalPreview({originalPreview, AudioContextClass=globalThis.AudioContext || globalThis.webkitAudioContext, maxMs=1800}={}) {
  let stopCurrent = () => {};
  let version = 0;
  const stop = () => { version++; stopCurrent(); stopCurrent=()=>{}; };
  const play = async (soundId, onEnd=()=>{}) => {
    stop();
    if (!IDS.has(soundId)) throw new Error("Unknown sound.");
    const generation = version;
    let ended=false, timer, dispose=()=>{};
    const end=() => {
      if (ended) return;
      ended=true; clearTimeout(timer); dispose();
      if (generation===version) onEnd();
    };
    stopCurrent=end;
    try {
      if (soundId === "original") {
        if (typeof originalPreview !== "function") throw new Error("Original local preview is unavailable. Existing sound is unchanged.");
        // Required contract: synchronous, local-only bounded preview, returning a stop function.
        const cleanup=originalPreview({maxMs, onEnd:end});
        if (typeof cleanup !== "function") throw new Error("Original local preview is unavailable.");
        dispose=cleanup;
        if (ended) { cleanup(); return; }
      } else {
        if (!AudioContextClass) throw new Error("Local audio is unavailable on this device.");
        const audio=new AudioContextClass();
        const nodes=[];
        dispose=()=> {
          for (const osc of nodes) { try { osc.stop(); osc.disconnect(); } catch {} }
          try { Promise.resolve(audio.close()).catch(()=>{}); } catch {}
        };
        await audio.resume();
        if (ended || generation!==version) return;
        const base=audio.currentTime+.03;
        for (const [offset,duration,from,to] of PATTERNS[soundId]) {
          const osc=audio.createOscillator(), gain=audio.createGain();
          nodes.push(osc); osc.type="sine";
          osc.frequency.setValueAtTime(from,base+offset);
          osc.frequency.linearRampToValueAtTime(to,base+offset+duration);
          gain.gain.setValueAtTime(0,base+offset);
          gain.gain.linearRampToValueAtTime(.10,base+offset+.035);
          gain.gain.setValueAtTime(.10,base+offset+duration-.035);
          gain.gain.linearRampToValueAtTime(0,base+offset+duration);
          osc.connect(gain); gain.connect(audio.destination);
          osc.start(base+offset); osc.stop(base+offset+duration+.01);
        }
      }
      timer=setTimeout(end, Math.min(maxMs,1800));
    } catch (error) { end(); throw error; }
  };
  return Object.freeze({play,stop,hasOriginal:typeof originalPreview==="function"});
}

// requestJson(path,{method,body,signal}) is provided by the app, using its
// existing authenticated session; it must throw on non-2xx. No tokens stored
// or read here. Only the exact school preference endpoint can be called.
export function mountDistressSoundSettings(root,{schoolId,requestJson,originalPreview,AudioContextClass}={}) {
  if (!root || typeof requestJson!=="function") throw new Error("Authorized settings context is required.");
  const path=preferencePath(schoolId);
  const doc=root.ownerDocument;
  const ac=new AbortController();
  const audio=createLocalPreview({originalPreview,AudioContextClass});
  let disposed=false, loading=true, saving=false, allowed=false, selected=null, saved=null, playing=false;
  const create=(tag,text)=>{const e=doc.createElement(tag); if(text) e.textContent=text; return e;};
  const box=create("section"); box.setAttribute("aria-label","Distress alert sound settings");
  const heading=create("h3","Distress alert sound");
  const info=create("p","Choose the foreground Safety sound for this school. Current distress alert is the default. Native lock-screen notifications and all-clear sounds remain unchanged.");
  const label=create("label","Sound selection "); const picker=create("select");
  // Associate using containment; no globally reused DOM id.
  label.append(picker);
  for (const c of CHOICES) {const opt=create("option",c.label);opt.value=c.id;picker.append(opt);}
  const preview=create("button","Test sound locally");
  const stop=create("button","Stop test");
  const save=create("button","Save school preference");
  for (const b of [preview,stop,save]) b.type="button";
  const note=create("p","LOCAL TEST ONLY — no alert, call, notification, or message is sent.");
  const status=create("p","Loading school sound settings…"); status.setAttribute("role","status"); status.setAttribute("aria-live","polite");
  box.append(heading,info,label,preview,stop,save,note,status);
  root.append(box);
  const render=()=>{
    const blocked=disposed||loading||saving||!allowed;
    picker.disabled=blocked;
    preview.disabled=blocked || !selected || playing || (selected==="original"&&!audio.hasOriginal);
    stop.disabled=!playing;
    save.disabled=blocked || !selected || selected===saved;
  };
  const writeStatus=(value)=>{if(!disposed)status.textContent=value;};
  const stopTest=()=>{audio.stop();playing=false;render();};
  const sync=(p)=>{allowed=p.canChange;selected=saved=p.soundId;picker.value=saved;};
  picker.addEventListener("change",()=>{
    if (disposed||!allowed||loading||saving||!IDS.has(picker.value))return;
    stopTest();selected=picker.value;
    writeStatus(selected===saved?"Saved school preference.":"Not saved. Test locally or save to apply.");render();
  });
  preview.addEventListener("click",async()=>{
    if(preview.disabled||disposed)return;
    playing=true;render();writeStatus("Playing local test only. No alert sent.");
    try {await audio.play(selected,()=>{if(!disposed){playing=false;render();writeStatus("Local test finished. No alert sent.");}});}
    catch (e) {playing=false;render();writeStatus(e.message||"Local preview unavailable.");}
  });
  stop.addEventListener("click",()=>{stopTest();writeStatus("Local test stopped. No alert sent.");});
  save.addEventListener("click",async()=>{
    if(save.disabled||disposed)return;
    stopTest(); saving=true;render();writeStatus("Saving school sound preference…");
    try {
      const intended=selected;
      const result=validPreference(await requestJson(path,{method:"PUT",body:{sound_id:intended},signal:ac.signal}));
      if(disposed)return;
      if(!result.canChange || result.soundId!==intended) throw new Error("Save not confirmed.");
      sync(result);
      writeStatus(result.canChange?"School preference saved.":"Principal authorization is required.");
    } catch {
      if(!disposed){
        // Treat a failed/ambiguous response as unverified. Reload before any further write.
        allowed=false;
        writeStatus("Save not verified. Reopen settings to check the server before trying again.");
      }
    } finally {if(!disposed){saving=false;render();}}
  });
  const ready=(async()=>{
    render();
    try {
      const result=validPreference(await requestJson(path,{method:"GET",signal:ac.signal}));
      if(disposed)return;
      sync(result);
      writeStatus(allowed?(selected==="original"&&!audio.hasOriginal?"Default unchanged. Existing local preview must be connected.":"Saved school preference."):"Only a verified principal may change this setting.");
    } catch {if(!disposed){allowed=false;writeStatus("Settings unavailable. Existing school sound is unchanged.");}}
    finally {if(!disposed){loading=false;render();}}
  })();
  return Object.freeze({ready, destroy(){disposed=true;ac.abort();stopTest();box.remove();}});
}
