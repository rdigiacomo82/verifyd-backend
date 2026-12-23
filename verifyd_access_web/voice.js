/* VeriFYD VERA contact calling. No WebSocket, OTP or direct dial API. */
(() => {
'use strict';
const normalize=s=>String(s||'').normalize('NFKC').toLowerCase().replace(/[.,!?;:]/g,' ').replace(/\s+/g,' ').trim();
const key=s=>normalize(s).replace(/^@/,'').replace(/['’_\- ]/g,'');
const blocked=s=>/^(?:911|9911|112|999|000|nineoneone|nineelev(en)?|oneonetwo|emergency|emergencyservices|police|ambulance|firedepartment|help|sos)$/.test(key(s));
const eligible=c=>!!c&&/^[a-z][a-z0-9_]{2,23}$/i.test(c.handle)&&!blocked(c.handle)&&
  !c.blocked&&!c.is_blocked&&!c.blocked_by_me&&!c.blocked_me&&c.can_call!==false&&c.can_receive_calls!==false&&
  !/^(blocked|removed|pending|inactive|disabled|revoked)$/i.test(c.status);
function match(phrase,contacts) {
 const m=normalize(phrase).match(/^vera (?:please )?call (.{1,80})$/);
 if(!m||blocked(m[1])||!key(m[1]))return null;
 const matches=contacts.filter(c=>[c?.handle,c?.display_label,c?.display_name].some(x=>x&&key(x)===key(m[1])));
 if(matches.length!==1||!eligible(matches[0]))return null;
 const c=matches[0];
 return {handle:c.handle,id:c.identity_id||'',name:String(c.display_label||c.display_name||c.handle).slice(0,64)};
}
let listening=null;
function mount(container,read){
 if(!container||typeof read!=='function')throw Error('Missing voice call controls');
 const panel=document.createElement('div');
 panel.className='vera-voice';
 panel.style.cssText='display:grid;gap:8px;margin:10px 0;max-width:34rem;border-radius:16px;background:#102d36;color:#fff;padding:12px;overflow-wrap:anywhere;text-align:left';
 const button=document.createElement('button'),status=document.createElement('span'),note=document.createElement('small');
 button.type='button';
 button.style.cssText='display:block;width:100%;min-height:48px;padding:10px 14px;background:#b5f9e7;color:#062a2c;border:1px solid #51ceb7;border-radius:12px;font:inherit;font-weight:700;cursor:pointer';
 status.setAttribute('role','status');status.setAttribute('aria-live','polite');
 status.style.cssText='font:600 1rem/1.4 system-ui';
 note.style.cssText='font:400 .88rem/1.45 system-ui;color:#daeeee';
 note.textContent='Say “VERA, please call” and a saved name. Confirm by voice. Speakerphone is requested where available. The device speech service may process audio online. Keep this screen open. For emergencies, use your phone’s emergency services.';
 panel.append(button,status,note);container.append(panel);
 let removed=false,armed=false,seq=0,cancel=null,retry,deadline,confirmation,invitation,selected,account,active=null,routed=null,voicePrompt,empty=0;
 const native=window.VeriFYDVoiceNative;
 const WebSpeech=window.SpeechRecognition||window.webkitSpeechRecognition;
 const snapshot=()=>read()||{};
 const ready=s=>s.enabled===true&&!!s.account&&!s.call&&Array.isArray(s.contacts)&&s.contacts.some(eligible)&&typeof s.placeCall==='function';
 const valid=()=>!removed&&armed&&!document.hidden&&container.isConnected&&snapshot().account===account&&ready(snapshot());
 const say=t=>{status.textContent=t};
 function sync(){
  if(removed)return;
  const s=snapshot();
  if(armed&&!valid())stop('Listening stopped.');
  button.textContent=armed?'Stop listening':'Listen for “VERA, please call”';
  button.setAttribute('aria-pressed',String(armed));
  button.disabled=!armed&&(!ready(s)||(!native?.listen&&!WebSpeech)||!!active);
  button.style.opacity=button.disabled?'.7':'1';
  if(!armed&&!active){
    if(!native?.listen&&!WebSpeech)say('Voice commands are unavailable here. Use the call button.');
    else if(!ready(s))say(s.call?'Listening is off during a call.':'Connect and allow access to saved contacts to use voice calling.');
    else if(button.dataset.ready!=='yes')say('Listening is off.');
  }
  button.dataset.ready=ready(s)?'yes':'no';
  if(active){
    const c=s.call;
    if(active.account!==s.account||(!c&&active.seen)||(c&&(c.direction!=='outgoing'||key(c.handle||c.remote?.handle)!==key(active.handle)||c.callType==='video'||(active.callId&&c.callId!==active.callId)))){release();return}
    if(c){
      active.seen=true;active.callId=c.callId||active.callId;clearTimeout(invitation);
      if(['connecting','connected'].includes(c.phase)&&!active.requested)output(active);
    }
  }
 }
 function silence(){
   ++seq;clearTimeout(retry);
   const f=cancel;cancel=null;try{f?.()}catch{}
   if(voicePrompt){voicePrompt.onend=voicePrompt.onerror=null;voicePrompt=null;try{window.speechSynthesis.cancel()}catch{}}
 }
 function stop(text='Listening stopped.'){
   armed=false;selected=null;silence();clearTimeout(deadline);clearTimeout(confirmation);
   if(listening===stop)listening=null;
   if(!removed){sync();say(text)}
 }
 function release(){
   clearTimeout(invitation);
   const old=active;active=null;
   if(old?.native)try{Promise.resolve(native.speaker(false)).catch(()=>{})}catch{}
   if(routed){const {audio,prev,id}=routed;routed=null;
     if(audio.sinkId===id)try{Promise.resolve(audio.setSinkId(prev)).catch(()=>{})}catch{}}
   if(!removed){say('Listening is off.');sync()}
 }
 async function output(call){
   call.requested=true;
   const still=()=>!removed&&active===call;
   try{
     if(native?.speaker){
       call.native=true;
       const accepted=await native.speaker(true);
       if(!still())return;
       say(accepted===false?'Your device kept the current audio output.':'Speakerphone requested. Check your call audio.');return
     }
     const audio=snapshot().audio;
     if(audio?.setSinkId&&navigator.mediaDevices?.enumerateDevices){
       const devices=await navigator.mediaDevices.enumerateDevices();
       if(devices.some(d=>d.kind==='audiooutput'&&/bluetooth|headset|headphone|airpod|hearing|earbuds|earphones|buds\b/i.test(d.label)))throw Error('Private audio');
       const speaker=devices.find(d=>d.kind==='audiooutput'&&d.deviceId&&!/^(default|communications)$/.test(d.deviceId)&&/\b(speakers?|loudspeaker|speakerphone)\b/i.test(d.label)&&!/bluetooth|headset|headphone|airpods|hdmi|usb|external/i.test(d.label));
       if(still()&&speaker){
         const prev=audio.sinkId||'';
         await audio.setSinkId(speaker.deviceId);
         if(!still()){if(audio.sinkId===speaker.deviceId)await audio.setSinkId(prev);return}
         routed={audio,prev,id:speaker.deviceId};say('Speaker selected.');return;
       }
     }
   }catch{}
   if(still())say('Using your current audio output. Select Speaker on your device if needed.');
 }
 function recognize(){
   if(!valid()){stop();return}
   const n=++seq;
   const usable=()=>seq===n&&valid();
   const fail=e=>{
     if(!usable())return;
     if(e==='no-speech'){ended();return}
     stop(/not.allowed|permission|denied/i.test(String(e))?'Microphone or speech access was denied. Use a call button or check device permissions.':'Voice recognition stopped. Use a call button or try again.');
   };
   function ended(){
     if(!usable())return;
     ++seq;cancel=null;
     if(++empty>=8){stop('Listening paused. Tap Listen to start again.');return}
     retry=setTimeout(recognize,450);
   }
   const result=t=>{
     if(!usable())return;
     silence();empty=0;
     const text=normalize(t);
     if(/^(?:vera )?(?:cancel|stop|never mind|no|stop listening)$/.test(text)){stop('Canceled. No call placed.');return}
     if(selected){
       if(!/^(?:vera )?(?:confirm|yes call|yes please call)$/.test(text)){stop('Call not confirmed. No call placed.');return}
       const s=snapshot(),again=match(selected.phrase,s.contacts);
       if(!valid()||!again||again.handle!==selected.handle||again.id!==selected.id||again.name!==selected.name||Date.now()>selected.until){stop('Contact or availability changed. No call placed.');return}
       const target=selected.handle;
       stop('Starting a voice call to @'+target+'…');
       if(document.hidden||removed||!ready(snapshot())||snapshot().account!==account)return;
       active={account,handle:target,seen:false};
       try{
         if(snapshot().placeCall(target)!==true)throw Error();
         invitation=setTimeout(()=>{if(active&&!active.seen)release()},5000);sync();
       }catch{release();say('The call could not start. Use the regular call button.')}
       return;
     }
     const who=match(text,snapshot().contacts);
     if(!who){
       if(/^vera\b/.test(text))say('No single saved contact matched. Say the full name or handle. No call placed.');
       retry=setTimeout(recognize,300);return;
     }
     selected={...who,phrase:text,until:Date.now()+18000};
     const prompt='Call '+who.name+' at '+who.handle+'?';
     say(prompt+' Say “VERA confirm” or “cancel”.');
     confirmation=setTimeout(()=>stop('Confirmation timed out. No call placed.'),18000);
     const next=()=>{if(!voicePrompt)return;voicePrompt=null;if(valid())retry=setTimeout(recognize,450)};
     if(window.speechSynthesis&&!window.speechSynthesis.speaking&&window.SpeechSynthesisUtterance){
       try{voicePrompt=new SpeechSynthesisUtterance(prompt+' Say Vera confirm to call, or cancel.');voicePrompt.lang='en-US';voicePrompt.onend=voicePrompt.onerror=next;window.speechSynthesis.speak(voicePrompt);return}catch{voicePrompt=null}
     }
     retry=setTimeout(recognize,400);
   };
   try{
     if(native?.listen){const f=native.listen(result,fail,ended);if(usable())cancel=f;else f?.();return}
     const sr=new WebSpeech();
     sr.lang='en-US';sr.continuous=false;sr.interimResults=false;sr.maxAlternatives=1;
     sr.onresult=e=>{const r=e.results?.[e.resultIndex||0];if(r?.isFinal)result(r[0].transcript)};
     sr.onend=ended;sr.onerror=e=>fail(e.error);
     cancel=()=>{sr.onresult=sr.onend=sr.onerror=null;sr.abort()};
     sr.start();
   }catch{fail('unavailable')}
 }
 button.onclick=()=>{
   if(armed){stop();return}
   const s=snapshot();if(document.hidden||!ready(s)||removed||active)return;
   listening?.();listening=stop;account=s.account;armed=true;empty=0;
   try{s.arm?.()?.catch?.(()=>{})}catch{}
   deadline=setTimeout(()=>stop('Listening timed out. Tap Listen to start again.'),180000);
   say('Listening for “VERA, please call” and a saved name.');sync();recognize();
 };
 const pause=()=>{if(armed)stop('Listening stopped.')};
 const hide=()=>{if(document.hidden)pause()};
 document.addEventListener('visibilitychange',hide);window.addEventListener('pagehide',pause);
 window.addEventListener('verifyd:stop-listening',pause);
 sync();
 return {update:sync,dispose(){
   if(removed)return;removed=true;stop();release();panel.remove();
   document.removeEventListener('visibilitychange',hide);window.removeEventListener('pagehide',pause);window.removeEventListener('verifyd:stop-listening',pause);
 }};
}
window.VeriFYDVoice=Object.freeze({mount});
})();