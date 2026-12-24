/* VeriFYD web access. The calling app owns all account and session state. */
import {startAuthentication,startRegistration,WebAuthnAbortService} from '@simplewebauthn/browser';
import {openVideo} from './camera.js';
import {startGaze} from './look.js';
import css from './access.css';

const api='https://verifyd-backend.onrender.com/trust-voice/';
const activation='handle-app/registration/activate/';
let current;
const errors={
 invalid_code:'Check your six-digit code or request a new one.',
 invalid_verification_code:'Check your six-digit code or request a new one.',
 email_already_has_identity:'This email has an active handle. Sign in normally with that email. Your reservation has not changed.',
 reservation_not_found:'We couldn’t match the reservation. Check the original email and spelling, or sign in if you already activated it.',
 reserved_handle_unavailable:'This name is protected. Contact VeriFYD support for help.',
 certificate_handle_changed:'This name needs a support review. Keep the original reservation.',
 school_managed_account:'School accounts must use their assigned sign-in.',
 personal_verified_account_required:'Use your own verified personal account.',
 personal_account_required:'Only verified personal accounts can set up a passkey.',
 invalid_email:'Check your email address.',
 invalid_handle:'Check your original handle.',
 reserved_handle:'This name is protected.',
 credential_in_use:'This passkey is already registered.',
 credential_not_found:'That passkey is no longer available.',
 passkey_failed:'The passkey was not accepted. Try your usual email sign-in.',
 persistent_session_required:'Sign in again using your email before setting up a passkey.',
 invalid_session:'Sign in again using your email.',
 expired_challenge:'This request expired. Start again.',
 unsupported_origin:'Use vfvid.com in Chrome, Edge or Safari.',
 email_send_failed:'Email delivery failed. Please try again in a minute.'
};
const recovery=e=>errors[e.message]||({429:'Please wait a minute and try again.',401:'Please sign in again with your email.',403:'Please use your regular sign-in method.',404:'This option is unavailable here. You can still sign in with email.',422:'Check the information you entered.'})[e.status]||'We couldn’t finish. Check your connection and try again, or use email.';
const escape=t=>String(t??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const btn=(id,title,kind='')=>'<button type="button" class="'+kind+'" id="'+id+'">'+title+'</button>';
const otp='<label for="code">Six-digit email code</label><input type="text" id="code" autocomplete="one-time-code" inputmode="numeric" maxlength="6" pattern="[0-9]{6}" required>';
const submit=t=>'<button type="submit" class="main">'+t+'</button>';
const stamp=t=>t&&Number.isFinite(Date.parse(t))?escape(new Date(t).toLocaleString()):'';
const supported=()=>window.top===window&&window.isSecureContext&&window.PublicKeyCredential&&navigator.credentials?.get;
function open(ctx){
 if(current)return current;
 if(!ctx||!['login','activate','manage'].includes(ctx.mode)||!['circle','therapy'].includes(ctx.app))return Promise.reject(Error('Invalid request'));
 if(ctx.signal?.aborted)return Promise.resolve();
 let resolve;
 const result=current=new Promise(r=>resolve=r);
 const anchor=document.activeElement;
 const host=document.createElement('div');
 const root=host.attachShadow({mode:'open'});
 root.innerHTML='<style>'+css+'</style><dialog aria-labelledby="title"><header>VeriFYD · '+(ctx.app==='circle'?'Circle':'Therapy')+btn('close','Close')+'</header><main></main></dialog>';
 const $=id=>root.getElementById(id);
 const box=root.querySelector('dialog'),main=root.querySelector('main');
 const abort=new AbortController();
 let closed=false,epoch=0,halt,tracker,timer,waiting=false,prepared,busy=false;
 function stop(){
   clearTimeout(timer);tracker?.();tracker=null;halt?.();halt=null;waiting=false;
 }
 function close(){
  if(closed)return;
  closed=true;++epoch;stop();abort.abort();WebAuthnAbortService.cancelCeremony();
  ctx.signal?.removeEventListener('abort',close);window.removeEventListener('pagehide',close);
  document.removeEventListener('visibilitychange',hide);
  if(box.open)box.close();host.remove();current=null;
  if(anchor?.isConnected)anchor.focus?.({preventScroll:true});resolve();
 }
 function hide(){if(document.hidden&&box.classList.contains('cam')&&!waiting)returnFromCamera('Camera paused. Start again when ready.')}
 document.body.appendChild(host);
 try{box.showModal()}catch(e){close();return Promise.reject(e)}
 $('close').onclick=close;box.oncancel=close;
 window.addEventListener('pagehide',close);document.addEventListener('visibilitychange',hide);
 ctx.signal?.addEventListener('abort',close,{once:true});
 function view(title,html,cam=false){
  ++epoch;stop();busy=false;main.removeAttribute('aria-busy');box.classList.toggle('cam',cam);
  main.innerHTML='<div><h2 tabindex="-1" id="title">'+title+'</h2><div role="alert" id="feedback"></div></div>'+html;
  $('title').focus({preventScroll:true});box.scrollTop=0;
 }
 function feedback(t){$('feedback').textContent=t;box.scrollTop=0}
 function pending(p){
  busy=p;main.querySelectorAll('button,input,select').forEach(el=>el.disabled=p);
  main.setAttribute('aria-busy',String(p));
 }
 async function act(message,go){
   if(busy||closed)return;
   const id=epoch;pending(true);feedback(message);
   try{await go()}catch(e){if(!closed&&epoch===id)feedback(recovery(e))}
   finally{if(!closed&&epoch===id)pending(false)}
 }
 async function post(path,body={},auth=false){
   const headers={'Content-Type':'application/json',Accept:'application/json'};
   if(auth){
    if(ctx.mode!=='manage'||!ctx.token)throw Error('invalid_session');
    headers.Authorization='Bearer '+ctx.token;
   }
   const r=await fetch(api+path,{method:'POST',headers,body:JSON.stringify(path.startsWith('access/')?{app:ctx.app,...body}:body),
      cache:'no-store',credentials:'omit',referrerPolicy:'no-referrer',redirect:'error',signal:abort.signal});
   const value=await r.json();
   if(closed)throw Error('cancelled');
   if(!r.ok)throw Object.assign(Error(value?.detail?.error||'request'),{status:r.status});
   return value;
 }
 const managePost=(path,data)=>post('access/'+path,data,true);
 function sendCode(){
   return act('Sending an email code…',async()=>{
     const a=await managePost('register/code');
     if(a.ok!==true)throw Error('request');
     view('Verify your email','<p>Enter the code sent to your account email. It expires in 10 minutes.</p><form>'+otp+submit('Verify code')+'</form>'+btn('again','Send another code'));
     $('again').onclick=sendCode;
     main.querySelector('form').onsubmit=e=>{
       e.preventDefault();const code=$('code').value.trim();$('code').value='';
       act('Checking code…',async()=>{
        const ticket=await managePost('register/options',{code});
        view('Create a passkey','<p>Confirm '+escape(ticket.options.user.name)+' on your device. This passkey will work for both Circle and Therapy.</p><p class="small">Use a personal device. Your passkey provider may sync it. Anyone who can unlock the device may be able to sign in.</p>'+btn('create','Create my passkey','main'));
        $('create').onclick=()=>act('Follow your device prompt…',async()=>{
         let response;
         try{response=await startRegistration({optionsJSON:ticket.options})}
         catch(e){if(!closed)manage(e.name==='InvalidStateError'?'This device already has a passkey for this account.':'Setup did not finish. Your existing sign-in still works.');return}
         if(closed)return;
         const ok=await managePost('register/verify',{challenge_id:ticket.challenge_id,response});
         if(!ok.registered)throw Error('request');
         inviteScan();
        });
       });
     };
     $('code').focus();
   });
 }
 // Setup reuses the same tracking threshold as sign-in. It never starts a
 // sign-in challenge or creates a second credential, even on camera errors.
 const aligning=ctx.mode==='manage';
 const scanInfo='<p>Check that the camera can follow your eyes. Look at the center of the ring until it fills.</p>'+
   '<p class="small">Images stay on this device. Your passkey confirms your identity. Email sign-in stays available.</p>';
 function inviteScan(note=''){
   view(note?'Set up Eye Gaze':'Passkey saved',
      (note?'':'<p>Your device can use this passkey to confirm it’s you in Circle or Therapy.</p>')+
      scanInfo+btn('start','Start eye scan','main')+btn('later','Maybe later'));
   if(note)feedback(note);
   $('start').onclick=()=>camera();
   $('later').onclick=close;
 }
 function aligned(){
   view('Eye scan complete','<p>Eye Gaze followed your eyes. The camera is off.</p>'+
    '<p>Next time, choose <strong>Sign in with Eye Gaze</strong>, look at the ring, then confirm with your passkey.</p>'+
    (ctx.app==='circle'?'<p class="small">To scan again, open Edit Profile and select Accessibility &amp; Assist.</p>':'')+btn('done','Done','main'));
   $('done').onclick=close;
 }
 function returnFromCamera(note=''){
   if(!aligning)return login(note);
   if(note)inviteScan(note);
   else manage();
 }
 function manage(note=''){
   view('Eye Gaze sign-in','<p>Checking your account…</p>');
   act('',async()=>{
     const info=await managePost('status');
     const registered=info.credentials.length>0;
     let html=registered
       ? '<p>You have a passkey. You can scan your eyes without creating another one.</p>'+scanInfo+btn('start','Start eye scan','main')
       : '<p>First, create a passkey so your device can confirm it’s you. Then scan your eyes to select sign-in by looking at a ring. You can still sign in by email.</p>';
     if(supported())html+=btn('setup',registered?'Add another passkey':'Set up with an email code',registered?'':'main');
     else html+='<p>Use Chrome, Safari or Edge on a device with a screen lock to create a passkey.</p>';
     info.credentials.forEach((k,i)=>{
       html+='<div class="entry"><strong>Passkey '+(i+1)+'</strong><p class="small">Created '+stamp(k.created_at)+(k.last_used_at?'<br>Last used '+stamp(k.last_used_at):'')+'</p>'+btn('remove'+i,'Remove passkey '+(i+1),'warn')+'</div>';
     });
     view('Eye Gaze sign-in',html);if(note)feedback(note);
     if($('start'))$('start').onclick=()=>camera();
     if($('setup'))$('setup').onclick=sendCode;
     info.credentials.forEach((k,i)=>$('remove'+i).onclick=()=>{
       view('Remove this passkey?','<p>The passkey created '+stamp(k.created_at)+' will stop working for both apps. Your active sessions and email sign-in will remain available.</p>'+btn('yes','Remove passkey','warn')+btn('back','Keep passkey'));
       $('back').onclick=()=>manage();
       $('yes').onclick=()=>act('Removing…',async()=>{
        const r=await managePost('revoke',{id:k.id});if(!r.revoked)throw Error('request');
        manage('Passkey removed. You may also delete it in your device’s password manager.');
       });
     });
   });
 }
 function activate(){
   view('Activate a reserved handle','<p>Keep your original username and enable sign-in for your personal VeriFYD account.</p><form><label for="email">Reservation email</label><input id="email" type="email" autocomplete="email" maxlength="254" required><label for="handle">Reserved handle</label><input id="handle" type="text" placeholder="@username" maxlength="25" autocapitalize="none" spellcheck="false" required><label class="consent"><input type="checkbox" required>I am 18 or older and I want to activate this reservation as a personal account.</label>'+submit('Send verification code')+'</form><p class="small">If you already have an active account, use your usual sign-in. Keep your reservation while you check.</p>');
   $('email').value=ctx.email||'';
   main.querySelector('form').onsubmit=e=>{
    e.preventDefault();
    const data={email:$('email').value.trim().toLowerCase(),handle:$('handle').value.trim().replace(/^@/,''),adult_attestation:true,confirm_activation:true};
    function send(){
     act('Sending a code…',async()=>{
       if(!(await post(activation+'code',data)).sent)throw Error('request');
       view('Verify your reservation','<p>Enter the code sent to '+escape(data.email)+' to activate @'+escape(data.handle)+'.</p><form>'+otp+submit('Activate my handle')+'</form>'+btn('resend','Send another code')+btn('back','Change details'));
       $('resend').onclick=send;$('back').onclick=activate;
       main.querySelector('form').onsubmit=e=>{
         e.preventDefault();const code=$('code').value.trim();$('code').value='';
         act('Verifying your reservation…',async()=>{
          const r=await post(activation+'verify',{...data,code});
          if(!r.activated||!r.sign_in_required)throw Error('request');
          view('Your handle is active','<p>'+escape(r.handle)+' is ready. Sign in with your email, then set up Eye Gaze in your account settings.</p>'+btn('signin','Continue to sign-in','main'));
          $('signin').onclick=()=>{close();ctx.onActivated?.(data.email)};
         });
       };
       $('code').focus();
     });
    }
    send();
   };
 }
 function prepare(){
   if(prepared&&Date.now()-prepared.at<140000)return;
   const p=prepared={at:Date.now()};
   p.promise=post('access/login/options').then(t=>p.ticket=t).catch(e=>p.error=e);
 }
 function byKey(gaze=false){
   if(closed||busy||document.hidden)return;
   view('Confirm on your device','<p>Use your passkey to sign in. Your camera is off.</p>');
   act('Waiting for confirmation…',async()=>{
     prepare();const p=prepared;prepared=null;
     if(!p.ticket)await p.promise;
     if(closed)return;
     if(p.error){login(recovery(p.error));return}
     let response;
     try{response=await startAuthentication({optionsJSON:p.ticket.options})}
     catch{if(!closed)login(gaze?'Tap Use passkey to continue if your browser needs a touch.':'No passkey confirmed. Try again or sign in with your email.');return}
     if(closed)return;
     let session;
     try{
       session=await post('access/login/verify',{challenge_id:p.ticket.challenge_id,response});
       if(!session.ok||!session.token||!session.identity?.identity_id||!session.identity.handle)throw Error('passkey_failed');
     }catch(e){if(!closed)login(recovery(e));return}
     if(!closed){await ctx.onSuccess(session);close()}
   });
 }
 function login(note=''){
   view('Sign in with Eye Gaze','<p>Use the camera to select sign-in, then confirm with your device. Your images stay on this device.</p>'+
    (supported()?btn('start','Start camera','main')+btn('key','Use passkey'):'<p>Open vfvid.com in Chrome, Safari or Edge on a device that supports passkeys.</p>')+
    '<p class="small">First time? Sign in by email and set up Eye Gaze in your account settings.</p>'+btn('back','Back to email sign-in'));
   if(note)feedback(note);
   if($('start')){$('start').onclick=()=>camera();$('key').onclick=()=>byKey();prepare()}
   $('back').onclick=close;
 }
 function camera(options={}){
   view(aligning?'Scan your eyes':'Eye Gaze','<div><div id="preview"><video aria-label="Camera preview" muted autoplay playsinline></video><span id="ring" hidden></span></div><p id="cue" role="status">Allow camera access if asked.</p></div><section>'+btn('go','Start Eye Gaze','main')+btn('resume','Show video')+'<select aria-label="Camera" id="lens"></select>'+btn('stop','Stop camera')+'</section>',true);
   const id=epoch,valid=()=>!closed&&epoch===id;
   const lens=$('lens'),go=$('go'),cue=$('cue'),resume=$('resume'),video=main.querySelector('video');
   lens.hidden=resume.hidden=go.hidden=true;
   waiting=true;
   $('stop').onclick=()=>returnFromCamera();
   lens.onchange=()=>{if(lens.value)camera({deviceId:lens.value})};
   go.onclick=()=>{
      if(!valid()||tracker)return;
      clearTimeout(timer);if(!aligning)prepare();go.hidden=lens.hidden=true;$('ring').hidden=false;
      cue.textContent='Loading Eye Gaze…';
      tracker=startGaze(video,(text,x)=>{
       if(!valid())return;
       if(cue.textContent!==text)cue.textContent=text;
       $('ring').style.setProperty('--p',x*360+'deg');
      },()=>{if(valid()&&!document.hidden){stop();if(aligning)aligned();else byKey(true)}},code=>{
       if(valid())returnFromCamera((code==='G03'?'Try again in better light.':'Eye tracking could not start. Use your passkey or try again.')+' · '+code);
      });
   };
   function fail(code){
     if(!valid())return;
     const tip={
       C01:'Open vfvid.com using HTTPS.',C02:'Allow camera access in the browser.',C03:'Open this page directly in your browser.',C04:'Use Chrome, Safari or Edge in a separate tab.',
       C05:/Android/i.test(navigator.userAgent)?'Allow Camera in Chrome site settings and in Android Settings under Apps, Chrome, Permissions.':'Allow camera access in your browser’s website settings and your device privacy settings.',
       C06:'Check that a camera is connected and turned on.',C07:'Close other apps using the camera and retry.',C08:'Camera disconnected.',C09:'No camera permission response. Check site settings.',C10:'Camera paused. Keep this page open.',C11:'Front camera unavailable.',C12:'Check the camera shutter and close other video apps.'
     };
     returnFromCamera((tip[code]||'Could not open your camera.')+' · '+code);
     if($('start')&&['C06','C07','C11','C12','C13'].includes(code)){
       $('start').insertAdjacentHTML('afterend',btn('alt','Try the default camera'));
       $('alt').onclick=()=>camera({fallback:true});
     }
   }
   const end=openVideo({
    video,failure:fail,
    opened(rear){if(valid()){waiting=false;video.style.transform=rear?'none':'scaleX(-1)';cue.textContent='Starting video…'}},
    waiting(){if(valid())cue.textContent='Check the camera permission prompt or site settings.'},
    playAgain(play){if(valid()){resume.hidden=false;resume.onclick=()=>{resume.hidden=true;play()}}},
    ready(){if(valid()){
      resume.hidden=true;go.hidden=false;
      if(aligning)go.textContent='Start tracking';
      cue.textContent=aligning?'Center your face, then start tracking. Look at the ring until it fills.':'When you see yourself, start Eye Gaze and look at the ring until it fills.';
      timer=setTimeout(()=>{if(valid())returnFromCamera('Camera turned off. Start again when ready.')},90000)
    }},
    devices(list,value){
     if(!valid()||list.length<2||tracker)return;
     if(!value)lens.add(new Option('Current camera',''));
     list.forEach((item,k)=>lens.add(new Option(item.label||'Camera '+(k+1),item.deviceId)));
     lens.value=value;lens.hidden=false;
    }
   },options);
   if(valid())halt=end;else end();
 }
 try{
   if(ctx.mode==='login'&&typeof ctx.onSuccess==='function')login();
   else if(ctx.mode==='activate')activate();
   else if(ctx.mode==='manage'&&ctx.token)manage();
   else close();
 }catch(e){close();return Promise.reject(e)}
 return result;
}
window.VeriFYDAccess=Object.freeze({open});
