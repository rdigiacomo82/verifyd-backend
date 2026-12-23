/* A user action opens video only. No model, permission query, overlay or network
   call precedes getUserMedia. Only a second action starts gaze selection. */
export function openVideo(ui,{deviceId='',fallback=false}={}){
 const video=ui.video;
 let stream=null,stopped=false,limit,slow,waitForPlay,watch,last=-1,started=false,mutedSince=null;
 const release=s=>s?.getTracks().forEach(t=>t.stop());
 function stop(){
  if(stopped)return;
  stopped=true;clearTimeout(limit);clearTimeout(slow);clearTimeout(waitForPlay);clearInterval(watch);
  release(stream);video.pause();video.srcObject=null;
 }
 function fail(code){if(stopped)return;stop();ui.failure(code)}
 function tryPlaying(){
  if(stopped)return;
  clearTimeout(waitForPlay);
  waitForPlay=setTimeout(()=>{if(!started&&!stopped)ui.playAgain(tryPlaying)},3500);
  try{Promise.resolve(video.play()).catch(()=>{if(!stopped&&!started)ui.playAgain(tryPlaying)})}catch{ui.playAgain(tryPlaying)}
 }
 async function cameras(track){
  try{
   const list=(await navigator.mediaDevices.enumerateDevices()).filter(x=>x.kind==='videoinput'&&x.deviceId);
   if(!stopped)ui.devices(list,track.getSettings?.().deviceId||deviceId)
  }catch{/* enumeration is optional */}
 }
 async function begin(){
  if(!window.isSecureContext)return fail('C01');
  const policy=document.permissionsPolicy||document.featurePolicy;
  if(policy?.allowsFeature?.('camera')===false)return fail(window.top===window?'C02':'C03');
  const media=navigator.mediaDevices;
  if(!media?.getUserMedia)return fail('C04');
  const constraints=deviceId?{deviceId:{exact:deviceId}}:fallback?true:{facingMode:{ideal:'user'}};
  try{
   const pending=media.getUserMedia({video:constraints,audio:false});
   slow=setTimeout(()=>{if(!stopped)ui.waiting()},5500);
   limit=setTimeout(()=>fail('C09'),60000);
   try{stream=await pending}
   catch(e){
    if(stopped)return;
    if(!['OverconstrainedError','TypeError'].includes(e.name)||deviceId||fallback)throw e;
    stream=await media.getUserMedia({video:true,audio:false});
   }
   clearTimeout(slow);clearTimeout(limit);
   if(stopped){release(stream);return}
   if(document.hidden){fail('C10');return}
   let track=stream.getVideoTracks()[0];
   if(!track||track.readyState==='ended')return fail('C06');
   // Some phones ignore ideal front-facing. Release the wrong lens before
   // explicitly requesting the front, then offer the default camera on request.
   if(!deviceId&&!fallback&&track.getSettings?.().facingMode==='environment'){
    release(stream);stream=null;
    limit=setTimeout(()=>fail('C09'),30000);
    try{stream=await media.getUserMedia({video:{facingMode:{exact:'user'}},audio:false})}
    catch(e){if(e.name==='NotAllowedError')throw e;return fail('C11')}
    clearTimeout(limit);
    if(stopped){release(stream);return}
    track=stream.getVideoTracks()[0];
    if(!track||track.getSettings?.().facingMode==='environment')return fail('C11');
   }
   if(document.hidden)return fail('C10');
   track.addEventListener('ended',()=>fail('C08'),{once:true});
   video.muted=true;video.defaultMuted=true;video.autoplay=true;video.playsInline=true;
   video.setAttribute('playsinline','');video.setAttribute('webkit-playsinline','');
   video.srcObject=stream;
   ui.opened(track.getSettings?.().facingMode==='environment');
   limit=setTimeout(()=>fail('C12'),24000);
   watch=setInterval(()=>{
    if(stopped)return;
    const now=performance.now();
    if(!track.muted&&video.readyState>=2&&video.videoWidth>0&&!video.paused&&video.currentTime!==last){
     last=video.currentTime;mutedSince=null;
     if(!started){started=true;clearTimeout(limit);clearTimeout(waitForPlay);ui.ready()}
    }else if(started){
     if(mutedSince===null)mutedSince=now;
     if(now-mutedSince>5500)fail('C12')
    }
   },160);
   tryPlaying();cameras(track);
  }catch(e){
   const codes={NotAllowedError:window.top===window?'C05':'C03',SecurityError:'C02',NotReadableError:'C07',TrackStartError:'C07',AbortError:'C07',NotFoundError:'C06',OverconstrainedError:'C11',DevicesNotFoundError:'C06',PermissionDeniedError:'C05',InvalidStateError:'C10'};
   fail(codes[e.name]||'C13')
  }
 }
 begin().catch(()=>fail('C13'));return stop;
}
