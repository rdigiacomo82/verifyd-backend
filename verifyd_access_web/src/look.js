import {sampleLandmarks} from './gaze-core.js';
import {FaceLandmarker,FilesetResolver} from '@mediapipe/tasks-vision';
// One consented center-dwell per use. These measurements never verify an identity.
export function gate(){
 let start=null,last=null,count=0;
 return function update(x,now){
  let cue;
  if(!x||!Number.isFinite(x.x)||!Number.isFinite(x.y))cue='Center your face in the camera';
  else if(x.blink)cue='Look at the circle';
  else if(Math.abs(x.x-.5)>.105||Math.abs(x.y-.5)>.235)cue='Look back at the center';
  if(cue||last===null||now-last>400){start=null;count=0}
  last=now;
  if(cue)return [cue,0,false];
  if(start===null)start=now;
  const fraction=Math.min(1,(now-start)/1850,++count/10);
  return ['Keep looking here',fraction,fraction===1];
 }
}

// These are the same bytes as the device-tested, pinned MediaPipe package.
// No video frame, account identifier, credential or referrer leaves the device
// with an asset request. Only execute the loader after verifying its digest.
const release='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm/';
const model='https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const hashes={
 'model':'64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff',
 'vision_wasm_internal.js':'e7fd9858e8e8f221d9b96eddc11f8e077f263e0b7bbd79d3cbe882b134274f8c',
 'vision_wasm_internal.wasm':'6a5c64584c2ab61c763b6e204afbdbc7ce1caf7f5216187322bca8df94f646bc',
 'vision_wasm_nosimd_internal.js':'438d1fe8ff7f4d946025bc211c291543c037d8a3785ed4eee60f1f521b236296',
 'vision_wasm_nosimd_internal.wasm':'8a3092d34c79d3f57e6ba8592105e8a90f6b07c27891ffecd14cca428bfd3e31'
};
async function read(name){
 const r=await fetch(name==='model'?model:release+name,{credentials:'omit',referrerPolicy:'no-referrer',cache:'force-cache',redirect:'error'});
 if(!r.ok)throw Error('assets');
 const a=new Uint8Array(await r.arrayBuffer());
 const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',a)),b=>b.toString(16).padStart(2,'0')).join('');
 if(hash!==hashes[name])throw Error('integrity');
 return a;
}
export async function loadTracker(){
 const base=await FilesetResolver.isSimdSupported()?'vision_wasm_internal':'vision_wasm_nosimd_internal';
 const [js,bin,modelAssetBuffer]=await Promise.all([read(base+'.js'),read(base+'.wasm'),read('model')]);
 const wasmLoaderPath=URL.createObjectURL(new Blob([js],{type:'text/javascript'}));
 const wasmBinaryPath=URL.createObjectURL(new Blob([bin],{type:'application/wasm'}));
 try{
   return await FaceLandmarker.createFromOptions({wasmLoaderPath,wasmBinaryPath},{
    baseOptions:{modelAssetBuffer,delegate:'CPU'},runningMode:'VIDEO',numFaces:2,
    outputFaceBlendshapes:true,minFaceDetectionConfidence:.6,minTrackingConfidence:.6
   });
 }finally{URL.revokeObjectURL(wasmLoaderPath);URL.revokeObjectURL(wasmBinaryPath)}
}
// The caller owns the stream. Tracking can fail or be retried independently.
export function startGaze(video,progress,done,error,makeTracker=loadTracker){
 let stopped=false,model=null,tick,deadline,last=-1;
 const update=gate();
 function stop(){
  if(stopped)return;
  stopped=true;clearTimeout(deadline);clearTimeout(tick);
  try{model?.close()}catch{}
 }
 function fail(reason){if(!stopped){stop();error(reason)}}
 function loop(){
  if(stopped)return;
  if(document.hidden){fail('C10');return}
  try{
   if(video.readyState>=2&&last!==video.currentTime&&video.videoWidth>0&&!video.paused){
    last=video.currentTime;
    const t=performance.now();
    const result=model.detectForVideo(video,t);
    const one=result.faceLandmarks?.length===1;
    const eyes=one?sampleLandmarks(result.faceLandmarks[0],result.faceBlendshapes?.[0]?.categories||[]):null;
    let [label,amount,hit]=update(eyes,t);
    if(result.faceLandmarks?.length>1)label='One person at a time, please';
    progress(label,amount);
    if(hit){stop();done();return}
   }
   tick=setTimeout(loop,65);
  }catch{fail('G02')}
 }
 deadline=setTimeout(()=>fail('G01'),90000);
 Promise.resolve().then(makeTracker).then(result=>{
  if(stopped){result.close();return}
  model=result;clearTimeout(deadline);
  deadline=setTimeout(()=>fail('G03'),45000);loop();
 }).catch(()=>fail('G01'));
 return stop
}
