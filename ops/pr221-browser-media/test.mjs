import { chromium } from 'playwright';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
const source=readFileSync(new URL('./controller.mjs',import.meta.url),'utf8').replace('export function','function');
const server=createServer((req,res)=>{res.setHeader('Content-Type','text/html');res.end('<html><body>isolated synthetic test</body></html>')});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
let browser;
try {
 browser=await chromium.launch({headless:true,args:['--no-sandbox','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream']});
 const page=await browser.newPage({permissions:['microphone','camera']});
 await page.goto('http://127.0.0.1:'+server.address().port);
 await page.addScriptTag({content:source+'\nwindow.makeResume=createTrustVoiceCallResume;'});
 const result=await page.evaluate(async()=>{
  const A=new RTCPeerConnection(),B=new RTCPeerConnection();
  const stream=await navigator.mediaDevices.getUserMedia({audio:true,video:true}),stream2=stream.clone();
  for(const t of stream.getTracks())A.addTrack(t,stream);
  for(const t of stream2.getTracks())B.addTrack(t,stream2);
  const qa=[],qb=[];
  A.onicecandidate=e=>{if(e.candidate){if(B.remoteDescription)B.addIceCandidate(e.candidate).catch(()=>{});else qb.push(e.candidate)}};
  B.onicecandidate=e=>{if(e.candidate){if(A.remoteDescription)A.addIceCandidate(e.candidate).catch(()=>{});else qa.push(e.candidate)}};
  const negotiate=async restart=>{await A.setLocalDescription(await A.createOffer(restart?{iceRestart:true}:{}));await B.setRemoteDescription(A.localDescription);for(const c of qb.splice(0))await B.addIceCandidate(c).catch(()=>{});await B.setLocalDescription(await B.createAnswer());await A.setRemoteDescription(B.localDescription);for(const c of qa.splice(0))await A.addIceCandidate(c).catch(()=>{})};
  const assert=(b,m)=>{if(!b)throw Error(m)},sleep=ms=>new Promise(r=>setTimeout(r,ms));
  const stats=async pc=>{let s={audio:0,video:0};for(const v of (await pc.getStats()).values())if(v.type==='inbound-rtp'&&!v.isRemote&&v.kind in s)s[v.kind]+=v.packetsReceived||0;return s};
  const waitMedia=async(prevA={audio:0,video:0},prevB={audio:0,video:0})=>{for(let i=0;i<100;i++){let a=await stats(A),b=await stats(B);if(a.audio>prevA.audio&&a.video>prevA.video&&b.audio>prevB.audio&&b.video>prevB.video&&A.connectionState==='connected'&&B.connectionState==='connected')return {a,b};await sleep(100)}throw Error('media timeout '+JSON.stringify({a:await stats(A),b:await stats(B),states:[A.connectionState,B.connectionState]}))};
  let current={callId:'synthetic-call'},out=[],waiting=0,restored=0,ended=0;
  const c=window.makeResume({send:m=>{out.push(m);return true},currentCall:()=>current,eligible:()=>true,onWaiting:()=>waiting++,onRestored:()=>restored++,onEnded:()=>ended++});
  try {
   c.message({type:'session_ready',call_resume:'session_bound_web_v1'});c.outgoing({type:'call_invite',call_type:'video'});
   const key=out[0].resume_key;assert(/^[0-9a-f]{64}$/.test(key),'key');
   c.message({type:'call_ringing',call_id:current.callId});c.message({type:'call_answered',call_id:current.callId,resume_enabled:true});
   await negotiate(false);const initial=await waitMedia();const ufrag=A.localDescription.sdp.match(/a=ice-ufrag:(.*)/)[1];
   assert(c.lose(),'preserve');assert(!c.canMedia(),'gate');assert(!c.outgoing({type:'webrtc_offer',call_id:current.callId}),'premature SDP');
   c.message({type:'session_ready',call_resume:'session_bound_web_v1'});assert(out.some(m=>m.type==='call_resume'&&m.resume_key===key),'same proof');
   c.message({type:'call_resumed',call_id:current.callId,peer_connected:true});assert(c.canMedia()&&restored===1&&waiting===1,'resume');
   await negotiate(true);assert(ufrag!==A.localDescription.sdp.match(/a=ice-ufrag:(.*)/)[1],'ICE credentials not renewed');
   const after=await waitMedia(initial.a,initial.b);assert(ended===0,'unexpected end');
   return {browser:'Chromium',bidirectional_audio_video:true,initial,after,ice_credentials_changed:true,signaling:'simulated recovery acknowledgement',same_call:true,physical_network_interruption:false,full_frontend:false};
  } finally {c.reset();A.close();B.close();for(const t of [...stream.getTracks(),...stream2.getTracks()])t.stop()}
 });
 console.log(JSON.stringify(result));
} finally {await browser?.close();await new Promise(r=>server.close(r))}
