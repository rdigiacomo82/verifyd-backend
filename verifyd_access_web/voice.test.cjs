// Isolated, deterministic DOM and recognizer simulation. Does not contact services.
const test=require('node:test'),assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
const source=fs.readFileSync(__dirname+'/voice.js','utf8');
function fixture(native=true){
 const events={}, timers=new Map(), output=[], calls=[];
 let rec, seq=0;
 const elem=()=>({style:{},dataset:{},isConnected:true,append(...a){this.children=a},setAttribute(){},remove(){this.isConnected=false}});
 const addEventListener=(n,f)=>events[n]=f;
 const document={createElement:elem,hidden:false,addEventListener,removeEventListener(){}};
 const window={addEventListener,removeEventListener(){},SpeechRecognition:class{start(){rec={result:t=>this.onresult?.({results:[{isFinal:true,0:{transcript:t}}]})}}abort(){}},
  VeriFYDVoiceNative:native?{listen(result,err,end){rec={result,err,end};return ()=>{rec=null}},speaker:on=>{output.push(on);return false}}:null};
 const devices=[{kind:'audiooutput',deviceId:'speaker',label:'Built-in Speaker'}];
 const navigator={mediaDevices:{enumerateDevices:async()=>devices}};
 vm.runInNewContext(source,{window,document,navigator,clearTimeout:id=>timers.delete(id),setTimeout(f,t){timers.set(++seq,{f,t});return seq}});
 const ctx={enabled:true,contacts:[{handle:'Alice11',display_label:'Alice Grant',identity_id:'a'}],account:'ok',call:null,placeCall:h=>{calls.push(h);return true},audio:{sinkId:'',async setSinkId(id){output.push(id);this.sinkId=id}}};
 const node=elem(),ui=window.VeriFYDVoice.mount(node,()=>ctx);
 const [button,status]=node.children[0].children;
 const run=t=>{for(const [id,item]of timers)if(item.t===t){timers.delete(id);item.f();return true}};
 return {ctx,calls,ui,events,output,document,devices,button,status,run,start:()=>button.onclick(),say:t=>rec?.result(t),get rec(){return rec}};
}
test('single contact, readback, confirmation and native speaker cleanup',async()=>{
 const f=fixture();assert.equal(f.rec,undefined);f.start();f.say('Vera, please call Alice Grant.');assert.equal(f.calls.length,0);
 assert.match(f.status.textContent,/Alice11/);assert.ok(f.run(400));let stale=f.rec;f.say('Vera confirm');stale.result('Vera confirm');
 assert.deepEqual(f.calls,['Alice11']);assert.equal(f.rec,null);assert.deepEqual(f.output,[]);
 f.ctx.call={direction:'outgoing',handle:'Alice11',callType:'audio',phase:'connected',callId:'123'};f.ui.update();await Promise.resolve();f.ui.update();f.ctx.call=null;f.ui.update();assert.deepEqual(f.output,[true,false]);
});
test('unknown, emergency, no wake phrase and duplicate names never select',()=>{
 for(const t of ['call Alice Grant','VERA please call 911','VERA call nine one one','VERA call police','VERA call Alice','VERA please call Alice Grant','VERA call Bob']){
   const f=fixture();f.ctx.contacts.push({handle:'Alice22',display_label:'Alice Grant'},{handle:'police'},{handle:'NineOneOne'});f.start();f.say(t);
   assert.equal(f.run(400),undefined);f.run(300);f.say('VERA confirm');assert.deepEqual(f.calls,[]);f.ui.dispose()
 }
});
test('after readback changes, cancellation, timeout and stale callback all fail closed',()=>{
 for(const reason of ['incoming','hidden','stop','account','removed','stale','revoke','blocked','duplicate','timeout','dispose','cancel','wrong','tools']){
  const f=fixture();f.start();f.say('Vera call Alice11');assert.ok(f.run(400));const stale=f.rec;
  if(reason==='incoming')f.ctx.call={direction:'incoming'};
  if(reason==='hidden'){f.document.hidden=true;f.events.visibilitychange()}
  if(reason==='stop')f.start();
  if(reason==='account')f.ctx.account='different';
  if(reason==='removed')f.ctx.contacts=[];
  if(reason==='stale')f.ctx.contacts[0].identity_id='other';
  if(reason==='revoke')f.ctx.enabled=false;
  if(reason==='blocked')f.ctx.contacts[0].blocked=true;
  if(reason==='duplicate')f.ctx.contacts.push({handle:'ALICE11'});
  if(reason==='timeout')assert.ok(f.run(18000));
  if(reason==='dispose')f.ui.dispose();
  if(reason==='cancel')f.say('cancel');
  if(reason==='wrong')f.say('probably');
  if(reason==='tools')f.events['verifyd:stop-listening']();
  f.ui.update();stale.result('VERA confirm');assert.deepEqual(f.calls,[],reason);assert.deepEqual(f.output,[],reason)
 }
});
test('web speaker request is scoped to confirmed outbound call and preserves private devices',async()=>{
 for(const headphones of [false,true]){
   const f=fixture(false);if(headphones)f.devices.push({kind:'audiooutput',label:'Bluetooth earbuds',deviceId:'buds'});
   f.start();f.say('VERA call Alice Grant');f.run(400);f.say('VERA confirm');assert.deepEqual(f.calls,['Alice11']);
   f.ctx.call={direction:'outgoing',handle:'Alice11',callType:'audio',phase:'connected'};f.ui.update();
   await new Promise(setImmediate);f.ctx.call=null;f.ui.update();assert.deepEqual(f.output,headphones?[]:['speaker','']);
 }
});
test('unauthorized, idle timeout, failure and existing calls never enable speech or change output',()=>{
 const f=fixture();f.ctx.enabled=false;f.ui.update();f.start();assert.equal(f.rec,undefined);
 f.ctx.enabled=true;f.start();f.rec.err('denied');assert.equal(f.rec,null);f.start();f.run(180000);assert.equal(f.rec,null);
 f.ctx.call={direction:'outgoing',phase:'connected',handle:'Alice11'};f.ui.update();f.start();assert.equal(f.rec,null);assert.deepEqual(f.calls,[]);assert.deepEqual(f.output,[])
});