// Dependency-free simulated DOM/WebAudio contract tests. No external network.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {CHOICES,preferencePath,createLocalPreview,mountDistressSoundSettings} from './distress-sound-settings.mjs';
class Element {
  constructor(tag,doc){this.tag=tag;this.ownerDocument=doc;this.children=[];this.listeners={};this.disabled=false;}
  append(...nodes){for(const n of nodes){n.parent=this;this.children.push(n);}}
  setAttribute(k,v){this[k]=v;}
  addEventListener(k,v){this.listeners[k]=v;}
  remove(){if(this.parent)this.parent.children=this.parent.children.filter(c=>c!==this);}
  async event(k){if(!this.disabled)await this.listeners[k]?.({target:this});}
  all(tag){return this.children.flatMap(c=>[...(c.tag===tag?[c]:[]),...c.all(tag)]);}
}
const doc={createElement:tag=>new Element(tag,doc)};
const fakeParam={setValueAtTime(){},linearRampToValueAtTime(){}};
function fixture(options={}){
  const state={requests:[],patterns:[],closed:0,values:{"school-a":"original","school-b":"triple_pulse"},role:options.role??true,failSave:false,wrongSave:false};
  class Audio {
    constructor(){this.currentTime=0;this.destination={};}
    resume(){return Promise.resolve();}
    createOscillator(){const rec=[];state.patterns.push(rec);return {
      frequency:{setValueAtTime(f){rec.push(f);},linearRampToValueAtTime(f){rec.push(f);}},connect(){},disconnect(){},start(){},stop(){}};}
    createGain(){return {gain:fakeParam,connect(){}};}
    close(){state.closed++;return Promise.resolve();}
  }
  const requestJson=async(path,opts)=>{
    state.requests.push({path,opts});
    const id=path.split('/').at(-2);
    if(opts.signal.aborted||!(id in state.values))throw Error('denied');
    if(opts.method==='PUT'){
      if(!state.role||state.failSave)throw Error('denied');
      if(!state.wrongSave)state.values[id]=opts.body.sound_id;
    }
    return {scope:'foreground_web_only',sound_id:state.values[id],choices:CHOICES,can_change:state.role};
  };
  const root=new Element('root',doc);
  const create=(schoolId='school-a')=>mountDistressSoundSettings(root,{schoolId,requestJson,AudioContextClass:Audio,originalPreview:options.noOriginal?undefined:()=>{state.patterns.push('original');return ()=>state.closed++;}});
  const controls=()=>({select:root.all('select')[0],preview:root.all('button')[0],stop:root.all('button')[1],save:root.all('button')[2],status:root.all('p').at(-1)});
  const change=async(id)=>{const {select}=controls();select.value=id;await select.event('change');};
  return {state,root,create,controls,change,Audio};
}
test('contract: exactly five allowlisted IDs and safe school path',()=>{
 assert.equal(CHOICES.length,5);assert.equal(new Set(CHOICES.map(c=>c.id)).size,5);
 assert.equal(preferencePath('abc'),'/trust-voice/school-safety/schools/abc/distress-sound');
 for(const id of ['',null,'../school','x?send=true','x#test','x\\school'])assert.throws(()=>preferencePath(id));
});
test('default is original and original preview delegated; no network beyond load',async()=>{
 const f=fixture(),m=f.create();await m.ready;
 assert.equal(f.controls().select.value,'original');assert.equal(f.root.all('option').length,5);
 await f.controls().preview.event('click');assert.deepEqual(f.state.patterns,['original']);
 await f.controls().stop.event('click');assert.equal(f.state.requests.length,1);assert.equal(f.state.closed,1);m.destroy();
});
test('four alternate local patterns, no preference write; bounded stop',async()=>{
 const f=fixture(),m=f.create();await m.ready;
 for(const [id,count] of [['double_pulse',2],['rising_sweep',1],['triple_pulse',3],['alternating_tone',4]]){
   f.state.patterns=[];await f.change(id);await f.controls().preview.event('click');assert.equal(f.state.patterns.length,count);
   await f.controls().stop.event('click');
 }
 assert.equal(f.state.requests.length,1);assert.equal(f.state.closed,4);m.destroy();
});
test('explicit save writes exact preference only and reload persists',async()=>{
 const f=fixture(),m=f.create();await m.ready;await f.change('rising_sweep');assert.equal(f.state.values['school-a'],'original');
 await f.controls().save.event('click');assert.deepEqual(f.state.requests[1].opts.body,{sound_id:'rising_sweep'});
 m.destroy();const reopened=f.create();await reopened.ready;assert.equal(f.controls().select.value,'rising_sweep');reopened.destroy();
});
test('nonprincipal cannot change, preview or save',async()=>{
 const f=fixture({role:false}),m=f.create();await m.ready;
 assert.ok(f.controls().select.disabled);assert.ok(f.controls().preview.disabled);assert.ok(f.controls().save.disabled);
 await f.controls().save.event('click');assert.equal(f.state.requests.length,1);m.destroy();
});
test('school change stops local sound and isolates saved selection',async()=>{
 const f=fixture(),m=f.create();await m.ready;await f.change('triple_pulse');await f.controls().preview.event('click');
 m.destroy();assert.equal(f.state.closed,1);
 const schoolB=f.create('school-b');await schoolB.ready;assert.equal(f.controls().select.value,'triple_pulse');
 assert.equal(f.state.values['school-a'],'original');schoolB.destroy();
});
test('failed save blocks repeat until reload',async()=>{
 const f=fixture(),m=f.create();await m.ready;f.state.failSave=true;await f.change('double_pulse');await f.controls().save.event('click');
 assert.ok(f.controls().save.disabled);assert.match(f.controls().status.textContent,/not verified/);assert.equal(f.state.values['school-a'],'original');
 await f.controls().save.event('click');assert.equal(f.state.requests.length,2);m.destroy();
});
test('wrong successful response does not claim saved',async()=>{
 const f=fixture(),m=f.create();await m.ready;f.state.wrongSave=true;await f.change('double_pulse');await f.controls().save.event('click');
 assert.match(f.controls().status.textContent,/not verified/);assert.ok(f.controls().save.disabled);m.destroy();
});
test('missing original preview does not substitute sound',async()=>{
 const f=fixture({noOriginal:true}),m=f.create();await m.ready;assert.ok(f.controls().preview.disabled);
 assert.deepEqual(f.state.patterns,[]);await f.change('double_pulse');assert.equal(f.controls().preview.disabled,false);m.destroy();
});
test('unauthorized school fails closed',async()=>{
 const f=fixture(),m=f.create('unknown');await m.ready;assert.ok(f.controls().save.disabled);assert.match(f.controls().status.textContent,/unavailable/);m.destroy();
});
test('unmount before slow read completes aborts without writing',async()=>{
 const root=new Element('root',doc);let resolve;
 const m=mountDistressSoundSettings(root,{schoolId:'school-a',requestJson:()=>new Promise(r=>resolve=r)});
 m.destroy();resolve({scope:'foreground_web_only',sound_id:'original',choices:CHOICES,can_change:true});await m.ready;
 assert.equal(root.children.length,0);
});
test('invalid audio ID fails; original missing fails, no fallback',async()=>{
 const preview=createLocalPreview({});await assert.rejects(()=>preview.play('dispatch'));await assert.rejects(()=>preview.play('original')); preview.stop();
});
