import test from "node:test";
import assert from "node:assert/strict";
import {createVerifiedAndroidEnrollment} from "./verifiedAndroidEnrollment.mjs";
function harness(){
 let handler,session={token:"synthetic-web-bearer",identityId:"account"},sent=[],states=[],requests=[];
 const win={location:{origin:"https://vfvid.com"},addEventListener:(n,f)=>handler=f,removeEventListener:()=>{}};
 const port={postMessage:x=>sent.push(JSON.parse(x)),close:()=>{},start:()=>{},onmessage:null};
 const data=JSON.stringify({schema:"verifyd.twa.native-bridge.v2",type:"hello",
  installation_id:"00000000-0000-4000-8000-000000000001",package_name:"com.verifyd.circle",public_key_spki_b64:"a".repeat(122)});
 const bridge=createVerifiedAndroidEnrollment({windowObject:win,getSession:()=>session,onState:s=>states.push(s),
  fetcher:async(url,options)=>{requests.push({url,options});return {ok:true,json:async()=>({schema:"verifyd.native-bridge.android.v2",intent_id:"nbi_"+"a".repeat(32),challenge:"b".repeat(43),expires_in_seconds:90})}}});
 return {bridge,port,sent,states,requests,hello:(origin="https://vfvid.com")=>handler({origin,data,ports:[port]}),change:()=>session={token:"other",identityId:"other"}};
}
test("cross-origin hello rejected",async()=>{const h=harness();h.hello("https://evil.example");assert.equal(await h.bridge.approve(),false);assert.equal(h.requests.length,0);h.bridge.dispose()});
test("user consent required, bearer stays in browser, result matched",async()=>{const h=harness();h.hello();assert.equal(h.requests.length,0);assert.equal(h.states.at(-1),"consent_required");assert.equal(await h.bridge.approve(),true);assert.equal(h.requests.length,1);assert.equal(h.sent.length,1);assert(!JSON.stringify(h.sent).includes("synthetic-web-bearer"));h.port.onmessage({data:JSON.stringify({schema:"verifyd.twa.native-bridge.v2",type:"result",request_id:"wrong",registered:true})});assert.equal(h.states.at(-1),"enrolling");h.port.onmessage({data:JSON.stringify({schema:"verifyd.twa.native-bridge.v2",type:"result",request_id:h.sent[0].request_id,registered:true})});assert.equal(h.states.at(-1),"registered");h.bridge.dispose()});
test("account switch invalidates success",async()=>{const h=harness();h.hello();await h.bridge.approve();h.change();h.port.onmessage({data:JSON.stringify({schema:"verifyd.twa.native-bridge.v2",type:"result",request_id:h.sent[0].request_id,registered:true})});assert.equal(h.states.at(-1),"not_registered");h.bridge.dispose()});
