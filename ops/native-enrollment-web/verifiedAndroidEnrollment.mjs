// Hostinger candidate only. Import early in the /voice application; do not enable before DAL and native build validation.
const ORIGIN="https://vfvid.com";
const API="https://verifyd-backend.onrender.com/trust-voice/native-bridge/android/intents";
const SCHEMA="verifyd.twa.native-bridge.v2";
const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
function parse(value) {
  if (typeof value!=="string" || value.length>2048) return null;
  try { const x=JSON.parse(value);return x&&typeof x==="object"&&!Array.isArray(x)?x:null; } catch {return null;}
}
export function createVerifiedAndroidEnrollment({windowObject=window,fetcher=fetch,getSession,onState=()=>{}}) {
  let port=null,hello=null,pending=null,disposed=false,revision=0;
  function clear() {
    revision++;
    if (pending?.timer) clearTimeout(pending.timer);
    pending?.abort?.abort();
    pending=null;hello=null;
    if(port){port.onmessage=null;port.close();port=null;}
  }
  const state=(phase)=>{ if(!disposed)onState(phase); };
  function receive(event) {
    if(disposed||windowObject.location.origin!==ORIGIN||event.origin!==ORIGIN||
       !event.ports||event.ports.length!==1||port) return;
    const msg=parse(event.data);
    if(!msg||msg.schema!==SCHEMA||msg.type!=="hello"||msg.package_name!=="com.verifyd.circle"||
       !uuid.test(msg.installation_id||"")||!/^[A-Za-z0-9_-]{100,200}$/.test(msg.public_key_spki_b64||"")) return;
    port=event.ports[0];hello={installation_id:msg.installation_id,
      package_name:msg.package_name,public_key_spki_b64:msg.public_key_spki_b64,opted_in:true};
    port.onmessage=(e)=>{
      const value=parse(e.data);
      if(!pending||!value||value.schema!==SCHEMA||value.type!=="result"||value.request_id!==pending.id)return;
      const current=getSession();
      const ok=value.registered===true&&current?.token===pending.token&&current?.identityId===pending.identityId;
      clear();state(ok?"registered":"not_registered");
    };
    port.start?.();state("consent_required");
  }
  if(windowObject.location.origin===ORIGIN)windowObject.addEventListener("message",receive);
  return {
    // Call only from explicit "Enable calls on this phone" user action after sign-in.
    async approve() {
      if(disposed||!port||!hello||pending) return false;
      const current=getSession();
      if(!current?.token||!current?.identityId) {state("sign_in_required");return false;}
      const expected=revision;
      const abort=new AbortController();
      const random=new Uint8Array(16);crypto.getRandomValues(random);
      const id="req_"+Array.from(random,b=>b.toString(16).padStart(2,"0")).join("");
      pending={id,token:current.token,identityId:current.identityId,abort,timer:setTimeout(()=>{
        if(revision===expected){clear();state("expired");}
      },90_000)};
      state("enrolling");
      try {
        const r=await fetcher(API,{method:"POST",credentials:"omit",redirect:"error",
          headers:{"Content-Type":"application/json","Authorization":"Bearer "+current.token},
          cache:"no-store",body:JSON.stringify(hello),signal:abort.signal});
        if(!r.ok)throw Error("unavailable");
        const data=await r.json();
        const active=getSession();
        if(disposed||revision!==expected||!pending||active?.token!==current.token||active?.identityId!==current.identityId||
          data.schema!=="verifyd.native-bridge.android.v2"||!/^nbi_[A-Za-z0-9_-]{32}$/.test(data.intent_id||"")||
          !/^[A-Za-z0-9_-]{43}$/.test(data.challenge||"")||data.expires_in_seconds!==90)throw Error("invalid");
        // The bearer token and account identifier never cross the native message port.
        port.postMessage(JSON.stringify({schema:SCHEMA,type:"redeem",request_id:id,
          intent_id:data.intent_id,challenge:data.challenge}));
        return true;
      } catch {
        if(revision===expected){clear();state("not_registered");}
        return false;
      }
    },
    accountChanged(){clear();state("not_registered");},
    dispose(){disposed=true;clear();windowObject.removeEventListener("message",receive);}
  };
}
