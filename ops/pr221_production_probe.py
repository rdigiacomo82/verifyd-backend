"""Unauthenticated, read-only release smoke probe. No calls or real accounts."""
import json, re, urllib.request, urllib.parse, concurrent.futures
from html.parser import HTMLParser
def get(url,limit=16000000):
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"VeriFYD release validation","Cache-Control":"no-cache"}),timeout=20) as r:
        return r.status,r.read(limit).decode("utf-8",errors="replace")
for path in ["/health","/trust-voice/signaling/health"]:
    try:
        status,body=get("https://verifyd-backend.onrender.com"+path,65536)
        try:
            d=json.loads(body)
            safe={k:d[k] for k in ["ok","status","feature_version","call_resume","call_resume_lease_seconds","shared_state_enabled","shared_state_available","signaling_enabled","webrtc_enabled","session_mode"] if k in d}
            print(json.dumps({"endpoint":path,"http":status,"fields":safe}),flush=True)
        except ValueError:
            print(json.dumps({"endpoint":path,"http":status,"json":False}),flush=True)
    except Exception as e:
        print(json.dumps({"endpoint":path,"error":str(e)}),flush=True)
class Scripts(HTMLParser):
    def __init__(self): super().__init__();self.urls=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=="script" and a.get("src"):self.urls.append(a["src"])
        if tag=="link" and a.get("rel")=="modulepreload" and a.get("href"):self.urls.append(a["href"])
root="https://vfvid.com/voice"
markers=["session_bound_web_v1","resume_key","call_resume_heartbeat","call_resumed","call_peer_resumed","restartIce","iceRestart","client_message_id","voice_resume_pilot","call_resume_alive","call_resume_required"]
try:
    status,html=get(root+"?voice_resume_pilot=1&release_check=20261207T210100",2000000)
    p=Scripts();p.feed(html)
    origin=urllib.parse.urlparse(root).netloc
    def normalize(base,u):
        u=urllib.parse.urljoin(base,u)
        parsed=urllib.parse.urlparse(u)
        return u if parsed.scheme=="https" and parsed.netloc==origin and parsed.path.endswith((".js",".mjs")) else None
    queue={x for u in p.urls if (x:=normalize(root,u))}
    seen=set();found={m:[] for m in markers};failures=0
    def scan(u):
        try:
            _,body=get(u)
            refs=re.findall(r"""['"]((?:\./|\.\./|/assets/|assets/)[^'"\s]{1,200}\.(?:m?js))['"]""",body)
            return u, [m for m in markers if m in body], [x for v in refs if (x:=normalize(u,v))], False
        except Exception:return u,[],[],True
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        while queue and len(seen)<80:
            batch=sorted(queue-seen)[:min(16,80-len(seen))]
            if not batch:break
            seen.update(batch);queue.difference_update(batch)
            for u,matched,refs,failed in pool.map(scan,batch):
                failures+=int(failed)
                for m in matched:found[m].append(urllib.parse.urlparse(u).path)
                queue.update(set(refs)-seen)
    print(json.dumps({"frontend_http":status,"scripts_scanned":len(seen),"fetch_failures":failures,"remaining":len(queue-seen),"markers":found}),flush=True)
except Exception as e:print(json.dumps({"frontend_error":str(e)}),flush=True)

# Check configuration gates only. No account authentication or real call creation.
for path in ["/trust-voice/push/health","/trust-voice/android-call-pairings","/trust-voice/native-calls/tvcall_00000000000000000000000000000000"]:
    try:
        status,body=get("https://verifyd-backend.onrender.com"+path,65536)
        d=json.loads(body)
        safe={k:v for k,v in d.items() if k in {"status","enabled","configured","vapid_configured","scheduler_started","available"} and isinstance(v,(str,bool,int))}
        print(json.dumps({"delivery_gate":path,"http":status,"fields":safe}),flush=True)
    except urllib.error.HTTPError as e:
        try:
            d=json.loads(e.read(16384))
            error=d.get("detail",{})
            safe=error.get("error","") if isinstance(error,dict) else ""
        except Exception:safe=""
        print(json.dumps({"delivery_gate":path,"http":e.code,"error_code":safe}),flush=True)
    except Exception as e:
        print(json.dumps({"delivery_gate":path,"error":str(e)}),flush=True)

# Public Digital Asset Links only; fingerprints are counted, not assumed.
try:
    status,body=get("https://vfvid.com/.well-known/assetlinks.json",65536)
    entries=json.loads(body)
    circle=[x for x in entries if isinstance(x,dict) and x.get("target",{}).get("package_name")=="com.verifyd.circle"]
    valid=[x for x in circle if "delegate_permission/common.use_as_origin" in x.get("relation",[]) and x.get("target",{}).get("sha256_cert_fingerprints")]
    print(json.dumps({"circle_dal_http":status,"circle_entries":len(circle),"use_as_origin_entries":len(valid),"play_signing_match_verified":False}),flush=True)
except Exception as e:
    print(json.dumps({"circle_dal_error":type(e).__name__}),flush=True)
