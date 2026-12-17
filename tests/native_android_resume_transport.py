"""Two-node real authenticated mixed browser/native Android signaling; no physical media."""
import asyncio,json,os,secrets,subprocess,sys,time
from urllib.parse import urlparse
from cryptography.fernet import Fernet
import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed
from tests import voice_authenticated_load as fixture
from database import get_db
from trust_voice_android_calls import router,ensure_schema,_write_device,AndroidDeviceRegistration,_digest
from trust_voice_signaling import _now_iso
assert os.environ["VOICE_LOAD_TEST_ISOLATED"]=="1"
assert urlparse(os.environ["REDIS_URL"]).hostname=="127.0.0.1"
os.environ.update(VERIFYD_TRUST_VOICE_CALL_RESUME_ENABLED="1",VERIFYD_NATIVE_CALL_RESUME_ENABLED="1",
    VERIFYD_ANDROID_CALLS_ENABLED="1",VERIFYD_ANDROID_CALLS_ALL_OPTED_IN_ENABLED="1",
    VERIFYD_ANDROID_NATIVE_AUDIO_ENABLED="1",VERIFYD_ANDROID_NATIVE_VIDEO_ENABLED="1",
    VERIFYD_ANDROID_THERAPY_CALLS_ENABLED="1",VERIFYD_ANDROID_FIREBASE_PROJECT_ID="isolated-ci-only",
    GOOGLE_APPLICATION_CREDENTIALS="/nonexistent/disposable-ci-firebase-credentials.json")
os.environ.setdefault("VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY",Fernet.generate_key().decode())
app=fixture.app
app.include_router(router)
PORTS=[18761,18762]
async def check_therapy_transport(tokens):
    """Two different workers, standard web caller and native callee, synthetic accounts only."""
    base = f"http://127.0.0.1:{PORTS[0]}/trust-voice"
    installation = "00000000-0000-4000-8000-000000000099"
    body = {"installation_id":installation, "package_name":"com.verifyd.therapy",
            "opted_in":True, "fcm_token":"syntheticFCM"*12}
    def auth(token):
        return {"Authorization":"Bearer "+token}
    def web(i, node):
        return connect(f"ws://127.0.0.1:{PORTS[node]}/trust-voice/ws?app_scope=therapy",
                       subprotocols=["verifyd-auth-v1","verifyd-session."+tokens[i]], ping_interval=None)
    async def send(ws, kind, **fields):
        await ws.send(json.dumps({"type":kind, **fields}))
    async with httpx.AsyncClient(timeout=5) as http:
        r = await http.post(base+"/therapy/android-call-devices/register", headers=auth(tokens[1]), json=body)
        r.raise_for_status()
        assert r.json()["identity_id"] == "load-id-1"
        device = r.json()["device_token"]
        async with web(2, 0) as caller, web(1, 1) as foreground:
            await fixture.receive(caller,"session_ready")
            await fixture.receive(foreground,"session_ready")
            await send(caller,"call_invite",target_handle="loaduser1",app_scope="therapy",call_type="video")
            ring, incoming = await asyncio.gather(fixture.receive(caller,"call_ringing"), fixture.receive(foreground,"incoming_call"))
            cid = ring["call_id"]
            assert incoming["call_id"] == cid
            def media(node):
                return connect(f"ws://127.0.0.1:{PORTS[node]}/trust-voice/android-calls/{cid}/media",
                               additional_headers=auth(device), ping_interval=None)
            async with media(1) as native, media(0) as duplicate:
                await send(native,"call_answer")
                await asyncio.gather(fixture.receive(native,"call_answered"),fixture.receive(caller,"call_answered"))
                assert (await fixture.receive(foreground,"call_ended"))["reason"] == "answered_on_another_device"
                await send(duplicate,"call_answer")
                try:
                    await asyncio.wait_for(duplicate.recv(),5)
                    raise AssertionError("duplicate native claim took ownership")
                except ConnectionClosed:
                    pass
                await foreground.close()
                await send(caller,"webrtc_offer",call_id=cid,sdp={"type":"offer","sdp":"v=0 synthetic"})
                await fixture.receive(native,"webrtc_offer")
                await send(native,"webrtc_answer",sdp={"type":"answer","sdp":"v=0 synthetic"})
                await fixture.receive(caller,"webrtc_answer")
                await send(caller,"webrtc_ice",call_id=cid,candidate={"candidate":"candidate:synthetic"})
                await fixture.receive(native,"webrtc_ice")
                await send(native,"call_end")
                await fixture.receive(caller,"call_ended")
        # Revocation immediately fences reads. Possession of this exact former device token can
        # still unlink, and a different signed-in account can enroll this same handset.
        with get_db() as conn:
            conn.cursor().execute("UPDATE verifyd_voice_sessions SET revoked_at=%s WHERE session_id=%s",
                                  (_now_iso(),"load-session-1"))
        assert (await http.get(base+"/android-call-devices/current/readiness",headers=auth(device))).status_code == 401
        assert (await http.delete(base+"/android-call-devices/current",headers=auth(device))).status_code == 200
        new = await http.post(base+"/therapy/android-call-devices/register",headers=auth(tokens[0]),json=body)
        new.raise_for_status()
        assert new.json()["identity_id"] == "load-id-0" and new.json()["device_token"] != device


async def main():
    fixture.N=3
    tokens=fixture.seed()
    ensure_schema()
    control="ac_"+secrets.token_urlsafe(32)
    other="ac_"+secrets.token_urlsafe(32)
    with get_db() as conn:
        cur=conn.cursor()
        for i,token in enumerate([control,other]):
            _write_device(cur,AndroidDeviceRegistration(installation_id=f"00000000-0000-4000-8000-00000000000{i+1}",
                package_name="com.verifyd.circle",fcm_token=chr(97+i)*120,opted_in=True),
                "load-id-1","load-session-1",_digest(token))
    processes=[];sockets=[]
    async def web(i,node):
        ws=await connect(f"ws://127.0.0.1:{PORTS[node]}/trust-voice/ws",
            subprotocols=["verifyd-auth-v1","verifyd-session."+tokens[i]],ping_interval=None)
        sockets.append(ws); await fixture.receive(ws,"session_ready");return ws
    async def native(cid,node,token):
        ws=await connect(f"ws://127.0.0.1:{PORTS[node]}/trust-voice/android-calls/{cid}/resume-media",
            additional_headers={"Authorization":"Bearer "+token},ping_interval=None)
        sockets.append(ws);return ws
    async def send(ws,kind,**fields): await ws.send(json.dumps({"type":kind,**fields}))
    async def closed(ws):
        try: await asyncio.wait_for(ws.recv(),5);raise AssertionError("expected rejection")
        except ConnectionClosed: pass
    try:
        async with httpx.AsyncClient(timeout=3) as http:
            for port in PORTS:
                processes.append(subprocess.Popen([sys.executable,"-m","uvicorn","tests.native_android_resume_transport:app","--host","127.0.0.1","--port",str(port),"--log-level","warning","--no-access-log"]))
                for _ in range(100):
                    try:
                        if (await http.get(f"http://127.0.0.1:{port}/trust-voice/signaling/health")).json().get("shared_state_available"): break
                    except (httpx.HTTPError,ValueError):pass
                    await asyncio.sleep(.2)
                else: raise AssertionError("node not ready")
        a,b=await web(0,0),await web(1,1)
        ka,kb=secrets.token_hex(32),secrets.token_hex(32)
        await send(a,"call_invite",target_handle="loaduser1",call_type="video",resume_key=ka)
        ring,incoming=await asyncio.gather(fixture.receive(a,"call_ringing"),fixture.receive(b,"incoming_call"))
        cid=incoming["call_id"];assert ring["call_id"]==cid
        n=await native(cid,1,control)
        await send(n,"call_answer",resume_key=kb)
        x,y,z=await asyncio.gather(fixture.receive(a,"call_answered"),fixture.receive(n,"call_answered"),fixture.receive(b,"call_ended"))
        assert x["resume_enabled"] and y["resume_enabled"] and z["reason"]=="answered_on_another_device"
        await send(a,"webrtc_offer",call_id=cid,sdp={"type":"offer","sdp":"v=0 synthetic"})
        await fixture.receive(n,"webrtc_offer")
        await send(n,"webrtc_answer",sdp={"type":"answer","sdp":"v=0 synthetic"})
        await fixture.receive(a,"webrtc_answer")
        wrong=await native(cid,0,other);await send(wrong,"call_resume",resume_key=kb);await closed(wrong)
        # Same account browser session cannot take native leg.
        await send(b,"call_resume",call_id=cid,resume_key=kb)
        assert (await fixture.receive(b,"error"))["error"]=="call_resume_rejected"
        await send(n,"call_resume_heartbeat");await fixture.receive(n,"call_resume_alive")
        n2=await native(cid,0,control);await send(n2,"call_resume",resume_key=kb)
        await fixture.receive(n2,"call_resumed");await fixture.receive(a,"call_peer_resumed")
        await send(n,"call_end");await closed(n)
        await send(n2,"call_resume_heartbeat");await fixture.receive(n2,"call_resume_alive")
        await send(a,"webrtc_offer",call_id=cid,sdp={"type":"offer","sdp":"v=0 restart"})
        await fixture.receive(n2,"webrtc_offer")
        await send(n2,"webrtc_answer",sdp={"type":"answer","sdp":"v=0 restart"})
        await fixture.receive(a,"webrtc_answer")
        await n2.close();await asyncio.sleep(.3)
        n3=await native(cid,1,control);await send(n3,"call_resume",resume_key=kb)
        await fixture.receive(n3,"call_resumed");await fixture.receive(a,"call_peer_resumed")
        await send(n3,"call_end")
        await asyncio.gather(fixture.receive(a,"call_ended"),fixture.receive(n3,"call_ended"))
        with get_db() as conn:
            cur=conn.cursor();cur.execute("SELECT status FROM verifyd_voice_calls WHERE call_id=%s",(cid,))
            assert cur.fetchone()["status"]=="ended"
        await check_therapy_transport(tokens)
        print(json.dumps({"therapy_web_native_cross_node":True,"therapy_revoked_account_switch":True,"mixed_android_web_cross_node":True,"wrong_device_denied":True,"web_native_takeover_denied":True,"stale_socket_end_denied":True,"same_call_sdp_relay":True,"durable_terminal":True,"physical_media_tested":False}),flush=True)
    finally:
        await asyncio.gather(*(w.close() for w in sockets),return_exceptions=True)
        for p in processes:p.terminate()
        for p in processes:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()
if __name__=="__main__":asyncio.run(asyncio.wait_for(main(),timeout=90))
