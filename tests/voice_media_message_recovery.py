"""Two real RTP peers + actual authenticated API routers; disposable services only."""
import asyncio, json, os, subprocess, sys, tempfile, time, uuid
from urllib.parse import urlparse
import httpx
from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription, AudioStreamTrack, VideoStreamTrack
from redis.asyncio import Redis
from redis.exceptions import RedisError
from websockets.asyncio.client import connect
from tests import voice_authenticated_load as fixture
from trust_voice_messages import router as messages_router, ensure_message_schema
from database import get_db

assert os.environ.get("VOICE_LOAD_TEST_ISOLATED") == "1"
assert urlparse(os.environ["REDIS_URL"]).hostname == "127.0.0.1"
assert urlparse(os.environ["REDIS_URL"]).port == 16379
assert urlparse(os.environ["DATABASE_URL"]).path == "/voice_load_ci"
os.environ["VERIFYD_TRUST_VOICE_MESSAGES_ENABLED"]="1"
os.environ["VERIFYD_WEB_PUSH_ENABLED"]="0"
app=fixture.app
app.include_router(messages_router)

async def eventually(check, timeout=30):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        try:
            if await check(): return
        except (RedisError,httpx.HTTPError,OSError,ValueError): pass
        await asyncio.sleep(.2)
    raise AssertionError("recovery timeout")

async def main():
    fixture.N=4
    tokens=fixture.seed()
    ensure_message_schema()
    ports=[18761,18762]
    headers=[{"Authorization":"Bearer "+t} for t in tokens]
    workers=[]; sockets=[]; peers=[]; tasks=[]
    proc=None
    admin=Redis.from_url(os.environ["REDIS_URL"],socket_timeout=1,socket_connect_timeout=1)
    with tempfile.TemporaryDirectory() as directory:
        async def boot():
            nonlocal proc
            proc=subprocess.Popen(["redis-server","--bind","127.0.0.1","--port","16379","--dir",directory,"--appendonly","yes","--appendfsync","always","--save",""],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            await eventually(admin.ping)
            assert proc.poll() is None
        def stop():
            nonlocal proc
            if proc and proc.poll() is None:
                proc.terminate(); proc.wait(timeout=10)
            proc=None
        async def attach(i,node):
            ws=await connect(f"ws://127.0.0.1:{ports[node]}/trust-voice/ws",subprotocols=["verifyd-auth-v1","verifyd-session."+tokens[i]],ping_interval=None,close_timeout=2)
            sockets.append(ws)
            assert (await fixture.receive(ws,"session_ready"))["identity"]["identity_id"]=="load-id-"+str(i)
            return ws
        async def invite(a,b,target):
            await a.send(json.dumps({"type":"call_invite","target_handle":target,"call_type":"video"}))
            ring,incoming=await asyncio.gather(fixture.receive(a,"call_ringing"),fixture.receive(b,"incoming_call"))
            cid=incoming["call_id"]; assert ring["call_id"]==cid
            await b.send(json.dumps({"type":"call_answer","call_id":cid}))
            await asyncio.gather(fixture.receive(a,"call_answered"),fixture.receive(b,"call_answered"))
            return cid
        async def send_sdp(ws,cid,desc):
            await ws.send(json.dumps({"type":"webrtc_"+desc.type,"call_id":cid,"sdp":{"type":desc.type,"sdp":desc.sdp}}))
        try:
            await boot()
            async with httpx.AsyncClient(timeout=12) as http:
                async def health(node,available):
                    data=(await http.get(f"http://127.0.0.1:{ports[node]}/trust-voice/signaling/health")).json()
                    return data["shared_state_available"] is available and data["status"]==("ok" if available else "degraded")
                for n,p in enumerate(ports):
                    workers.append(subprocess.Popen([sys.executable,"-m","uvicorn","tests.voice_media_message_recovery:app","--host","127.0.0.1","--port",str(p),"--log-level","warning","--no-access-log"]))
                    await eventually(lambda n=n:health(n,True))
                a,b=await attach(0,0),await attach(1,1)
                cid=await invite(a,b,"loaduser1")
                counters=[{"audio":0,"video":0},{"audio":0,"video":0}]
                async def consume(track,counts):
                    while True:
                        await track.recv()
                        counts[track.kind]+=1
                for n in range(2):
                    pc=RTCPeerConnection(RTCConfiguration(iceServers=[]))
                    peers.append(pc)
                    @pc.on("track")
                    def on_track(track,n=n):
                        tasks.append(asyncio.create_task(consume(track,counters[n])))
                    pc.addTrack(AudioStreamTrack())
                    pc.addTrack(VideoStreamTrack())
                left,right=peers
                await left.setLocalDescription(await left.createOffer())
                await send_sdp(a,cid,left.localDescription)
                offer=await fixture.receive(b,"webrtc_offer")
                await right.setRemoteDescription(RTCSessionDescription(**offer["sdp"]))
                await right.setLocalDescription(await right.createAnswer())
                await send_sdp(b,cid,right.localDescription)
                answer=await fixture.receive(a,"webrtc_answer")
                await left.setRemoteDescription(RTCSessionDescription(**answer["sdp"]))
                async def frames_after(previous):
                    return all(counters[i][kind]>=previous[i][kind]+5 for i in range(2) for kind in ("audio","video"))
                def snapshot():return [dict(c) for c in counters]
                await eventually(lambda:frames_after([{"audio":0,"video":0}]*2))
                before=snapshot()
                # No media relay through Redis: assert real decoded frames during outage.
                stop()
                await asyncio.gather(*(eventually(lambda n=n:health(n,False)) for n in range(2)))
                outage_start=snapshot()
                await eventually(lambda:frames_after(outage_start))
                during=snapshot()
                # Durable text sent during the outage, receiver is offline (identity 3).
                base=[f"http://127.0.0.1:{p}/trust-voice" for p in ports]
                async def request(method,node,path,user,**kw):
                    return await http.request(method,base[node]+path,headers=headers[user],**kw)
                for user in (2,3):
                    response=await request("PUT",user%2,"/message-settings",user,json={"message_privacy":"anyone"})
                    response.raise_for_status()
                response=await request("POST",0,"/conversations/direct",2,json={"target_handle":"loaduser3"})
                response.raise_for_status()
                conversation=response.json()["conversation"]["conversation_id"]
                path="/conversations/"+conversation+"/messages"
                key=str(uuid.uuid4())
                payload={"body":"synthetic outage message","client_message_id":key}
                first=await request("POST",0,path,2,json=payload)
                first.raise_for_status()
                mid=first.json()["message"]["message_id"]
                await boot()
                await asyncio.gather(*(eventually(lambda n=n:health(n,True)) for n in range(2)))
                async def subscribed():return (await admin.pubsub_numsub("verifyd:trust-voice:events:v1"))[0][1]>=2
                await eventually(subscribed)
                await eventually(lambda:frames_after(during))
                after=snapshot()
                # The lost realtime hint is recovered via authoritative history.
                history=await request("GET",1,path,3)
                history.raise_for_status()
                assert [m["message_id"] for m in history.json()["messages"]]==[mid]
                retries=await asyncio.gather(*(request("POST",n%2,path,2,json=payload) for n in range(6)))
                assert all(r.status_code==200 and r.json()["replayed"] and r.json()["message"]["message_id"]==mid for r in retries)
                conflict=await request("POST",1,path,2,json={**payload,"body":"different"})
                assert conflict.status_code==409
                denied=await request("GET",0,path,0)
                assert denied.status_code in (403,404)
                history=await request("GET",1,path,3)
                assert len(history.json()["messages"])==1
                # No false local-only relay errors left queued; call end must arrive.
                await a.send(json.dumps({"type":"call_end","call_id":cid}))
                await asyncio.gather(fixture.receive(a,"call_ended"),fixture.receive(b,"call_ended"))
                print(json.dumps({"real_rtp_audio_video_both_directions":True,"frames_before":before,"frames_during_outage":during,"frames_after_recovery":after,"outage_message_recovered_from_http":True,"idempotent_retries":6,"duplicate_rows":0,"conflicting_retry_rejected":True,"nonmember_denied":True,"native_devices_tested":False}),flush=True)
        finally:
            for t in tasks:t.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            await asyncio.gather(*(pc.close() for pc in peers),return_exceptions=True)
            await asyncio.gather(*(ws.close() for ws in sockets),return_exceptions=True)
            for w in workers:w.terminate()
            for w in workers:
                try:w.wait(timeout=10)
                except subprocess.TimeoutExpired:w.kill();w.wait()
            await admin.aclose()
            stop()
if __name__=="__main__":asyncio.run(asyncio.wait_for(main(),timeout=180))
