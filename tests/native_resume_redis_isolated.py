"""Disposable loopback Redis test of the draft native ownership adapter.
No real accounts, live service, push, or media. No production route is wired.
"""
import asyncio
import os
import time
import uuid
from urllib.parse import urlparse
from trust_voice_shared_state import VoiceSharedState
from trust_voice_native_resume import bind, atomic_transition

async def main():
    url=os.environ["NATIVE_RESUME_TEST_REDIS_URL"]
    assert urlparse(url).hostname == "127.0.0.1"
    async def event(identity,payload): pass
    a,b=VoiceSharedState(url,event),VoiceSharedState(url,event)
    cid="synthetic-"+uuid.uuid4().hex
    ctx=dict(identity_id="synthetic-a",session_id="session-a",device_binding="device-a",
             transport="android_native",connection_id="old")
    peer=dict(identity_id="synthetic-b",session_id="session-b",device_binding="device-b",
              transport="ios_native",connection_id="peer")
    key="ab"*32
    async def yes(record): return True
    async def no(record): return False
    try:
        await a.put_call(dict(call_id=cid,caller_id=ctx["identity_id"],callee_id=peer["identity_id"],
             state="answered",created_at=time.time(),native_resume_legs=[bind(ctx,key,time.time()),bind(peer,"cd"*32,time.time())]))
        bad=ctx | {"device_binding":"other"}
        assert await atomic_transition(a,cid,bad,"resume",yes,key) is None
        assert await atomic_transition(a,cid,ctx,"resume",no,key) is None
        assert await atomic_transition(a,cid,ctx,"resume",yes,"ef"*32) is None
        new=ctx | {"connection_id":"new"}
        assert await atomic_transition(b,cid,new,"resume",yes,key)
        assert await atomic_transition(a,cid,ctx,"disconnect",yes) is None
        assert await atomic_transition(a,cid,ctx,"heartbeat",yes) is None
        assert await atomic_transition(b,cid,new,"heartbeat",yes)
        assert (await a.get_call(cid))["native_resume_legs"][0]["connection_id"]=="new"
        assert await atomic_transition(a,cid,new,"disconnect",yes)
        assert (await b.get_call(cid))["native_resume_legs"][0]["connection_id"]==""
        # Competing same-device resume and stale close must leave the new socket owner.
        third=ctx | {"connection_id":"third"}
        outcomes=await asyncio.gather(atomic_transition(a,cid,third,"resume",yes,key),
                                     atomic_transition(b,cid,new,"disconnect",yes))
        assert outcomes[0] and outcomes[1] is None
        assert (await b.get_call(cid))["native_resume_legs"][0]["connection_id"]=="third"
        async def end_during_auth(record):
            await b.update_call(cid,expected_state="answered",changes={"state":"ended"},remove=True)
            return True
        assert await atomic_transition(a,cid,third,"heartbeat",end_during_auth) is None
        assert await b.get_call(cid) is None
        print("Native recovery Redis ownership: wrong device/proof denied; revoked auth denied; cross-client fence; stale disconnect denied; terminal race denied; PASS")
    finally:
        await a.close()
        await b.close()

if __name__=="__main__":
    asyncio.run(main())
