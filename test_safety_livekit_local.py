"""Real isolated LiveKit server permission and room deletion checks."""
import asyncio
import os
import sys
import types
import unittest
import uuid
from datetime import timedelta
from unittest.mock import patch
from livekit import api, rtc
from test_safety_test_live_media_isolated import pilot

URL="ws://127.0.0.1:7880"
KEY="devkey"
SECRET="secret"


class LocalMedia(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.rooms=[]
        self.names=[]
        module=types.ModuleType("trust_voice_group_video")
        module._livekit_api_url=lambda:"http://127.0.0.1:7880"
        module._livekit_key=lambda:KEY
        module._livekit_secret=lambda:SECRET
        self.module_patch=patch.dict(sys.modules,{"trust_voice_group_video":module})
        self.module_patch.start()

    async def asyncTearDown(self):
        for r in self.rooms:
            try:
                await asyncio.wait_for(r.disconnect(),timeout=5)
            except Exception:
                pass
        for name in self.names:
            try:
                await asyncio.wait_for(pilot.delete_and_verify(name),timeout=5)
            except Exception:
                pass
        self.module_patch.stop()

    async def join(self,name,identity,mode,creator=False):
        token=(api.AccessToken(KEY,SECRET).with_identity(identity)
            .with_grants(api.VideoGrants(room_join=True,room=name,**pilot.permissions(mode,creator)))
            .with_ttl(timedelta(seconds=30)).to_jwt())
        room=rtc.Room()
        self.rooms.append(room)
        await asyncio.wait_for(room.connect(URL,token),timeout=15)
        return room

    async def participants(self,name):
        async with api.LiveKitAPI("http://127.0.0.1:7880",api_key=KEY,api_secret=SECRET) as lk:
            return (await lk.room.list_participants(api.ListParticipantsRequest(room=name))).participants

    async def test_radio_single_publisher_and_release(self):
        name=pilot.room_name("synthetic-ci",str(uuid.uuid4()))
        self.names.append(name)
        first=await self.join(name,"first","radio")
        second=await self.join(name,"second","radio")
        people=await self.participants(name)
        self.assertEqual({p.identity for p in people},{"first","second"})
        self.assertFalse(any(p.permission.can_publish for p in people))
        self.assertTrue(await pilot.set_radio_floor(name,"first"))
        people=await self.participants(name)
        self.assertEqual([p.identity for p in people if p.permission.can_publish],["first"])
        self.assertTrue(await pilot.set_radio_floor(name,None))
        self.assertFalse(any(p.permission.can_publish for p in await self.participants(name)))
        self.assertTrue(await pilot.set_radio_floor(name,"second"))
        people=await self.participants(name)
        self.assertEqual([p.identity for p in people if p.permission.can_publish],["second"])
        self.assertFalse(any(p.permission.can_publish_data for p in people))
        self.assertTrue(await pilot.set_radio_floor(name,None))
        self.assertTrue(await pilot.delete_and_verify(name))

    async def test_restricted_student_receives_without_publish_permission(self):
        name=pilot.room_name("synthetic-ci",str(uuid.uuid4()))
        self.names.append(name)
        principal=await self.join(name,"principal","intercom",True)
        student=rtc.Room()
        self.rooms.append(student)
        token=(api.AccessToken(KEY,SECRET).with_identity("student")
            .with_grants(api.VideoGrants(room_join=True,room=name,**pilot.student_receive_permissions()))
            .with_ttl(timedelta(seconds=30)).to_jwt())
        await asyncio.wait_for(student.connect(URL,token),timeout=15)
        people={p.identity:p for p in await self.participants(name)}
        self.assertTrue(people["student"].permission.can_subscribe)
        self.assertFalse(people["student"].permission.can_publish)
        self.assertFalse(people["student"].permission.can_publish_data)
        self.assertFalse(people["student"].permission.can_publish_sources)
        subscribed=asyncio.Event()
        @student.on("track_subscribed")
        def receive(track,publication,participant):
            if participant.identity=="principal":
                subscribed.set()
        source=rtc.AudioSource(48000,1)
        track=rtc.LocalAudioTrack.create_audio_track("synthetic",source)
        await asyncio.wait_for(principal.local_participant.publish_track(track,
            rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)),timeout=10)
        await asyncio.wait_for(subscribed.wait(),timeout=10)
        self.assertTrue(await pilot.delete_and_verify(name))

    async def test_announcement_and_response_room_permissions(self):
        for mode in ("announcement","response_room","intercom","trip"):
            name=pilot.room_name("synthetic-ci",str(uuid.uuid4()))
            self.names.append(name)
            a=await self.join(name,"creator",mode,True)
            b=await self.join(name,"recipient",mode,False)
            people={p.identity:p for p in await self.participants(name)}
            self.assertEqual(set(people),{"creator","recipient"})
            self.assertTrue(people["creator"].permission.can_publish)
            self.assertEqual(people["recipient"].permission.can_publish,mode!="announcement")
            self.assertFalse(any(p.permission.can_publish_data for p in people.values()))
            # Verify actual audio track publication using a synthetic source, not
            # microphones, cameras, or real identities. Permission assertions
            # are server-side; this is not an acoustic device test.
            source=rtc.AudioSource(48000,1)
            track=rtc.LocalAudioTrack.create_audio_track("synthetic",source)
            publication=await asyncio.wait_for(a.local_participant.publish_track(track,
                rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)),timeout=10)
            self.assertTrue(publication.sid)
            await a.disconnect()
            await b.disconnect()
            self.assertTrue(await pilot.delete_and_verify(name))


if __name__=="__main__":
    unittest.main()
