"""Disposable PostgreSQL and installed LiveKit SDK contract verification.

Never connect to production: the workflow supplies a dedicated localhost DB.
"""
import os
import uuid
import unittest
from datetime import datetime,timezone,timedelta
from contextlib import contextmanager
from unittest.mock import patch,AsyncMock
import psycopg2
from psycopg2.extras import RealDictCursor
from livekit import api
from test_safety_test_live_media_isolated import pilot


class Migration(unittest.TestCase):
    def test_upgrade_preserves_old_session_and_supports_new_modes(self):
        dsn=os.environ["SAFETY_TEST_POSTGRES_DSN"]
        if "127.0.0.1" not in dsn or "/safety_test" not in dsn:
            raise RuntimeError("Disposable localhost DB required")
        conn=psycopg2.connect(dsn,cursor_factory=RealDictCursor)
        try:
            with conn.cursor() as cur:
                cur.execute("""CREATE TABLE verifyd_safety_test_live_media (
                    school_id TEXT NOT NULL, session_id UUID PRIMARY KEY, creator_id TEXT NOT NULL,
                    client_id UUID NOT NULL, mode TEXT NOT NULL CHECK(mode IN ('announcement','response_room')),
                    written_instruction TEXT NOT NULL, expires_at TIMESTAMPTZ NOT NULL,
                    closed_at TIMESTAMPTZ, UNIQUE(school_id,creator_id,client_id), UNIQUE(school_id,session_id))""")
                old=str(uuid.uuid4())
                def insert(mode,sid,school="synthetic"):
                    cur.execute("""INSERT INTO verifyd_safety_test_live_media
                      (school_id,session_id,creator_id,client_id,mode,written_instruction,expires_at)
                      VALUES(%s,%s,'admin',%s,%s,'synthetic',clock_timestamp()+interval '15 minutes')""",
                      (school,sid,str(uuid.uuid4()),mode))
                insert("announcement",old)
                pilot.ensure(cur)
                pilot.ensure(cur)
                cur.execute("SELECT mode,written_instruction FROM verifyd_safety_test_live_media WHERE session_id=%s",(old,))
                self.assertEqual(cur.fetchone()["mode"],"announcement")
                for mode in ("radio","intercom","trip"):
                    sid=str(uuid.uuid4())
                    insert(mode,sid)
                    if mode=="trip":
                        cur.execute("""INSERT INTO verifyd_safety_test_trip_attendance(school_id,session_id,student_id)
                          VALUES('synthetic',%s,'synthetic-child') RETURNING status""",(sid,))
                        self.assertEqual(cur.fetchone()["status"],"unconfirmed")
                        cur.execute("SELECT count(*) AS n FROM verifyd_safety_test_live_media_members WHERE session_id=%s",(sid,))
                        self.assertEqual(cur.fetchone()["n"],0)
                cur.execute("SAVEPOINT wrong_school")
                with self.assertRaises(psycopg2.errors.ForeignKeyViolation):
                    cur.execute("""INSERT INTO verifyd_safety_test_trip_attendance(school_id,session_id,student_id)
                      VALUES('different-school',%s,'different-synthetic-child')""",(sid,))
                cur.execute("ROLLBACK TO SAVEPOINT wrong_school")
                cur.execute("SAVEPOINT wrong_mode")
                with self.assertRaises(psycopg2.errors.CheckViolation):
                    insert("district",str(uuid.uuid4()))
                cur.execute("ROLLBACK TO SAVEPOINT wrong_mode")
        finally:
            conn.rollback()
            conn.close()


class SDKContract(unittest.TestCase):
    def test_actual_sdk_grants_and_microphone_permission(self):
        for mode in pilot.MODES:
            rights=pilot.permissions(mode,False)
            grant=api.VideoGrants(room_join=True,room="synthetic",**rights)
            token=(api.AccessToken("synthetic-api-key","synthetic-secret-not-for-production")
                .with_identity("synthetic-admin").with_grants(grant).with_ttl(timedelta(seconds=30)).to_jwt())
            self.assertTrue(token)
            self.assertEqual(grant.can_publish,mode in {"response_room","intercom","trip"})
        revoke=api.UpdateParticipantRequest(room="synthetic",identity="synthetic-admin",
            permission=api.ParticipantPermission(can_subscribe=True,can_publish=False,can_publish_data=False,can_publish_sources=[]))
        self.assertFalse(revoke.permission.can_publish)
        promote=api.UpdateParticipantRequest(room="synthetic",identity="synthetic-admin",
            permission=api.ParticipantPermission(can_subscribe=True,can_publish=True,can_publish_data=False,
                can_publish_sources=[api.TrackSource.MICROPHONE]))
        self.assertEqual(list(promote.permission.can_publish_sources),[api.TrackSource.MICROPHONE])
        self.assertFalse(promote.permission.can_publish_data)
        self.assertEqual(api.ListParticipantsRequest(room="synthetic").room,"synthetic")


if __name__=="__main__":
    unittest.main()
