"""Run as a script in the synthetic broadcast PostgreSQL environment only.

Uses the loopback-only broadcast fixture and a disposable schema. Identity and
pilot authorization are fixtures. Scheduling, delivery rows and revocations
exercise the real handlers. No network, email, APNs or FCM sends.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import json
import os
from threading import Barrier
from unittest.mock import Mock, patch
from uuid import uuid4

from cryptography.fernet import Fernet
from fastapi import HTTPException
import test_school_broadcast_postgres as fixture
import trust_voice_school_call_delivery as calls
import trust_voice_school_communications as comm


def race(*ops):
    start = Barrier(len(ops))

    def run(op):
        start.wait(timeout=10)
        try:
            return op()
        except HTTPException as exc:
            return exc.status_code

    with ThreadPoolExecutor(max_workers=len(ops)) as pool:
        return list(pool.map(run, ops))


def posts(case):
    case.rows("ALTER TABLE verifyd_safety_training_schools ADD COLUMN school_name text DEFAULT 'Fixture'")
    case.rows("INSERT INTO verifyd_safety_comms_student_groups VALUES('a','s','6','6a')")
    now = datetime.now(timezone.utc)
    future = now + timedelta(hours=2)
    attach = comm.AttachmentInput(filename="note.txt", mime_type="text/plain", base64_data="YWJj")
    with patch.multiple(comm, get_db=case.db, _ready=False, _family_schema=Mock(), _audit=Mock(),
            _actor=lambda user: {"id": user}, _id_for_handle=lambda handle: handle.lstrip("@"),
            _school_admin=lambda cur, sid, user: "principal" if (sid,user) in {("a","p"),("b","pb")} else "admin",
            POLICY_VERSION="synthetic"):
        assert not comm.guardian_posts("g")["posts"]
        for audience, value in (("school",""),("grade","6"),("class","6a"),("families","")):
            data = comm.PostInput(title="Reminder", body="Class trip reminder", audience_type=audience,
                audience_value=value, guardian_handles=["@g"] if audience=="families" else [],
                publish_at=future, request_id=uuid4())
            case.denied(403, comm.create_post, "a", data, "a1")

            def send():
                return comm.create_post("a", data, "p")

            results = race(send, send, send)
            pid, = {row["post_id"] for row in results}
            assert sum(row["duplicate"] for row in results) == 2
            assert all(row["in_app_only"] and not row["push_sent"] and row["recipients"] == 1
                       and row["scheduled"] and row["revision"] == 1 for row in results)
            legacy = data.model_copy(update={"request_id": None})
            assert comm.create_post("a", legacy, "p")["duplicate"]
            case.denied(409, comm.create_post, "a", data.model_copy(update={"title": "Changed"}), "p")
            assert pid not in {row["post_id"] for row in comm.guardian_posts("g")["posts"]}
            file_id = comm.attach("a", pid, attach, "p")["attachment_id"]
            case.denied(404, comm.download, file_id, "g")
            edit = comm.ScheduledPostEdit(title="Updated trip", body="The new time is later.",
                                           publish_at=future+timedelta(hours=2), revision=1)
            for invalid in ({"title": "a  "}, {"body": "evacuate now"}, {"publish_at": now},
                            {"publish_at": future.replace(tzinfo=None)}, {"publish_at": now+timedelta(days=367)}):
                case.denied(422, comm.edit_post, "a", pid, edit.model_copy(update=invalid), "p")
            case.denied(403, comm.edit_post, "a", pid, edit, "a1")
            case.denied(403, comm.cancel_post, "a", pid, 1, "a1")
            case.denied(409, comm.edit_post, "b", pid, edit, "pb")
            case.denied(409, comm.cancel_post, "b", pid, 1, "pb")

            def change():
                return comm.edit_post("a", pid, edit, "p")

            one, two = sorted(race(change, change), key=lambda result: result == 409)
            assert one["revision"] == 2 and not one["cancelled"] and two == 409
            case.denied(409, send)
            case.denied(409, change)
            case.denied(409, comm.cancel_post, "a", pid, 1, "p")
            listed = comm.staff_posts("a", "p")["posts"][0]
            assert listed["revision"] == 2 and listed["title"] == edit.title and listed["recipient_count"] == 1
            if audience in ("school", "grade"):
                cancel = comm.cancel_post("a", pid, 2, "p")
                assert cancel["cancelled"] and cancel["revision"] == 3
                case.denied(409, comm.cancel_post, "a", pid, 2, "p")
                case.denied(409, comm.edit_post, "a", pid, edit.model_copy(update={"revision": 3}), "p")
                case.denied(409, send)
                assert pid not in {row["post_id"] for row in comm.staff_posts("a", "p")["posts"]}
            case.rows("UPDATE verifyd_safety_comms_posts SET publish_at=NOW()-INTERVAL '1 second' WHERE post_id=%s",(pid,))
            if audience in ("school", "grade"):
                case.denied(404, comm.download, file_id, "g")
                case.denied(404, comm.mark_read, pid, "g")
            else:
                assert comm.download(file_id, "g").body == b"abc"
                assert comm.mark_read(pid, "g")["ok"]
                case.denied(409, comm.cancel_post, "a", pid, 2, "p")
                case.denied(409, comm.edit_post, "a", pid, edit.model_copy(update={"revision": 2}), "p")
            assert not comm.guardian_posts("gu")["posts"]
        assert len(comm.guardian_posts("g")["posts"]) == 2
        # A second linked child has no current consent. The first child's
        # signoff must not make the sibling's class or grade an eligible target.
        case.rows("""INSERT INTO verifyd_safety_training_guardians VALUES('a','su','g');
                     INSERT INTO verifyd_safety_comms_student_groups VALUES('a','su','7','7b')""")
        sibling = [comm.PostInput(title="Sibling notice",body="Field trip for another class",
                   publish_at=future,audience_type=kind,audience_value=value)
                   for kind,value in (("grade","7"),("class","7b"))]
        for message in sibling:
            case.denied(422, comm.create_post, "a", message, "p")
        case.rows("INSERT INTO verifyd_safety_training_signoffs VALUES('a','g','su','guardian','synthetic',NULL)")
        files = {}
        for message in sibling:
            post = comm.create_post("a",message,"p")["post_id"]
            files[post] = comm.attach("a",post,attach,"p")["attachment_id"]
            case.rows("UPDATE verifyd_safety_comms_posts SET publish_at=NOW()-INTERVAL '1 second' WHERE post_id=%s",(post,))
            assert comm.download(files[post],"g").body == b"abc"
        assert len(comm.guardian_posts("g")["posts"]) == 4
        for change in ("UPDATE verifyd_safety_comms_student_groups SET class_label='8c',grade_label='8' WHERE student_id='su'",
                       "UPDATE verifyd_safety_training_signoffs SET revoked_at=NOW() WHERE actor_id='g' AND subject_id='su'"):
            case.rows(change)
            remaining = comm.guardian_posts("g")["posts"]
            assert len(remaining) == 2 and all(row["post_id"] not in files for row in remaining)
            for post, attachment in files.items():
                case.denied(404, comm.mark_read, post, "g")
                case.denied(404, comm.attachment_list, post, "g")
                case.denied(404, comm.download, attachment, "g")
            case.rows("UPDATE verifyd_safety_comms_student_groups SET class_label='7b',grade_label='7' WHERE student_id='su'")
        case.rows("UPDATE verifyd_safety_training_signoffs SET revoked_at=NOW() WHERE actor_id='g'")
        assert not comm.guardian_posts("g")["posts"]
        case.denied(404, comm.download, file_id, "g")


def devices(case):
    installation = uuid4()
    revoke = calls.revoke_this_call_device

    def enroll(token, school="a", transport="fcm"):
        payload = calls.CallDevice(transport=transport, token=token*64, client_build=23,
                                   background_refresh=transport=="fcm")
        reply = calls.enroll(school, installation, payload, "p", "synthetic", None)
        return json.loads(reply.body)["call_device"]

    def state():
        return (case.rows("SELECT school,transport,session_ref,digest FROM verifyd_school_call_devices ORDER BY school,transport"),
                case.rows("SELECT school,session_ref,digest FROM verifyd_school_call_refresh_grants ORDER BY school"))

    with patch("database.get_db", case.db), \
         patch("trust_voice_native_calls._auth", return_value=({},{"session_id":"synthetic"})), \
         patch("trust_voice_school_call_invites.authorized_call_role", return_value=("admin",None)), \
         patch("trust_voice_school_call_invites.test_call_school", return_value=True), \
         patch.dict(os.environ, VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY=Fernet.generate_key().decode()):
        stale = enroll("a")
        replacement = enroll("b")
        other = enroll("c", "b")
        voip = enroll("d", transport="voip-sandbox")
        before = state()
        assert len(before[0]) == 3 and len(before[1]) == 2
        case.denied(401, revoke, "a", installation, None)
        case.denied(401, revoke, "a", installation, "short")
        for sid, device, key in (("a",installation,stale),("b",installation,replacement),
                                 ("a",installation,other),("a",uuid4(),replacement)):
            response = revoke(sid,device,key)
            assert response.status_code == 204 and response.headers["cache-control"] == "no-store"
            assert state() == before
        revoke("a",installation,voip)
        assert len(state()[0]) == 2 and state()[1] == before[1]
        case.rows("UPDATE verifyd_school_call_refresh_grants SET session_ref='replacement' WHERE school='a'")
        protected = state()[1]
        revoke("a",installation,replacement)
        assert len(state()[0]) == 1 and state()[1] == protected
        old = enroll("e")
        result, current = race(lambda: revoke("a",installation,old),lambda: enroll("f"))
        assert result.status_code == 204 and len(state()[0]) == len(state()[1]) == 2
        revoke("a",installation,current)
        revoke("a",installation,current)
        assert [row["school"] for row in state()[0]] == [row["school"] for row in state()[1]] == ["b"]
        revoke("b",installation,other)
        assert state() == ([],[])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Requires assertions")
    case = fixture.Integration()
    with ExitStack() as stack:
        stack.callback(case.doCleanups)
        case.setUp()
        blocked = [stack.enter_context(patch(target,side_effect=AssertionError("Unexpected transport")))
                   for target in ("socket.socket.connect","emailer._send","emailer._send_with_status",
                                  "trust_voice_push.notify_identity_push")]
        posts(case)
        devices(case)
        for transport in blocked:
            transport.assert_not_called()
    print("Passed scheduling, revisions, audience isolation, school call-device revocation and no-send checks.")
