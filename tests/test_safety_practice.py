"""Exercise the isolated mobile routes with fake providers and a local SQL store."""
from contextlib import contextmanager
import os
import sqlite3
import sys
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient

import trust_voice_safety_practice as service


BASE = "/trust-voice/school-safety"
DEMO = BASE + "/schools/demo-school"
CCS = BASE + "/schools/ccs-school"
PTG = BASE + "/schools/ptg-school"
SF = BASE + "/schools/schoolfront-school"
NI = BASE + "/schools/novus-school"
VIV = BASE + "/schools/vivacity-school"
EDA = BASE + "/schools/edana-school"
ODS = BASE + "/schools/ondatasuite-school"
MCI = BASE + "/schools/mcci-school"
CTS = BASE + "/schools/captech-school"
CPS = BASE + "/schools/cpsi-school"
DNV = BASE + "/schools/docunav-school"
RSL = BASE + "/schools/resultant-school"
VRC = BASE + "/schools/veracity-school"
LRN = BASE + "/schools/learn-school"
OTP = BASE + "/schools/otop-school"
MCG = BASE + "/schools/midtown-school"
UPD = BASE + "/schools/upd-school"
LVD = BASE + "/schools/leveldata-school"
VIZ = BASE + "/schools/vizor-school"
CLG = BASE + "/schools/clg-school"
PST = BASE + "/schools/pstech-school"


class LocalDB:
    """Use the same DDL, constraints and queries outside PostgreSQL CI."""
    def __init__(self):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.lock = Lock()

    @contextmanager
    def get_db(self):
        with self.lock, self.db:
            yield self

    def cursor(self):
        native = self.db.cursor()
        def execute(sql, args=()):
            if "pg_advisory_xact_lock" not in sql:
                native.execute(sql.replace("%s", "?"), args)
        return SimpleNamespace(execute=execute, fetchall=native.fetchall, fetchone=native.fetchone)


class PracticeTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(service.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.db = LocalDB()
        self.addCleanup(self.db.db.close)
        key = Fernet.generate_key()
        self.enterContext(patch.dict(os.environ, VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY=key.decode()))
        self.enterContext(patch.dict(sys.modules, {
            "database": self.db, "trust_voice_native_calls": SimpleNamespace(_token_cipher=lambda: Fernet(key)),
        }))
        self.enterContext(patch.object(service, "_schema_ready", False))
        self.now = service.CUTOFF - 86400
        self.enterContext(patch.object(service, "_now", lambda: self.now))
        self.post = self.enterContext(patch.object(service.httpx, "post"))
        self.media = self.enterContext(patch.object(service, "media"))
        self.media.ready.return_value = self.media.push.return_value = True
        self.media.connection.return_value = {"participant_token": "mock", "server_url": "wss://example.test"}
        self.enterContext(patch.object(service, "ALLOWED", {key: {} for key in service.SITES}))

    def login(self, role, base=DEMO):
        sid = base.rsplit("/", 1)[-1]
        alias = role + "." + "a"*26 + {DEMO: "@school-demo.test", CCS: "@ccs.test", PTG: "@ptg.test",
                                             SF: "@schoolfront.test", NI: "@novus.test",
                                             CLG: "@clg.test", VIV: "@vivacity.test",
                                             EDA: "@edana.test",
                                             ODS: "@ondatasuite.test",
                                             MCI: "@mcci.test",
                                             CTS: "@captech.test",
                                             CPS: "@cpsi.test",
                                             DNV: "@docunav.test",
                                             RSL: "@resultant.test",
                                             VRC: "@veracity.test",
                                             LRN: "@learn.test",
                                             OTP: "@otop.test",
                                             MCG: "@midtown.test",
                                             UPD: "@upd.test",
                                             LVD: "@leveldata.test",
                                             VIZ: "@vizor.test",
                                             PST: "@pstech.test"}[base]
        service.ALLOWED[sid][role] = service._digest(alias)
        token = service.SITES[sid][1] + uuid4().hex + uuid4().hex
        self.post.return_value = Mock(status_code=200)
        self.post.return_value.json.return_value = dict(ok=True, expires=(self.now+86400)*1000, token=token)
        res = self.client.post(BASE+"/practice/app-entry", json={"email": alias})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["expires"], (self.now+43200)*1000)
        self.assertEqual(res.json()["school_id"], sid)
        site = service.SITES[sid][0]
        self.post.assert_called_with(site+"/practice/entry", json={"email": alias},
                                     headers={"Origin": site}, follow_redirects=False, timeout=6)
        return {"Authorization": "Bearer " + token}

    def bind(self, role, base=DEMO, transport="fcm"):
        auth = self.login(role, base)
        path = base + "/call-devices/" + str(uuid4())
        body = dict(transport=transport, token=uuid4().hex + uuid4().hex)
        response = self.client.put(path, headers=auth, json=body)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["registered"])
        self.assertEqual(response.json(), self.client.put(path, headers=auth, json=body).json())
        key = response.json()["call_device"]
        self.assertRegex(key, "^[0-9a-f]{64}$")
        dbdump = "".join(self.db.db.iterdump())
        for value in [key, body["token"], auth["Authorization"][7:]]:
            self.assertNotIn(value, dbdump)
        return auth, {"X-VeriFYD-Call-Device": key}, path, body

    def call(self, auth, destination, base=DEMO, mode="video", rid=None):
        return self.client.post(base+"/calls", headers=auth,
                                json=dict(request_id=rid or str(uuid4()), media=mode, recipient_id=destination))

    def test_bad_alias_declined_locally_and_site_rejection_respected(self):
        path = BASE + "/practice/app-entry"
        service.ALLOWED["ccs-school"]["student"] = "f"*64
        address = "student." + "b"*26 + "@ccs.test"
        for email in ["person@example.org", address, "someone@ccs.test"]:
            self.assertEqual(self.client.post(path, json={"email": email}).status_code, 401)
        self.post.assert_not_called()
        service.ALLOWED["ccs-school"]["student"] = service._digest(address)
        self.post.return_value = Mock(status_code=403)
        self.assertEqual(self.client.post(path, json={"email": address}).status_code, 401)
        self.assertEqual(self.client.get(BASE+"/schools/actual/calls/readiness").status_code, 404)

    def test_staff_call_native_answer_grant_end_and_replay(self):
        principal, caller, _, _ = self.bind("principal")
        self.assertEqual(self.call(principal, "@DemoAdmin").status_code, 409)
        admin, receiver, _, packet = self.bind("admin", transport="voip-production")
        ready = self.client.get(DEMO+"/calls/readiness", headers=principal).json()
        self.assertTrue(ready["available"])
        self.assertEqual([c["handle"] for c in ready["contacts"]], ["DemoAdmin"])
        rid = str(uuid4())
        invite = self.call(principal, "@DemoAdmin", rid=rid).json()
        self.assertEqual(invite["state"], "ringing")
        self.assertEqual(self.call(principal, "@DemoAdmin", rid=rid).json(), invite)
        self.assertEqual(self.call(admin, "@DemoPrincipal").status_code, 409)
        self.media.push.assert_called_once_with("voip-production", packet["token"], "demo-school",
                                                 invite["id"], "video", self.now + 30)
        self.assertEqual(self.client.get(DEMO+"/calls/incoming", headers=admin).json()["invitations"], [invite])
        path = DEMO + "/calls/" + invite["id"]
        grant = path + "/media/connection?screen_share=true"
        self.assertEqual(self.client.post(grant, headers=caller).status_code, 409)
        self.assertEqual(self.client.post(path+"/accept", headers=caller).status_code, 403)
        self.assertEqual(self.client.post(path+"/accept", headers=receiver).json()["state"], "accepted")
        for party in [caller, receiver]:
            self.assertEqual(self.client.get(path, headers=party).json()["state"], "accepted")
            self.assertEqual(self.client.post(grant, headers=party).json()["participant_token"], "mock")
        self.assertEqual(self.client.post(path+"/end", headers=caller).json()["state"], "ended")
        self.media.close_room.assert_called_once_with("demo-school", invite["id"])
        self.assertEqual(self.client.post(grant, headers=receiver).status_code, 409)

    def test_family_scoping_revoke_and_mixed_auth(self):
        guardian, caller, _, _ = self.bind("guardian", CCS, "voip-sandbox")
        student, receiver, _, _ = self.bind("student", CCS)
        outsider = self.login("guardian")
        wrong = self.login("principal", CCS)
        for value in ["@CCSPrincipal", "@DemoStudent", "@RealContact"]:
            self.assertEqual(self.call(guardian, value, CCS).status_code, 403)
        self.media.push.assert_not_called()
        row = self.call(guardian, "@CCSStudent", CCS, "audio").json()
        path = CCS + "/calls/" + row["id"]
        for headers in (outsider, {**student, **receiver}, {"Authorization": "Bearer user"}, {}):
            self.assertEqual(self.client.get(path, headers=headers).status_code, 401)
        self.assertEqual(self.client.get(path, headers=wrong).status_code, 404)
        self.assertEqual(self.client.get(path.replace(CCS, DEMO), headers=receiver).status_code, 401)
        self.assertEqual(self.client.post(path+"/accept", headers=receiver).status_code, 200)
        self.assertEqual(self.client.post(path+"/media/connection?screen_share=true", headers=caller).status_code, 403)
        self.assertEqual(self.client.post(BASE+"/practice/logout", headers=student).status_code, 200)
        for headers in (student, receiver):
            self.assertEqual(self.client.get(path, headers=headers).status_code, 401)
        self.assertEqual(self.client.get(path, headers=caller).json()["state"], "ended")
        self.media.close_room.assert_called_once_with("ccs-school", row["id"])

    def test_no_takeover_and_token_change_revokes_old_key(self):
        auth, original, path, packet = self.bind("admin")
        second = self.login("admin")
        self.assertEqual(self.client.put(path, headers=second, json=packet).status_code, 409)
        packet["token"] = uuid4().hex + uuid4().hex
        refreshed = self.client.put(path, headers=auth, json=packet)
        key = {"X-VeriFYD-Call-Device": refreshed.json()["call_device"]}
        test = DEMO + "/calls/" + str(uuid4())
        self.assertEqual(self.client.get(test, headers=original).status_code, 401)
        self.assertEqual(self.client.get(test, headers=key).status_code, 404)
        self.assertEqual(self.client.delete(path, headers=auth).status_code, 200)
        self.assertEqual(self.client.get(test, headers=key).status_code, 401)
        self.assertEqual(self.client.put(path, headers=second, json=packet).status_code, 200)

    def test_expiry_decline_unavailable_push_and_limits(self):
        principal, _, _, _ = self.bind("principal")
        _, receiver, _, _ = self.bind("admin")
        self.media.ready.return_value = False
        self.assertEqual(self.call(principal, "@DemoAdmin").status_code, 503)
        self.media.push.assert_not_called()
        self.media.ready.return_value = True
        self.media.push.return_value = False
        self.assertEqual(self.call(principal, "@DemoAdmin").status_code, 503)
        self.media.push.return_value = True
        first = self.call(principal, "@DemoAdmin").json()["id"]
        self.now += 31
        self.assertEqual(self.client.post(DEMO+"/calls/"+first+"/accept", headers=receiver).status_code, 409)
        for i in range(4):
            cid = self.call(principal, "@DemoAdmin").json()["id"]
            decline = self.client.post(DEMO+"/calls/"+cid+"/decline", headers=receiver)
            self.assertEqual(decline.json()["state"], "declined")
        self.assertEqual(self.call(principal, "@DemoAdmin").status_code, 429)
        self.now += 43200
        self.assertEqual(self.client.get(DEMO+"/calls/"+first, headers=receiver).status_code, 401)
        self.now = service.CUTOFF
        self.assertEqual(self.client.get(DEMO+"/calls/incoming", headers=principal).status_code, 401)
        self.media.connection.assert_not_called()

    def test_ptg_exclusive_pairs_and_school_boundaries(self):
        for src, dst, mode in [("guardian", "student", "audio"), ("principal", "admin", "video")]:
            with self.subTest(role=src):
                sender, caller, _, _ = self.bind(src, PTG, "voip-production")
                recipient, receiver, _, _ = self.bind(dst, PTG)
                target = "@PTG" + dst.title()
                ready = self.client.get(PTG + "/calls/readiness", headers=sender).json()
                self.assertTrue(ready["available"])
                self.assertEqual([v["handle"] for v in ready["contacts"]], [target[1:]])
                for wrong in (CCS, DEMO):
                    for auth in (sender, receiver):
                        self.assertEqual(self.client.get(wrong + "/calls/incoming", headers=auth).status_code, 401)
                for wrong in ("@CCS" + dst.title(), "@Demo" + dst.title(), "@PTG" + src.title()):
                    self.assertEqual(self.call(sender, wrong, PTG).status_code, 403)
                invite = self.call(sender, target, PTG, mode).json()
                self.assertEqual(invite["caller_school"], "PTG Practice School")
                path = PTG + "/calls/" + invite["id"]
                self.assertEqual(self.client.post(path + "/accept", headers=receiver).status_code, 200)
                self.assertEqual(self.client.post(path + "/media/connection", headers=caller).status_code, 200)
                self.assertEqual(self.client.post(path + "/end", headers=caller).status_code, 200)
                for auth in (sender, recipient):
                    self.assertEqual(self.client.post(BASE + "/practice/logout", headers=auth).status_code, 200)
                self.assertEqual(self.client.get(path, headers=receiver).status_code, 401)
        self.assertEqual(self.media.push.call_count, 2)

    def test_ptg_expiration_and_wrong_school_rejected(self):
        endpoint = BASE + "/practice/app-entry"
        address = "principal." + "c"*26 + "@ptg.test"
        service.ALLOWED["ptg-school"]["principal"] = service._digest(address)
        service.ALLOWED["ccs-school"]["principal"] = "0"*64
        for email in (address.replace("ptg", "ccs"), address.replace("c"*26, "b"*26)):
            self.assertEqual(self.client.post(endpoint, json={"email": email}).status_code, 401)
        self.now = service.CUTOFF
        self.assertEqual(self.client.post(endpoint, json={"email": address}).status_code, 401)
        self.post.assert_not_called()

    def test_partner_calls_and_school_isolation(self):
        for base, label, prefix in [(SF, "SchoolFront", "SF"), (NI, "Novus Insight", "NI"),
                                     (CLG, "Computer Logic Group", "CLG"), (VIV, "Vivacity Tech", "VIV"),
                                     (EDA, "Education Analytics", "EDA"),
                                     (ODS, "OnDataSuite", "ODS"),
                                     (MCI, "MCCi", "MCI"),
                                     (CTS, "Capitol Tech Solutions", "CTS"),
                                     (CPS, "CPSI", "CPS"),
                                     (DNV, "DocuNav Solutions", "DNV"),
                                     (RSL, "Resultant", "RSL"),
                                     (VRC, "Veracity", "VRC"),
                                     (LRN, "Learn21", "LRN"),
                                     (OTP, "One to One Plus", "OTP"),
                                     (MCG, "Midtown Consulting Group", "MCG"),
                                     (UPD, "UPD Consulting", "UPD"),
                                     (LVD, "Level Data", "LVD"),
                                     (VIZ, "VIZOR", "VIZ"),
                                     (PST, "PSTechGroup", "PST")]:
            for src, dst, mode in [("principal", "admin", "video"), ("guardian", "student", "audio")]:
                with self.subTest(school=base, role=src):
                    sender, caller, _, _ = self.bind(src, base, "voip-production")
                    recipient, receiver, _, _ = self.bind(dst, base)
                    handle = prefix + dst.title()
                    ready = self.client.get(base + "/calls/readiness", headers=sender).json()
                    self.assertEqual([v["handle"] for v in ready["contacts"]], [handle])
                    for other in (CCS, DEMO, PTG, SF, NI, CLG, PST, VIV, EDA, ODS, MCI, CTS, CPS, DNV, RSL, VRC, LRN, OTP, MCG, UPD, LVD, VIZ):
                        if other != base:
                            for auth in (sender, receiver):
                                result = self.client.get(other + "/calls/incoming", headers=auth)
                                self.assertEqual(result.status_code, 401)
                    for wrong in ("CCS", "Demo", "PTG", "SF", "NI", "CLG", "PST", "VIV", "EDA", "ODS", "MCI", "CTS", "CPS", "DNV", "RSL", "VRC", "LRN", "OTP", "MCG", "UPD", "LVD", "VIZ"):
                        if wrong != prefix:
                            self.assertEqual(self.call(sender, "@" + wrong + dst.title(), base).status_code, 403)
                    invite = self.call(sender, "@" + handle, base, mode).json()
                    self.assertEqual(invite["caller_school"], label + " Practice School")
                    path = base + "/calls/" + invite["id"]
                    self.assertEqual(self.client.post(path + "/accept", headers=receiver).status_code, 200)
                    self.assertEqual(self.client.post(path + "/media/connection", headers=caller).status_code, 200)
                    self.assertEqual(self.client.post(path + "/end", headers=caller).status_code, 200)
                    for auth in (sender, recipient):
                        self.assertEqual(self.client.post(BASE + "/practice/logout", headers=auth).status_code, 200)
                    self.assertEqual(self.client.get(path, headers=receiver).status_code, 401)
        self.assertEqual(self.media.push.call_count, 38)

    def test_partner_login_wrong_domain_and_cutoff(self):
        path = BASE + "/practice/app-entry"
        for name in ("schoolfront", "novus", "clg", "pstech", "vivacity", "edana", "ondatasuite", "mcci", "captech", "cpsi", "docunav", "resultant", "veracity", "learn", "otop", "midtown", "upd", "leveldata", "vizor"):
            address = "student." + "d"*26 + "@" + name + ".test"
            service.ALLOWED[name + "-school"]["student"] = service._digest(address)
        for name in ("schoolfront", "novus", "clg", "pstech", "vivacity", "edana", "ondatasuite", "mcci", "captech", "cpsi", "docunav", "resultant", "veracity", "learn", "otop", "midtown", "upd", "leveldata", "vizor"):
            address = "student." + "b"*26 + "@" + name + ".test"
            self.assertEqual(self.client.post(path, json={"email": address}).status_code, 401)
        self.now = service.CUTOFF
        for name in ("schoolfront", "novus", "clg", "pstech", "vivacity", "edana", "ondatasuite", "mcci", "captech", "cpsi", "docunav", "resultant", "veracity", "learn", "otop", "midtown", "upd", "leveldata", "vizor"):
            address = "student." + "d"*26 + "@" + name + ".test"
            self.assertEqual(self.client.post(path, json={"email": address}).status_code, 401)
        self.post.assert_not_called()

    def test_partner_address_is_bound_to_assigned_school(self):
        for source, other in (("clg", "pstech"), ("pstech", "clg"),
                              ("vivacity", "edana"), ("edana", "ondatasuite"), ("ondatasuite", "mcci"), ("mcci", "captech"), ("captech", "vivacity"),
                              ("cpsi", "docunav"), ("docunav", "resultant"), ("resultant", "veracity"), ("veracity", "learn"), ("learn", "cpsi"),
                              ("otop", "midtown"), ("midtown", "upd"), ("upd", "leveldata"), ("leveldata", "vizor"), ("vizor", "otop")):
            first = "guardian." + "a"*26 + "@" + source + ".test"
            second = "guardian." + "b"*26 + "@" + other + ".test"
            service.ALLOWED[source + "-school"]["guardian"] = service._digest(first)
            service.ALLOWED[other + "-school"]["guardian"] = service._digest(second)
            changed = first.replace("@" + source, "@" + other)
            self.assertEqual(self.client.post(BASE + "/practice/app-entry", json={"email": changed}).status_code, 401)
        self.post.assert_not_called()
