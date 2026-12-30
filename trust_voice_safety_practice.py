"""Time-limited direct calls between paired devices in synthetic Safety schools.

Mount before school_live_comms_router. Every school path is literal. No ordinary
identity, school, enrollment, delivery, messaging or alert table is consulted.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import hmac
import os
import re
from time import time
from typing import Literal
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response
from pydantic import BaseModel, Field

import trust_voice_practice_media as media

router = APIRouter(prefix="/trust-voice/school-safety", include_in_schema=False)
CUTOFF = int(datetime(2027, 1, 21, 5, tzinfo=timezone.utc).timestamp())
SITES = {
    "vizor-school": ("https://vizor-safety.vfvid.com", "vizor_", "VIZ", "VIZOR Practice School"),
    "leveldata-school": ("https://leveldata-safety.vfvid.com", "leveldata_", "LVD", "Level Data Practice School"),
    "upd-school": ("https://upd-safety.vfvid.com", "upd_", "UPD", "UPD Consulting Practice School"),
    "midtown-school": ("https://midtown-safety.vfvid.com", "midtown_", "MCG", "Midtown Consulting Group Practice School"),
    "otop-school": ("https://otop-safety.vfvid.com", "otop_", "OTP", "One to One Plus Practice School"),
    "learn-school": ("https://learn-safety.vfvid.com", "learn_", "LRN", "Learn21 Practice School"),
    "veracity-school": ("https://veracity-safety.vfvid.com", "veracity_", "VRC", "Veracity Practice School"),
    "resultant-school": ("https://resultant-safety.vfvid.com", "resultant_", "RSL", "Resultant Practice School"),
    "docunav-school": ("https://docunav-safety.vfvid.com", "docunav_", "DNV", "DocuNav Solutions Practice School"),
    "cpsi-school": ("https://cpsi-safety.vfvid.com", "cpsi_", "CPS", "CPSI Practice School"),
    "captech-school": ("https://captech-safety.vfvid.com", "captech_", "CTS", "Capitol Tech Solutions Practice School"),
    "mcci-school": ("https://mcci-safety.vfvid.com", "mcci_", "MCI", "MCCi Practice School"),
    "ondatasuite-school": ("https://ondatasuite-safety.vfvid.com", "ondatasuite_", "ODS", "OnDataSuite Practice School"),
    "edana-school": ("https://edana-safety.vfvid.com", "edana_", "EDA", "Education Analytics Practice School"),
    "vivacity-school": ("https://vivacity-safety.vfvid.com", "vivacity_", "VIV", "Vivacity Tech Practice School"),
    "pstech-school": ("https://pstech-safety.vfvid.com", "pstech_", "PST", "PSTechGroup Practice School"),
    "clg-school": ("https://clg-safety.vfvid.com", "clg_", "CLG", "Computer Logic Group Practice School"),
    "schoolfront-school": ("https://schoolfront-safety.vfvid.com", "schoolfront_", "SF", "SchoolFront Practice School"),
    "novus-school": ("https://novus-safety.vfvid.com", "novus_", "NI", "Novus Insight Practice School"),
    "ptg-school": ("https://ptg-safety.vfvid.com", "ptg_", "PTG", "PTG Practice School"),
    "demo-school": ("https://school-demo.vfvid.com", "schooldemo_", "Demo", "VeriFYD Practice School"),
    "ccs-school": ("https://ccs-safety.vfvid.com", "ccs_", "CCS", "CCS Practice School"),
}
# SHA-256 of the randomly generated high-entropy access addresses.
# The corresponding site's active account and expiry are also mandatory.
ALLOWED = {'vizor-school': {'admin': '646d8762fddc08ba29b925c63f56b1b8b0b2b27b58b546f84ddb0dda139ff77a',
                      'guardian': '66fe56474aeb024cbd55615d181b451e74e70d58eeb858feb4f1ad462f40365e',
                      'principal': '010f1cddc20d82d93d1f305abcffdff385b91c8fe2389ce4918d426bb9b4df96',
                      'student': '1a621fda1a5c432706903d57e037b0e710e0fffde0ceb17b9d1636ec0f50f36a'},
 'leveldata-school': {'admin': '58b3ce0fdc16ac63d3b0f087b80af89fc620d16dc5b9038aae7528e9d5473bff',
                      'guardian': 'b3d5dcff5c82d16def34bc03cca9f44631f049f654cd9d117f034c5523be4b7f',
                      'principal': '4eeb098f8d0684e4e9d593ba778fa22d1d2496bd6b0e5a02f2012b95993cb19f',
                      'student': 'ed1459e6b0e9a6e4c97fdd326af4a3e31c8c1442541b6f7565f84218b26a9b89'},
 'upd-school': {'admin': '86b5cc009685a3830a11f8d55a3725c92f80cca5110964407a2c281441875d92',
                      'guardian': 'c409256f757bbe8afaf61294e42e864e8262d7b62daae888a30892ad92095453',
                      'principal': '258d5f41e009f06e6b47dd14762a004566c95d0ab3fb8761a3b8923fb0fdb6b3',
                      'student': '177f882c642f150f99559c75b62a0bf5187fbc0cae5a48785211d2d5b764251b'},
 'midtown-school': {'admin': 'd535b871409d86e07368ea55d0cc1220a84233a636efc2fb987fe0740d2e8d00',
                      'guardian': '20eaba9ec088ffa1124c2b208dfbacdf27eb9626690bc78646107719157a323d',
                      'principal': '85ab744a6c31f36882d90fee9d5ac3fe9161b8677451c8d97ed1528498fd4fb4',
                      'student': 'f3973115b15a55bdae279d5b9395571e3c6bf17dcea4df6a4fcbe24c09b54929'},
 'otop-school': {'admin': '10416db8caaf6b1b7fd1fbdd9c60a5bbc0e8e78c82bd26942a99fdeec2568031',
                      'guardian': 'e80fd60c1a21ae2606be35edc5362be163157884039aed6e67abb5dce878e780',
                      'principal': 'bf82fd7b374a241203e689307b839e6318139722a3339a730a7bfaee58e96d90',
                      'student': '749bb2a718f6cf439f1474227072a6d1b4ff4b5ce250bb760d18c34a505844e8'},
 'learn-school': {'admin': '16c1e645fc27057885fd690e89fe0158dd8e36f82c457e7f389ceb6444b2d978',
                      'guardian': '726ec11f80a83b324f7dd4e877312699ab7c97c9dbfc1cbc2d6195fcde00120d',
                      'principal': '095a757efb1239c228edd4beccadd1d0d3a60807aefe04d77bab550c20d995d2',
                      'student': 'a53d1ee380e213d708ed0d15c500732b4a2dd28fc3eb49d2f7f269f6c7a37827'},
 'veracity-school': {'admin': '630b2b4c0e23f0530804cc2187e20f3a17f039f2ffe440a6cc4941ef014b066d',
                      'guardian': '87a7dc0a9248b02a5354b77629604ebe2c8927b0a8042b3d7afc3afc1f4cef98',
                      'principal': 'c390556c33caf380daa5d55d3c6c58100093924658450b18cda39c6a429f4d91',
                      'student': '19854b2ccf627caaaa8ebfbdb196775bab67838aa312c16a53645349260de99c'},
 'resultant-school': {'admin': 'e5b11d72ef5e47db24636f91b14d19a1ad27f60ee5c76f87fbc813ef84a65a84',
                      'guardian': '90813234229b03374a3ca00b34711b7d2f1e6e439b79a2405f1ead18a53a4e33',
                      'principal': 'c11c6ed13ef1f60b3e1f67e970c862e85804bd8016d74f03f571b22ded00891d',
                      'student': '3f2fa425c8df6984d4643450e7a26c7cc58d67882e9da5104fe35ddce97ed15f'},
 'docunav-school': {'admin': '66151b748411c04eaf3d491c3e2288f426da6cd63a339a879db8de82f55f664b',
                      'guardian': '99283196964aba5e3afe9dcdb1db59d3598288611c82b41fbf204f7916e1e5f1',
                      'principal': 'f47f60679e25abc0067a7395e5ff57d8017303d9914ba001f867222562fa4bfa',
                      'student': 'f39e47a6f1d86b3090ef7fb3df708f7c0e852e48b153d4a3643b877be37a2097'},
 'cpsi-school': {'admin': 'f24186a7601581d5e2ddfc3373c1233214e7cc3f2ca197acf939b05c594efb85',
                      'guardian': '82db3c08a43692981f50ca6f5aa65ea352f4a2fb8e20c54f64b7ac8a9694a251',
                      'principal': 'a538cd54a665e343c7e8761a9f58b4ad628a65084142359cb19565fd637611ef',
                      'student': 'a655d265065f0b5a5e2b2dac31586e712acb84ad1d269204a041e9e0f4f3d900'},
 'captech-school': {'admin': '42dbaee65917ae3f9f5e100185cd611970cd0dd588f1e93bb44c1f45b7cfbfe3',
                      'guardian': 'b4b9139c94bac6614e0c0f4b33ee3808a7901d9671129a0044ab3f544e54c18e',
                      'principal': '2285219ef1088b1ec40ec02e95fe321e506a95b35195ed8e5917dacfb663d31f',
                      'student': '5110d425ce1253ab7d67cac1c117ba020ce532ea9bfddd9f40ebaeb9c118260b'},
 'mcci-school': {'admin': '58e8453ad71ec8ad2a35f7ca41f4b45112d3ef5580a593fbc520f09441eb05b5',
                      'guardian': '785323f001ecb77c9bcd8c7487d9dc3708b4f4180a9c7a7941d1e289aff6a694',
                      'principal': '2047a69b2323b37e3f8d4fc81f3b64355f652a077177f8f70ab807daa8a1694f',
                      'student': '7aa2d739bc5b0743dfe39664d03ebde9aaa3d5175424d459b00b147c7e0a1508'},
 'ondatasuite-school': {'admin': '9bb3287f9ed7d9ee7734aaed31bf27c2f8607eafafa5024fe9bf98d10dae19a0',
                      'guardian': '8d08fd3fd7f3e9978570d6995121f17ad9ec490e9f057c6b445c11eb9947ace8',
                      'principal': '81286737d5cff7fcb70c4c2e5c404c4ae2267fb365d4789c306ee64d32b990e0',
                      'student': '9ada6d2687a6a6725fb5aeae2b5be847ccb3daa344f98e6a6b8a4ee30240ecff'},
 'edana-school': {'admin': 'ae408deae7afec2a4811db1e2fdccd6e89c359e15c081e4b3f891a8b8c85f95b',
                      'guardian': '725ed5c626c42bbcf51f633e402bc910dee7dd8f5dce7abe8ddc8423274f4601',
                      'principal': '274221ae4055f947688670580631335549d1a4b7ec0ff3a4f84601a13fc84d71',
                      'student': 'd5689e284adc968bb6d87c093e0a4b787d54c316e3092cd7fb2325284c517dee'},
 'vivacity-school': {'admin': '69f5ef8ffabd3b1af497e82d2a2854971eaa15a3d04b99df59a90f1f38ff48df',
                      'guardian': '74a78115ae256e44d1bb7338e58445111053875f7b83af3c5bf511624167af23',
                      'principal': '50d62614f9e930c53b936c8bb902a4bf83eb8b8e8b6bb3f1658c985e4b0118e6',
                      'student': '8025e5dc5433349ed63dba7271bf214623b11efd3161ac542423ecaf9bf11ebe'},
 'pstech-school': {'admin': 'a3fc64f1e500a958e30d2f480a1ceee766043f42af812ad647388d293293e197',
                      'guardian': '44766a96b7436ff4fed07a2dfde203b035d60614586624a770d3b2aabd866bd9',
                      'principal': 'da1edb86d1f7c515b09e49ddb069efe8c0481e300f8523adfe8e4cbf22c7aa20',
                      'student': 'd5463d70fdf36887879cc8bfb96b56774ede8919bb6b71973994818ca89c74fb'},
 'clg-school': {'admin': '1e46740838c173be54846b1d2dc90e4048898d0da93b1c38e758d68d4e65b8d2',
                      'guardian': 'f11510b6e4e6c2167e302ff8579ebca474e12294623569166362c6d79cf2420d',
                      'principal': 'e48f135c7b6e7318efbd3eabeb2b323ee213a2d5beccdd0591a5b4f35a20c61b',
                      'student': 'ffd9e2173a5d5d688451e000b6fc32c0859969d80b9660eb6c263925cce4a7f9'},
 'schoolfront-school': {'admin': '6ec9f44250aceae668a63f1e43af3346ab34fc9e76237805ee5ce940d68aca84',
                      'guardian': '0c62ea8f5c743bf477996ea0be5e1148c73521c663341d7633355313f7803c43',
                      'principal': '86b086e08c31eac4d0513c0809f53e4647e64b25936f56bb09b90b87b56e9971',
                      'student': 'dae09fc72600ff7b3e5832b4b22838a412e50cdf86583300febfe9211edb1ce2'},
 'novus-school': {'admin': 'c88fbb2a24460aabfdf29259d50c10fd4e6b716c97312c2fe6dcdc83bf719e09',
                      'guardian': '75654c47666fcc6554eeb7ef7c7d2ab1ab0eb46264d3c2c54d1b1164cecb3f18',
                      'principal': 'c67943d7fa989dc5576fae270b23c8f5368a9d4bd7646ecee8fd66d95d4c338d',
                      'student': 'f2c41f2561f642c766638fde04048af04b8cd41611e50f1920feb526505d51d2'},
 'ptg-school': {'admin': '2f60cfdf7115d7efb75913adeb1206f2cac90c3ace9bcdc4bce96bff441a1a0a',
                'guardian': '4d11a20f65e8a9caffd770058b292289b2afbc64d55f3955bc4d628eb18b805f',
                'principal': '23f6533981ac356014bcfde4a3a988dd8f22c46f9c31a1b30b42c0b6117687c2',
                'student': '5d28c6e3a88d9fc6bb782f498ac51d0047a77c6bded78ca04f7d84e91281fe2c'},
 'ccs-school': {'admin': '03f167c9aacd1a329accebfab2ee458d7b0e2551afe582aec8571892d0d71443',
                'guardian': '6f7d6eeff3b1710d049c4788a062a924e6acbca35c18b767e18742d30570ccc3',
                'principal': 'a5445adc843572a28f831aa08d3e9bd656d5d5fc5c8ba23e47a966fd4931a1bf',
                'student': 'f73433391d6b1fdf9266465552001986064c003d465b2b93e4231ece21e4f095'},
 'demo-school': {'admin': 'f5c48aa4cd9745617cf167759bedd492b7d9371d91f758acaac22fda9b16c562',
                 'guardian': '9ee113cbadbb371556086e64169d305a63c552152d5afcd149a83cd2755500b4',
                 'principal': 'f1fb3cc1bb63e9f98954912e9acd3efd0c3641e8067c2129bc66263c74448f97',
                 'student': '56ed1d820b0788e59a7821bbad19ab3d8c6b25659453cef2ce37a4e475a1553b'}}
PAIRS = {"principal": "admin", "admin": "principal", "guardian": "student", "student": "guardian"}
LABEL = {"principal": "Principal", "admin": "Principal Admin", "guardian": "Guardian", "student": "Student"}
_schema_ready = False


def _error(status, reason="practice_access_required"):
    raise HTTPException(status, detail={"error": reason}, headers={"Cache-Control": "no-store"})


def _digest(value):
    return sha256(value.encode()).hexdigest()


def _now():
    return int(time())


def _handle(school, role):
    return SITES[school][2] + role.title()


@contextmanager
def _db(write=False):
    from database import get_db
    global _schema_ready
    if not _schema_ready:
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('safety_practice_schema_v1'))")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_practice_sessions (
                ref TEXT PRIMARY KEY, school TEXT NOT NULL, member TEXT NOT NULL,
                issued BIGINT NOT NULL, until_s BIGINT NOT NULL)""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_practice_devices (
                school TEXT NOT NULL, member TEXT NOT NULL, installation TEXT UNIQUE NOT NULL,
                ref TEXT UNIQUE NOT NULL REFERENCES verifyd_practice_sessions(ref) ON DELETE CASCADE,
                transport TEXT NOT NULL, token_hash TEXT UNIQUE NOT NULL, encrypted TEXT NOT NULL,
                device_hash TEXT UNIQUE NOT NULL, PRIMARY KEY(school,member))""")
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_practice_calls (
                id TEXT PRIMARY KEY, school TEXT NOT NULL, owner_role TEXT NOT NULL,
                src TEXT NOT NULL, dst TEXT NOT NULL, request_id TEXT NOT NULL,
                media TEXT NOT NULL, state TEXT NOT NULL, created BIGINT NOT NULL,
                until_s BIGINT NOT NULL, UNIQUE(src,request_id))""")
        _schema_ready = True
    with get_db() as conn:
        cur = conn.cursor()
        if write:
            # Tiny bounded population. Serialize changes across replicas, never
            # holding the lock while contacting a media, push or account service.
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('safety_practice_write_v1'))")
            now = _now()
            cur.execute("DELETE FROM verifyd_practice_sessions WHERE until_s<=%s", (now,))
            cur.execute("DELETE FROM verifyd_practice_calls WHERE created<%s", (now-43200,))
        yield cur


def _auth(request, school=None, device=False):
    values = request.headers.getlist("authorization")
    keys = request.headers.getlist("x-verifyd-call-device")
    if _now() >= CUTOFF or request.headers.getlist("x-verifyd-safety-session"):
        _error(401)
    if device and not values and len(keys) == 1 and re.fullmatch("[0-9a-f]{64}", keys[0]):
        return True, _digest(keys[0])
    if len(values) != 1 or keys:
        _error(401)
    prefix = SITES[school][1] if school else "(?:ccs_|schooldemo_|ptg_|schoolfront_|novus_|clg_|pstech_|vivacity_|edana_|ondatasuite_|mcci_|captech_|cpsi_|docunav_|resultant_|veracity_|learn_|otop_|midtown_|upd_|leveldata_|vizor_)"
    if not re.fullmatch("Bearer " + prefix + "[a-f0-9]{64}", values[0]):
        _error(401)
    return False, _digest(values[0][7:])


def _session(cur, school, auth):
    device, digest = auth
    sql = """SELECT s.ref,s.school,s.member,s.until_s,d.installation,d.transport,d.token_hash
             FROM verifyd_practice_sessions s LEFT JOIN verifyd_practice_devices d ON d.ref=s.ref
             WHERE s.until_s>%s AND """
    cur.execute(sql + ("d.device_hash=%s" if device else "s.ref=%s"), (_now(), digest))
    person = cur.fetchone()
    if not person or (school and person["school"] != school) or _now() >= CUTOFF:
        _error(401)
    return person


def _peer(cur, school, role):
    cur.execute("""SELECT d.ref,d.transport,d.encrypted,s.until_s FROM verifyd_practice_devices d
                   JOIN verifyd_practice_sessions s ON d.ref=s.ref
                   WHERE d.school=%s AND d.member=%s AND s.until_s>%s""", (school, PAIRS[role], _now()))
    return cur.fetchone()


def _stop(cur, ref, tasks):
    cur.execute("""SELECT school,id FROM verifyd_practice_calls WHERE state='accepted'
                   AND (src=%s OR dst=%s)""", (ref, ref))
    for row in cur.fetchall():
        tasks.add_task(media.close_room, row["school"], row["id"])
    cur.execute("""UPDATE verifyd_practice_calls SET state='ended',until_s=%s
                   WHERE (src=%s OR dst=%s) AND state IN ('ringing','accepted')""", (_now(), ref, ref))
    cur.execute("DELETE FROM verifyd_practice_devices WHERE ref=%s", (ref,))


@router.post("/practice/app-entry")
def app_entry(body: dict, response: Response):
    response.headers["Cache-Control"] = "no-store"
    address = body.get("email")
    if not isinstance(address, str) or len(address) > 96 or set(body) != {"email"} or _now() >= CUTOFF:
        _error(401)
    address = address.strip().lower()
    match = re.fullmatch(r"(principal|admin|guardian|student)\.[a-z2-7]{26}@(school-demo|ccs|ptg|schoolfront|novus|clg|pstech|vivacity|edana|ondatasuite|mcci|captech|cpsi|docunav|resultant|veracity|learn|otop|midtown|upd|leveldata|vizor)\.test", address)
    if not match:
        _error(401)
    role = match[1]
    school = "demo-school" if match[2] == "school-demo" else match[2] + "-school"
    if not hmac.compare_digest(_digest(address), ALLOWED[school][role]):
        _error(401)
    origin, prefix, _, _ = SITES[school]
    try:
        result = httpx.post(origin + "/practice/entry", json={"email": address},
                            headers={"Origin": origin}, follow_redirects=False, timeout=6)
        if result.status_code in (401, 403):
            _error(401)
        data = result.json() if result.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        _error(503, "practice_service_unavailable")
    if not isinstance(data, dict) or data.get("ok") is not True or type(data.get("expires")) is not int:
        _error(503, "practice_service_unavailable")
    token = data.get("token")
    now = _now()
    until = min(CUTOFF, now + 43200, data["expires"] // 1000)
    if not isinstance(token, str) or not re.fullmatch(prefix + "[a-f0-9]{64}", token) or until <= now:
        _error(401)
    with _db(True) as cur:
        cur.execute("""SELECT count(*) AS n FROM verifyd_practice_sessions
                       WHERE school=%s AND member=%s AND issued>%s""", (school, role, now - 60))
        if cur.fetchone()["n"] >= 8:
            _error(429, "practice_sign_in_limit")
        cur.execute("""INSERT INTO verifyd_practice_sessions(ref,school,member,issued,until_s)
                       VALUES (%s,%s,%s,%s,%s)""", (_digest(token), school, role, now, until))
    return {"ok": True, "token": token, "expires": until * 1000, "school_id": school}


@router.post("/practice/logout")
def logout(request: Request, tasks: BackgroundTasks):
    auth = _auth(request)
    with _db(True) as cur:
        _stop(cur, auth[1], tasks)
        cur.execute("DELETE FROM verifyd_practice_sessions WHERE ref=%s", (auth[1],))
    return {"ok": True}


class Invite(BaseModel, extra="forbid"):
    request_id: UUID
    recipient_id: str = Field(min_length=1, max_length=64)
    media: Literal["audio", "video"]
    foreground_only: Literal[False] = False


def _view(row):
    school, role = row["school"], row["owner_role"]
    state = row["state"]
    if state in ("ringing", "accepted") and row["until_s"] <= _now():
        state = "ended"
    return {"id": row["id"], "media": row["media"], "state": state, "response_room_id": None,
            "foreground_only": False, "caller_name": LABEL[role], "caller_role": LABEL[role],
            "caller_handle": "@" + _handle(school, role), "caller_school": SITES[school][3],
            "expires_at": datetime.fromtimestamp(row["until_s"], timezone.utc).isoformat()}


def _find(cur, person, call_id):
    cur.execute("""SELECT * FROM verifyd_practice_calls WHERE school=%s AND id=%s
                   AND (src=%s OR dst=%s)""", (person["school"], str(call_id), person["ref"], person["ref"]))
    row = cur.fetchone()
    if not row:
        _error(404, "practice_call_not_found")
    return row


def _set_state(cur, row, state, until):
    cur.execute("UPDATE verifyd_practice_calls SET state=%s,until_s=%s WHERE id=%s", (state, until, row["id"]))
    return _view(dict(row, state=state, until_s=until))


def _device(body):
    transport, token = body.get("transport"), body.get("token")
    if (transport not in ("fcm", "voip-production", "voip-sandbox") or not isinstance(token, str)
            or not re.fullmatch(r"[A-Za-z0-9_:.-]{32,4096}", token)
            or set(body) - {"transport", "token", "client_build", "background_refresh"}):
        _error(422, "invalid_practice_device")
    if transport != "fcm":
        if not re.fullmatch(r"(?:[a-fA-F0-9]{2}){16,128}", token):
            _error(422, "invalid_practice_device")
        token = token.lower()
    return transport, token


def _routes(school):
    routes = APIRouter(prefix="/schools/" + school)

    @routes.put("/call-devices/{installation}")
    def register(request: Request, response: Response, installation: UUID, body: dict):
        from trust_voice_native_calls import _token_cipher
        response.headers["Cache-Control"] = "no-store"
        auth = _auth(request, school)
        transport, token = _device(body)
        with _db(True) as cur:
            person = _session(cur, school, auth)
            ref, role, inst = person["ref"], person["member"], str(installation)
            token_hash = _digest(token)
            cur.execute("""SELECT ref,installation FROM verifyd_practice_devices
                WHERE (school=%s AND member=%s) OR installation=%s OR token_hash=%s""",
                        (school, role, inst, token_hash))
            if any(r["ref"] != ref or r["installation"] != inst for r in cur.fetchall()):
                _error(409, "practice_device_in_use")
            cipher = _token_cipher()
            material = "\0".join(("safety-practice-v1", school, role, ref, inst, transport, token_hash))
            secret = os.environ["VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY"].encode()
            credential = hmac.new(secret, material.encode(), sha256).hexdigest()
            encrypted = cipher.encrypt(token.encode()).decode()
            cur.execute("""INSERT INTO verifyd_practice_devices
                (school,member,installation,ref,transport,token_hash,encrypted,device_hash)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (school,member) DO UPDATE SET transport=excluded.transport,
                  token_hash=excluded.token_hash,encrypted=excluded.encrypted,device_hash=excluded.device_hash""",
                        (school, role, inst, ref, transport, token_hash, encrypted, _digest(credential)))
        return {"ok": True, "registered": True, "call_device": credential}

    @routes.delete("/call-devices/{installation}")
    def unregister(request: Request, tasks: BackgroundTasks, installation: UUID):
        auth = _auth(request, school)
        with _db(True) as cur:
            person = _session(cur, school, auth)
            if person["installation"] == str(installation):
                _stop(cur, person["ref"], tasks)
        return {"ok": True, "registered": False}

    @routes.get("/calls/readiness")
    def readiness(request: Request, response: Response):
        response.headers["Cache-Control"] = "no-store"
        auth = _auth(request, school)
        with _db() as cur:
            person = _session(cur, school, auth)
            role = person["member"]
            other = PAIRS[role]
            peer = _peer(cur, school, role)
        configured = bool(peer and media.ready(peer["transport"]))
        local = bool(person["transport"] and media.ready(person["transport"]))
        return {"ok": True, "school_id": school, "enabled": True, "authorized": True,
                "provider_configured": {"android": media.ready("fcm"), "ios": media.ready("voip-production")},
                "self_registered": bool(person["installation"]), "available": local and configured,
                "media_configured": local, "test_call_scope": True,
                "contacts": [{"role": other, "handle": _handle(school, other), "label": LABEL[other],
                              "native_registered": bool(peer), "provider_configuration_present": configured}]}

    @routes.get("/calls/incoming")
    def incoming(request: Request, response: Response):
        response.headers["Cache-Control"] = "no-store"
        auth = _auth(request, school)
        with _db() as cur:
            person = _session(cur, school, auth)
            cur.execute("""SELECT * FROM verifyd_practice_calls WHERE school=%s AND dst=%s
                           AND state='ringing' AND until_s>%s""", (school, person["ref"], _now()))
            return {"ok": True, "invitations": [_view(row) for row in cur.fetchall()]}

    @routes.post("/calls")
    def invite(request: Request, body: Invite):
        from trust_voice_native_calls import _token_cipher
        auth = _auth(request, school)
        with _db(True) as cur:
            person = _session(cur, school, auth)
            role, ref, now = person["member"], person["ref"], _now()
            if body.recipient_id != "@" + _handle(school, PAIRS[role]):
                _error(403, "practice_pair_required")
            peer = _peer(cur, school, role)
            if not person["installation"] or not peer:
                _error(409, "practice_both_devices_required")
            if not media.ready(person["transport"]) or not media.ready(peer["transport"]):
                _error(503, "practice_provider_unavailable")
            rid = str(body.request_id)
            cur.execute("SELECT * FROM verifyd_practice_calls WHERE src=%s AND request_id=%s", (ref, rid))
            previous = cur.fetchone()
            if previous:
                if previous["media"] != body.media or previous["dst"] != peer["ref"]:
                    _error(409, "practice_request_conflict")
                return _view(previous)
            cur.execute("""SELECT id FROM verifyd_practice_calls WHERE school=%s AND
                           (src=%s OR dst=%s) AND state IN ('ringing','accepted') AND until_s>%s""",
                        (school, ref, ref, now))
            if cur.fetchone():
                _error(409, "practice_line_busy")
            cur.execute("""SELECT count(*) AS n FROM verifyd_practice_calls
                           WHERE school=%s AND owner_role=%s AND created>%s""", (school, role, now-60))
            if cur.fetchone()["n"] >= 6:
                _error(429, "practice_call_limit")
            until = min(now+30, person["until_s"], peer["until_s"])
            if until <= now + 1:
                _error(409, "practice_session_expiring")
            cid = str(uuid4())
            cur.execute("""INSERT INTO verifyd_practice_calls
                (id,school,owner_role,src,dst,request_id,media,state,created,until_s)
                VALUES (%s,%s,%s,%s,%s,%s,%s,'ringing',%s,%s)""",
                        (cid, school, role, ref, peer["ref"], rid, body.media, now, until))
            target = _token_cipher().decrypt(peer["encrypted"].encode()).decode()
        # Publish only after commit so an immediate native answer can succeed.
        try:
            delivered = media.push(peer["transport"], target, school, cid, body.media, until)
        except Exception:
            delivered = False
        with _db(True) as cur:
            row = _find(cur, person, cid)
            if delivered or row["state"] != "ringing":
                return _view(row)
            _set_state(cur, row, "ended", _now())
        _error(503, "practice_delivery_unconfirmed")

    @routes.get("/calls/{call_id}")
    def status(request: Request, response: Response, call_id: UUID):
        response.headers["Cache-Control"] = "no-store"
        auth = _auth(request, school, device=True)
        with _db() as cur:
            return _view(_find(cur, _session(cur, school, auth), call_id))

    @routes.post("/calls/{call_id}/{action}")
    def change(request: Request, tasks: BackgroundTasks, call_id: UUID,
               action: Literal["accept", "decline", "end"]):
        auth = _auth(request, school, device=True)
        with _db(True) as cur:
            person = _session(cur, school, auth)
            row = _find(cur, person, call_id)
            state, now = _view(row)["state"], _now()
            if action == "end":
                if state == "accepted":
                    tasks.add_task(media.close_room, school, row["id"])
                return _set_state(cur, row, "ended", now)
            if row["dst"] != person["ref"]:
                _error(403, "practice_recipient_required")
            target = "accepted" if action == "accept" else "declined"
            if state == target:
                return _view(row)
            if state != "ringing":
                _error(409, "practice_not_ringing")
            peer = _peer(cur, school, person["member"])
            if not peer or peer["ref"] != row["src"]:
                _error(409, "practice_both_devices_required")
            until = min(now+1800, person["until_s"], peer["until_s"]) if action == "accept" else now
            return _set_state(cur, row, target, until)

    @routes.post("/calls/{call_id}/media/connection")
    def connect(request: Request, response: Response, call_id: UUID, screen_share: bool = False):
        response.headers["Cache-Control"] = "no-store"
        auth = _auth(request, school, device=True)
        with _db() as cur:
            person = _session(cur, school, auth)
            row = _find(cur, person, call_id)
            if _view(row)["state"] != "accepted":
                _error(409, "practice_answer_required")
            if screen_share and row["media"] != "video":
                _error(403, "practice_video_required")
        try:
            return media.connection(school, row["id"], person["member"], row["media"], screen_share)
        except (ValueError, RuntimeError):
            _error(503, "practice_media_unavailable")

    return routes


for _school in SITES:
    router.include_router(_routes(_school))
