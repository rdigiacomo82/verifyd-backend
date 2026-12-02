"""Isolated student invitation schema and disabled-feature route gate."""
import os
from urllib.parse import urlparse
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
import database
import trust_voice_school_student_email as email
from trust_voice_identity import _ensure_identity_schema

url = urlparse(database.DATABASE_URL)
assert url.hostname == "127.0.0.1" and url.path == "/verifyd_legacy_ci"
assert not os.environ.get("RESEND_API_KEY")
assert not email._registration_invites_enabled()
# Initialize the real upstream identity schema in the disposable database.
_ensure_identity_schema()
email._schema()
email._schema()  # idempotency
with database.get_db() as conn:
    cur=conn.cursor()
    cur.execute("SELECT to_regclass('public.verifyd_safety_student_registration_invites') AS name")
    assert cur.fetchone()["name"]
    cur.execute("SELECT count(*) AS n FROM verifyd_safety_student_registration_invites")
    assert cur.fetchone()["n"] == 0

app=FastAPI()
app.include_router(email.router)
root="/trust-voice/school-safety/student-devices/email/schools/"
with TestClient(app) as client, patch.object(email,"_send_registration_invitation") as send:
    payload={"student_id":"synthetic-child","school_verified_student_email":True}
    response=client.post(root+"synthetic-school/registration-invitations",json=payload)
    assert response.status_code==503, response.text
    assert response.json()["detail"]["error"]=="student_registration_invitations_disabled"
    response=client.post(root+"other-school/registration-invitations",json=payload)
    assert response.status_code==403, response.text
    send.assert_not_called()
with database.get_db() as conn:
    cur=conn.cursor()
    cur.execute("SELECT count(*) AS n FROM verifyd_safety_student_registration_invites")
    assert cur.fetchone()["n"]==0
database.close_db_pool()
print("PASS: real PostgreSQL additive invitation schema; disabled and outside-school routes rejected; zero invitation rows or sends")
