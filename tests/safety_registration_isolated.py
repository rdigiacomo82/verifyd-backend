"""Exercise Safety registration against an EMPTY, disposable loopback Postgres.

Run with SAFETY_TEST_ISOLATED=1 and TEST_PG_DSN pointing to that database.
All provider transports are captured and network sockets blocked. Never run
this inside a shared process or with an application database.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import socket
import sys
import types
from urllib import request
from urllib.parse import urlsplit

from fastapi import HTTPException
import psycopg2


class Mail:
    def __init__(self):
        self.calls = []
        self.down = set()

    def send(self, payload):
        address, = payload["to"]
        assert address.endswith("@example.invalid") or address == "support@vfvid.com"
        self.calls.append(payload)
        if address in self.down:
            raise OSError("simulated outage")
        return {"id": "fake-" + str(len(self.calls))}

    def urlopen(self, req, timeout):
        assert req.full_url == "https://api.resend.com/emails"
        payload = json.loads(req.data)
        payload["key"] = req.get_header("Idempotency-key")
        self.response = self.send(payload)
        return self

    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self, *_):
        return json.dumps(self.response).encode()

    @property
    def last(self):
        return self.calls[-1]


def denied(status, function, *args):
    try:
        function(*args)
    except HTTPException as exc:
        assert exc.status_code == status, exc.detail
        return exc.detail
    raise AssertionError(function.__name__ + " should have rejected this request")


def setup():
    if not __debug__ or os.getenv("SAFETY_TEST_ISOLATED") != "1":
        raise RuntimeError("Use an isolated test process with assertions enabled")
    dsn = os.environ["TEST_PG_DSN"]
    url = urlsplit(dsn)
    if url.scheme != "postgresql" or url.hostname != "127.0.0.1" or url.query or url.fragment:
        raise RuntimeError("A local, disposable test database is required")
    parsed = psycopg2.extensions.parse_dsn(dsn)
    if parsed.get("host") != "127.0.0.1" or set(parsed) - {"user","password","host","port","dbname"}:
        raise RuntimeError("Unexpected connection parameters")
    for key in list(os.environ):
        if key.startswith(("PG", "VERIFYD_", "RESEND_")):
            del os.environ[key]
    with psycopg2.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("""SELECT 1 FROM pg_tables WHERE schemaname NOT LIKE 'pg_%'
                           AND schemaname<>'information_schema' LIMIT 1""")
            if cur.fetchone():
                raise RuntimeError("Refusing to run on a nonempty database")
    conn.close()
    os.environ.update(DATABASE_URL=dsn, VERIFYD_SAFETY_TRAINING_OPERATOR_IDS="owner",
                      RESEND_API_KEY="synthetic-no-route", VERIFYD_TRUST_VOICE_ENABLED="1")
    for feature in ("TRAINING","MANAGED_ROSTER","FAMILY_INVITES","STUDENT_DEVICE",
                    "STUDENT_EMAIL","ELECTRONIC_ACK","CHILD_ACTIVATION"):
        os.environ["VERIFYD_SAFETY_" + feature + "_ENABLED"] = "1"

    def block(*_, **__):
        raise RuntimeError("unexpected outbound connection")

    socket.socket.connect = block
    mail = Mail()
    sys.modules["resend"] = types.SimpleNamespace(Emails=mail)
    request.urlopen = mail.urlopen
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    return mail


def main():
    mail = setup()
    import database as db
    import trust_voice_identity as identity
    import trust_voice_school_safety_training as training
    import trust_voice_school_safety_consents as consent
    import trust_voice_school_safety_registration as reg
    import trust_voice_school_staff_invites as staff
    import trust_voice_school_managed_roster as roster
    import trust_voice_school_family_invitations as family
    import trust_voice_school_electronic_ack as ack
    import trust_voice_school_family_link as links
    import trust_voice_school_unified_signup as signup
    import trust_voice_school_family_onboarding as intake
    import trust_voice_school_child_activation as activation

    def sql(statement, *args):
        with db.get_db() as conn:
            cur = conn.cursor()
            cur.execute(statement, args)
            return cur.fetchall() if cur.description else []

    db.init_db()
    identity._ensure_identity_schema()
    for name in ("owner","principal","other"):
        sql("""INSERT INTO verifyd_identities
            (id,email_lower,handle,handle_lower,display_name,created_at,updated_at)
            VALUES(%s,%s,%s,%s,%s,'now','now')""", name,name+"@example.invalid",name,name,name)
    training._identity_from_bearer = lambda bearer: sql(
        "SELECT * FROM verifyd_identities WHERE id=%s", bearer)[0]
    school = reg.SchoolApplication(school_name="QA School TEST ONLY",
        district_name="Fictional District",school_address="123 Fictional Road, QA State",
        official_email="official@example.invalid",principal_name="Synthetic Principal",
        reason="Testing the school application and email handoff.")
    reg._application_schema()
    with ThreadPoolExecutor(max_workers=2) as executor:
        replies = list(executor.map(lambda _: reg.submit_school_application(school,"principal"),range(2)))
    app, = {r["application_id"] for r in replies}
    assert len(mail.calls) == 1 and mail.last["to"] == ["support@vfvid.com"]
    support_key = mail.last["key"]
    sql("""UPDATE verifyd_safety_school_application_notifications SET status='sending',
        last_attempt_at=NOW()-INTERVAL '20 minutes' WHERE application_id=%s""", app)
    assert reg.retry_owner_notifications("owner")["attempted"] == 1
    assert mail.last["key"] == support_key
    assert reg.retry_owner_notifications("owner")["attempted"] == 0
    decision = reg.ReviewDecision(decision="approve",internal_test_school=True,
                                  review_note="Synthetic QA approval")
    denied(403,reg.review_school_application,app,decision,"other")
    sid = reg.review_school_application(app,decision,"owner")["school_id"]
    assert mail.last["to"] == ["principal@example.invalid"]
    decision_key = mail.last["key"]
    sql("""UPDATE verifyd_safety_school_decision_notifications SET status='sending',
        last_attempt_at=NOW()-INTERVAL '20 minutes' WHERE application_id=%s""", app)
    assert reg.retry_principal_decision_notifications("owner")["attempted"] == 1
    assert mail.last["key"] == decision_key
    sql("DELETE FROM verifyd_safety_school_decision_notifications WHERE application_id=%s",app)
    assert reg.retry_principal_decision_notifications("owner")["attempted"] == 0
    historical = reg.submit_school_application(school,"other")["application_id"]
    sql("DELETE FROM verifyd_safety_school_application_notifications WHERE application_id=%s",historical)
    assert reg.retry_owner_notifications("owner")["attempted"] == 0
    for flag in ("MANAGED_ROSTER","FAMILY_INVITE","STUDENT_DEVICE","STUDENT_EMAIL","ELECTRONIC_ACK"):
        os.environ["VERIFYD_SAFETY_"+flag+"_SCHOOL_IDS"] = sid
    consent.accept_signoff(sid,consent.SignoffInput(kind="school",accepted=True,
                            policy_version=consent.POLICY_VERSION),"principal")

    def rapid_taps(fn, data):
        assert fn(data)["retry_after_seconds"] == 60
        count = len(mail.calls)
        for _ in range(6):
            assert 0 < denied(429,fn,data)["retry_after_seconds"] <= 60
        assert len(mail.calls) == count
        return mail.last["subject"].split()[0]

    employee = "employee@example.invalid"
    invite = staff.StaffInvite(staff_name="Synthetic Staff",official_email=employee,
        position="Teacher",principal_verified_employment_and_authority=True,access_kind="staff")
    mail.down.add(employee)
    assert staff.create_staff_invite(sid,invite,"principal")["retry_available"]
    mail.down.clear()
    assert staff.create_staff_invite(sid,invite,"principal")["delivery_status"] == "accepted_by_provider"
    denied(409,staff.create_staff_invite,sid,invite,"principal")
    code = re.search('school-staff=([^"]+)',mail.last["html"])[1]
    rapid_taps(staff.staff_invite_email_code,staff.StaffInviteCode(invitation_code=code))
    assert sql("SELECT otp_requests FROM verifyd_safety_staff_invites WHERE revoked_at IS NULL")[0]["otp_requests"] == 1

    rows = [dict(local_ref=f"TEST-{i:03}",first_name="Example",last_name="Student",
                 student_email=f"child{i}@example.invalid",primary_guardian_email=f"guard{i}@example.invalid")
            for i in range(1,45)]
    preview = roster.preview_managed_roster(sid,roster.ManagedRosterPreview(students=rows),"principal")
    roster.commit_managed_roster(sid,roster.ManagedRosterCommit(
        preview_id=preview["preview_id"],confirm_pending_only=True),"principal")
    approvals = [dict(local_ref=r["local_ref"],method="school_authority",
        evidence_ref="Evidence_"+r["local_ref"],authority_reference="QA File Reference",
        individually_verified=True) for r in rows[:3]]
    roster.approve_managed_school_enrollment(sid,roster.SchoolAuthorizationBatch(
        approvals=approvals,principal_confirms_evidence_on_file=True,school_use_only=True),"principal")
    assert not sql("SELECT * FROM verifyd_safety_guardian_ready_notices")

    def save(items):
        contacts = [dict(local_ref=r["local_ref"],guardian_name="QA Guardian",
                         guardian_email=r["primary_guardian_email"]) for r in items]
        family.save_school_family_contact_drafts(sid,family.SavedFamilyContacts(
            contacts=contacts,school_verified_emails_and_relationships=True),"principal")

    def send_saved():
        return family.send_saved_family_invitations(sid,family.SendSavedInvitations(
            local_refs=[r["local_ref"] for r in rows[:3]],principal_confirms_recipient_list=True),"principal")

    save(rows)
    mail.down.update({"guard1@example.invalid","guard2@example.invalid"})
    partial = send_saved()
    assert not partial["ok"] and partial["sent"] == 1 and partial["failed"] == 2
    mail.down.clear()
    retried = send_saved()
    assert retried["sent"] == 2 and retried["existing_invitations"] == 1
    assert send_saved()["sent"] == 0
    assert {m["to"][0] for m in mail.calls[-2:]} == {"guard1@example.invalid","guard2@example.invalid"}
    invite_id = retried["invitations"][-1]["invitation_id"]
    original = re.search('family-invite=([^"]+)',mail.last["html"])[1]
    original_request = family.InvitationCode(invitation_code=original)
    resend = family.ResendInvitation(principal_confirms_address=True)

    def replace():
        sql("UPDATE verifyd_safety_family_invitations SET last_sent_at=NOW()-INTERVAL '3 minutes' WHERE invite_id=%s",invite_id)
        return family.resend_school_family_invitation(sid,invite_id,resend,"principal")

    mail.down.add("guard2@example.invalid")
    assert not replace()["prior_invitation_link_revoked"]
    mail.down.clear()
    rapid_taps(family.request_invitation_email_otp,original_request)
    assert sql("SELECT otp_requests FROM verifyd_safety_family_invitations WHERE invite_id=%s",
               invite_id)[0]["otp_requests"] == 1
    assert replace()["prior_invitation_link_revoked"]
    fresh = re.search('family-invite=([^"]+)',mail.last["html"])[1]
    denied(403,family.request_invitation_email_otp,original_request)
    sql("UPDATE email_otp SET created_at=(NOW()-INTERVAL '3 minutes')::text")
    pin = rapid_taps(family.request_invitation_email_otp,family.InvitationCode(invitation_code=fresh))
    claim = family.verify_family_invitation(family.VerifyInvitation(invitation_code=fresh,email_code=pin))
    family.confirm_family_claim(family.ConfirmFamily(claim_session=claim["claim_session"],
                                relationship_confirmed=True,acknowledge_school_safety_policy=True))
    assert not sql("SELECT * FROM verifyd_safety_guardian_ready_notices")
    batch = family.FinalBatchApproval(invite_ids=[invite_id],independently_verified_family_relationships=True)
    denied(403,family.approve_family_invitation_batch,sid,batch,"other")
    assert family.approve_family_invitation_batch(sid,batch,"principal")["guardian_ready_emails_queued"] == 1
    mail.down.add("guard2@example.invalid")
    assert ack.dispatch_schoolwide_mail_once()["guardian_ready_emails"]["retry"] == 1
    ready_key = mail.last["key"]
    mail.down.clear()
    sql("UPDATE verifyd_safety_guardian_ready_notices SET available_at=NOW()")
    assert ack.dispatch_schoolwide_mail_once()["guardian_ready_emails"]["accepted"] == 1
    assert mail.last["key"] == ready_key and "Example Student" not in mail.last["text"]
    assert ack.dispatch_schoolwide_mail_once()["guardian_ready_emails"]["accepted"] == 0

    def campaign(items):
        return ack.send_schoolwide_campaign(sid,ack.Campaign(local_refs=[r["local_ref"] for r in items],
            school_confirmed_guardian_recipient_assignments=True,principal_confirms_send=True),"principal")

    def history():
        result = ack.schoolwide_invitation_history(sid,"principal")
        return {r["local_ref"]: r for r in result["students"]}

    denied(403,ack.schoolwide_invitation_history,sid,"other")
    members = rows[3:43]
    denied(422,campaign,rows[3:])
    result = campaign(members)
    assert result["queued"] == 40 and result["pending"] == 30
    assert campaign(members)["queued"] == 0
    snapshot = history()
    assert sum(len(r["accepted_recipient_emails"]) for r in snapshot.values()) == 10
    assert sum(len(r["pending_recipient_emails"]) for r in snapshot.values()) == 30
    for cumulative in (15,30,40):
        for _ in range(2):
            ack.dispatch_schoolwide_mail_once(sid,20)
        assert sql("SELECT count(*) AS n FROM verifyd_safety_family_mail_queue WHERE status='accepted'")[0]["n"] == cumulative
        sql("UPDATE verifyd_safety_family_mail_ledger SET created_at=created_at-INTERVAL '25 hours'")
        sql("UPDATE verifyd_safety_family_mail_queue SET available_at=NOW()")
    assert campaign(members)["queued"] == 0
    sibling = {**rows[-1],"primary_guardian_email":members[0]["primary_guardian_email"]}
    save([sibling])
    snapshot = history()
    assert not snapshot[sibling["local_ref"]]["accepted_recipient_emails"]
    assert snapshot[members[0]["local_ref"]]["accepted_recipient_emails"] == [sibling["primary_guardian_email"]]
    assert campaign([sibling])["queued"] == 1
    assert campaign([sibling])["queued"] == 0
    links.rotate_school_registration_link(sid,links.SchoolLinkRotation(principal_confirms_new_link=True),"principal")
    assert not any(r["accepted_recipient_emails"] or r["pending_recipient_emails"] for r in history().values())
    assert campaign(members)["queued"] == 40
    assert campaign(members)["queued"] == 0
    jobs = ack.family_mail_delivery_status(sid,"principal")["jobs"]
    assert sum(j["link_current"] for j in jobs) == 40 and len(jobs) == 81
    pending = next(r for r in history().values() if r["pending_recipient_emails"])
    backup = dict(local_ref=pending["local_ref"],slot=2,guardian_name="Synthetic Backup",
                  guardian_email="backup@example.invalid")
    family.save_school_family_contact_drafts(sid,family.SavedFamilyContacts(
        contacts=[backup],school_verified_emails_and_relationships=True),"principal")
    row = history()[pending["local_ref"]]
    assert row["total_guardian_emails"] == 2 and row["pending_recipient_emails"] == pending["pending_recipient_emails"]
    links.rotate_school_registration_link(sid,links.SchoolLinkRotation(principal_confirms_new_link=True),"principal")
    assert not any(r["accepted_recipient_emails"] or r["pending_recipient_emails"] for r in history().values())
    assert not any(j["link_current"] for j in ack.family_mail_delivery_status(sid,"principal")["jobs"])

    parent = "parent@example.invalid"
    children = [dict(handle="SyntheticChild",display_label="Child")]
    application = signup.UnifiedFamilyApplication(school_id=sid,email=parent,email_code=db.create_otp(parent),
        parent_handle="SyntheticParent",parent_display_name="Synthetic Parent",children=children,
        parental_authority_acknowledged=True,supervised_creation_consent=True)
    assert signup.open_schools()["schools"] == []
    denied(404,signup.register_family,application)
    denied(404,intake.submit,intake.Intake(school_id=sid,children=children,
            parental_authority_acknowledged=True),"other")
    os.environ["VERIFYD_SAFETY_CHILD_ACTIVATION_SCHOOL_IDS"] = sid
    assert signup.open_schools()["schools"][0]["school_id"] == sid
    request_id = signup.register_family(application)["children"][0]["request_id"]
    mail.down.add(parent)
    verified = activation.verify_child(sid,request_id,activation.SchoolVerify(
        independently_verified=True,verification_note="Synthetic review only"),"principal")
    assert verified["activated"] and verified["parent_completion_email"]["status"] == "failed"
    mail.down.clear()
    retry = activation.ApprovalEmailRetry(request_ids=[request_id])
    denied(403,activation.retry_parent_approval_email,sid,retry,"other")
    for status in ("sent","already_sent"):
        response = activation.retry_parent_approval_email(sid,retry,"principal")
        assert response["parent_completion_email"]["status"] == status
    print("Registration, role, recovery, quota and activation checks passed. All mail was captured.")


if __name__ == "__main__":
    main()
