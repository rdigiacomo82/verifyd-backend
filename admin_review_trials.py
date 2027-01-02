"""One non-renewing exercise per review queue. No real accounts or application rows.

Only server configuration can provision these samples. No request can create
a sample, supply a recipient or select the sample path for an actual case.
"""
import logging
import os
import re
import uuid

from fastapi import HTTPException

from database import get_db
from nova_alerts import _send

THERAPY = "test_therapy_review_01"
HANDLE = "test_handle_review_01"
TEST_HANDLES = {"therapy": "TherapyReviewQA", "handle": "dbdhandleqa"}
_IDS = {"therapy": THERAPY, "handle": HANDLE}
log = logging.getLogger(__name__)


def addresses():
    return tuple(os.getenv("VERIFYD_TRIAL_"+key+"_EMAIL","").strip().lower()
                 for key in ("THERAPY","HANDLE"))


def enabled():
    therapy, handle = addresses()
    return (therapy != handle and all(re.fullmatch(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]+",addr)
            for addr in (therapy, handle)) and
            os.getenv("VERIFYD_THERAPY_VALIDATOR_ENABLED","").lower() in ("1","true","on","yes")
            and bool(os.getenv("VERIFYD_DASHBOARD_REVIEW_EMAIL","").strip()))


def schema(cur):
    cur.execute("SELECT pg_advisory_xact_lock(541821553)")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_dashboard_trials (
        product TEXT PRIMARY KEY CHECK(product IN ('therapy','handle')),
        applicant_email TEXT NOT NULL, submitted_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','approved','rejected','information','withdrawn')),
        decided_at TIMESTAMPTZ, reviewer TEXT
    )""")
    cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_dashboard_trial_mail (
        product TEXT NOT NULL REFERENCES verifyd_dashboard_trials(product) ON DELETE CASCADE,
        event TEXT NOT NULL CHECK(event IN ('alert','decision')),
        delivery_id TEXT NOT NULL UNIQUE, recipient TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), due_at TIMESTAMPTZ DEFAULT NOW(),
        attempts INTEGER NOT NULL DEFAULT 0, receipt TEXT, accepted_at TIMESTAMPTZ,
        PRIMARY KEY(product,event)
    )""")


def _queue(cur, product, event, address):
    cur.execute("""INSERT INTO verifyd_dashboard_trial_mail
        (product,event,delivery_id,recipient) VALUES(%s,%s,%s,%s)
        ON CONFLICT(product,event) DO NOTHING""", (product,event,str(uuid.uuid4()),address))


def seed(cur, therapy_email, handle_email):
    from trust_voice_admin import dashboard_review_email
    from protected_handles import SUPPORT
    if not enabled() or addresses() != (therapy_email,handle_email):
        return
    for product, email, reviewer in (("therapy",therapy_email,dashboard_review_email()),
                                     ("handle",handle_email,SUPPORT)):
        cur.execute("""INSERT INTO verifyd_dashboard_trials(product,applicant_email)
            VALUES (%s,%s) ON CONFLICT(product) DO NOTHING RETURNING product""", (product,email))
        if cur.fetchone():
            _queue(cur, product, "alert", reviewer)


def start():
    if not enabled():
        return
    with get_db() as conn:
        cur = conn.cursor()
        schema(cur)
        seed(cur, *addresses())
    return deliver()


def card(cur, product):
    if not enabled():
        return []
    cur.execute("SELECT to_regclass('public.verifyd_dashboard_trials') AS installed")
    if not cur.fetchone()["installed"]:
        return []
    cur.execute("""SELECT t.applicant_email,t.submitted_at,m.accepted_at FROM verifyd_dashboard_trials t
        LEFT JOIN verifyd_dashboard_trial_mail m ON m.product=t.product AND m.event='alert'
        WHERE t.product=%s AND t.status='pending'""", (product,))
    x = cur.fetchone()
    if not x:
        return []
    if product == "therapy":
        return [dict(identity_id=THERAPY,handle=TEST_HANDLES["therapy"],display_name="TEST · Therapy review",
            account_name="Simulated adult applicant",professional_role="TEST · Speech-Language Pathologist",
            specialty="Admin review exercise",organization="TEST · No real practice",
            licensing_board="Simulation only",license_jurisdiction="TEST",license_number="TEST-ONLY",
            npi=None,account_status="test",email_verified=False,status="pending",is_test=True,
            submitted_at=x["submitted_at"].isoformat(),test_email=x["applicant_email"],
            screening="test",can_review=True)]
    return [dict(id=HANDLE,name=TEST_HANDLES["handle"],email=x["applicant_email"],state="pending",
        notified=x["accepted_at"] is not None,approval_block=None,is_test=True,evidence=dict(
        organization="TEST · Organization review",category="Other",representative="Test representative",
        role="Simulation only",jurisdiction="TEST",registration="TEST-ONLY",
        evidence="Admin exercise. Approval sends a test email only. No handle is reserved or activated."))]


def record(cur, product, actor, action, submitted_at=None):
    if not enabled() or product not in _IDS:
        raise HTTPException(404,"Test case unavailable.")
    states={"approve":"approved","reject":"rejected"}
    if product=="handle":
        states["information"]="information"
    if action not in states:
        raise HTTPException(422,"Unsupported test action.")
    cur.execute("""SELECT submitted_at,applicant_email FROM verifyd_dashboard_trials
        WHERE product=%s AND status='pending' FOR UPDATE""",(product,))
    x=cur.fetchone()
    if not x or (product=="therapy" and x["submitted_at"].isoformat()!=submitted_at):
        raise HTTPException(409,"Test already decided or changed.")
    cur.execute("""UPDATE verifyd_dashboard_trials SET status=%s,reviewer=%s,decided_at=NOW()
        WHERE product=%s""",(states[action],actor,product))
    _queue(cur,product,"decision",x["applicant_email"])
    return states[action]


def withdraw(cur, product, actor, confirm_handle, submitted_at=None):
    if not enabled() or product not in _IDS:
        raise HTTPException(404, "Test case unavailable.")
    if confirm_handle != "@" + TEST_HANDLES[product]:
        raise HTTPException(409, "Check the test handle and refresh the pending list.")
    cur.execute("SELECT pg_advisory_xact_lock(541821553)")
    cur.execute("""SELECT submitted_at FROM verifyd_dashboard_trials
        WHERE product=%s AND status='pending' FOR UPDATE""", (product,))
    row = cur.fetchone()
    if not row or (product == "therapy" and row["submitted_at"].isoformat() != submitted_at):
        raise HTTPException(409, "Test already decided or changed.")

    # An existing two-row exercise table predates withdrawal. Upgrade only its
    # known check constraint on first use, inside this same transaction.
    cur.execute("""SELECT 1 FROM pg_constraint
        WHERE conrelid='verifyd_dashboard_trials'::regclass
          AND conname='verifyd_dashboard_trials_status_check' AND contype='c'
          AND position('withdrawn' in pg_get_constraintdef(oid))=0""")
    if cur.fetchone():
        cur.execute("""ALTER TABLE verifyd_dashboard_trials
            DROP CONSTRAINT verifyd_dashboard_trials_status_check,
            ADD CONSTRAINT verifyd_dashboard_trials_status_check
            CHECK (status IN ('pending','approved','rejected','information','withdrawn'))""")
    cur.execute("""UPDATE verifyd_dashboard_trials
        SET status='withdrawn',reviewer=%s,decided_at=NOW() WHERE product=%s""",
                (actor, product))
    cur.execute("""UPDATE verifyd_dashboard_trial_mail SET due_at=NULL
        WHERE product=%s AND event='alert' AND receipt IS NULL""", (product,))


def _claim(product=None):
    with get_db() as conn:
        cur=conn.cursor()
        cur.execute("""SELECT m.product,m.event,m.delivery_id,m.recipient,t.status
            FROM verifyd_dashboard_trial_mail m JOIN verifyd_dashboard_trials t USING(product)
            WHERE m.receipt IS NULL AND m.due_at<=NOW() AND m.created_at>NOW()-interval '23 hours'
              AND (m.event='decision' OR t.status='pending')
              AND (%s='' OR (m.product=%s AND m.event='decision'))
            ORDER BY m.created_at LIMIT 1 FOR UPDATE OF m SKIP LOCKED""",(product or "",product or ""))
        row=cur.fetchone()
        if row:
            cur.execute("""UPDATE verifyd_dashboard_trial_mail SET attempts=attempts+1,
                due_at=CASE WHEN attempts>=6 THEN NULL ELSE NOW()+interval '2 minutes' END
                WHERE delivery_id=%s""",(row["delivery_id"],))
        return row


def _send_one(row):
    name=row["product"].title()
    key="admin-test/"+row["delivery_id"]
    if row["event"]=="alert":
        subject="[TEST] VeriFYD "+name+" application awaiting review"
        text=("A TEST application is ready for your review. Sign in and open the card marked TEST. "
              "No account or permissions will change.\n\nhttps://vfvid.com/admin?section="+row["product"])
    elif row["product"]=="therapy" and row["status"]=="approved":
        from therapy_approval_mail import send_confirmation
        return send_confirmation(row["recipient"],key,test=True)
    else:
        outcome={"approved":"approved","rejected":"declined","information":"needs more information"}[row["status"]]
        subject="[TEST] VeriFYD "+name+" application "+outcome
        text=("The simulated "+name+" application was reviewed. Test result — "+outcome+
              ". This is a test only. No account, handle, or professional access was granted.")
    return _send(row["recipient"],subject,text,key)


def deliver(product=None):
    if not enabled():
        return 0
    accepted=0
    for _ in range(1 if product else 4):
        try:
            row=_claim(product)
            if not row:
                break
            receipt=_send_one(row)
            if not receipt:
                continue
            with get_db() as conn:
                conn.cursor().execute("""UPDATE verifyd_dashboard_trial_mail SET receipt=%s,
                    accepted_at=NOW(),due_at=NULL WHERE delivery_id=%s""",(receipt,row["delivery_id"]))
            accepted+=1
        except Exception:
            log.warning("Test review mail pending")
            break
    return accepted


def delivery_status(product):
    if deliver(product):
        return "accepted"
    return "queued"
