"""Voicemail intelligence: private, recipient-opt-in analysis and per-recipient inbox deletion.

API is intentionally limited to existing verified-network audio attachments.
No PSTN ingestion or public business endpoint is enabled in Phase 1.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel
from database import get_db
from trust_voice_messages import _identity_from_bearer
from trust_voice_attachments import (
    _require_attachment_member, _storage_configured,
    _get_attachment_client, TRUST_VOICE_BUCKET,
)
from trust_voice_attachment_validation import validate_attachment_content
from trust_voice_voicemail_risk import review_voicemail_content

log = logging.getLogger("verifyd.voice.voicemail_review")
router = APIRouter(prefix="/trust-voice/voicemail", tags=["Trust Voice Voicemail Intelligence"])
MAX_BYTES = 25 * 1024 * 1024
PREFIX = "VeriFYD_Voicemail_"
# Pilot recovery allowance: two additional consented attempts for users who
# exhausted the old 3-attempt limit during the 2026-11-05 RQ/DB pool outage.
# Remains strictly bounded and only accessible to the server-side pilot list.
MAX_REVIEW_ATTEMPTS = 5
CONSENT_VERSION = "voicemail-intelligence-2026-11-v1"


def _enabled() -> bool:
    return os.environ.get("VERIFYD_VOICEMAIL_INTELLIGENCE_ENABLED", "0").lower().strip() in {"1","true","yes","on"}


def _require_enabled() -> None:
    if not _enabled():
        raise HTTPException(404, detail={"error": "voicemail_analysis_unavailable"})


def _pilot_handles() -> set[str]:
    raw = os.environ.get("VERIFYD_VOICEMAIL_INTELLIGENCE_PILOT_HANDLES", "")
    return {x.strip().lower().lstrip("@") for x in raw.split(",") if x.strip()}


def _in_pilot(identity: dict) -> bool:
    allowed = _pilot_handles()
    # Fail closed when no approved test handles have been configured.
    # Broader rollout requires an explicit, reviewed change.
    if not allowed:
        return False
    handle = str(identity.get("handle_lower") or identity.get("handle") or "").lower().strip().lstrip("@")
    return bool(handle and handle in allowed)


def _require_pilot(identity: dict) -> None:
    if not _in_pilot(identity):
        raise HTTPException(404, detail={"error": "voicemail_analysis_unavailable"})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _schema() -> None:
    # Separate from existing messaging/attachments tables; no existing rows changed.
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS verifyd_voice_voicemail_reviews (
                attachment_id TEXT NOT NULL REFERENCES verifyd_voice_attachments(attachment_id) ON DELETE CASCADE,
                recipient_identity_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                status TEXT NOT NULL DEFAULT 'not_started',
                attempt_count INTEGER NOT NULL DEFAULT 0,
                result_json TEXT,
                deleted_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (attachment_id, recipient_identity_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_verifyd_voice_vm_reviews_recipient
            ON verifyd_voice_voicemail_reviews (recipient_identity_id, updated_at)
        """)
        cur.execute("""
            ALTER TABLE verifyd_voice_voicemail_reviews
            ADD COLUMN IF NOT EXISTS consent_mode TEXT NOT NULL DEFAULT 'legacy_per_message'
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS verifyd_voice_voicemail_consents (
                identity_id TEXT PRIMARY KEY REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                consent_version TEXT NOT NULL,
                granted BOOLEAN NOT NULL,
                consented_at TEXT,
                revoked_at TEXT,
                updated_at TEXT NOT NULL
            )
        """)


def _owner(authorization: Optional[str]) -> dict:
    return _identity_from_bearer(authorization)


def _consent_row(owner_id: str) -> dict | None:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT consent_version,granted,consented_at,revoked_at,updated_at
            FROM verifyd_voice_voicemail_consents WHERE identity_id=%s
        """, (owner_id,))
        row = cur.fetchone()
    return dict(row) if row else None


def _consent_active(owner_id: str) -> bool:
    row = _consent_row(owner_id)
    return bool(row and row.get("granted") and row.get("consent_version") == CONSENT_VERSION)


def _consent_public(row: dict | None) -> dict:
    return {
        "consent_granted": bool(
            row and row.get("granted") and row.get("consent_version") == CONSENT_VERSION
        ),
        "disclosure_version": CONSENT_VERSION,
        "transcription_provider": "OpenAI",
        "manual_analysis_only": True,
        "consented_at": row.get("consented_at") if row else None,
        "revoked_at": row.get("revoked_at") if row else None,
    }


def _incoming_voicemail(attachment_id: str, owner_id: str) -> dict:
    row = _require_attachment_member(attachment_id, owner_id)
    if not str(row.get("filename") or "").startswith(PREFIX) or str(row.get("media_category")) != "audio":
        raise HTTPException(404, detail={"error": "voicemail_not_found"})
    if str(row.get("uploader_identity_id")) == str(owner_id):
        raise HTTPException(403, detail={"error": "recipient_only"})
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT deleted_at, sender_identity_id FROM verifyd_voice_messages
            WHERE message_id=%s AND conversation_id=%s LIMIT 1
        """, (row["message_id"], row["conversation_id"]))
        msg = cur.fetchone()
    if (
        not msg
        or msg.get("deleted_at")
        or str(msg["sender_identity_id"]) == str(owner_id)
        or str(msg["sender_identity_id"]) != str(row.get("uploader_identity_id"))
    ):
        # An attachment must match the actual message sender. Do not analyze
        # unrelated audio merely because its filename resembles a voicemail.
        raise HTTPException(404, detail={"error": "voicemail_not_found"})
    return row


def _review_state(attachment_id: str, owner_id: str) -> dict | None:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT status,result_json,deleted_at,updated_at,consent_mode
            FROM verifyd_voice_voicemail_reviews
            WHERE attachment_id=%s AND recipient_identity_id=%s
        """, (attachment_id, owner_id))
        row = cur.fetchone()
    return dict(row) if row else None


def _public(row: dict | None) -> dict:
    if not row:
        return {"status": "not_started", "analysis": None}
    result = None
    if row.get("result_json"):
        try:
            result = json.loads(row["result_json"])
        except (TypeError, ValueError):
            result = None
    return {
        "status": str(row.get("status") or "not_started"),
        "analysis": result,
        "updated_at": row.get("updated_at"),
    }


def _set_state(attachment_id: str, owner_id: str, status: str, result: dict | None = None) -> bool:
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            UPDATE verifyd_voice_voicemail_reviews
            SET status=%s,result_json=%s,updated_at=%s
            WHERE attachment_id=%s AND recipient_identity_id=%s
              AND deleted_at IS NULL AND status != 'consent_revoked'
        """, (
            status, json.dumps(result, ensure_ascii=False) if result is not None else None,
            _now(), attachment_id, owner_id,
        ))
        return bool(cur.rowcount)


def _transcribe(path: str) -> str:
    """Transcribe selected message only; never persist generated WAV."""
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("transcription_not_configured")

    fd, wav_path = tempfile.mkstemp(prefix="verifyd_voicemail_transcribe_", suffix=".wav")
    os.close(fd)
    try:
        command = [
            os.environ.get("FFMPEG_BIN", "ffmpeg"), "-nostdin", "-y",
            "-hide_banner", "-loglevel", "error", "-i", path,
            "-vn", "-t", "125", "-ac", "1", "-ar", "16000", wav_path,
        ]
        run = subprocess.run(command, capture_output=True, timeout=100)
        if run.returncode != 0 or os.path.getsize(wav_path) < 200:
            raise RuntimeError("audio_conversion_failed")
        with open(wav_path, "rb") as fh:
            text = OpenAI(timeout=120).audio.transcriptions.create(
                model=os.environ.get("VERIFYD_VOICEMAIL_TRANSCRIPTION_MODEL", "gpt-transcribe"),
                file=fh,
            )
        return str(getattr(text, "text", "") or "").strip()[:12000]
    finally:
        try:
            os.unlink(wav_path)
        except OSError:
            pass


def process_voicemail_review(attachment_id: str, owner_id: str) -> dict:
    """Worker entry point. An earlier 'Delete' invalidates pending jobs."""
    temp_path = ""
    try:
        if not _enabled():
            return {"ok": False, "reason": "feature_disabled"}
        # Recheck authorization in the background worker, since pilot access
        # or the recipient's account may be revoked after RQ enqueue.
        from trust_voice_signaling import _identity_by_id
        recipient = _identity_by_id(str(owner_id))
        if not recipient or not _in_pilot(recipient):
            return {"ok": False, "reason": "pilot_access_revoked"}
        review = _review_state(attachment_id, owner_id)
        if not review or review.get("deleted_at") or review.get("status") not in {"queued", "analyzing"}:
            return {"ok": False, "reason": "not_pending"}
        if review.get("consent_mode") == "account" and not _consent_active(owner_id):
            return {"ok": False, "reason": "account_consent_revoked"}
        row = _incoming_voicemail(attachment_id, owner_id)
        if row.get("malware_status") == "blocked":
            _set_state(attachment_id, owner_id, "failed", {"error": "attachment_security_blocked"})
            return {"ok": False, "reason": "attachment_security_blocked"}
        if not _set_state(attachment_id, owner_id, "analyzing"):
            return {"ok": False, "reason": "deleted"}
        if not _storage_configured():
            raise RuntimeError("private_storage_unavailable")
        if int(row.get("size_bytes") or 0) < 200 or int(row.get("size_bytes") or 0) > MAX_BYTES:
            raise RuntimeError("voicemail_size_invalid")
        ext = str(row.get("extension") or "")
        if ext.lower() not in {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".webm"}:
            raise RuntimeError("voicemail_media_unsupported")
        fd, temp_path = tempfile.mkstemp(prefix="verifyd_private_vm_", suffix=ext)
        os.close(fd)
        _get_attachment_client().download_file(TRUST_VOICE_BUCKET, str(row["storage_key"]), temp_path)
        digest = hashlib.sha256()
        with open(temp_path, "rb") as file:
            for chunk in iter(lambda: file.read(1024*1024), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != str(row.get("sha256") or "").lower():
            raise RuntimeError("attachment_integrity_failed")
        checked = validate_attachment_content(temp_path, extension=ext, supplied_content_type="")
        if checked.get("media_category") != "audio":
            raise RuntimeError("voicemail_media_invalid")

        # A queued consented job must not send audio to an external provider
        # after the user disables the account-level feature.
        if review.get("consent_mode") == "account" and not _consent_active(owner_id):
            return {"ok": False, "reason": "account_consent_revoked"}
        transcript = ""
        transcript_status = "available"
        try:
            transcript = _transcribe(temp_path)
            if not transcript:
                transcript_status = "unavailable"
        except Exception as e:
            log.warning("Voicemail transcription unavailable, attachment_id=%s reason=%s",
                        attachment_id, type(e).__name__)
            transcript_status = "unavailable"

        from audio_detector import analyze_audio
        audio = {}
        try:
            audio = analyze_audio(temp_path) or {}
        except Exception as e:
            log.warning("Voicemail heuristic unavailable attachment_id=%s reason=%s",
                        attachment_id, type(e).__name__)
        risk = review_voicemail_content(transcript, audio)
        result = {
            "schema_version": "verifyd_voicemail_review_v1",
            "attachment_id": attachment_id,
            "source_type": "verifyd_network",
            "transcript": transcript if transcript_status == "available" else None,
            "transcript_status": transcript_status,
            "risk": risk,
            "analyzed_at": _now(),
            "advisory": "AI and spam detection are estimates, not proof of safety, identity or synthetic speech.",
        }
        # Delete is idempotent and wins against an in-flight analysis.
        # Preserve a useful blue advisory when transcription fails, but allow
        # the recipient to retry later rather than permanently caching an
        # incomplete result as if speech-to-text succeeded.
        final_status = "completed" if transcript_status == "available" else "partial"
        if review.get("consent_mode") == "account" and not _consent_active(owner_id):
            return {"ok": False, "reason": "account_consent_revoked"}
        if not _set_state(attachment_id, owner_id, final_status, result):
            return {"ok": False, "reason": "deleted_or_consent_revoked"}
        return {"ok": True, "status": final_status}
    except Exception:
        log.exception("Private voicemail review failed attachment_id=%s", attachment_id)
        _set_state(attachment_id, owner_id, "failed", {
            "message": "Voicemail analysis was unavailable. Retry later; do not assume the message is safe."
        })
        return {"ok": False, "reason": "analysis_unavailable"}
    finally:
        if temp_path:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


class AnalyzeConsent(BaseModel):
    # Older clients obtain per-voicemail informed consent through their
    # confirmation UI. New clients send {} and rely on account-level consent.
    consent_to_external_transcription: bool = False


class AccountConsentUpdate(BaseModel):
    enabled: bool
    acknowledge_external_processing: bool = False


@router.get("/consent")
def get_voicemail_account_consent(authorization: Optional[str] = Header(default=None)):
    _require_enabled()
    owner = _owner(authorization)
    _require_pilot(owner)
    _schema()
    return _consent_public(_consent_row(str(owner["id"])))


@router.put("/consent")
def update_voicemail_account_consent(
    update: AccountConsentUpdate, authorization: Optional[str] = Header(default=None),
):
    _require_enabled()
    owner = _owner(authorization)
    _require_pilot(owner)
    if update.enabled and not update.acknowledge_external_processing:
        raise HTTPException(400, detail={"error": "external_processing_acknowledgement_required"})
    _schema()
    owner_id = str(owner["id"])
    now = _now()
    with get_db() as conn:
        cur = conn.cursor()
        if update.enabled:
            cur.execute("""
                INSERT INTO verifyd_voice_voicemail_consents
                    (identity_id,consent_version,granted,consented_at,revoked_at,updated_at)
                VALUES (%s,%s,TRUE,%s,NULL,%s)
                ON CONFLICT(identity_id) DO UPDATE SET
                    consent_version=EXCLUDED.consent_version,
                    granted=TRUE,consented_at=EXCLUDED.consented_at,
                    revoked_at=NULL,updated_at=EXCLUDED.updated_at
            """, (owner_id, CONSENT_VERSION, now, now))
        else:
            cur.execute("""
                INSERT INTO verifyd_voice_voicemail_consents
                    (identity_id,consent_version,granted,consented_at,revoked_at,updated_at)
                VALUES (%s,%s,FALSE,NULL,%s,%s)
                ON CONFLICT(identity_id) DO UPDATE SET
                    granted=FALSE,revoked_at=EXCLUDED.revoked_at,
                    updated_at=EXCLUDED.updated_at
            """, (owner_id, CONSENT_VERSION, now, now))
            # The RQ worker rechecks consent. Also close queued requests
            # and prevent already-running jobs from saving a late result.
            cur.execute("""
                UPDATE verifyd_voice_voicemail_reviews
                SET status='consent_revoked', result_json=NULL, updated_at=%s
                WHERE recipient_identity_id=%s AND consent_mode='account'
                AND status IN ('queued','analyzing') AND deleted_at IS NULL
            """, (now, owner_id))
    return _consent_public(_consent_row(owner_id))


@router.get("/health")
def voicemail_intelligence_health(authorization: Optional[str] = Header(default=None)):
    effective = _enabled()
    # Only an authenticated pilot participant can see this feature as enabled.
    if effective:
        try:
            effective = _in_pilot(_owner(authorization))
        except Exception:
            effective = False
    return {
        "feature": "voicemail_intelligence",
        "enabled": effective,
        "mode": "recipient_initiated",
        "transcription_configured": bool(os.environ.get("OPENAI_API_KEY")),
        "public_business_ingestion": False,
    }


@router.get("/inbox-state")
def voicemail_inbox_state(authorization: Optional[str] = Header(default=None)):
    _require_enabled()
    owner = _owner(authorization)
    _require_pilot(owner)
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            SELECT attachment_id,status,deleted_at,result_json FROM verifyd_voice_voicemail_reviews
            WHERE recipient_identity_id=%s ORDER BY updated_at DESC LIMIT 500
        """, (str(owner["id"]),))
        rows = cur.fetchall() or []
    summaries = {}
    for record in rows:
        if record["deleted_at"] or record["status"] not in {"completed", "partial"} or not record["result_json"]:
            continue
        try:
            analysis = json.loads(record["result_json"])
            risk = analysis.get("risk") or {}
            summaries[str(record["attachment_id"])] = {
                "level": risk.get("level", "blue"),
                "title": str(risk.get("title") or "Review message")[:100],
                "explanation": str((risk.get("explanations") or [""])[0])[:170],
                "transcript_excerpt": str(analysis.get("transcript") or "")[:180],
            }
        except (ValueError, TypeError, AttributeError):
            continue
    return {
        "deleted_attachment_ids": [str(x["attachment_id"]) for x in rows if x["deleted_at"]],
        "review_statuses": {str(x["attachment_id"]): x["status"] for x in rows if not x["deleted_at"]},
        "review_summaries": summaries,
    }


@router.get("/{attachment_id}/review")
def get_voicemail_review(attachment_id: str, authorization: Optional[str] = Header(default=None)):
    _require_enabled()
    owner = _owner(authorization)
    _require_pilot(owner)
    _incoming_voicemail(attachment_id, str(owner["id"]))
    _schema()
    record = _review_state(attachment_id, str(owner["id"]))
    if record and record.get("deleted_at"):
        raise HTTPException(404, detail={"error": "voicemail_not_found"})
    return {"attachment_id": attachment_id, **_public(record)}


@router.post("/{attachment_id}/review")
def request_voicemail_review(
    attachment_id: str, consent: AnalyzeConsent,
    authorization: Optional[str] = Header(default=None),
):
    _require_enabled()
    owner = _owner(authorization)
    _require_pilot(owner)
    owner_id = str(owner["id"])
    row = _incoming_voicemail(attachment_id, owner_id)
    if row.get("malware_status") == "blocked":
        raise HTTPException(422, detail={"error": "attachment_security_blocked"})
    _schema()
    account_consent = _consent_active(owner_id)
    if not account_consent and not consent.consent_to_external_transcription:
        raise HTTPException(403, detail={"error": "account_voicemail_consent_required"})
    # Legacy per-message affirmative consent remains compatible until old
    # clients have been upgraded. It is NOT stored as permanent account consent.
    consent_mode = "account" if account_consent else "legacy_per_message"
    if not os.environ.get("OPENAI_API_KEY"):
        raise HTTPException(503, detail={"error": "transcription_not_configured"})
    now = _now()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO verifyd_voice_voicemail_reviews
                (attachment_id,recipient_identity_id,status,created_at,updated_at)
            VALUES (%s,%s,'not_started',%s,%s)
            ON CONFLICT (attachment_id,recipient_identity_id) DO NOTHING
        """, (attachment_id, owner_id, now, now))
        cur.execute("""
            SELECT status,deleted_at,attempt_count FROM verifyd_voice_voicemail_reviews
            WHERE attachment_id=%s AND recipient_identity_id=%s FOR UPDATE
        """, (attachment_id, owner_id))
        existing = cur.fetchone()
        if not existing or existing.get("deleted_at"):
            raise HTTPException(404, detail={"error": "voicemail_not_found"})
        if existing["status"] in {"queued", "analyzing", "completed"}:
            return {"ok": True, "queued": False, "status": existing["status"]}
        if int(existing["attempt_count"] or 0) >= MAX_REVIEW_ATTEMPTS:
            raise HTTPException(429, detail={"error": "analysis_retry_limit"})
        cur.execute("""
            UPDATE verifyd_voice_voicemail_reviews
            SET status='queued',result_json=NULL,attempt_count=attempt_count+1,
                consent_mode=%s,updated_at=%s
            WHERE attachment_id=%s AND recipient_identity_id=%s AND deleted_at IS NULL
        """, (consent_mode, now, attachment_id, owner_id))
    try:
        import redis
        from rq import Queue
        queue = Queue(
            os.environ.get("VERIFYD_TRUST_VOICE_ANALYSIS_QUEUE", "verifyd"),
            connection=redis.from_url(os.environ["REDIS_URL"]),
        )
        queue.enqueue(process_voicemail_review, attachment_id, owner_id,
                      job_timeout=600, result_ttl=600, failure_ttl=3600)
    except Exception:
        log.exception("Voicemail analysis queue unavailable attachment_id=%s", attachment_id)
        _set_state(attachment_id, owner_id, "failed", {
            "message": "Voicemail analysis queue unavailable. You can retry later."
        })
        raise HTTPException(503, detail={"error": "analysis_queue_unavailable"})
    return {"ok": True, "queued": True, "status": "queued"}


@router.delete("/{attachment_id}")
def delete_voicemail_for_recipient(
    attachment_id: str, authorization: Optional[str] = Header(default=None),
):
    """Remove from THIS user's inbox across devices, preserving the sender's copy.

    This is not a claim of physical erasure from R2; retention/purge needs its
    own separately audited operation.
    """
    _require_enabled()
    owner = _owner(authorization)
    _require_pilot(owner)
    owner_id = str(owner["id"])
    _incoming_voicemail(attachment_id, owner_id)
    _schema()
    now = _now()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO verifyd_voice_voicemail_reviews
            (attachment_id,recipient_identity_id,status,result_json,deleted_at,created_at,updated_at)
            VALUES (%s,%s,'deleted',NULL,%s,%s,%s)
            ON CONFLICT (attachment_id,recipient_identity_id) DO UPDATE SET
               status='deleted',result_json=NULL,deleted_at=EXCLUDED.deleted_at,
               updated_at=EXCLUDED.updated_at
        """, (attachment_id, owner_id, now, now, now))
    return {"ok": True, "removed_from_recipient_inbox": True, "audio_deleted_from_storage": False}


@router.post("/{attachment_id}/restore")
def restore_voicemail_for_recipient(
    attachment_id: str, authorization: Optional[str] = Header(default=None),
):
    _require_enabled()
    owner = _owner(authorization)
    _require_pilot(owner)
    owner_id = str(owner["id"])
    _incoming_voicemail(attachment_id, owner_id)
    _schema()
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("""
            UPDATE verifyd_voice_voicemail_reviews SET status='not_started',
                result_json=NULL,deleted_at=NULL,updated_at=%s
            WHERE attachment_id=%s AND recipient_identity_id=%s
        """, (_now(), attachment_id, owner_id))
    return {"ok": True, "restored": True}
