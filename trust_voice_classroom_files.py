"""Authenticated Classroom attachments. No access to legacy quarantine objects."""
import hashlib
import io
import os
import secrets
import threading
import zipfile
from datetime import datetime, timezone

from cryptography.fernet import Fernet
from fastapi import APIRouter, File, Header, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool

from database import get_db
from trust_voice_attachments import TRUST_VOICE_BUCKET, _get_attachment_client, _storage_configured
from trust_voice_classrooms import _assignment, _identity, _member, _schema
from trust_voice_classroom_quarantine import (
    MAX_FILE_SIZE, MAX_FILES_PER_ASSIGNMENT, _classroom_assignment_visible,
    _prepare_classroom_audience, check_signature, safe_name,
)
from upload_scan_gate import enabled, require_bytes_scan

router = APIRouter(prefix="/trust-voice/classroom")
PATH = "/classes/{class_id}/assignments/{assignment_id}/files"
FLOW = "CLASSROOM_QUARANTINE"
PREFIX = "classroom/verified-v1/"
_lock = threading.Lock()
_ready = False


def available():
    return (os.getenv("VERIFYD_CLASSROOM_SECURE_FILES_ENABLED") == "1"
            and os.getenv("VERIFYD_CIRCLE_CLASSROOM_ENABLED", "").lower() in {"true","1","yes","on"}
            and enabled(FLOW) and os.getenv("VERIFYD_UPLOAD_SCANNER_TRANSPORT") == "r2_production"
            and TRUST_VOICE_BUCKET == "verifyd-trust-voice-private" and _storage_configured())


@router.get("/files/health")
def health():
    return {"enabled": available(), "max_bytes": MAX_FILE_SIZE}


def prepare():
    global _ready
    _schema()
    _prepare_classroom_audience()
    with _lock:
        if _ready:
            return
        with get_db() as conn:
            cur = conn.cursor()
            # Removing work/class erases its per-file decryption key as well.
            cur.execute("""CREATE TABLE IF NOT EXISTS verifyd_circle_class_files (
                file_id TEXT PRIMARY KEY,
                assignment_id TEXT NOT NULL REFERENCES verifyd_circle_class_assignments(assignment_id) ON DELETE CASCADE,
                owner_id TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                student_id TEXT CHECK(student_id IS NULL OR student_id=owner_id),
                original_name TEXT NOT NULL, byte_size INTEGER NOT NULL CHECK(byte_size BETWEEN 1 AND 8388608),
                sha256 TEXT NOT NULL, file_key TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
                FOREIGN KEY(assignment_id,student_id) REFERENCES verifyd_circle_class_submissions(assignment_id,student_id)
                ON DELETE CASCADE)""")
            cur.execute("""CREATE INDEX IF NOT EXISTS idx_class_files_owner
                ON verifyd_circle_class_files(assignment_id,owner_id)""")
        _ready = True


def access(cur, cid, aid, user, writing=False):
    if not available():
        raise HTTPException(503, "Files unavailable")
    if writing:
        cur.execute("""SELECT assignment_id FROM verifyd_circle_class_assignments
            WHERE class_id=%s AND assignment_id=%s FOR UPDATE""", (cid, aid))
    teacher = _member(cur, cid, user)["teacher_id"] == user
    a = _assignment(cur, cid, aid)
    if not teacher and (a["status"] != "published" or
            (a["publish_at"] and a["publish_at"] > datetime.now(timezone.utc)) or
            not _classroom_assignment_visible(cur, aid, user)):
        raise HTTPException(404, "Assignment unavailable")
    if not teacher and writing:
        cur.execute("""INSERT INTO verifyd_circle_class_submissions(assignment_id,student_id)
            VALUES (%s,%s) ON CONFLICT DO NOTHING""", (aid,user))
    cur.execute("""SELECT status FROM verifyd_circle_class_submissions
        WHERE assignment_id=%s AND student_id=%s""" + (" FOR UPDATE" if writing else ""), (aid,user))
    work = cur.fetchone()
    editable = a["status"] == "draft" if teacher else not work or work["status"] == "draft"
    cur.execute("""SELECT COUNT(*) AS total FROM verifyd_circle_class_files
        WHERE assignment_id=%s AND owner_id=%s""", (aid,user))
    return user, teacher, editable and cur.fetchone()["total"] < MAX_FILES_PER_ASSIGNMENT


def lookup(cid, aid, auth, fid=None):
    if not available():
        raise HTTPException(503, "Files unavailable")
    actor = _identity(auth)
    prepare()
    with get_db() as conn:
        cur = conn.cursor()
        user, teacher, editable = access(cur,cid,aid,actor)
        fields = "f.file_id,f.original_name,f.byte_size,i.handle AS owner_handle,f.student_id IS NULL AS material"
        if fid is not None:
            fields += ",f.file_key,f.sha256"
        cur.execute("SELECT " + fields + """ FROM verifyd_circle_class_files f
            JOIN verifyd_identities i ON i.id=f.owner_id
            LEFT JOIN verifyd_circle_class_submissions s
                ON s.assignment_id=f.assignment_id AND s.student_id=f.student_id
            WHERE f.assignment_id=%s AND (f.student_id IS NULL OR f.student_id=%s
                OR (%s AND s.status IN ('submitted','returned')))"""
            + (" AND f.file_id=%s" if fid is not None else " ORDER BY f.created_at"),
            (aid,user,teacher) + ((fid,) if fid is not None else ()))
        if fid is None:
            return {"enabled": True, "can_upload": bool(editable), "files": [dict(x) for x in cur.fetchall()]}
        row = cur.fetchone()
        if not row:
            raise HTTPException(404, "File unavailable")
        return row


@router.get(PATH)
def listing(class_id: str, assignment_id: str, response: Response, authorization: str = Header(None)):
    response.headers["Cache-Control"] = "private, no-store"
    return lookup(class_id, assignment_id, authorization)


def validate(name, data):
    if not 0 < len(data) <= MAX_FILE_SIZE:
        raise HTTPException(413, "Invalid file size")
    check_signature(name, data)
    if name.lower().endswith(".docx"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                items = archive.infolist()
                if (len(items) <= 1000 and sum(i.file_size for i in items) <= 32*1024*1024
                        and {"word/document.xml","[Content_Types].xml"} <= set(archive.namelist())
                        and all(not i.flag_bits & 1 and not i.filename.lower().endswith((".bin",".exe",".js"))
                                and not i.filename.startswith("/") and ".." not in i.filename.split("/")
                                for i in items) and archive.testzip() is None):
                    return
        except Exception:
            pass
        raise HTTPException(415, "Unsupported Word document")


def store(cid, aid, auth, name, data, expected):
    fid = secrets.token_hex(24)
    key = Fernet.generate_key()
    client = _get_attachment_client()
    obj = dict(Bucket=TRUST_VOICE_BUCKET, Key=PREFIX+fid)
    try:
        client.put_object(**obj, Body=Fernet(key).encrypt(data), ContentType="application/octet-stream")
    except Exception:
        raise HTTPException(503, "Storage unavailable") from None
    try:
        actor = _identity(auth)
        with get_db() as conn:
            cur = conn.cursor()
            user, teacher, allowed = access(cur,cid,aid,actor,True)
            if not allowed or (user,teacher) != expected:
                raise HTTPException(409, "Upload unavailable")
            cur.execute("""INSERT INTO verifyd_circle_class_files
                (file_id,assignment_id,owner_id,student_id,original_name,byte_size,sha256,file_key)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                (fid,aid,user,None if teacher else user,name,len(data),hashlib.sha256(data).hexdigest(),key.decode()))
    except Exception:
        client.delete_object(**obj)
        raise
    return {"file_id":fid}


def preflight(cid,aid,auth):
    if not available():
        raise HTTPException(503, "Files unavailable")
    actor = _identity(auth)
    prepare()
    with get_db() as conn:
        user,teacher,allowed = access(conn.cursor(),cid,aid,actor)
        if not allowed:
            raise HTTPException(409, "Upload unavailable")
        return user,teacher


@router.post(PATH)
async def upload(class_id: str, assignment_id: str, file: UploadFile = File(...), authorization: str = Header(None)):
    expected = await run_in_threadpool(preflight,class_id,assignment_id,authorization)
    name = safe_name(file.filename)
    data = await file.read(MAX_FILE_SIZE+1)
    await run_in_threadpool(validate,name,data)
    if await require_bytes_scan(FLOW,data) is not True:
        raise HTTPException(503, "Scan unavailable")
    return await run_in_threadpool(store,class_id,assignment_id,authorization,name,data,expected)


@router.get(PATH+"/{file_id}")
def download(class_id: str, assignment_id: str, file_id: str, authorization: str = Header(None)):
    row = lookup(class_id,assignment_id,authorization,file_id)
    try:
        stream = _get_attachment_client().get_object(Bucket=TRUST_VOICE_BUCKET,Key=PREFIX+row["file_id"])["Body"]
        try:
            data = Fernet(row["file_key"].encode()).decrypt(stream.read(2*MAX_FILE_SIZE))
        finally:
            stream.close()
    except Exception:
        raise HTTPException(503, "File unavailable") from None
    if len(data) != row["byte_size"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise HTTPException(503, "File unavailable")
    lookup(class_id,assignment_id,authorization,file_id)
    return Response(data,media_type="application/octet-stream",headers={
        "Cache-Control":"private, no-store", "X-Content-Type-Options":"nosniff",
        "Content-Disposition":'attachment; filename="' + safe_name(row["original_name"]) + '"'})

