"""Opt-in shared worksheet tools. Keep drafts, reviewed work and live scratch space separate."""
import hashlib
import json
import secrets
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Literal

from cryptography.fernet import Fernet
from fastapi import APIRouter, File, Header, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from database import get_db
import trust_voice_classrooms as classroom
import trust_voice_therapy_practice as therapy
import trust_voice_classroom_files as files
from upload_scan_gate import require_bytes_scan

router = APIRouter(prefix="/trust-voice/study-studio")
PATH = "/{area}/{group}/{task}"
Area = Literal["classroom", "therapy"]
Kind = Literal["pdf", "audio", "video"]
MAX = 8 * 1024 * 1024
PREFIX = "study-studio/verified-v1/"
SCHEMAS = {
    "classroom": ("verifyd_circle_class_assignments", "verifyd_circle_class_submissions", "assignment_id", "student_id"),
    "therapy": ("verifyd_therapy_tasks", "verifyd_therapy_responses", "task_id", "client_id"),
}
_lock = threading.Lock()
_ready = set()


def prepare(area):
    if area in _ready:
        return
    with _lock:
        if area in _ready:
            return
        if area == "classroom":
            classroom._schema()
            classroom._prepare_classroom_audience()
        else:
            therapy._schema()
        parent, work, tid, uid = SCHEMAS[area]
        table = "verifyd_studio_" + area
        with get_db() as db:
            cur = db.cursor()
            cur.execute(f"""CREATE TABLE IF NOT EXISTS {table} (
                task TEXT NOT NULL REFERENCES {parent}({tid}) ON DELETE CASCADE,
                actor TEXT NOT NULL REFERENCES verifyd_identities(id) ON DELETE CASCADE,
                learner TEXT CHECK(learner IS NULL OR learner=actor),
                kind TEXT NOT NULL CHECK(kind IN ('pdf','video','audio','notes','live')),
                version TEXT NOT NULL, content TEXT NOT NULL, expires TIMESTAMPTZ,
                PRIMARY KEY(task,actor,kind),
                FOREIGN KEY(task,learner) REFERENCES {work}({tid},{uid}) ON DELETE CASCADE)""")
            cur.execute(f"CREATE INDEX IF NOT EXISTS {table}_expiry ON {table}(expires) WHERE expires IS NOT NULL")
        _ready.add(area)


def denied():
    raise HTTPException(404, "Workspace unavailable")


def identify(area, auth):
    return (classroom if area == "classroom" else therapy)._identity(auth)


def role(cur, area, group, task, actor):
    if area == "classroom":
        owner = classroom._member(cur, group, actor)["teacher_id"]
        row = classroom._assignment(cur, group, task)
        if owner != actor:
            if (row["status"] != "published" or
                    (row["publish_at"] and row["publish_at"] > datetime.now(timezone.utc)) or
                    not classroom._classroom_assignment_visible(cur, task, actor)):
                denied()
            classroom._approved_teacher(owner, cur)
    else:
        owner = therapy._membership(cur, group, actor)["professional_id"]
        if owner == actor:
            cur.execute("SELECT task_id FROM verifyd_therapy_tasks WHERE task_id=%s AND program_id=%s AND author_id=%s",
                        (task, group, actor))
            if not cur.fetchone():
                denied()
        else:
            therapy._visible_task(cur, group, task, actor)
    return owner


@contextmanager
def access(area, group, task, auth, participant="", writing=False, live=False):
    actor = identify(area, auth)
    prepare(area)
    table = "verifyd_studio_" + area
    with get_db() as db:
        cur = db.cursor()
        owner = role(cur, area, group, task, actor)
        manager = actor == owner
        target = participant or actor
        if target != actor:
            if not manager or role(cur, area, group, task, target) != owner:
                denied()
            cur.execute("SELECT id FROM verifyd_identities WHERE id=%s AND status='active'", (target,))
            if not cur.fetchone():
                denied()
        elif manager and live:
            denied()
        status = None
        if target != owner:
            _, work, tid, uid = SCHEMAS[area]
            if writing and not manager:
                cur.execute(f"INSERT INTO {work}({tid},{uid}) VALUES (%s,%s) ON CONFLICT DO NOTHING",
                            (task,target))
            cur.execute(f"SELECT status FROM {work} WHERE {tid}=%s AND {uid}=%s" +
                        (" FOR UPDATE" if writing else ""), (task,target))
            status = (cur.fetchone() or {}).get("status","draft")
            if manager and not live and (writing or status not in ("submitted","returned")):
                denied()
            if writing and not live and status != "draft":
                raise HTTPException(409,"Work is locked")
        yield cur, table, actor, owner, target, status


class Mark(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    page: StrictInt = Field(ge=1,le=500)
    tool: Literal["pen","highlight","text"]
    points: list[tuple[float,float]] = Field(min_length=1,max_length=512)
    text: str = Field(default="",max_length=500)

    @field_validator("points")
    @classmethod
    def bounded(cls, points):
        if any(not (0 <= x <= 1 and 0 <= y <= 1) for x,y in points):
            raise ValueError("Point outside page")
        return points


class Sheet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    marks: list[Mark] = Field(default_factory=list,max_length=300)
    note: str = Field(default="",max_length=4000)
    page: StrictInt = Field(default=1,ge=1,le=500)
    version: str = Field(default="", max_length=64)

    def content(self):
        raw = self.model_dump_json(exclude={"version"})
        if len(raw.encode()) > 96000:
            raise HTTPException(413, "Use fewer marks")
        return raw


def read_sheet(row):
    return {**json.loads(row["content"]), "version":row["version"]} if row else Sheet().model_dump()


def write(cur, table, task, actor, learner, kind, raw, version, active=False):
    token = secrets.token_hex(16)
    expiry = "NOW()+INTERVAL '15 minutes'" if active else "NULL"
    if version:
        cur.execute(f"""UPDATE {table} SET version=%s,content=%s,expires={expiry}
            WHERE task=%s AND actor=%s AND kind=%s AND version=%s
            AND (expires IS NULL OR expires>NOW()) RETURNING version""",
                    (token, raw, task, actor, kind, version))
    else:
        cur.execute(f"""INSERT INTO {table}(task,actor,learner,kind,version,content,expires)
            VALUES (%s,%s,%s,%s,%s,%s,{expiry}) ON CONFLICT DO NOTHING RETURNING version""",
                    (task, actor, learner, kind, token, raw))
    if not cur.fetchone():
        raise HTTPException(409, "Changed elsewhere. Reload before editing.")
    return {"version": token}


@router.get(PATH)
def workspace(area:Area, group:str, task:str, response:Response, participant:str="", authorization:str=Header(None)):
    response.headers["Cache-Control"]="private, no-store"
    with access(area,group,task,authorization,participant) as (cur,table,actor,owner,target,status):
        cur.execute(f"""SELECT kind,version,content FROM {table} WHERE task=%s AND
            ((actor=%s AND kind='pdf') OR (actor=%s AND kind IN ('audio','video','notes')))""",
                    (task, owner, target))
        rows = {r["kind"]:r for r in cur.fetchall()}
        return {"manager":actor==owner, "status":status, "uploads":files.available(),
                "notes":read_sheet(rows.pop("notes",None)),
                "assets":{k:{"version":r["version"],"size":json.loads(r["content"])["size"]} for k,r in rows.items()}}


@router.put(PATH+"/notes")
def notes(area:Area, group:str, task:str, data:Sheet, authorization:str=Header(None)):
    with access(area,group,task,authorization,writing=True) as (cur,table,actor,owner,_,status):
        if actor==owner:
            denied()
        return write(cur,table,task,actor,actor,"notes",data.content(),data.version)


@router.get(PATH+"/sessions")
def sessions(area:Area,group:str,task:str,response:Response,authorization:str=Header(None)):
    response.headers["Cache-Control"]="private, no-store"
    with access(area,group,task,authorization) as (cur,table,actor,owner,_,status):
        if actor!=owner:
            denied()
        cur.execute(f"""SELECT s.actor,i.handle FROM {table} s JOIN verifyd_identities i ON i.id=s.actor
            WHERE s.task=%s AND kind='live' AND expires>NOW() AND i.status='active' LIMIT 100""",(task,))
        active=[]
        for row in cur.fetchall():
            try:
                if role(cur, area, group, task, row["actor"])==owner:
                    active.append(dict(row))
            except HTTPException as exc:
                if exc.status_code not in (403,404):
                    raise
        return {"sessions":active}


@router.get(PATH+"/live")
def board(area:Area, group:str, task:str, response:Response, participant:str="", since:str="", authorization:str=Header(None)):
    response.headers["Cache-Control"]="private, no-store"
    with access(area,group,task,authorization,participant,live=True) as (cur,table,actor,owner,target,status):
        cur.execute(f"SELECT content,version FROM {table} WHERE task=%s AND actor=%s AND kind='live' AND expires>NOW()",
                    (task,target))
        row = cur.fetchone()
        if row and row["version"]==since:
            return {"unchanged":True}
        return {"board":read_sheet(row) if row else None}


@router.put(PATH+"/live")
def share(area:Area,group:str,task:str,data:Sheet,participant:str="",authorization:str=Header(None)):
    with access(area,group,task,authorization,participant,writing=True,live=True) as (cur,table,actor,owner,target,status):
        if actor==owner and not data.version:
            denied()
        cur.execute(f"DELETE FROM {table} WHERE expires<=NOW() AND kind='live'")
        return write(cur,table,task,target,target,"live",data.content(),data.version,True)


@router.delete(PATH+"/live")
def close(area:Area,group:str,task:str,version:str,participant:str="",authorization:str=Header(None)):
    with access(area,group,task,authorization,participant,live=True) as (cur,table,actor,owner,target,status):
        cur.execute(f"DELETE FROM {table} WHERE task=%s AND actor=%s AND kind='live' AND version=%s RETURNING version",
                    (task,target,version))
        if not cur.fetchone():
            raise HTTPException(409, "Reload the board")
        return {"closed":True}


def media_type(kind, mime, data):
    if not data or len(data)>MAX:
        raise HTTPException(413,"Use a file up to 8 MiB")
    mime=(mime or "").split(";")[0].lower().strip()
    if kind=="pdf":
        files.validate("worksheet.pdf",data)
        if b"%%EOF" not in data[-2048:]:
            raise HTTPException(415,"Incomplete worksheet")
        return "application/pdf"
    if mime==kind+"/webm" and data.startswith(b"\x1aE\xdf\xa3") and b"webm" in data[:128]:
        return mime
    if mime==kind+"/mp4" and data[4:8]==b"ftyp" and data[8:12] in (b"isom",b"iso5",b"iso6",b"mp41",b"mp42",b"M4A ",b"avc1"):
        return mime
    raise HTTPException(415,"Use WebM or MP4")


def preflight(area,group,task,kind,auth):
    if not files.available():
        raise HTTPException(503,"Scanner or storage unavailable")
    with access(area,group,task,auth) as (cur,table,actor,owner,_,status):
        if (actor==owner) != (kind=="pdf"):
            denied()
        if status and status!="draft":
            raise HTTPException(409,"Work locked")
        cur.execute(f"SELECT version FROM {table} WHERE task=%s AND actor=%s AND kind=%s",(task,actor,kind))
        if cur.fetchone():
            raise HTTPException(409,"Already attached")
        return actor


def persist(area,group,task,kind,auth,expected,data,mime):
    key=Fernet.generate_key()
    fid=secrets.token_hex(24)
    client=files._get_attachment_client()
    obj=dict(Bucket=files.TRUST_VOICE_BUCKET,Key=PREFIX+fid)
    raw=json.dumps(dict(fid=fid,key=key.decode(),mime=mime,size=len(data),sha=hashlib.sha256(data).hexdigest()))
    try:
        client.put_object(**obj,Body=Fernet(key).encrypt(data),ContentType="application/octet-stream")
        with access(area,group,task,auth,writing=True) as (cur,table,actor,owner,_,status):
            if not files.available() or actor!=expected or (actor==owner)!=(kind=="pdf"):
                denied()
            result=write(cur,table,task,actor,None if actor==owner else actor,kind,raw,"")
        return result
    except Exception:
        try:
            client.delete_object(**obj)
        except Exception:
            pass
        raise


@router.post(PATH+"/assets/{kind}")
async def attach(area:Area,group:str,task:str,kind:Kind,file:UploadFile=File(...),authorization:str=Header(None)):
    actor=await run_in_threadpool(preflight,area,group,task,kind,authorization)
    data=await file.read(MAX+1)
    mime=media_type(kind,file.content_type,data)
    if await require_bytes_scan(files.FLOW,data) is not True:
        raise HTTPException(503,"Scan unavailable")
    return await run_in_threadpool(persist,area,group,task,kind,authorization,actor,data,mime)


def resolve(area,group,task,kind,auth,participant,version,remove=False):
    with access(area,group,task,auth,participant,writing=remove) as (cur,table,actor,owner,target,status):
        if remove and (actor==owner or kind=="pdf"):
            denied()
        query="DELETE" if remove else "SELECT content"
        suffix=" RETURNING content" if remove else ""
        cur.execute(f"{query} FROM {table} WHERE task=%s AND actor=%s AND kind=%s AND version=%s{suffix}",
                    (task,owner if kind=="pdf" else target,kind,version))
        row=cur.fetchone()
        if not row:
            denied()
        return json.loads(row["content"])


@router.get(PATH+"/assets/{kind}")
def fetch(area:Area,group:str,task:str,kind:Kind,version:str,participant:str="",authorization:str=Header(None)):
    if not files.available():
        raise HTTPException(503,"File service unavailable")
    args=(area,group,task,kind,authorization,participant,version)
    row=resolve(*args)
    try:
        stream=files._get_attachment_client().get_object(Bucket=files.TRUST_VOICE_BUCKET,Key=PREFIX+row["fid"])["Body"]
        try:
            data=Fernet(row["key"].encode()).decrypt(stream.read(2*MAX))
        finally:
            stream.close()
    except Exception:
        raise HTTPException(503,"Attachment unavailable") from None
    if len(data)!=row["size"] or hashlib.sha256(data).hexdigest()!=row["sha"]:
        raise HTTPException(503,"Attachment unavailable")
    resolve(*args)
    return Response(data,media_type=row["mime"],headers={"Cache-Control":"private, no-store",
        "X-Content-Type-Options":"nosniff","Content-Disposition":"attachment",
        "Content-Security-Policy":"default-src 'none'; sandbox"})


@router.delete(PATH+"/assets/{kind}")
def remove(area:Area,group:str,task:str,kind:Literal["audio","video"],version:str,authorization:str=Header(None)):
    row=resolve(area,group,task,kind,authorization,"",version,True)
    try:
        files._get_attachment_client().delete_object(Bucket=files.TRUST_VOICE_BUCKET,Key=PREFIX+row["fid"])
    except Exception:
        # The sole decryption key was erased with the row.
        pass
    return {"removed":True}
