"""Anonymous two-device foreground exercise. No accounts or delivery hooks."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import time
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
import redis

router = APIRouter(prefix="/safety-demo", include_in_schema=False)
TTL = 600
NS = "safety-pair-v1:"
ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
           "X-Content-Type-Options": "nosniff"}


@lru_cache(maxsize=1)
def database():
    return redis.from_url(os.environ["REDIS_URL"], decode_responses=True,
                          socket_timeout=2, socket_connect_timeout=2, max_connections=16)


class Action(BaseModel):
    op: Literal["start", "join", "status", "send", "ack", "clear", "end"]
    code: str = Field(default="", max_length=8, pattern=r"^[A-Z2-9]{0,8}$")
    role: Literal["Staff", "Student", "Guardian"] = "Staff"
    token: str = Field(default="", max_length=64, pattern=r"^[A-Za-z0-9_-]*$")
    seq: int = Field(default=0, ge=0, le=1000)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def limit(db, key, maximum):
    with db.pipeline() as p:
        p.incr(NS+"limit:"+key)
        p.expire(NS+"limit:"+key, 60, nx=True)
        if p.execute()[0] > maximum:
            raise HTTPException(429, "Please wait a minute and try again.")


def qr(code):
    import qrcode
    data = io.BytesIO()
    qrcode.make("https://verifyd-backend.onrender.com/safety-demo#"+code,
                box_size=5).save(data, format="PNG")
    return base64.b64encode(data.getvalue()).decode()


@router.get("")
def page():
    nonce = secrets.token_urlsafe(18)
    html = Path(__file__).with_name("safety_pair.html").read_text(encoding="utf-8")
    policy = (f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; "
              "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; "
              "frame-ancestors 'self' https://vfvid.com https://www.vfvid.com")
    return HTMLResponse(html.replace("NONCE_HERE", nonce),
                        headers={**HEADERS, "Content-Security-Policy": policy})


@router.post("")
def action(a: Action, request: Request):
    try:
        result = process(database(), a, request.client.host if request.client else "unknown")
        return JSONResponse(result, headers=HEADERS)
    except (redis.RedisError, KeyError):
        raise HTTPException(503, "Practice temporarily unavailable.")


def process(db, a, ip):
    now = int(time.time())
    if a.op in ("start", "join"):
        limit(db, a.op+digest(ip), 20 if a.op == "join" else 8)
        limit(db, a.op, 300 if a.op == "join" else 60)
    else:
        limit(db, "poll:"+digest(ip), 1200)
    token = secrets.token_urlsafe(32)
    if a.op == "start":
        code = "".join(secrets.choice(ALPHABET) for _ in range(8))
        state = dict(admin=digest(token), receiver="", role="", stage="waiting",
                     expires=now+TTL, seq=0, admin_seen=now, receiver_seen=0)
        image = qr(code)
        if not db.set(NS+code, json.dumps(state), nx=True, ex=TTL):
            raise HTTPException(409, "Please start again.")
        return dict(code=code, token=token, image=image, **view(state, "admin", now))

    invalid = HTTPException(404, "Code unavailable. Check it or start a new practice.")
    if len(a.code) != 8:
        raise invalid
    key = NS+a.code
    for _ in range(4):
        try:
            with db.pipeline() as p:
                p.watch(key)
                s = json.loads(p.get(key) or "null")
                if not s or s["expires"] <= now:
                    raise invalid
                joining = a.op == "join"
                if joining:
                    if s["receiver"] or s["stage"] != "waiting" or a.token:
                        raise invalid
                    who = "receiver"
                    s.update(receiver=digest(token), role=a.role, stage="ready")
                else:
                    who = next((k for k in ("admin","receiver") if
                                secrets.compare_digest(s[k], digest(a.token))), None)
                    if not who:
                        raise invalid
                s[who+"_seen"] = now
                if a.op in ("send", "clear", "ack"):
                    if a.seq != s["seq"]:
                        raise HTTPException(409, "Practice changed. Check the latest status.")
                    if a.op == "send" and who == "admin" and s["stage"] in ("ready","clear"):
                        if now-s["receiver_seen"] > 8:
                            raise HTTPException(409, "Reopen practice on the receiver.")
                        s.update(stage="alert", seq=s["seq"]+1)
                    elif a.op == "ack" and who == "receiver" and s["stage"] == "alert":
                        s.update(stage="ack")
                    elif a.op == "clear" and who == "admin" and s["stage"] in ("alert","ack"):
                        s.update(stage="clear")
                    else:
                        raise HTTPException(409, "Action unavailable.")
                p.multi()
                if a.op == "end":
                    p.delete(key)
                else:
                    p.set(key, json.dumps(s), xx=True, keepttl=True)
                if not p.execute()[0]:
                    raise invalid
                if a.op == "end":
                    return {"ended": True}
                result = view(s, who, now)
                if joining:
                    result.update(token=token, code=a.code)
                return result
        except redis.WatchError:
            continue
    raise HTTPException(409, "Please try again.")


def view(s, who, now):
    other = "receiver" if who == "admin" else "admin"
    return dict(side=who, role=s["role"], stage=s["stage"], seq=s["seq"],
                remaining=s["expires"]-now, online=now-s[other+"_seen"] <= 8,
                myId=who.title()+"-"+s[who][:6].upper(),
                peerId=other.title()+"-"+s[other][:6].upper() if s[other] else "")
