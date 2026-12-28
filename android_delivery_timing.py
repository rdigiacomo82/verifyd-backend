"""Timing only. No call authority, school, caller, token, or stable device identifier."""
import hashlib
import hmac
import logging
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter()
log = logging.getLogger("verifyd.delivery_timing")
APPS = {"C":"circle", "T":"therapy", "S":"safety_call", "A":"safety_alert"}
WINDOW = 180_000
seen = OrderedDict()
lock = threading.Lock()


def _sign(value):
    key = os.environ["VERIFYD_NATIVE_CALL_TOKEN_ENCRYPTION_KEY"]
    if not key:
        raise ValueError("Empty key")
    return hmac.new(key.encode(), b"android-timing-v1\0"+value.encode(), hashlib.sha256).hexdigest()


def timed_data(data, kind):
    """Optional one-push capability, kept separate from the call and alert contract."""
    try:
        issued = int(time.time()*1000)
        trace = secrets.token_hex(12)
        prefix = f"{kind}.{issued}.{trace}"
        ticket = prefix + "." + _sign(prefix)
        log.info("android_timing trace=%s app=%s stage=dispatch at_ms=%d",trace,APPS[kind],issued)
        return {**data,"delivery_timing":ticket}
    except Exception:
        return data


def provider_result(data, status):
    try:
        if "delivery_timing" in data:
            kind, _, trace, _ = data["delivery_timing"].split(".")
            log.info("android_timing trace=%s app=%s stage=provider at_ms=%d status=%d",
                     trace,APPS[kind],int(time.time()*1000),int(status))
    except Exception:
        pass


Offset = Annotated[int,Field(ge=0,le=45000)]


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True)
    received_ms: int = Field(ge=1,le=9999999999999)
    sent_ms: int = Field(ge=0,le=9999999999999)
    build: int = Field(ge=1,le=1000000)
    priority: int = Field(ge=0,le=2)
    original: int = Field(ge=0,le=2)
    locked: bool | None = None
    idle: bool | None = None
    interactive: bool | None = None
    restricted: bool | None = None
    submitted_ms: Offset | None = None
    ringing_ms: Offset | None = None
    posted_ms: Offset | None = None
    play_ms: Offset | None = None
    playing_ms: Offset | None = None
    blocked_ms: Offset | None = None
    invalid_ms: Offset | None = None
    fallback_ms: Offset | None = None


@router.post("/android-delivery-timing",status_code=204)
def receipt(sample:Sample, ticket:str=Header(default="",alias="X-Delivery-Timing")):
    now=int(time.time()*1000)
    denied=HTTPException(401,"Invalid timing receipt")
    if not re.fullmatch(r"[CTSA]\.[0-9]{13}\.[0-9a-f]{24}\.[0-9a-f]{64}",ticket):
        raise denied
    kind,issued,trace,signature=ticket.split(".")
    if not -5000<=now-int(issued)<=WINDOW:
        raise denied
    try:
        expected=_sign(ticket.rsplit(".",1)[0])
    except (KeyError,ValueError):
        raise denied
    if not hmac.compare_digest(expected,signature):
        raise denied
    # A second observation may include late Telecom or ringtone callbacks.
    # Bound duplicate logging per worker without any session, DB or Redis dependency.
    stages=frozenset(k for k in sample.model_fields_set if k.endswith("_ms") and getattr(sample,k) is not None)
    with lock:
        while seen and next(iter(seen.values()))[0]<now-WINDOW-5000:
            seen.popitem(last=False)
        first,prior=seen.get(trace,(now,frozenset()))
        if stages<=prior:
            return Response(status_code=204)
        seen[trace]=(first,prior|stages)
        if len(seen)>4096:
            seen.popitem(last=False)
    # Android offsets use elapsedRealtime. FCM sent and device wall clocks may differ.
    log.info("android_timing trace=%s app=%s stage=handset server_ms=%d sample=%s",
             trace,APPS[kind],now,sample.model_dump_json(exclude_none=True))
    return Response(status_code=204)
