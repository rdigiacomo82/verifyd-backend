"""Immutable-by-version, public browser code. No session or media processing."""
from pathlib import Path
from fastapi import APIRouter, Response

router = APIRouter(prefix="/trust-voice/access/assets", include_in_schema=False)
_ASSET = Path(__file__).parent / "verifyd_access_web" / "access.js"

@router.get("/v1/access.js")
def browser_access():
    return Response(content=_ASSET.read_bytes(), media_type="text/javascript", headers={
        "Cache-Control": "public, max-age=300, must-revalidate",
        "X-Content-Type-Options": "nosniff",
    })


@router.get("/v1/notices.txt")
def browser_notices():
    return Response(content=_ASSET.with_name("notices.txt").read_bytes(), media_type="text/plain",
                    headers={"Cache-Control": "public, max-age=300"})


def _javascript(name):
    return Response(content=_ASSET.with_name(name).read_bytes(), media_type="text/javascript",
                    headers={"Cache-Control": "public, max-age=300, must-revalidate",
                             "X-Content-Type-Options": "nosniff"})


@router.get("/v1/vera.js")
def browser_vera():
    return _javascript("vera.js")


@router.get("/v1/voice.js")
def browser_voice():
    return _javascript("voice.js")


@router.get("/v2/vera.js")
def browser_vera_v2():
    """Serve updated help copy without changing the asset pinned by v1 clients."""
    return _javascript("vera-v2.js")


@router.get("/v2/access.js")
def browser_access_v2():
    """Offer a camera alignment step without changing the v1 passkey flow."""
    return _javascript("access-v2.js")


@router.get("/v3/vera.js")
def browser_vera_v3():
    """Serve current Safety help while preserving existing client integrity pins."""
    return _javascript("vera-v3.js")
