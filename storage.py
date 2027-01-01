# ============================================================
#  VeriFYD — storage.py
#
#  Unified storage layer: Cloudflare R2 (S3-compatible) for
#  video files and certified outputs.
#
#  Falls back to Redis if R2 env vars are not set, so the
#  existing system keeps working during transition.
#
#  Required env vars (set on Render):
#    R2_ACCOUNT_ID      — Cloudflare account ID
#    R2_ACCESS_KEY_ID   — R2 API token access key
#    R2_SECRET_KEY      — R2 API token secret key
#    R2_BUCKET          — bucket name (e.g. verifyd-videos)
#    R2_PUBLIC_URL      — public bucket URL (optional, for direct serving)
# ============================================================

import os
import logging
import mimetypes
import time
from functools import lru_cache
import boto3
from botocore.config import Config

log = logging.getLogger("verifyd.storage")

# ── Configuration ─────────────────────────────────────────────
ACCOUNT_ID  = os.environ.get("R2_ACCOUNT_ID", "")
ACCESS_KEY  = os.environ.get("R2_ACCESS_KEY_ID", "")
# Render currently has the existing Trust Voice secret variable name.
# Accept it as a compatibility alias for the shared R2 storage layer.
SECRET_KEY  = (
    os.environ.get("R2_SECRET_KEY", "").strip()
    or os.environ.get("R2_TRUST_VOICE_SECRET_KEY", "").strip()
)
BUCKET      = os.environ.get("R2_BUCKET", "verifyd-videos")
PUBLIC_URL  = os.environ.get("R2_PUBLIC_URL", "")  # optional CDN URL

# R2 endpoint follows this pattern
R2_ENDPOINT = f"https://{ACCOUNT_ID}.r2.cloudflarestorage.com" if ACCOUNT_ID else ""

# TTLs for presigned URLs (seconds)
UPLOAD_URL_TTL = 3600        # 1 hour — raw upload files
CERT_URL_TTL   = 86400 * 6   # 6 days - R2 presigned URL max is 7 days (604800s)

def _is_configured() -> bool:
    return bool(ACCOUNT_ID and ACCESS_KEY and SECRET_KEY and BUCKET)

def _get_client():
    """Return boto3 S3 client pointed at Cloudflare R2."""
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        config=Config(signature_version="s3v4"),
        region_name="auto",
    )


def private_docs_id(job_id):
    return str(job_id).lower().startswith(("docs-", "docschild-"))

def private_docs_bucket():
    bucket = os.environ.get("R2_DOCS_PRIVATE_BUCKET", "").strip()
    if not bucket or bucket == BUCKET:
        raise RuntimeError("Dedicated Docs private bucket required")
    return bucket

def docs_storage_target(job_id):
    if not private_docs_id(job_id):
        return _get_client(), BUCKET
    bucket = private_docs_bucket()
    key = os.environ.get("R2_DOCS_ACCESS_KEY_ID", "")
    secret = os.environ.get("R2_DOCS_SECRET_KEY", "")
    if not ACCOUNT_ID or not key or not secret:
        raise RuntimeError("Dedicated Docs R2 credentials required")
    return boto3.client("s3", endpoint_url=R2_ENDPOINT, aws_access_key_id=key,
        aws_secret_access_key=secret, config=Config(signature_version="s3v4"), region_name="auto"), bucket

@lru_cache(maxsize=1)
def _video_client(pid, endpoint, bucket, access_key, secret_key):
    # The ordinary R2 settings above are fixed at import. Never share an
    # inherited connection pool with a forked RQ worker.
    from video_put import configure_video_put
    client = _get_client()
    configure_video_put(client, ACCOUNT_ID, bucket)
    return client


def _fast_video(job_id, enabled):
    return (enabled and not private_docs_id(job_id)
            and os.getenv("VERIFYD_VIDEO_TRANSFER_FAST", "1") == "1")


def _transfer_target(job_id, video_transfer):
    if _fast_video(job_id, video_transfer):
        return _video_client(os.getpid(), R2_ENDPOINT, BUCKET, ACCESS_KEY, SECRET_KEY), BUCKET
    return docs_storage_target(job_id)


def warm_video_storage():
    """Construct only local SDK and MIME state in the serving API process."""
    if (not _is_configured() or os.getenv("VERIFYD_VIDEO_STORAGE_WARM", "1") != "1"
            or os.getenv("VERIFYD_VIDEO_TRANSFER_FAST", "1") != "1"):
        return False
    # Use the same PID and credentials as the post-verdict transfer. No
    # storage operation, bucket check or upload data is needed here.
    _video_client(os.getpid(), R2_ENDPOINT, BUCKET, ACCESS_KEY, SECRET_KEY)
    _content_type_for_path("warm.mp4")
    return True


def _upload_config(job_id, path, video_transfer):
    # Avoid multipart initiation, part uploads and completion for bounded
    # video files. Keep the SDK's normal upload path and retry policy.
    limit = 32 * 1024 * 1024
    if _fast_video(job_id, video_transfer) and 0 < os.path.getsize(path) <= limit:
        from boto3.s3.transfer import TransferConfig
        # One bounded PUT has no parts to run in parallel. Retain the SDK's
        # managed transfer, checksum, signing, error and retry behavior.
        inline = os.getenv("VERIFYD_VIDEO_INLINE_PUT", "1") == "1"
        return {"Config": TransferConfig(multipart_threshold=limit + 1, use_threads=not inline)}
    return {}


def docs_storage_key_target(key, *, video_transfer=False):
    name = str(key).rsplit("/", 1)[-1]
    return _transfer_target(name.split(".", 1)[0], video_transfer)

def _content_type_for_path(path: str, default: str = "application/octet-stream") -> str:
    guessed, _ = mimetypes.guess_type(path or "")
    return guessed or default

# ── Upload raw video/file upload ──────────────────────────────
def upload_video(job_id: str, file_path: str, filename: str, *, video_transfer=False) -> str:
    """
    Upload a raw file to R2.

    Historical name is upload_video because video was the first VeriFYD media
    type. This helper is also used by document/photo upload staging, so Phase 9A
    now stores a safer content type based on the uploaded filename.
    Returns the R2 object key.
    """
    if not _is_configured():
        raise RuntimeError("R2 not configured — missing env vars")

    suffix = os.path.splitext(filename)[1] or ".mp4"
    key    = f"uploads/{job_id}{suffix}"

    start = time.monotonic()
    client, bucket = _transfer_target(job_id, video_transfer)
    client_ready = time.monotonic()
    options = _upload_config(job_id, file_path, video_transfer)
    media_type = _content_type_for_path(filename, "application/octet-stream")
    prepared = time.monotonic()
    client.upload_file(
        file_path,
        bucket,
        key,
        ExtraArgs={"ContentType": media_type},
        **options,
    )
    if video_transfer:
        finish = time.monotonic()
        log.info("Video storage upload_ms=%d single_put=%s client_ms=%d prep_ms=%d sdk_ms=%d",
                 1000*(finish-start), bool(options), 1000*(client_ready-start),
                 1000*(prepared-client_ready), 1000*(finish-prepared))
    log.info("storage: raw upload stored")
    return key

# ── Download raw video/file upload ────────────────────────────
def download_video(key: str, dest_path: str, *, video_transfer=False) -> None:
    """Download a staged upload from R2 to dest_path."""
    start = time.monotonic()
    client, bucket = docs_storage_key_target(key, video_transfer=video_transfer)
    pinned = False
    if _fast_video(str(key).rsplit("/", 1)[-1].split(".", 1)[0], video_transfer):
        from video_put import download_from_receipt
        pinned = download_from_receipt(client, bucket, key, dest_path)
    if not pinned:
        client.download_file(bucket, key, dest_path)
    if video_transfer:
        log.info("Video storage download_ms=%d", 1000*(time.monotonic()-start))
    log.info("storage: raw upload retrieved")

# ── Delete raw video/file upload ──────────────────────────────
def delete_video(key: str, *, video_transfer=False) -> None:
    """Delete a staged upload from R2 (call after worker finishes)."""
    try:
        start = time.monotonic()
        client, bucket = docs_storage_key_target(key, video_transfer=video_transfer)
        client.delete_object(Bucket=bucket, Key=key)
        if video_transfer:
            log.info("Video storage delete_ms=%d", 1000*(time.monotonic()-start))
        log.info("storage: raw upload deleted")
    except Exception as e:
        log.warning("storage: raw upload cleanup failed")

# ── Upload certified video ────────────────────────────────────
# Plan-based retention in days
CERT_RETENTION_DAYS = {
    "free":       1,    # 24 hours
    "creator":    3,    # 72 hours
    "pro":        7,    # 7 days
    "enterprise": 30,   # 30 days
}

_PLAN_ORDER = ["free", "creator", "pro", "enterprise"]
_LOOKUP_PLAN_ORDER = ["pro", "creator", "enterprise", "free"]

def upload_certified(job_id: str, cert_path: str, plan: str = "free") -> str:
    """Upload a certified (stamped) video to R2."""
    key = f"certified/{plan}/{job_id}.mp4"
    start = time.monotonic()
    client, bucket = _transfer_target(job_id, True)
    options = _upload_config(job_id, cert_path, True)
    client.upload_file(
        cert_path,
        bucket,
        key,
        ExtraArgs={
            "ContentType": "video/mp4",
            "Metadata": {"plan": plan, "job_id": job_id},
        },
        **options,
    )
    log.info("Video storage certified_ms=%d single_put=%s", 1000*(time.monotonic()-start), bool(options))
    log.info("storage: certified video stored")
    return key

# ── Generate presigned download URL ──────────────────────────
def get_download_url(job_id: str, expires: int = CERT_URL_TTL) -> str:
    if private_docs_id(job_id):
        raise RuntimeError("Private Docs artifacts cannot receive shareable URLs")
    from upload_scanner.legacy_delivery_guard import check_certified_delivery
    check_certified_delivery(BUCKET, job_id, media="video")
    key = get_certified_key(job_id)
    if PUBLIC_URL:
        return f"{PUBLIC_URL.rstrip('/')}/{key}"
    client = _get_client()
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": BUCKET, "Key": key},
        ExpiresIn=expires,
    )

# ── Check if certified video exists ──────────────────────────
def certified_exists(job_id: str) -> bool:
    client, bucket = docs_storage_target(job_id)
    for plan in _PLAN_ORDER:
        try:
            client.head_object(Bucket=bucket, Key=f"certified/{plan}/{job_id}.mp4")
            return True
        except Exception:
            continue
    return False


def get_certified_key(job_id: str) -> str:
    client, bucket = docs_storage_target(job_id)
    for plan in _PLAN_ORDER:
        key = f"certified/{plan}/{job_id}.mp4"
        try:
            client.head_object(Bucket=bucket, Key=key)
            return key
        except Exception:
            continue
    return f"certified/free/{job_id}.mp4"

def upload_certified_photo(job_id: str, cert_path: str,
                           plan: str = "free", ext: str = ".jpg") -> str:
    """Upload a certified (stamped) photo to R2."""
    content_types = {
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png":  "image/png",
        ".webp": "image/webp",
    }
    content_type = content_types.get(ext.lower(), "image/jpeg")
    key = f"certified-photos/{plan}/{job_id}{ext}"

    client, bucket = docs_storage_target(job_id)
    client.upload_file(
        cert_path,
        bucket,
        key,
        ExtraArgs={
            "ContentType": content_type,
            "Metadata": {"plan": plan, "job_id": job_id, "type": "photo"},
        },
    )
    log.info("storage: certified photo stored")
    return key



def upload_certified_document(job_id: str, cert_path: str, plan: str = "free") -> str:
    """Upload a certified/stamped document PDF to R2."""
    key = f"certified-documents/{plan}/{job_id}.pdf"
    client, bucket = docs_storage_target(job_id)
    client.upload_file(
        cert_path,
        bucket,
        key,
        ExtraArgs={
            "ContentType": "application/pdf",
            "Metadata": {"plan": plan, "job_id": job_id, "type": "document"},
        },
    )
    log.info("storage: certified document stored")
    return key


def certified_document_exists(job_id: str) -> bool:
    """Check whether a certified document exists in R2 (any plan subfolder)."""
    client, bucket = docs_storage_target(job_id)
    for plan in _PLAN_ORDER:
        try:
            client.head_object(Bucket=bucket, Key=f"certified-documents/{plan}/{job_id}.pdf")
            return True
        except Exception:
            continue
    return False


def get_certified_document_key(job_id: str) -> str:
    """Find the R2 key for a certified document across plan subfolders."""
    client, bucket = docs_storage_target(job_id)
    for plan in _PLAN_ORDER:
        key = f"certified-documents/{plan}/{job_id}.pdf"
        try:
            client.head_object(Bucket=bucket, Key=key)
            return key
        except Exception:
            continue
    return f"certified-documents/free/{job_id}.pdf"


def get_document_download_url(job_id: str, expires: int = CERT_URL_TTL) -> str:
    """Generate a presigned URL for downloading a certified document PDF."""
    if private_docs_id(job_id):
        raise RuntimeError("Private Docs artifacts cannot receive shareable URLs")
    from upload_scanner.legacy_delivery_guard import check_certified_delivery
    check_certified_delivery(BUCKET, job_id, package=False)
    key = get_certified_document_key(job_id)
    if PUBLIC_URL:
        return f"{PUBLIC_URL.rstrip('/')}/{key}"
    client = _get_client()
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": BUCKET, "Key": key},
        ExpiresIn=expires,
    )



# ─────────────────────────────────────────────
# Certified audio storage
# ─────────────────────────────────────────────

def upload_certified_audio(job_id: str, cert_path: str, plan: str = "free", ext: str = ".mp3") -> str:
    """Upload a certified audio file to R2 without changing the audible content."""
    ext = (ext or ".mp3").lower()
    content_types = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".m4a": "audio/mp4",
        ".aac": "audio/aac",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
        ".oga": "audio/ogg",
        ".opus": "audio/opus",
        ".webm": "audio/webm",
    }
    key = f"certified-audio/{plan}/{job_id}{ext}"
    client, bucket = docs_storage_target(job_id)
    client.upload_file(
        cert_path,
        bucket,
        key,
        ExtraArgs={
            "ContentType": content_types.get(ext, "application/octet-stream"),
            "Metadata": {"plan": plan, "job_id": job_id, "type": "audio", "ext": ext.lstrip(".")},
        },
    )
    log.info("storage: certified audio stored")
    return key

def certified_audio_exists(job_id: str) -> bool:
    client, bucket = docs_storage_target(job_id)
    for plan in _PLAN_ORDER:
        for ext in (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".webm"):
            try:
                client.head_object(Bucket=bucket, Key=f"certified-audio/{plan}/{job_id}{ext}")
                return True
            except Exception:
                continue
    return False

def get_certified_audio_key(job_id: str) -> str:
    client, bucket = docs_storage_target(job_id)
    for plan in _PLAN_ORDER:
        for ext in (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".webm"):
            key = f"certified-audio/{plan}/{job_id}{ext}"
            try:
                client.head_object(Bucket=bucket, Key=key)
                return key
            except Exception:
                continue
    return f"certified-audio/free/{job_id}.mp3"

def get_audio_download_url(job_id: str, expires: int = CERT_URL_TTL) -> str:
    if private_docs_id(job_id):
        raise RuntimeError("Private Docs artifacts cannot receive shareable URLs")
    from upload_scanner.legacy_delivery_guard import check_certified_delivery
    check_certified_delivery(BUCKET, job_id, media="audio")
    key = get_certified_audio_key(job_id)
    if PUBLIC_URL:
        return f"{PUBLIC_URL.rstrip('/')}/{key}"
    client = _get_client()
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": BUCKET, "Key": key},
        ExpiresIn=expires,
    )

# ─────────────────────────────────────────────
# Phase 9A — Universal Certified File Package
# ─────────────────────────────────────────────

def upload_certified_file_package(job_id: str, package_path: str, plan: str = "free") -> str:
    """
    Upload a universal VeriFYD certified file package to R2.
    Stored at certified-files/{plan}/{job_id}.zip.
    """
    key = f"certified-files/{plan}/{job_id}.zip"
    client, bucket = docs_storage_target(job_id)
    client.upload_file(
        package_path,
        bucket,
        key,
        ExtraArgs={
            "ContentType": "application/zip",
            "Metadata": {
                "plan": plan,
                "job_id": job_id,
                "type": "universal_certified_file",
                "format": "zip",
            },
        },
    )
    log.info("storage: certified file package stored")
    return key


def certified_file_package_exists(job_id: str) -> bool:
    """Check whether a universal certified file package exists in R2."""
    client, bucket = docs_storage_target(job_id)
    for plan in _PLAN_ORDER:
        try:
            client.head_object(Bucket=bucket, Key=f"certified-files/{plan}/{job_id}.zip")
            return True
        except Exception:
            continue
    return False


def get_certified_file_package_key(job_id: str) -> str:
    """Find the R2 key for a universal certified file package."""
    client, bucket = docs_storage_target(job_id)
    for plan in _PLAN_ORDER:
        key = f"certified-files/{plan}/{job_id}.zip"
        try:
            client.head_object(Bucket=bucket, Key=key)
            return key
        except Exception:
            continue
    return f"certified-files/free/{job_id}.zip"


def get_certified_file_package_download_url(job_id: str, expires: int = CERT_URL_TTL) -> str:
    """Generate a presigned URL for downloading a universal certified file package."""
    if private_docs_id(job_id):
        raise RuntimeError("Private Docs artifacts cannot receive shareable URLs")
    from upload_scanner.legacy_delivery_guard import check_certified_delivery
    check_certified_delivery(BUCKET, job_id, package=True)
    key = get_certified_file_package_key(job_id)
    if PUBLIC_URL:
        return f"{PUBLIC_URL.rstrip('/')}/{key}"
    client = _get_client()
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": BUCKET, "Key": key},
        ExpiresIn=expires,
    )




# ─────────────────────────────────────────────
# Trust Desk package storage
# ─────────────────────────────────────────────

def upload_trust_desk_package(job_id: str, package_path: str, plan: str = "free") -> str:
    """Upload a Trust Desk return package ZIP to R2."""
    key = f"trust-desk/{plan}/{job_id}.zip"
    client, bucket = docs_storage_target(job_id)
    client.upload_file(
        package_path,
        bucket,
        key,
        ExtraArgs={
            "ContentType": "application/zip",
            "Metadata": {"plan": plan, "job_id": job_id, "type": "trust_desk_package"},
        },
    )
    log.info("storage: Trust Desk package stored")
    return key

def trust_desk_package_exists(job_id: str) -> bool:
    client, bucket = docs_storage_target(job_id)
    for plan in _PLAN_ORDER:
        try:
            client.head_object(Bucket=bucket, Key=f"trust-desk/{plan}/{job_id}.zip")
            return True
        except Exception:
            continue
    return False

def get_trust_desk_package_key(job_id: str) -> str:
    client, bucket = docs_storage_target(job_id)
    for plan in _PLAN_ORDER:
        key = f"trust-desk/{plan}/{job_id}.zip"
        try:
            client.head_object(Bucket=bucket, Key=key)
            return key
        except Exception:
            continue
    return f"trust-desk/free/{job_id}.zip"

def get_trust_desk_download_url(job_id: str, expires: int = CERT_URL_TTL) -> str:
    if private_docs_id(job_id):
        raise RuntimeError("Private Docs artifacts cannot receive shareable URLs")
    from upload_scanner.legacy_delivery_guard import check_certified_delivery
    check_certified_delivery(BUCKET, job_id, media="desk")
    key = get_trust_desk_package_key(job_id)
    if PUBLIC_URL:
        return f"{PUBLIC_URL.rstrip('/')}/{key}"
    client = _get_client()
    return client.generate_presigned_url(
        "get_object",
        Params={"Bucket": BUCKET, "Key": key},
        ExpiresIn=expires,
    )


# ─────────────────────────────────────────────
# VeriFYD Lens installer storage
# ─────────────────────────────────────────────

LENS_BUCKET = os.environ.get("R2_LENS_BUCKET", BUCKET)
LENS_INSTALLER_KEY = "lens/releases/current/VeriFYD_Lens_Setup.exe"
LENS_INSTALLER_FILENAME = "VeriFYD_Lens_Setup.exe"
LENS_INSTALLER_URL_TTL = 600


def upload_lens_installer(installer_path: str, version: str = "") -> dict:
    installer_path = str(installer_path or "").strip()
    version = str(version or "").strip()

    if not installer_path or not os.path.isfile(installer_path):
        raise ValueError("lens_installer_file_not_found")
    if os.path.splitext(installer_path)[1].lower() != ".exe":
        raise ValueError("lens_installer_must_be_exe")

    client = _get_client()
    client.upload_file(
        installer_path,
        LENS_BUCKET,
        LENS_INSTALLER_KEY,
        ExtraArgs={
            "ContentType": "application/vnd.microsoft.portable-executable",
            "ContentDisposition": f'attachment; filename="{LENS_INSTALLER_FILENAME}"',
            "Metadata": {
                "type": "verifyd_lens_installer",
                "version": version or "unknown",
            },
        },
    )

    info = get_lens_installer_info()
    log.info(
        "storage: uploaded Lens installer → r2://%s/%s version=%s size=%s",
        LENS_BUCKET,
        LENS_INSTALLER_KEY,
        version or "unknown",
        info.get("size_bytes", 0),
    )
    return info


def lens_installer_exists() -> bool:
    try:
        client = _get_client()
        client.head_object(Bucket=LENS_BUCKET, Key=LENS_INSTALLER_KEY)
        return True
    except Exception:
        return False


def get_lens_installer_info() -> dict:
    try:
        client = _get_client()
        head = client.head_object(Bucket=LENS_BUCKET, Key=LENS_INSTALLER_KEY)
        metadata = head.get("Metadata") or {}
        modified = head.get("LastModified")
        return {
            "available": True,
            "filename": LENS_INSTALLER_FILENAME,
            "version": str(metadata.get("version") or "unknown"),
            "size_bytes": int(head.get("ContentLength") or 0),
            "last_modified": modified.isoformat() if hasattr(modified, "isoformat") else str(modified or ""),
        }
    except Exception as exc:
        log.info("storage: Lens installer not available")
        return {
            "available": False,
            "filename": LENS_INSTALLER_FILENAME,
            "version": "",
            "size_bytes": 0,
            "last_modified": "",
        }


def get_lens_installer_download_url(expires: int = LENS_INSTALLER_URL_TTL) -> str:
    if not lens_installer_exists():
        raise FileNotFoundError("lens_installer_not_available")

    try:
        expires = int(expires)
    except Exception:
        expires = LENS_INSTALLER_URL_TTL

    expires = max(60, min(expires, 900))

    client = _get_client()
    return client.generate_presigned_url(
        "get_object",
        Params={
            "Bucket": LENS_BUCKET,
            "Key": LENS_INSTALLER_KEY,
            "ResponseContentDisposition": f'attachment; filename="{LENS_INSTALLER_FILENAME}"',
            "ResponseContentType": "application/vnd.microsoft.portable-executable",
        },
        ExpiresIn=expires,
    )


# ── Convenience: is R2 available? ────────────────────────────
def r2_available() -> bool:
    return _is_configured()



