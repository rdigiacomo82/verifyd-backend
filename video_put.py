"""Avoid an optional HTTP round trip on bounded video PUTs to our R2 hosts."""
import logging
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar

_ID = r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}"
_MEDIA = re.compile(r"(?:uploads/" + _ID + r"\.(?:mp4|mov|m4v)|"
                    r"certified/(?:free|creator|pro|enterprise)/" + _ID + r"\.mp4)", re.ASCII | re.I)
_PAYLOAD = re.compile(r"mailbox-v1/payload/[a-f0-9]{32}")
_REQUEST = re.compile(r"mailbox-v1/request/[a-f0-9]{32}")
_LIMIT = 32 * 1024 * 1024
log = logging.getLogger("verifyd.video_transfer")
_receipt = ContextVar("video_put_receipt", default=None)
_ETAG = re.compile(r'"[0-9a-fA-F]{32}"')


@contextmanager
def upload_receipt():
    """Limit the SDK hook to this queue producer's inline PUT."""
    meta = {}
    token = _receipt.set(meta)
    try:
        yield meta
    finally:
        _receipt.reset(token)


def _accepted(http_response, parsed, context, **kwargs):
    meta = _receipt.get()
    put = context.get("verifyd_video_upload")
    if meta is None or not put or http_response.status_code != 200:
        return
    etag = parsed.get("ETag")
    if isinstance(etag, str) and _ETAG.fullmatch(etag):
        meta["video_put_v1"] = (*put, etag)


def _queued_receipt(bucket, key):
    if (os.getenv("VERIFYD_VIDEO_PUT_RECEIPT", "1") != "1" or not key.startswith("uploads/")
            or not _MEDIA.fullmatch(key)):
        return None
    try:
        from rq import get_current_job
        job = get_current_job()
        if (job is None or job.func_name != "worker.process_upload_job"
                or key.split("/")[1].split(".")[0] != job.id):
            return None
        dest, name, size, etag = job.meta.get("video_put_v1", ())
        if (bucket == dest and name == key and type(size) is int
                and 8 * 1024 * 1024 <= size <= _LIMIT
                and isinstance(etag, str) and _ETAG.fullmatch(etag)):
            return size, etag
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
        pass
    return None


def download_from_receipt(client, bucket, key, path):
    """Supply the committed size and ETag for the same SDK ranged transfer.

    Preserve checksum validation, retries, atomic writes and If-Match on
    every range. An error after dispatch must never cause an unpinned retry.
    """
    receipt = _queued_receipt(bucket, key)
    if not receipt:
        return False
    try:
        from boto3.s3.transfer import TransferConfig
        from s3transfer.futures import TransferMeta
        from s3transfer.manager import TransferManager
        from s3transfer.subscribers import BaseSubscriber
    except ImportError:
        return False
    size, etag = receipt
    config = TransferConfig()
    if (not hasattr(TransferMeta, "provide_object_etag") or size < config.multipart_threshold
            or getattr(client.meta.config, "response_checksum_validation", None) != "when_supported"):
        return False

    class CommittedVideo(BaseSubscriber):
        def on_queued(self, future, **kwargs):
            future.meta.provide_transfer_size(size)
            future.meta.provide_object_etag(etag)

    with TransferManager(client, config) as manager:
        manager.download(bucket, key, path, subscribers=[CommittedVideo()]).result()
    if os.path.getsize(path) != size:
        raise ValueError("Video transfer length mismatch")
    log.info("Video storage pinned ranged download completed")
    return True


def configure_video_put(client, account, bucket, *, quarantine=False, request_manifest=False):
    """Attach once to a dedicated, process-local video client before first use.

    Only omit Expect: 100-continue, before the SDK signs the request.
    Retain the body, framing, checksums, conditional writes, TLS, credentials,
    retry policy and the requirement for a successful final response.
    """
    if not re.fullmatch("[a-f0-9]{32}", account or ""):
        return
    if quarantine and bucket != "verifyd-upload-quarantine-production":
        return
    endpoint = "https://" + account + ".r2.cloudflarestorage.com"
    if client.meta.endpoint_url != endpoint:
        return

    def stream(request, **kwargs):
        if (os.getenv("VERIFYD_VIDEO_DIRECT_PUT", "1") != "1"
                or os.getenv("VERIFYD_VIDEO_TRANSFER_FAST", "1") != "1"
                or request.method != "PUT" or request.headers.get("Expect") != "100-continue"):
            return
        params = request.context.get("input_params") or {}
        key = params.get("Key")
        if (params.get("Bucket") != bucket or not isinstance(key, str)
                or request.url != endpoint + "/" + bucket + "/" + key):
            return
        # Only the video producer opts in for small signed requests. The
        # request still follows the successful conditional payload write.
        manifest = (quarantine and request_manifest and _REQUEST.fullmatch(key)
                    and os.getenv("VERIFYD_VIDEO_MANIFEST_PUT", "1") == "1")
        if not manifest and not (_PAYLOAD if quarantine else _MEDIA).fullmatch(key):
            return
        if quarantine and request.headers.get("If-None-Match") != "*":
            return
        size = request.headers.get("X-Amz-Decoded-Content-Length") or request.headers.get("Content-Length")
        limit = 4096 if manifest else _LIMIT
        if not re.fullmatch(r"[0-9]{1,8}", str(size)) or not 0 < int(size) <= limit:
            return
        del request.headers["Expect"]
        if (not quarantine and key.startswith("uploads/") and _receipt.get() is not None
                and int(size) >= 8 * 1024 * 1024 and os.getenv("VERIFYD_VIDEO_PUT_RECEIPT", "1") == "1"):
            request.context["verifyd_video_upload"] = (bucket, key, int(size))
        stage = "scan" if quarantine else ("certified" if key.startswith("certified/") else "upload")
        log.info("Video transfer stage=%s immediate_body=True", "manifest" if manifest else stage)

    if not quarantine:
        client.meta.events.register("after-call.s3.PutObject", _accepted, unique_id="verifyd-video-receipt")
    client.meta.events.register("before-sign.s3.PutObject", stream, unique_id="verifyd-video-put")
