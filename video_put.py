"""Avoid an optional HTTP round trip on bounded video PUTs to our R2 hosts."""
import logging
import os
import re

_ID = r"[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}"
_MEDIA = re.compile(r"(?:uploads/" + _ID + r"\.(?:mp4|mov|m4v)|"
                    r"certified/(?:free|creator|pro|enterprise)/" + _ID + r"\.mp4)", re.ASCII | re.I)
_PAYLOAD = re.compile(r"mailbox-v1/payload/[a-f0-9]{32}")
_REQUEST = re.compile(r"mailbox-v1/request/[a-f0-9]{32}")
_LIMIT = 32 * 1024 * 1024
log = logging.getLogger("verifyd.video_transfer")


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
        stage = "scan" if quarantine else ("certified" if key.startswith("certified/") else "upload")
        log.info("Video transfer stage=%s immediate_body=True", "manifest" if manifest else stage)

    client.meta.events.register("before-sign.s3.PutObject", stream, unique_id="verifyd-video-put")
