"""Upload preview preparation. Only the bundled public logo crosses job boundaries."""
from contextvars import ContextVar
from io import BytesIO
import math
import os
import stat

from video_cpu import tune_upload

_ASSET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "VeriFYD_Logo.png")
_watermark = None
_offset = ContextVar("upload_preview_offset", default=None)


def _identity(path):
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        return None
    return (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns, info.st_size)


def probe_key(path):
    """One upload only. No user media or paths are saved."""
    if os.getenv("VERIFYD_VIDEO_PREVIEW_PROBE", "1") != "1" or not tune_upload("CERT_PREP"):
        return None
    from rq import get_current_job
    identity = _identity(path)
    job_id = getattr(get_current_job(), "id", None)
    if job_id and identity:
        return os.getpid(), job_id, identity
    return None


def _quarter_turn(side):
    if (not isinstance(side, list) or len(side) != 1 or not isinstance(side[0], dict)
            or side[0].get("side_data_type") != "Display Matrix"
            or side[0].get("rotation") not in (-90, 90)):
        return False
    sign = 65536 if side[0]["rotation"] == 90 else -65536
    matrix = side[0].get("displaymatrix")
    if not isinstance(matrix, str):
        return False
    try:
        values = [[int(v) for v in line.split()[1:]] for line in matrix.strip().splitlines()]
    except ValueError:
        return False
    return values == [[0, -sign, 0], [sign, 0, 0], [0, 0, 1073741824]]


def _phone_preview(stream):
    """Permit the shorter filter chain only for an even, rotated 1080p HEVC track."""
    if not isinstance(stream, dict):
        return False
    side = stream.get("side_data_list")
    return (stream.get("codec_name") == "hevc" and stream.get("codec_tag_string") == "hvc1"
            and stream.get("pix_fmt") == "yuv420p" and stream.get("width") == 1920
            and stream.get("height") == 1080 and stream.get("start_pts") == 0
            and stream.get("field_order") in (None, "unknown", "progressive")
            and _quarter_turn(side))


def remember_offset(path, key, duration, *, stream=None):
    if key and math.isfinite(duration) and duration >= 0 and key == probe_key(path):
        _offset.set((key, int(duration * 0.20) if duration > 12.0 else 0,
                     _phone_preview(stream)))


def remember_preview_idr(path, info, verified_pts, closed_pts):
    """Only skip decoder preroll when the first displayed frame is itself a closed IDR."""
    saved = _offset.get()
    if not saved or not saved[2] or not tune_upload("PREVIEW_IDR") or saved[0] != probe_key(path):
        return
    streams = info.get("streams", ())
    if (len(streams) != 2 or not _phone_preview(streams[0]) or
            streams[1].get("codec_name") != "aac" or streams[1].get("codec_type") != "audio"):
        return
    # A phone keyframe a few ticks after the requested whole second can
    # make FFmpeg decode the entire preceding GOP. Keep the exact phase.
    start = saved[1] * 90000
    pts = tuple(t - start for t in verified_pts if start <= t < start + 540000)
    if (not 150 <= len(pts) <= 181 or not 0 < pts[0] <= 1350 or
            pts[0] + start not in closed_pts or verified_pts[-1] < start + 540000 or
            any(start - 45000 < t <= start for t in closed_pts)):
        return
    micros = (pts[0] * 1000000 + 45000) // 90000
    _offset.set((*saved[:3], (saved[1], micros, pts)))


def preview_idr(key):
    saved = _offset.get()
    if saved and len(saved) == 4 and key == saved[0] and tune_upload("PREVIEW_IDR"):
        return saved[3]
    return None


def take_preview_plan(path):
    saved = _offset.get()
    _offset.set(None)
    if saved and saved[0] == probe_key(path):
        return saved[1], saved[2] and tune_upload("CERT_PHONE")
    return None, False


def pending_phone_key(path):
    """Keep the normal preview plan intact until the final verdict."""
    saved = _offset.get()
    if (saved and saved[2] and saved[0] == probe_key(path)
            and 0 < saved[0][-1][-1] <= 32 * 1024 * 1024
            and tune_upload("CERT_PHONE") and tune_upload("PREVIEW")
            and tune_upload("PENDING") and os.getenv("VERIFYD_FAST_PREVIEW", "1") == "1"):
        return saved[0]
    return None


def take_offset(path):
    return take_preview_plan(path)[0]


def _render_logo(source, *, bounded=False):
    from PIL import Image
    import numpy as np
    with Image.open(source) as img:
        if bounded and (img.format != "PNG" or img.width * img.height > 4_194_304
                        or img.height > img.width * 2):
            raise ValueError("Unexpected packaged logo")
        data = np.array(img.convert("RGBA"))
    mask = ((data[:, :, 0] < 40) & (data[:, :, 1] < 40) &
            (data[:, :, 2] < 40) & (data[:, :, 3] > 10))
    data[:, :, 3][mask] = 0
    img = Image.fromarray(data)
    size = 280, int(img.height * (280 / img.width))
    output = BytesIO()
    img.resize(size, Image.LANCZOS).save(output, format="PNG")
    return output.getvalue(), size


def preload_watermark():
    """Called once by the worker parent, before any job inputs are available."""
    global _watermark
    _watermark = None
    if os.getenv("VERIFYD_VIDEO_CPU_CERT_PREP", "1") != "1":
        return False
    key = _identity(_ASSET)
    if not key or key[-1] > 8 * 1024 * 1024 or os.path.realpath(_ASSET) != _ASSET:
        return False
    try:
        rendered = _render_logo(_ASSET, bounded=True)
    except Exception:
        return False
    if _identity(_ASSET) != key or len(rendered[0]) > 512 * 1024:
        return False
    _watermark = key, rendered
    return True


def preview_logo(source, *, upload):
    if (upload and _watermark and source == _ASSET and tune_upload("CERT_PREP")
            and _identity(source) == _watermark[0]):
        return *_watermark[1], True
    return *_render_logo(source), False


def preview_packet_status(path):
    """Check only our just-encoded six-second preview. None keeps ffprobe.

    The loaded FFmpeg demuxer can verify an H.264 video stream and count
    every compressed packet without decoding or spawning another process.
    Never use this check for incoming video, links or any other user input.
    """
    if not tune_upload("PREVIEW") or not tune_upload("CERT_PACKETS"):
        return None
    key = _identity(path)
    if not key or key[-1] > 64 * 1024 * 1024:
        return None
    try:
        import cv2
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_FORMAT, -1, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
        try:
            if not cap.isOpened() or cap.get(cv2.CAP_PROP_FORMAT) != -1:
                return None
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if (cap.get(cv2.CAP_PROP_FOURCC) != cv2.VideoWriter_fourcc(*"h264") or
                    cap.get(cv2.CAP_PROP_CODEC_PIXEL_FORMAT) != cv2.VideoWriter_fourcc(*"I420") or
                    not 0 < width <= 720 or not 0 < height <= 1280 or
                    width % 2 or height % 2 or not 1 <= count <= 360 or count != int(count)):
                return None
            return (all(cap.grab() for _ in range(int(count))) and not cap.grab()
                    and _identity(path) == key)
        finally:
            cap.release()
    except Exception:
        # Older OpenCV/FFmpeg versions may not support raw packet mode.
        return None
