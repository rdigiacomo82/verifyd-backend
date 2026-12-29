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


def remember_offset(path, key, duration):
    if key and math.isfinite(duration) and duration >= 0 and key == probe_key(path):
        _offset.set((key, int(duration * 0.20) if duration > 12.0 else 0))


def take_offset(path):
    saved = _offset.get()
    _offset.set(None)
    return saved[1] if saved and saved[0] == probe_key(path) else None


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
