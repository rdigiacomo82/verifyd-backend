"""Reuse one successful ffprobe report during a single immutable upload."""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import os
import shutil

from video_cert import probe_key
from video_cpu import tune_upload

_current = ContextVar("video_source_probe", default=None)


@contextmanager
def upload_probe(path):
    state = None
    if tune_upload("SOURCE_PROBE"):
        key = probe_key(path)
        if key and key[-1][-1] <= 128 * 1024 * 1024:
            state = {"key": key}
    token = _current.set(state)
    try:
        yield
    finally:
        if state is not None:
            state.clear()
        _current.reset(token)


def remember(path, result, data):
    """Only retain ordinary, error-free MP4 reports. Never use a partial probe."""
    state = _current.get()
    if not state or "report" in state:
        return
    try:
        if (result.returncode != 0 or result.stderr or len(result.stdout) > 131072
                or state["key"] != probe_key(path)):
            return
        fmt, streams = data["format"], data["streams"]
        if (not isinstance(streams, list) or not 1 <= len(streams) <= 2
                or streams[0]["codec_type"] != "video"
                or streams[0]["codec_name"] not in ("hevc", "h264")
                or streams[0]["disposition"]["attached_pic"] != 0
                or (len(streams) == 2 and streams[1]["codec_type"] != "audio")
                or "mp4" not in fmt["format_name"].split(",")
                or int(fmt["size"]) != state["key"][-1][-1]
                or not 0 < float(fmt["duration"]) < math.inf):
            return
        state["report"] = data
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError):
        return


def report(path, executable="ffprobe"):
    state = _current.get()
    if not state or "report" not in state:
        return None
    try:
        if (state["key"] == probe_key(path) and tune_upload("SOURCE_PROBE")
                and os.path.samefile(shutil.which("ffprobe"), shutil.which(executable))):
            return state["report"]
    except (TypeError, OSError, ValueError):
        pass
    return None


def audio_hint(path):
    """Select an already-validated report on the job thread, before handing off audio."""
    if not _current.get() or not tune_upload("AUDIO_PROBE"):
        return None
    data = report(path, os.environ.get("FFPROBE_BIN", "ffprobe"))
    if not data:
        return None
    streams = data["streams"]
    if (len(streams) != 2 or streams[0].get("codec_name") != "hevc"
            or streams[1].get("codec_name") != "aac"
            or (streams[0].get("width"), streams[0].get("height")) not in
            ((1920, 1080), (1080, 1920))):
        return None
    # Recheck the same job's immutable file identity on the audio thread.
    return _current.get()


def audio_report(path, hint, executable):
    """Never use a stale file, a different binary, or data from another process."""
    from video_cert import _identity
    try:
        key, data = hint["key"], hint["report"]
        if (key[0] == os.getpid() and _identity(path) == key[-1] and
                os.path.samefile(shutil.which("ffprobe"), shutil.which(executable))):
            return data
    except (TypeError, OSError, ValueError, IndexError, KeyError):
        pass
    return None
