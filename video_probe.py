"""Reuse one successful ffprobe report during a single immutable upload."""
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
import json
import logging
import math
import os
import shutil
import subprocess

from video_cert import probe_key
from video_cpu import tune_upload

_current = ContextVar("video_source_probe", default=None)
log = logging.getLogger("verifyd.video_probe")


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


def _confirmed_timeline(path, executable, original, data):
    """Resolve only reporting differences, never change a timestamp or seek.

    This is an alternative to comparing summaries, only for paired phone
    tracks. The configured demuxer must still pass the normal clip planner,
    independent HEVC access checks, decoded PTS proof and output checks.
    """
    if not tune_upload("PHONE_TIMELINE"):
        return None
    source, configured = original["streams"][0], data["streams"][0]
    count = int(configured["nb_frames"])
    # At 12–18.46 s the first clip always starts at zero. Match the actual
    # millisecond seek used for the second and the whole-second preview seek.
    def offsets(seconds):
        return (f"{seconds * 0.65 - 4.0:.3f}", int(seconds * 0.20) if seconds > 12 else 0)

    a, b = (float(item["format"]["duration"]) for item in (original, data))
    if (not 12 <= b < 18.46 or offsets(a) != offsets(b)
            or source["index"] != 0 or original["streams"][1]["index"] != 1
            or configured.get("field_order") not in (None, "unknown")
            or any(float(item["format"]["start_time"]) != 0 for item in (original, data))):
        return None
    # The two summaries may count the MP4 track end or the original last
    # sample's end. Require whole 90 kHz ticks and one common final picture.
    ends = set()
    for stream in (source, configured):
        rate = Fraction(stream["avg_frame_rate"])
        duration = stream["duration_ts"]
        if type(duration) is not int or not 23 <= rate <= 30:
            return None
        nominal = count * 90000 / rate
        if nominal.denominator != 1 or nominal - duration not in (0, 1):
            return None
        ends.update((int(nominal), duration))
    if max(ends) - min(ends) > 1 or (len(ends) > 1 and
            os.getenv("VERIFYD_VIDEO_HEVC_ONE_TICK", "1") != "1"):
        return None

    def packets(binary):
        result = subprocess.run([
            binary, "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#561",
            "-show_entries", "packet=pts,dts,duration,flags,pos,size:packet_side_data=side_data_type",
            "-of", "json", path
        ], capture_output=True, text=True, timeout=5, check=True)
        if result.stderr or len(result.stdout) > 262144 or report(path) is not original:
            return None
        rows = json.loads(result.stdout)["packets"]
        if not isinstance(rows, list) or len(rows) != count:
            return None
        end = 0
        for row in rows:
            if (set(row) != {"pts", "dts", "duration", "flags", "pos", "size"}
                    or any(type(row[k]) is not int for k in ("pts", "dts", "duration"))
                    or row["pts"] != end or row["dts"] != end
                    or not 1800 <= row["duration"] <= 4500
                    or not isinstance(row["flags"], str) or not 2 <= len(row["flags"]) <= 8
                    or row["flags"].rstrip("_") not in ("", "K")):
                return None
            end += row["duration"]
        if (end not in ends or rows[-1]["pts"] <= (float(offsets(b)[0]) + 8.1) * 90000
                or any(not 1800 <= t - rows[-1]["pts"] <= 4500 for t in ends)):
            return None
        return rows

    reference = packets("ffprobe")
    if not reference:
        return None
    current = packets(executable)
    if not current:
        return None
    # Compare every sample's actual location, length, keyframe and clocks.
    # Only the final duration may reflect the proven unsampled end above.
    for i, (x, y) in enumerate(zip(reference, current)):
        if (any(x[k] != y[k] for k in ("pts", "dts", "pos", "size"))
                or ("K" in x["flags"]) != ("K" in y["flags"])
                or (i < count - 1 and x["duration"] != y["duration"])):
            return None
    return current


def phone_preflight(path, executable, fields):
    """Read the configured decoder's stream report and optional packet table.

    PATH and the bundled ffprobe may differ. The first, complete metadata
    inspection is an eligibility and consistency check only. Do not mix the
    binaries' fields or trust packets across jobs or across file changes.
    """
    if not _current.get() or not tune_upload("PHONE_PREFLIGHT"):
        return None
    try:
        original = report(path)
        if not original:
            log.info("Video phone preflight declined reason=source_report")
            return None
        stream = original["streams"][0]
        if (stream.get("codec_name") != "hevc" or stream.get("codec_tag_string") != "hvc1"
                or stream.get("pix_fmt") != "yuv420p" or stream.get("start_pts") != 0
                or (stream.get("width"), stream.get("height")) not in
                    ((1920, 1080), (1080, 1920))
                or not 12 <= float(original["format"]["duration"]) < 18.46
                or not 1 <= int(stream["nb_frames"]) <= 560):
            if stream.get("codec_name") == "hevc":
                log.info("Video HEVC preflight declined reason=source_profile")
            return None
        def differences(fresh, data):
            # Log only field names selected here, never untrusted tag values.
            changed = [k for k in (
                "codec_type", "codec_name", "codec_tag_string", "pix_fmt", "width", "height",
                "time_base", "start_pts", "nb_frames", "duration_ts", "avg_frame_rate")
                if fresh[k] != stream[k]]
            if float(data["format"]["duration"]) != float(original["format"]["duration"]):
                changed.append("duration")
            return changed

        # A video-only packet query cannot prove the matching AAC track
        # required by the certified preview's direct IDR seek. For eligible
        # rotated phones, collect both track descriptions from the configured
        # binary. The normal video-only packet query follows in the planner,
        # preserving its 561-packet ceiling and every original timing check.
        from video_cert import _phone_preview
        if (tune_upload("PHONE_TRACKS") and tune_upload("PREVIEW_IDR")
                and _current.get()["key"][-1][-1] <= 32 * 1024 * 1024
                and _phone_preview(stream) and len(original["streams"]) == 2
                and original["streams"][1].get("codec_name") == "aac"
                and stream.get("time_base") == "1/90000" and stream.get("has_b_frames") == 0):
            result = subprocess.run([
                executable, "-v", "error", "-show_entries", fields + ":stream=index",
                "-of", "json", path
            ], capture_output=True, text=True, timeout=10, check=True)
            if result.stderr or len(result.stdout) > 131072 or report(path) is not original:
                log.info("Video HEVC paired tracks declined reason=probe_or_identity")
                return None
            data = json.loads(result.stdout)
            fresh, audio = data["streams"]
            if (fresh["index"] != 0 or fresh["codec_type"] != "video" or not _phone_preview(fresh)
                    or fresh["time_base"] != "1/90000" or fresh["has_b_frames"] != 0
                    or audio["index"] != 1 or audio["codec_type"] != "audio"
                    or audio["codec_name"] != "aac"):
                log.info("Video HEVC paired tracks declined reason=track_layout")
                return None
            # _phone_preview verified both entire quarter-turn matrices.
            # Compare rotation rather than whitespace in the printed matrices.
            if fresh["side_data_list"][0]["rotation"] != stream["side_data_list"][0]["rotation"]:
                log.info("Video HEVC paired tracks declined reason=rotation")
                return None
            changed = differences(fresh, data)
            if changed:
                log.info("Video HEVC paired track mismatch fields=%s", ",".join(changed))
                if set(changed) <= {"duration_ts", "avg_frame_rate", "duration"}:
                    packets = _confirmed_timeline(path, executable, original, data)
                    if packets:
                        log.info("Video HEVC paired tracks reconciled packets=%d", len(packets))
                        return data, packets
                log.info("Video HEVC paired tracks declined reason=stream_mismatch")
                return None
            return data, None
        log.info("Video HEVC paired tracks declined reason=preview_profile")
        result = subprocess.run([
            executable, "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#561",
            "-show_entries", fields + ":packet=pts,dts,duration,flags,pos,size:"
            "packet_side_data=side_data_type", "-of", "json", path
        ], capture_output=True, text=True, timeout=10, check=True)
        if result.stderr or len(result.stdout) > 262144 or report(path) is not original:
            return None
        data = json.loads(result.stdout)
        packets = data.pop("packets")
        if (len(data["streams"]) != 1 or not isinstance(packets, list)
                or len(packets) != int(stream["nb_frames"])
                or not all(isinstance(p, dict) for p in packets)):
            return None
        fresh = data["streams"][0]
        if differences(fresh, data):
            log.info("Video HEVC preflight declined reason=stream_mismatch")
            return None
        return data, packets
    except (OSError, subprocess.SubprocessError, TypeError, LookupError, ValueError,
            AttributeError, ArithmeticError):
        log.info("Video phone preflight declined reason=incomplete_probe")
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
