"""CPU limits for the existing one-vCPU, fork-per-job Video upload worker."""
from contextlib import contextmanager
import logging
import os

log = logging.getLogger("verifyd.video_cpu")


def tune_upload(stage):
    """Resolve on the job thread, before launching any FFmpeg subprocesses."""
    if os.getenv("VERIFYD_VIDEO_CPU_" + stage, "1") != "1":
        return False
    try:
        from rq import get_current_job
        job = get_current_job()
        return job is not None and job.func_name == "worker.process_upload_job"
    except (ImportError, AttributeError, RuntimeError):
        return False


@contextmanager
def one_thread(get_count, set_count):
    """Scope a native pool limit to an isolated upload job. Never tune the RQ parent."""
    restore = None
    try:
        old = get_count()
        if old > 1:
            restore = old
            set_count(1)
    except Exception:
        log.warning("Native video thread limit unavailable")
    try:
        yield
    finally:
        if restore is not None:
            try:
                set_count(restore)
            except Exception:
                log.warning("Native thread restore unavailable in isolated video job")


def read_clip_frames(cap, indices):
    """Read an ordered sample from a new, locally encoded 30 fps clip.

    The caller owns the capture. On any mismatch it must use the original
    seek path for the entire sample. Never pass untrusted source media here.
    """
    try:
        import cv2
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (not 1 <= count <= 240 or cap.get(cv2.CAP_PROP_FPS) != 30 or
                width != 320 or not 0 < height <= 640 or
                cap.get(cv2.CAP_PROP_POS_FRAMES) != 0 or not 1 <= len(indices) <= 24):
            return None
        frames = []
        pos = 0
        for target in indices:
            if not pos <= target < count:
                return None
            while pos < target:
                if not cap.grab():
                    return None
                pos += 1
            ok, frame = cap.read()
            pos += 1
            if (not ok or frame is None or frame.shape != (height, width, 3) or
                    cap.get(cv2.CAP_PROP_POS_FRAMES) != pos):
                return None
            frames.append(frame)
        return frames
    except Exception:
        return None
