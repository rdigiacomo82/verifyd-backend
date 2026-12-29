"""CPU limits for the existing one-vCPU, fork-per-job Video upload worker."""
import os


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
