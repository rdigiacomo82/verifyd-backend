# ============================================================
#  VeriFYD — worker.py
#
#  RQ background worker for async video/photo/document analysis.
#
#  Phase 9A-1 update:
#  - For REAL documents, create the existing certified PDF exactly as before.
#  - Also create a universal VeriFYD certified file package ZIP containing
#    the original file, certified PDF report, hashes, signed seal, and metadata.
#  - Existing video/photo behavior is preserved.
# ============================================================

import os
import logging
import hashlib
import json
import tempfile
import shutil

log = logging.getLogger("verifyd.worker")
logging.basicConfig(level=logging.INFO)

# IMPORTANT:
# Do NOT pre-warm HuggingFace / transformer models at module import time.
# Detection modules lazy-load/cache models only when an actual job needs them.

RESULT_TTL = 1800   # 30 min


def _get_redis():
    import redis
    url = os.environ.get("REDIS_URL", "redis://localhost:6379")
    return redis.from_url(url, decode_responses=False)


def _sha256_file(path: str) -> str:
    """Compute SHA256 of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _finish_video_download(path, key, remove):
    """Only after a successful GET. Join local hashing and remote cleanup before detection."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    started = time.monotonic()
    future = None
    try:
        overlap = (os.getenv("VERIFYD_VIDEO_HASH_OVERLAP", "1") == "1"
                   and os.path.getsize(path) >= 8 * 1024 * 1024)
    except OSError:
        overlap = False
    if overlap:
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                future = pool.submit(_sha256_file, path)
            except RuntimeError:
                log.warning("Video background hashing unavailable, hashing inline")
            # Keep the storage client and job context on the worker thread.
            remove(key, video_transfer=True)
    else:
        remove(key, video_transfer=True)
    digest = future.result() if future is not None else _sha256_file(path)
    log.info("Video hash and cleanup overlap=%s duration_ms=%d",
             future is not None, 1000 * (time.monotonic() - started))
    return digest


def _store_result(redis_conn, job_id: str, result: dict) -> None:
    redis_conn.setex(f"result:{job_id}", RESULT_TTL, json.dumps(result))
    log.info("Stored result: job=%s label=%s auth=%s video_ready=%s",
             job_id, result.get("label"), result.get("authenticity_score"), result.get("video_ready"))


# ─────────────────────────────────────────────────────────────
#  Phase 3A — VeriFYD Content Credentials Plus Report
# ─────────────────────────────────────────────────────────────
def _content_credentials_report_for_path(path: str, filename: str = "", media_type: str = "") -> dict:
    """
    Best-effort C2PA / Content Credentials inspection.

    This is informational in Phase 3A. It does not make or override the final
    authenticity decision; it adds a provenance card to the verification result.
    """
    try:
        from c2pa_checker import analyze_content_credentials
        return analyze_content_credentials(path, filename=filename, media_type=media_type)
    except Exception as exc:
        log.warning("Content Credentials Plus report failed for %s: %s", filename, exc)
        return {
            "title": "VeriFYD Content Credentials Plus Report",
            "status": "CONTENT_CREDENTIALS_UNAVAILABLE",
            "manifest_found": False,
            "manifest_valid": "unknown",
            "claim_generator": "",
            "reported_actions": [],
            "ingredients": [],
            "interpretation": (
                "Content Credentials inspection was not available for this file. "
                "This does not affect VeriFYD's forensic, AI, metadata, hash, and file-structure analysis."
            ),
            "risk_level": "informational",
            "filename": filename or "",
            "media_type": media_type or "",
            "tool_available": False,
            "tool_used": "",
            "technical_notes": [str(exc)[:200]],
        }




# ─────────────────────────────────────────────────────────────
#  Content Credentials AI / generative provenance override
# ─────────────────────────────────────────────────────────────
def _content_credentials_ai_provenance_detected(report: dict) -> bool:
    """Return True when C2PA / Content Credentials explicitly claim AI or generative media.

    This is intentionally narrow: it only triggers when the embedded provenance
    itself points to an AI/generative tool or workflow. It does not punish files
    merely for having missing or normal Content Credentials.
    """
    if not isinstance(report, dict) or not report.get("manifest_found"):
        return False

    text_parts = [
        str(report.get("status", "")),
        str(report.get("claim_generator", "")),
        str(report.get("risk_level", "")),
        " ".join(str(x) for x in (report.get("reported_actions") or [])),
        " ".join(str(x) for x in (report.get("ingredients") or [])),
        str(report.get("interpretation", "")),
    ]
    blob = " ".join(text_parts).lower().replace("_", " ").replace("-", " ")

    generative_terms = (
        "ai or generative", "generative tool", "generative media", "ai generator",
        "ai generated", "generated image", "created with ai", "adobe firefly",
        "firefly", "openai", "dall e", "dalle", "midjourney", "runway",
        "sora", "pika", "kling", "stable diffusion", "stability ai",
        "microsoft designer", "canva", "gemini", "imagen",
    )
    return any(term in blob for term in generative_terms)


def _apply_content_credentials_ai_override(
    authenticity: int,
    label: str,
    detail: dict,
    certify: bool,
    report: dict,
    media_type: str = "file",
) -> tuple[int, str, dict, bool]:
    """Use explicit signed AI/generative provenance as source-level evidence.

    Pixel/GPT engines can miss photorealistic generative images. When Content
    Credentials explicitly identify an AI/generative workflow, VeriFYD should
    not certify the file as real just because it looks camera-like.
    """
    if not _content_credentials_ai_provenance_detected(report):
        return authenticity, label, detail, certify

    detail = dict(detail or {})
    generator = str(report.get("claim_generator") or "generative media tool").replace("_", " ").strip()
    status = str(report.get("status") or "AI/generative provenance claimed").replace("_", " ").strip()
    reason = (
        f"Embedded Content Credentials identify an AI/generative workflow"
        f" ({generator}). VeriFYD treats signed provenance as source-level evidence, "
        f"even when pixel and visual realism signals appear natural."
    )

    detail["content_credentials_provenance_override"] = True
    detail["provenance_override"] = True
    detail["ai_source_detected"] = True
    detail["ai_source_generator"] = generator
    detail["ai_source_confidence"] = "high" if str(report.get("manifest_valid", "")).lower() in ("true", "yes", "valid") or report.get("manifest_valid") is True else "medium"
    detail["ai_source_matched"] = status
    detail["ai_score"] = max(int(float(detail.get("ai_score", 0) or 0)), 95)
    detail["signal_ai_score"] = max(int(float(detail.get("signal_ai_score", 0) or 0)), 95)
    detail["gpt_ai_score"] = max(int(float(detail.get("gpt_ai_score", 0) or 0)), 95)
    detail["gpt_reasoning"] = (reason + " " + str(detail.get("gpt_reasoning", ""))).strip()[:1200]

    flags = list(detail.get("gpt_flags") or [])
    for flag in ("content_credentials_ai_provenance", "generative_tool_claimed"):
        if flag not in flags:
            flags.append(flag)
    detail["gpt_flags"] = flags

    log.info(
        "CONTENT_CREDENTIALS_OVERRIDE: %s label=%s→AI authenticity=%s→5 generator=%s status=%s",
        media_type, label, authenticity, generator, status,
    )
    return 5, "AI", detail, False


# ─────────────────────────────────────────────────────────────
#  Runtime diagnostics / document-rendering dependencies
# ─────────────────────────────────────────────────────────────
_OFFICE_DIAGNOSTICS_LOGGED = False

_OFFICE_EXTRA_PATHS = (
    "/usr/lib/libreoffice/program",
    "/usr/local/lib/libreoffice/program",
    "/opt/libreoffice/program",
)


def _ensure_office_paths() -> None:
    """
    Make common LibreOffice executable folders visible to child modules.

    Some Linux images install soffice under /usr/lib/libreoffice/program
    even when /usr/bin/soffice is not present. doc_certifier.py uses
    shutil.which("soffice") / shutil.which("libreoffice"), so updating PATH
    here allows the existing conversion logic to work without changing
    doc_certifier.py again.
    """
    current_path = os.environ.get("PATH", "")
    parts = [p for p in current_path.split(os.pathsep) if p]
    changed = False

    for extra in _OFFICE_EXTRA_PATHS:
        if os.path.isdir(extra) and extra not in parts:
            parts.insert(0, extra)
            changed = True

    if changed:
        os.environ["PATH"] = os.pathsep.join(parts)


def _which_office_binary() -> str:
    """Return the best LibreOffice/soffice executable path available."""
    _ensure_office_paths()

    found = shutil.which("soffice") or shutil.which("libreoffice")
    if found:
        return found

    for extra in _OFFICE_EXTRA_PATHS:
        for name in ("soffice", "libreoffice"):
            candidate = os.path.join(extra, name)
            if os.path.exists(candidate) and os.access(candidate, os.X_OK):
                return candidate

    return ""


def _office_version(binary: str) -> str:
    """Best-effort LibreOffice version string for Render logs."""
    if not binary:
        return ""
    try:
        import subprocess
        proc = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=20)
        output = (proc.stdout or proc.stderr or "").strip()
        return output[:300]
    except Exception as e:
        return f"version_check_failed: {e}"[:300]


def _log_worker_runtime_dependencies(context: str = "startup", force: bool = False) -> None:
    """
    Log the exact worker runtime state needed to diagnose document rendering.

    This intentionally logs only paths/binary availability, not secrets.
    """
    global _OFFICE_DIAGNOSTICS_LOGGED
    if _OFFICE_DIAGNOSTICS_LOGGED and not force:
        return

    _ensure_office_paths()
    office_bin = _which_office_binary()
    log.info("Worker runtime diagnostics [%s]: PATH=%s", context, os.environ.get("PATH", ""))
    log.info("Worker runtime diagnostics [%s]: shutil.which('soffice')=%s", context, shutil.which("soffice"))
    log.info("Worker runtime diagnostics [%s]: shutil.which('libreoffice')=%s", context, shutil.which("libreoffice"))
    log.info("Worker runtime diagnostics [%s]: selected_office_binary=%s", context, office_bin or "NOT_FOUND")
    if office_bin:
        log.info("Worker runtime diagnostics [%s]: office_version=%s", context, _office_version(office_bin))

    _OFFICE_DIAGNOSTICS_LOGGED = True


# Log once when the RQ worker imports this module.
_log_worker_runtime_dependencies("module_import")



def process_upload_job(file_key: str, filename: str, email: str, suppress_email: bool = False) -> dict:
    """Background job: retrieve uploaded video, analyze it, store result."""
    from rq import get_current_job
    from detection import run_detection_multiclip
    from video import stamp_preview
    from database import insert_certificate, increment_user_uses, update_certificate_hashes
    from config import BASE_URL
    from emailer import send_certification_email

    rq_job = get_current_job()
    job_id = rq_job.id if rq_job else file_key.replace("file:", "")
    r = _get_redis()

    LABEL_UI = {
        "REAL": ("REAL VIDEO VERIFIED", "green", True),
        "UNDETERMINED": ("VIDEO UNDETERMINED", "blue", False),
        "AI": ("AI DETECTED", "red", False),
    }

    suffix = os.path.splitext(filename)[1] or ".mp4"
    tmp_path = os.path.join(tempfile.gettempdir(), f"{job_id}{suffix}")

    if file_key.startswith("r2:"):
        r2_key = file_key[3:]
        try:
            from storage import download_video, delete_video
            download_video(r2_key, tmp_path, video_transfer=True)
            sha256 = _finish_video_download(tmp_path, r2_key, delete_video)
            log.info("Retrieved file from R2: job=%s key=%s size=%d bytes", job_id, r2_key, os.path.getsize(tmp_path))
        except Exception as e:
            log.error("R2 download failed: key=%s job=%s error=%s", r2_key, job_id, e)
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            result = {"job_status": "error", "error": "File could not be retrieved. Please re-upload."}
            _store_result(r, job_id, result)
            return result
    else:
        file_bytes = r.get(file_key)
        if not file_bytes:
            result = {"job_status": "error", "error": "File expired from queue. Please re-upload."}
            _store_result(r, job_id, result)
            return result
        with open(tmp_path, "wb") as f:
            f.write(file_bytes)
        r.delete(file_key)
        sha256 = hashlib.sha256(file_bytes).hexdigest()

    pending = None
    try:
        log.info("Worker: starting detection for job=%s", job_id)

        # AI_SOURCE_PROVENANCE_PATCH: preserve original upload filename/source text.
        # Detection receives a temp/R2-staged path, so write a sidecar to keep
        # evidence such as "Made with @higgsfield.ai" available to detection.py.
        try:
            import json as _json
            _sidecar_path = os.path.splitext(tmp_path)[0] + ".meta.json"
            _sidecar_data = {
                "source": "upload",
                "original_filename": filename or "",
                "submitted_email": email or "",
                "job_id": job_id or "",
            }
            with open(_sidecar_path, "w", encoding="utf-8") as _sf:
                _json.dump(_sidecar_data, _sf, ensure_ascii=False)
            log.info("Worker: wrote upload source sidecar for provenance detection: %s", _sidecar_path)
        except Exception as _sidecar_exc:
            log.warning("Worker: could not write upload source sidecar for %s: %s", job_id, _sidecar_exc)

        import time
        started = time.monotonic()
        overlap = os.getenv("VERIFYD_VIDEO_REVIEW_OVERLAP", "1") == "1"
        from video_review import upload_review, withheld_video_result
        from video_probe import upload_probe
        from video_pending import PendingPreview
        pending = PendingPreview(tmp_path, job_id)
        with upload_review(pending=pending) as review, upload_probe(tmp_path):
            authenticity, label, detail = run_detection_multiclip(
                tmp_path, overlap_review=overlap, review=review)
        content_credentials_report = _content_credentials_report_for_path(tmp_path, filename, "video")
        ui_text, color, certify = LABEL_UI.get(label, ("VIDEO UNDETERMINED", "blue", False))
        authenticity, label, detail, certify = _apply_content_credentials_ai_override(
            authenticity, label, detail, certify, content_credentials_report, "video"
        )
        ui_text, color, _default_certify = LABEL_UI.get(label, ("VIDEO UNDETERMINED", "blue", False))
        certify = bool(certify and _default_certify)
        if not certify:
            pending.close()

        increment_user_uses(email)
        # Evaluate signed AI provenance first. A visual hold is terminal and
        # must never create a publicly verifiable database record by job ID.
        if label != "AI" and detail.get("visual_review_complete") is False:
            result = withheld_video_result()
            _store_result(r, job_id, result)
            return result
        insert_certificate(
            cert_id=job_id,
            email=email,
            original_file=filename,
            label=label,
            authenticity=authenticity,
            ai_score=detail["ai_score"],
            sha256=sha256,
        )

        try:
            update_certificate_hashes(job_id, original_sha256=sha256)
        except Exception as hash_e:
            log.warning("Worker: original hash persistence failed for %s: %s", job_id, hash_e)

        result = {
            "status": ui_text,
            "authenticity_score": authenticity,
            "color": color,
            "label": label,
            "gpt_reasoning": detail.get("gpt_reasoning", ""),
            "gpt_flags": detail.get("gpt_flags", []),
            "signal_score": detail.get("signal_ai_score", 0),
            "gpt_score": detail.get("gpt_ai_score", 0),
            "audio_score": detail.get("audio_ai_score", 50),
            "audio_confidence": detail.get("audio_confidence", "unavailable"),
            "audio_contribution": detail.get("audio_contribution", 0),
            "audio_evidence": detail.get("audio_evidence", []),
            # AI_SOURCE_PROVENANCE_PATCH: expose provenance flags in job results
            "ai_source_detected": detail.get("ai_source_detected", False),
            "ai_source_generator": detail.get("ai_source_generator", ""),
            "ai_source_matched": detail.get("ai_source_matched", ""),
            "ai_source_confidence": detail.get("ai_source_confidence", ""),
            "blend_mode": detail.get("blend_mode", ""),
            "provenance_override": detail.get("provenance_override", False),
            "content_credentials_report": content_credentials_report,
            "job_status": "complete",
            "video_ready": False,
        }

        if certify:
            result["certificate_id"] = job_id
            result["download_url"] = f"{BASE_URL}/download/{job_id}"
            result["certification_status"] = "processing"
        _store_result(r, job_id, result)
        analyzed = time.monotonic()
        log.info("Video verdict duration_ms=%d overlap_review=%s", 1000 * (analyzed-started), overlap)

        if certify:
            certified_path = os.path.join(tempfile.gettempdir(), f"cert_{job_id}.mp4")
            download_url = f"{BASE_URL}/download/{job_id}"
            try:
                if not pending.finish(certified_path, label=label, certify=certify):
                    stamp_preview(tmp_path, certified_path, job_id)

                if not os.path.isfile(certified_path) or not os.path.getsize(certified_path):
                    raise RuntimeError("Certified preview unavailable")
                from database import get_user_status as _gus
                try:
                    _plan = _gus(email).get("plan", "free")
                except Exception:
                    _plan = "free"

                _stored_in_r2 = False
                try:
                    from storage import upload_certified, r2_available
                    if r2_available():
                        upload_certified(job_id, certified_path, _plan)
                        os.remove(certified_path)
                        _stored_in_r2 = True
                        log.info("Worker: certified video stored in R2: job=%s plan=%s", job_id, _plan)
                except Exception as _r2e:
                    log.warning("R2 cert upload failed, falling back to Redis: %s", _r2e)

                if not _stored_in_r2:
                    _cert_ttl = {"free": 86400, "creator": 259200, "pro": 604800, "enterprise": 2592000}.get(_plan, 86400)
                    with open(certified_path, "rb") as vf:
                        cert_bytes = vf.read()
                    if str(job_id).startswith(("docs-", "docschild-")):
                        raise RuntimeError("Private Docs artifact storage failed")
                    r.setex(f"cert:{job_id}", _cert_ttl, cert_bytes)
                    os.remove(certified_path)

                result["video_ready"] = True
                result["certification_status"] = "ready"
                _store_result(r, job_id, result)
                log.info("Certified preview duration_ms=%d", 1000 * (time.monotonic()-analyzed))

                if email and "@" in email:
                    try:
                        if suppress_email:
                            log.info("Worker: certification email suppressed for child job=%s", job_id)
                        else:
                            send_certification_email(email, job_id, authenticity, filename, download_url)
                    except Exception as e:
                        log.warning("Worker: email failed for %s: %s", job_id, e)

            except Exception as e:
                log.error("Worker: stamp failed for %s: %s", job_id, e)
                result["video_ready"] = False
                result["certification_status"] = "failed"
                result["certification_error"] = "Certified video generation failed, but analysis completed."
                _store_result(r, job_id, result)
        return result
    except Exception as e:
        log.exception("Worker: job %s failed", job_id)
        result = {"job_status": "error", "error": str(e)[:300]}
        _store_result(r, job_id, result)
        return result
    finally:
        if pending is not None:
            pending.close()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
            log.info("Worker: cleaned up temp file %s", tmp_path)



def process_audio_upload_job(file_key: str, filename: str, email: str, suppress_email: bool = False) -> dict:
    """Background job: retrieve standalone audio, analyze it, certify REAL audio, and store result."""
    import os as _os
    import tempfile
    import hashlib
    from rq import get_current_job
    from audio_detector import analyze_audio
    from database import insert_certificate, increment_user_uses, get_user_status as _gus, update_certificate_hashes
    from config import BASE_URL
    from emailer import send_certification_email

    rq_job = get_current_job()
    job_id = rq_job.id if rq_job else file_key.replace("file:", "")
    r = _get_redis()

    AUDIO_LABEL_UI = {
        "REAL": ("REAL AUDIO VERIFIED", "green", True),
        "UNDETERMINED": ("AUDIO REVIEW RECOMMENDED", "blue", True),
        "AI": ("AI AUDIO DETECTED", "red", False),
    }

    ext = _os.path.splitext(filename)[1].lower() or ".mp3"
    if ext not in (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".webm"):
        ext = ".mp3"
    tmp_path = _os.path.join(tempfile.gettempdir(), f"{job_id}{ext}")

    try:
        if file_key.startswith("r2:"):
            r2_key = file_key[3:]
            from storage import download_video, delete_video
            download_video(r2_key, tmp_path)
            delete_video(r2_key)
            sha256 = _sha256_file(tmp_path)
            log.info("Worker: retrieved audio from R2: job=%s key=%s size=%d bytes", job_id, r2_key, _os.path.getsize(tmp_path))
        else:
            file_bytes = r.get(file_key)
            if not file_bytes:
                result = {"job_status": "error", "error": "Audio file expired from queue. Please re-upload."}
                _store_result(r, job_id, result)
                return result
            with open(tmp_path, "wb") as fh:
                fh.write(file_bytes)
            r.delete(file_key)
            sha256 = hashlib.sha256(file_bytes).hexdigest()

        detail = analyze_audio(tmp_path)
        content_credentials_report = _content_credentials_report_for_path(tmp_path, filename, "audio")
        audio_score = int(detail.get("audio_ai_score", 50))
        authenticity = max(0, min(100, 100 - audio_score))
        # Keep audio scoring aligned with current VeriFYD certificate thresholds:
        # 55–100 = REAL / Certified, 40–54 = UNDETERMINED, 0–39 = AI/Tampering Detected.
        if authenticity >= 55:
            label = "REAL"
        elif authenticity >= 40:
            label = "UNDETERMINED"
        else:
            label = "AI"

        ui_text, color, certify = AUDIO_LABEL_UI.get(label, ("AUDIO UNDETERMINED", "blue", False))
        authenticity, label, detail, certify = _apply_content_credentials_ai_override(
            authenticity, label, detail, certify, content_credentials_report, "audio"
        )
        ui_text, color, _default_certify = AUDIO_LABEL_UI.get(label, ("AUDIO UNDETERMINED", "blue", False))
        certify = bool(certify and _default_certify)

        increment_user_uses(email)
        insert_certificate(
            cert_id=job_id,
            email=email,
            original_file=filename,
            label=label,
            authenticity=authenticity,
            ai_score=audio_score,
            sha256=sha256,
            original_sha256=sha256,
        )

        try:
            update_certificate_hashes(job_id, original_sha256=sha256)
        except Exception as hash_e:
            log.warning("Worker: original hash persistence failed for %s: %s", job_id, hash_e)

        result = {
            "status": ui_text,
            "authenticity_score": authenticity,
            "color": color,
            "label": label,
            "media_type": "audio",
            "job_status": "complete",
            "audio_ready": False,
            "certified_audio_ready": False,
            "audio_score": audio_score,
            "base_audio_score": detail.get("base_audio_ai_score", audio_score),
            "audio_confidence": detail.get("confidence", "low"),
            "audio_evidence": detail.get("evidence", []),
            "audio_duration": detail.get("audio_duration", 0),
            "duration_mismatch": detail.get("duration_mismatch", 0),
            "stereo_corr": detail.get("stereo_corr"),
            "gpt_audio_score": detail.get("gpt_audio_score", 0),
            "gpt_audio_available": detail.get("gpt_audio_available", False),
            "gpt_audio_adjustment": detail.get("gpt_audio_adjustment", 0),
            "gpt_audio_reasoning": detail.get("gpt_audio_reasoning", ""),
            "gpt_audio_flags": detail.get("gpt_audio_flags", []),
            "signal_score": audio_score,
            "gpt_score": detail.get("gpt_audio_score", 0),
            "gpt_reasoning": _audio_reasoning_for_ui(detail, label),
            "gpt_flags": detail.get("evidence", [])[:5],
            "sha256": sha256,
            "certificate_id": job_id,
            "content_credentials_report": content_credentials_report,
        }

        if certify:
            result["download_url"] = f"{BASE_URL}/download-audio/{job_id}"
            result["share_url"] = result["download_url"]
            result["download_type"] = "certified_audio"
            result["certification_status"] = "processing"
            result["certified_audio_ready"] = False

        _store_result(r, job_id, result)

        if certify:
            certified_path = _os.path.join(tempfile.gettempdir(), f"cert_audio_{job_id}{ext}")
            download_url = f"{BASE_URL}/download-audio/{job_id}"
            try:
                log.info(
                    "Worker: creating certified audio: job=%s src=%s dest=%s label=%s auth=%s",
                    job_id, tmp_path, certified_path, label, authenticity,
                )
                _create_certified_audio_copy(
                    src_path=tmp_path,
                    dest_path=certified_path,
                    cert_id=job_id,
                    authenticity=authenticity,
                    sha256=sha256,
                    filename=filename,
                )
                _cert_exists = _os.path.exists(certified_path)
                _cert_size = _os.path.getsize(certified_path) if _cert_exists else 0
                log.info(
                    "Worker: certified audio created: job=%s exists=%s size=%d path=%s",
                    job_id, _cert_exists, _cert_size, certified_path,
                )
                if not _cert_exists or _cert_size < 256:
                    raise RuntimeError("Certified audio output missing or too small")

                certified_audio_sha256 = _sha256_file(certified_path)
                result["certified_audio_sha256"] = certified_audio_sha256
                result["certified_file_hash"] = certified_audio_sha256
                try:
                    update_certificate_hashes(
                        job_id,
                        original_sha256=sha256,
                        certified_audio_sha256=certified_audio_sha256,
                        certified_file_hash=certified_audio_sha256,
                    )
                    log.info("Worker: certified audio sha256 calculated job=%s hash=%s", job_id, certified_audio_sha256)
                except Exception as hash_e:
                    log.warning("Worker: certified audio hash persistence failed for %s: %s", job_id, hash_e)

                try:
                    _plan = _gus(email).get("plan", "free")
                except Exception:
                    _plan = "free"

                _stored = False
                try:
                    from storage import r2_available, upload_certified_audio
                    if r2_available():
                        log.info(
                            "Worker: uploading certified audio to R2: job=%s path=%s size=%d plan=%s",
                            job_id, certified_path, _os.path.getsize(certified_path), _plan,
                        )
                        upload_certified_audio(job_id, certified_path, _plan, ext)
                        _os.remove(certified_path)
                        _stored = True
                        log.info("Worker: certified audio stored in R2: job=%s plan=%s ext=%s", job_id, _plan, ext)
                except Exception as _r2e:
                    log.warning("R2 audio cert upload failed, falling back to Redis: %s", _r2e)

                if not _stored and _os.path.exists(certified_path):
                    _cert_ttl = {"free": 86400, "creator": 259200, "pro": 604800, "enterprise": 2592000}.get(_plan, 86400)
                    with open(certified_path, "rb") as af:
                        cert_bytes = af.read()
                    if str(job_id).startswith(("docs-", "docschild-")):
                        raise RuntimeError("Private Docs artifact storage failed")
                    r.setex(f"audiocert:{job_id}", _cert_ttl, cert_bytes)
                    if str(job_id).startswith(("docs-", "docschild-")):
                        raise RuntimeError("Private Docs artifact storage failed")
                    r.setex(f"audiocert:{job_id}:ext", _cert_ttl, ext)
                    _os.remove(certified_path)
                    log.info("Worker: certified audio stored in Redis fallback: job=%s ttl=%s", job_id, _cert_ttl)

                if email and "@" in email:
                    try:
                        if suppress_email:
                            sent = False
                            log.info("Worker: audio certification email suppressed for child job=%s", job_id)
                        else:
                            sent = send_certification_email(email, job_id, authenticity, filename, download_url, is_audio=True)
                        log.info("Worker: audio certification email sent=%s job=%s", sent, job_id)
                    except Exception as em:
                        log.warning("Worker: audio certification email failed for %s: %s", job_id, em)

                result["audio_ready"] = True
                result["certified_audio_ready"] = True
                result["certification_status"] = "ready"
                result["download_url"] = download_url
                result["share_url"] = download_url
                result["download_type"] = "certified_audio"
                _store_result(r, job_id, result)
            except Exception as cert_err:
                log.error("Worker: audio certification failed for %s: %s", job_id, cert_err)
                result["audio_ready"] = False
                result["certified_audio_ready"] = False
                result["certification_status"] = "failed"
                result["certification_error"] = "Certified audio generation failed, but analysis completed."
                _store_result(r, job_id, result)

        log.info("Worker: audio detection complete job=%s label=%s auth=%d score=%d", job_id, label, authenticity, audio_score)
        return result
    except Exception as e:
        log.exception("Worker: audio job %s failed", job_id)
        result = {"job_status": "error", "error": str(e)[:300]}
        _store_result(r, job_id, result)
        return result
    finally:
        if _os.path.exists(tmp_path):
            _os.remove(tmp_path)
            log.info("Worker: cleaned up audio temp file %s", tmp_path)



def _create_certified_audio_copy(src_path: str, dest_path: str, cert_id: str, authenticity: int, sha256: str, filename: str) -> None:
    """
    Create a certified audio artifact without audible watermarking.

    Preferred path uses ffmpeg stream-copy with metadata tags, preserving the
    original audio frames where the container supports it. Fallback is byte copy.
    """
    import os as _os
    import shutil
    import subprocess

    metadata_args = [
        "-metadata", "title=VeriFYD Certified Audio",
        "-metadata", f"comment=VeriFYD Certificate ID: {cert_id}; Authenticity Score: {authenticity}; SHA-256: {sha256}",
        "-metadata", "encoded_by=VeriFYD",
        "-metadata", f"verifyd_certificate_id={cert_id}",
        "-metadata", f"verifyd_authenticity={authenticity}",
        "-metadata", f"verifyd_original_sha256={sha256}",
        "-metadata", f"verifyd_original_filename={filename[:180]}",
    ]

    cmd = [
        "ffmpeg", "-y", "-i", src_path,
        "-vn", "-map", "0:a:0",
        "-c:a", "copy",
        *metadata_args,
        dest_path,
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90)
        if proc.returncode == 0 and _os.path.exists(dest_path) and _os.path.getsize(dest_path) > 256:
            return
        log.warning("Certified audio ffmpeg metadata copy failed, falling back to byte copy: %s", proc.stderr.decode(errors="replace")[-200:])
    except Exception as e:
        log.warning("Certified audio ffmpeg metadata copy exception, falling back to byte copy: %s", e)

    shutil.copyfile(src_path, dest_path)



def _audio_reasoning_for_ui(detail: dict, label: str) -> str:
    """Short user-safe explanation for standalone audio results."""
    evidence = detail.get("evidence", []) if isinstance(detail, dict) else []
    evidence_text = "; ".join(str(x) for x in evidence[:3])
    if not evidence_text:
        evidence_text = "Audio forensic signals were limited or inconclusive."
    gpt_note = ""
    if isinstance(detail, dict) and detail.get("gpt_audio_available"):
        gpt_note = f" Spectrogram review nudged the score {int(detail.get('gpt_audio_adjustment', 0)):+d}."
    if label == "REAL":
        return f"Audio analysis found more natural recording characteristics than synthetic-audio indicators. {evidence_text}{gpt_note}"
    if label == "AI":
        return f"Audio analysis found synthetic-media indicators in the track. {evidence_text}{gpt_note}"
    return f"Audio analysis was mixed or inconclusive. {evidence_text}{gpt_note}"




def process_photo_upload_job(file_key: str, filename: str, email: str, suppress_email: bool = False) -> dict:
    """Background job: retrieve photo from R2/Redis, analyze it, stamp if REAL, store result."""
    import os as _os
    import tempfile
    import hashlib
    from rq import get_current_job
    from photo_detection import run_photo_detection
    from database import insert_certificate, increment_user_uses, get_user_status as _gus, update_certificate_hashes
    from config import BASE_URL
    from emailer import send_certification_email

    rq_job = get_current_job()
    job_id = rq_job.id if rq_job else file_key.replace("file:", "")
    r = _get_redis()

    LABEL_UI = {
        "REAL": ("REAL PHOTO VERIFIED", "green", True),
        "UNDETERMINED": ("PHOTO UNDETERMINED", "blue", False),
        "AI": ("AI DETECTED", "red", False),
    }

    ext = _os.path.splitext(filename)[1].lower() or ".jpg"
    if ext not in (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"):
        ext = ".jpg"
    tmp_path = _os.path.join(tempfile.gettempdir(), f"{job_id}{ext}")

    try:
        if file_key.startswith("r2:"):
            r2_key = file_key[3:]
            from storage import download_video, delete_video
            download_video(r2_key, tmp_path)
            delete_video(r2_key)
            sha256 = _sha256_file(tmp_path)
            log.info("Worker: retrieved photo from R2: job=%s key=%s size=%d bytes", job_id, r2_key, _os.path.getsize(tmp_path))
        else:
            file_bytes = r.get(file_key)
            if not file_bytes:
                result = {"job_status": "error", "error": "Photo expired from queue. Please re-upload."}
                _store_result(r, job_id, result)
                return result
            with open(tmp_path, "wb") as fh:
                fh.write(file_bytes)
            r.delete(file_key)
            sha256 = hashlib.sha256(file_bytes).hexdigest()

        authenticity, label, detail = run_photo_detection(tmp_path)
        content_credentials_report = _content_credentials_report_for_path(tmp_path, filename, "photo")
        ui_text, color, certify = LABEL_UI.get(label, ("PHOTO UNDETERMINED", "blue", False))
        authenticity, label, detail, certify = _apply_content_credentials_ai_override(
            authenticity, label, detail, certify, content_credentials_report, "photo"
        )
        ui_text, color, _default_certify = LABEL_UI.get(label, ("PHOTO UNDETERMINED", "blue", False))
        certify = bool(certify and _default_certify)

        increment_user_uses(email)
        insert_certificate(
            cert_id=job_id,
            email=email,
            original_file=filename,
            label=label,
            authenticity=authenticity,
            ai_score=detail["ai_score"],
            sha256=sha256,
        )

        try:
            update_certificate_hashes(job_id, original_sha256=sha256)
        except Exception as hash_e:
            log.warning("Worker: photo original hash persistence failed for %s: %s", job_id, hash_e)

        result = {
            "status": ui_text,
            "authenticity_score": authenticity,
            "color": color,
            "label": label,
            "gpt_reasoning": detail.get("gpt_reasoning", ""),
            "gpt_flags": detail.get("gpt_flags", []),
            "signal_score": detail.get("signal_ai_score", 0),
            "gpt_score": detail.get("gpt_ai_score", 0),
            "ela_score": detail.get("ela_score", 0),
            "generator_guess": detail.get("generator_guess", "Unknown"),
            "media_type": "photo",
            "content_credentials_report": content_credentials_report,
            "job_status": "complete",
            "photo_ready": False,
        }

        if certify:
            result["certificate_id"] = job_id
            result["download_url"] = f"{BASE_URL}/download-photo/{job_id}"
            result["certification_status"] = "processing"

        _store_result(r, job_id, result)

        if not certify:
            return result

        certified_ext = ext
        certified_path = _os.path.join(tempfile.gettempdir(), f"cert_{job_id}{certified_ext}")
        download_url = f"{BASE_URL}/download-photo/{job_id}"
        _heic_converted = None

        try:
            from video import stamp_photo

            _stamp_src = tmp_path
            if ext in (".heic", ".heif"):
                import subprocess as _sp
                import tempfile as _tf

                with _tf.NamedTemporaryFile(suffix=".jpg", delete=False) as _jpg_file:
                    _jpg_tmp = _heic_converted = _jpg_file.name
                _converted_ok = False

                try:
                    _r = _sp.run(["ffmpeg", "-y", "-i", tmp_path, "-q:v", "2", _jpg_tmp], capture_output=True, timeout=60)
                    _converted_ok = _r.returncode == 0 and _os.path.exists(_jpg_tmp) and _os.path.getsize(_jpg_tmp) > 1000
                except Exception:
                    pass

                if not _converted_ok:
                    try:
                        _r2 = _sp.run(["convert", tmp_path, _jpg_tmp], capture_output=True, timeout=60)
                        _converted_ok = _r2.returncode == 0 and _os.path.exists(_jpg_tmp) and _os.path.getsize(_jpg_tmp) > 1000
                    except Exception:
                        pass

                if not _converted_ok:
                    raise RuntimeError("HEIC/HEIF photo conversion failed during certification stamping.")

                _stamp_src = _jpg_tmp
                _heic_converted = _jpg_tmp
                certified_ext = ".jpg"
                certified_path = _os.path.join(tempfile.gettempdir(), f"cert_{job_id}.jpg")

            stamp_photo(_stamp_src, certified_path, job_id)

            if _heic_converted and _os.path.exists(_heic_converted):
                _os.remove(_heic_converted)
                _heic_converted = None

            if not _os.path.exists(certified_path) or _os.path.getsize(certified_path) < 1000:
                raise RuntimeError("Certified photo was not created or was too small.")

            certified_photo_sha256 = _sha256_file(certified_path)
            log.info("Worker: certified photo sha256 calculated job=%s hash=%s", job_id, certified_photo_sha256)
            try:
                update_certificate_hashes(job_id, original_sha256=sha256, certified_photo_sha256=certified_photo_sha256)
            except Exception as hash_e:
                log.warning("Worker: certified photo hash persistence failed for %s: %s", job_id, hash_e)

            try:
                _plan = _gus(email).get("plan", "free")
            except Exception:
                _plan = "free"

            _stored = False
            try:
                from storage import r2_available, upload_certified_photo
                if r2_available():
                    upload_certified_photo(job_id, certified_path, _plan, certified_ext)
                    _os.remove(certified_path)
                    _stored = True
                    log.info("Worker: certified photo stored in R2: job=%s plan=%s ext=%s", job_id, _plan, certified_ext)
            except Exception as _r2e:
                log.warning("R2 photo cert upload failed, falling back to Redis: %s", _r2e)

            if not _stored and _os.path.exists(certified_path):
                _cert_ttl = {"free": 86400, "creator": 259200, "pro": 604800, "enterprise": 2592000}.get(_plan, 86400)
                with open(certified_path, "rb") as pf:
                    cert_bytes = pf.read()
                if str(job_id).startswith(("docs-", "docschild-")):
                    raise RuntimeError("Private Docs artifact storage failed")
                r.setex(f"cert:{job_id}", _cert_ttl, cert_bytes)
                _os.remove(certified_path)
                log.info("Worker: certified photo stored in Redis fallback: job=%s ttl=%s", job_id, _cert_ttl)

            if email and "@" in email:
                try:
                    if suppress_email:
                        sent = False
                        log.info("Worker: photo certification email suppressed for child job=%s", job_id)
                    else:
                        sent = send_certification_email(email, job_id, authenticity, filename, download_url, is_photo=True)
                    log.info("Worker: photo certification email sent=%s job=%s", sent, job_id)
                except Exception as em:
                    log.warning("Worker: photo certification email failed for %s: %s", job_id, em)

            result["photo_ready"] = True
            result["certification_status"] = "ready"
            result["download_url"] = download_url
            _store_result(r, job_id, result)

        except Exception as stamp_err:
            log.error("Worker: photo certification failed for %s: %s", job_id, stamp_err)
            result["photo_ready"] = False
            result["certification_status"] = "failed"
            result["certification_error"] = "Certified photo generation failed, but analysis completed."
            _store_result(r, job_id, result)
        finally:
            if _heic_converted and _os.path.exists(_heic_converted):
                try:
                    _os.remove(_heic_converted)
                except Exception:
                    pass

        return result
    except Exception as e:
        log.exception("Worker: photo job %s failed", job_id)
        result = {"job_status": "error", "error": str(e)[:300]}
        _store_result(r, job_id, result)
        return result
    finally:
        if _os.path.exists(tmp_path):
            _os.remove(tmp_path)
            log.info("Worker: cleaned up photo temp file %s", tmp_path)



def process_photo_link_job(job_id: str, image_url: str, email: str) -> dict:
    """Background job: download image from URL, analyze it, certify if REAL, store result."""
    import os
    import tempfile
    import urllib.request
    import urllib.error
    import hashlib as _hashlib

    r = _get_redis()
    tmp_path = os.path.join(tempfile.gettempdir(), f"{job_id}.jpg")

    try:
        try:
            headers = {"User-Agent": "Mozilla/5.0", "Accept": "image/webp,image/apng,image/*,*/*;q=0.8"}
            req = urllib.request.Request(image_url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                content_type = resp.headers.get("Content-Type", "")
                data = resp.read()
            ext = ".jpg"
            if "png" in content_type or data[:4] == b"\x89PNG":
                ext = ".png"
            elif "webp" in content_type or (data[:4] == b"RIFF" and data[8:12] == b"WEBP"):
                ext = ".webp"
            if ext != ".jpg":
                tmp_path = tmp_path.replace(".jpg", ext)
            with open(tmp_path, "wb") as fh:
                fh.write(data)
            sha256 = _hashlib.sha256(data).hexdigest()
        except urllib.error.HTTPError as e:
            result = {"job_status": "error", "error": f"Could not download image: HTTP {e.code}. The image may be private or require login."}
            _store_result(r, job_id, result)
            return result
        except Exception as e:
            result = {"job_status": "error", "error": f"Could not download image: {str(e)[:150]}"}
            _store_result(r, job_id, result)
            return result

        try:
            from database import get_or_create_user
            get_or_create_user(email)
        except Exception:
            pass

        from photo_detection import run_photo_detection
        from database import insert_certificate, increment_user_uses, get_user_status as _gus, update_certificate_hashes
        from config import BASE_URL
        from emailer import send_certification_email

        authenticity, label, detail = run_photo_detection(tmp_path)
        LABEL_UI = {
            "REAL": ("REAL PHOTO VERIFIED", "green", True),
            "UNDETERMINED": ("PHOTO UNDETERMINED", "blue", False),
            "AI": ("AI DETECTED", "red", False),
        }
        ui_text, color, certify = LABEL_UI.get(label, ("PHOTO UNDETERMINED", "blue", False))
        increment_user_uses(email)
        insert_certificate(
            cert_id=job_id,
            email=email,
            original_file=image_url,
            label=label,
            authenticity=authenticity,
            ai_score=detail["ai_score"],
            sha256=sha256,
        )

        try:
            update_certificate_hashes(job_id, original_sha256=sha256)
        except Exception as hash_e:
            log.warning("Worker: photo original hash persistence failed for %s: %s", job_id, hash_e)

        result = {
            "status": ui_text,
            "authenticity_score": authenticity,
            "color": color,
            "label": label,
            "gpt_reasoning": detail.get("gpt_reasoning", ""),
            "gpt_flags": detail.get("gpt_flags", []),
            "signal_score": detail.get("signal_ai_score", 0),
            "gpt_score": detail.get("gpt_ai_score", 0),
            "ela_score": detail.get("ela_score", 0),
            "generator_guess": detail.get("generator_guess", "Unknown"),
            "media_type": "photo",
            "job_status": "complete",
            "photo_ready": False,
        }

        if certify:
            result["certificate_id"] = job_id
            result["download_url"] = f"{BASE_URL}/download-photo/{job_id}"
            result["certification_status"] = "processing"

        _store_result(r, job_id, result)

        if certify:
            certified_path = os.path.join(tempfile.gettempdir(), f"cert_{job_id}{ext}")
            download_url = f"{BASE_URL}/download-photo/{job_id}"
            try:
                from video import stamp_photo
                stamp_photo(tmp_path, certified_path, job_id)

                if not os.path.exists(certified_path) or os.path.getsize(certified_path) < 1000:
                    raise RuntimeError("Certified linked photo was not created or was too small.")

                certified_photo_sha256 = _sha256_file(certified_path)
                log.info("Worker: certified linked photo sha256 calculated job=%s hash=%s", job_id, certified_photo_sha256)
                try:
                    update_certificate_hashes(job_id, original_sha256=sha256, certified_photo_sha256=certified_photo_sha256)
                except Exception as hash_e:
                    log.warning("Worker: certified linked photo hash persistence failed for %s: %s", job_id, hash_e)

                try:
                    _plan = _gus(email).get("plan", "free")
                except Exception:
                    _plan = "free"

                _stored = False
                try:
                    from storage import r2_available, upload_certified_photo
                    if r2_available():
                        upload_certified_photo(job_id, certified_path, _plan, ext)
                        os.remove(certified_path)
                        _stored = True
                        log.info("Worker: certified linked photo stored in R2: job=%s plan=%s ext=%s", job_id, _plan, ext)
                except Exception as _r2e:
                    log.warning("R2 linked photo cert upload failed, falling back to Redis: %s", _r2e)

                if not _stored and os.path.exists(certified_path):
                    _cert_ttl = {"free": 86400, "creator": 259200, "pro": 604800, "enterprise": 2592000}.get(_plan, 86400)
                    with open(certified_path, "rb") as pf:
                        cert_bytes = pf.read()
                    if str(job_id).startswith(("docs-", "docschild-")):
                        raise RuntimeError("Private Docs artifact storage failed")
                    r.setex(f"cert:{job_id}", _cert_ttl, cert_bytes)
                    os.remove(certified_path)
                    log.info("Worker: certified linked photo stored in Redis fallback: job=%s ttl=%s", job_id, _cert_ttl)

                if email and "@" in email:
                    try:
                        if suppress_email:
                            sent = False
                            log.info("Worker: photo-link certification email suppressed for child job=%s", job_id)
                        else:
                            sent = send_certification_email(email, job_id, authenticity, image_url, download_url, is_photo=True)
                        log.info("Worker: linked photo certification email sent=%s job=%s", sent, job_id)
                    except Exception as em:
                        log.warning("Worker: linked photo certification email failed for %s: %s", job_id, em)

                result["photo_ready"] = True
                result["certification_status"] = "ready"
                result["download_url"] = download_url
                _store_result(r, job_id, result)
            except Exception as stamp_err:
                log.error("Worker: linked photo certification failed for %s: %s", job_id, stamp_err)
                result["photo_ready"] = False
                result["certification_status"] = "failed"
                result["certification_error"] = "Certified linked photo generation failed, but analysis completed."
                _store_result(r, job_id, result)

        try:
            import hashlib as _hl, json as _jc
            _key = "urlcache:photo:v1:" + _hl.md5(image_url.strip().encode()).hexdigest()
            _cache = {k: v for k, v in result.items() if k != "job_status"}
            r.setex(_key, 3600, _jc.dumps(_cache))
        except Exception:
            pass

        return result
    except Exception as e:
        log.exception("Worker: photo link job %s failed", job_id)
        result = {"job_status": "error", "error": str(e)[:300]}
        _store_result(r, job_id, result)
        return result
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


def process_link_job(job_id: str, video_url: str, email: str, double_count: bool = False) -> dict:
    """Background job: download and analyze a video from a URL."""
    from detection import run_detection_multiclip
    from video import download_video_ytdlp
    from database import insert_certificate, increment_user_uses, update_certificate_hashes

    r = _get_redis()
    LABEL_UI = {
        "REAL": ("REAL VIDEO VERIFIED", "green", True),
        "UNDETERMINED": ("VIDEO UNDETERMINED", "blue", False),
        "AI": ("AI DETECTED", "red", False),
    }
    tmp_path = os.path.join(tempfile.gettempdir(), f"{job_id}.mp4")
    try:
        download_video_ytdlp(video_url, tmp_path)
        if not os.path.exists(tmp_path):
            raise RuntimeError(f"Download produced no file: {video_url}")
        sha256 = _sha256_file(tmp_path)
        try:
            from database import get_or_create_user
            get_or_create_user(email)
        except Exception:
            pass
        authenticity, label, detail = run_detection_multiclip(tmp_path)
        ui_text, color, _ = LABEL_UI.get(label, ("VIDEO UNDETERMINED", "blue", False))
        uses = 2 if double_count else 1
        for _ in range(uses):
            increment_user_uses(email)
        if label != "AI" and detail.get("visual_review_complete") is False:
            from video_review import withheld_video_result
            result = withheld_video_result()
            _store_result(r, job_id, result)
            return result  # Never cache an incomplete review as a link verdict.
        insert_certificate(cert_id=job_id, email=email, original_file=video_url, label=label, authenticity=authenticity, ai_score=detail["ai_score"], sha256=sha256)
        try:
            update_certificate_hashes(job_id, original_sha256=sha256)
        except Exception as hash_e:
            log.warning("Worker: original hash persistence failed for %s: %s", job_id, hash_e)

        result = {
            "status": ui_text,
            "authenticity_score": authenticity,
            "color": color,
            "label": label,
            "gpt_reasoning": detail.get("gpt_reasoning", ""),
            "gpt_flags": detail.get("gpt_flags", []),
            "signal_score": detail.get("signal_ai_score", 0),
            "gpt_score": detail.get("gpt_ai_score", 0),
            "audio_score": detail.get("audio_ai_score", 50),
            "audio_confidence": detail.get("audio_confidence", "unavailable"),
            "audio_contribution": detail.get("audio_contribution", 0),
            "audio_evidence": detail.get("audio_evidence", []),
            "job_status": "complete",
        }
        _store_result(r, job_id, result)
        try:
            import hashlib as _hl, json as _jc
            _url_cache_key = "urlcache:v2:" + _hl.md5(video_url.strip().encode()).hexdigest()
            _cache_result = {k: v for k, v in result.items() if k != "job_status"}
            r.setex(_url_cache_key, 3600, _jc.dumps(_cache_result))
        except Exception:
            pass
        return result
    except Exception as e:
        log.exception("Worker: link job %s failed", job_id)
        err_str = str(e).lower()
        if "comfortable for some audiences" in err_str or "not comfortable" in err_str:
            user_error = "This TikTok video has restricted access and cannot be downloaded for analysis. To analyze it: open TikTok, save the video to your device, then upload the file directly using the Upload button."
        elif "sign in to confirm" in err_str or "login" in err_str or "bot" in err_str:
            user_error = "This video requires sign-in to access and cannot be analyzed via link. This happens with age-restricted or restricted videos. Try downloading the video to your device and uploading the file directly."
        elif "403" in err_str or "forbidden" in err_str:
            user_error = "Access to this video was blocked (403 Forbidden). The video may be region-locked, private, or restricted. Try uploading the video file directly instead."
        elif "private" in err_str:
            user_error = "This video is private and cannot be accessed."
        elif "not available" in err_str or "unavailable" in err_str:
            user_error = "This video is unavailable or has been removed."
        elif "download produced no file" in err_str:
            user_error = "The video could not be downloaded. YouTube may be blocking automated access to this video. Try uploading the video file directly instead."
        else:
            user_error = "This video could not be analyzed. YouTube may be blocking access, or the link may be invalid. Try uploading the video file directly instead."
        result = {"job_status": "error", "error": user_error, "error_detail": str(e)[:300]}
        _store_result(r, job_id, result)
        return result
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ─────────────────────────────────────────────────────────────
#  Pro/Enterprise ZIP expanded-content certification helpers
# ─────────────────────────────────────────────────────────────
ZIP_EXPANDED_CERT_EXTENSIONS = {
    ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt",
    ".odt", ".ods", ".odp",
    ".txt", ".md", ".csv", ".rtf", ".eml", ".msg",
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif",
    ".html", ".htm", ".mhtml", ".mht", ".xml", ".json", ".svg", ".vsdx",
    ".yaml", ".yml", ".ini", ".log", ".sql",
    ".dwg", ".dxf",
}

ZIP_EXPANDED_CERT_MAX_FILES = int(os.environ.get("VERIFYD_ZIP_CHILD_CERT_MAX_FILES", "75"))
ZIP_EXPANDED_CERT_MAX_TOTAL_BYTES = int(os.environ.get("VERIFYD_ZIP_CHILD_CERT_MAX_TOTAL_BYTES", str(150 * 1024 * 1024)))


def _zip_safe_member_name(name: str) -> str:
    import posixpath
    raw = str(name or "").replace("\\", "/").strip()
    if not raw or raw.endswith("/"):
        return ""
    norm = posixpath.normpath(raw).lstrip("/")
    if not norm or norm.startswith("../") or "/../" in norm or norm in (".", ".."):
        return ""
    return norm[:240]


def _zip_child_safe_arc_part(value: str, fallback: str = "file") -> str:
    import re
    base = str(value or "").replace("\\", "/").split("/")[-1].strip() or fallback
    base = re.sub(r"[^A-Za-z0-9._ -]+", "_", base)
    base = base.strip(" ._") or fallback
    return base[:120]


def _create_zip_child_certified_artifacts(zip_path: str, *, parent_cert_id: str, label: str,
                                          authenticity: int, certified_to: str,
                                          detail: dict | None = None) -> list[dict]:
    import hashlib
    import os as _os
    import shutil
    import tempfile
    import zipfile

    artifacts: list[dict] = []
    detail = dict(detail or {})

    if not zipfile.is_zipfile(zip_path):
        return artifacts

    from doc_certifier import stamp_document

    work_dir = tempfile.mkdtemp(prefix=f"verifyd_zip_children_{parent_cert_id[:8]}_")
    total_selected = 0
    selected_count = 0

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            infos = []
            for info in zf.infolist():
                safe_name = _zip_safe_member_name(info.filename)
                if not safe_name:
                    continue
                ext = _os.path.splitext(safe_name)[1].lower()
                if ext not in ZIP_EXPANDED_CERT_EXTENSIONS:
                    continue
                if ext == ".zip":
                    continue
                if selected_count >= ZIP_EXPANDED_CERT_MAX_FILES:
                    break
                if info.file_size < 0:
                    continue
                if total_selected + int(info.file_size or 0) > ZIP_EXPANDED_CERT_MAX_TOTAL_BYTES:
                    break
                infos.append((info, safe_name, ext))
                total_selected += int(info.file_size or 0)
                selected_count += 1

            log.info(
                "Worker: ZIP expanded certification selected %d file(s) from %s total_bytes=%d",
                len(infos), zip_path, total_selected
            )

            for idx, (info, safe_name, ext) in enumerate(infos, start=1):
                child_id = f"{parent_cert_id}-{idx:03d}"
                safe_base = _zip_child_safe_arc_part(safe_name, fallback=f"file_{idx:03d}{ext}")
                extract_path = _os.path.join(work_dir, f"child_{idx:03d}_{safe_base}")
                cert_path = _os.path.join(work_dir, f"child_cert_{idx:03d}.pdf")

                with zf.open(info, "r") as src, open(extract_path, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)

                h = hashlib.sha256()
                with open(extract_path, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                        h.update(chunk)
                child_sha = h.hexdigest()

                child_detail = dict(detail)
                child_detail["parent_zip_certificate_id"] = parent_cert_id
                child_detail["parent_zip_member"] = safe_name
                child_detail["sha256"] = child_sha

                try:
                    stamp_document(
                        src_path=extract_path,
                        dest_path=cert_path,
                        cert_id=child_id,
                        authenticity=authenticity,
                        label=label,
                        filename=safe_name,
                        sha256=child_sha,
                        detail=child_detail,
                    )
                    if _os.path.exists(cert_path) and _os.path.getsize(cert_path) > 1000:
                        folder = f"{idx:03d}_{_zip_child_safe_arc_part(_os.path.splitext(safe_base)[0], fallback='file')}"
                        artifacts.append({
                            "path": cert_path,
                            "arcname": f"zip_contents_certified/{folder}/VeriFYD_Certified_Report_{child_id}.pdf",
                            "kind": "zip_child_certified_report",
                            "source_member": safe_name,
                            "child_certificate_id": child_id,
                        })
                        artifacts.append({
                            "path": extract_path,
                            "arcname": f"zip_contents_original/{folder}/{safe_base}",
                            "kind": "zip_child_original_file",
                            "source_member": safe_name,
                            "child_certificate_id": child_id,
                        })
                        log.info("Worker: ZIP child certified report created parent=%s child=%s member=%s", parent_cert_id, child_id, safe_name)
                    else:
                        log.warning("Worker: ZIP child certified report missing/small parent=%s member=%s", parent_cert_id, safe_name)
                except Exception as child_err:
                    log.warning("Worker: ZIP child certification failed parent=%s member=%s error=%s", parent_cert_id, safe_name, child_err)

        if artifacts:
            manifest = {
                "parent_certificate_id": parent_cert_id,
                "certified_to": certified_to or "",
                "mode": "pro_expanded_zip_certification",
                "selected_file_limit": ZIP_EXPANDED_CERT_MAX_FILES,
                "selected_total_bytes_limit": ZIP_EXPANDED_CERT_MAX_TOTAL_BYTES,
                "artifact_count": len(artifacts),
                "child_reports": [
                    {
                        "child_certificate_id": a.get("child_certificate_id"),
                        "source_member": a.get("source_member"),
                        "package_path": a.get("arcname"),
                        "kind": a.get("kind"),
                    }
                    for a in artifacts
                ],
            }
            manifest_path = _os.path.join(work_dir, "zip_child_manifest.json")
            import json
            with open(manifest_path, "w", encoding="utf-8") as mf:
                json.dump(manifest, mf, indent=2, sort_keys=True)
            artifacts.append({
                "path": manifest_path,
                "arcname": "verifyd/zip_child_certification_manifest.json",
                "kind": "zip_child_manifest",
                "source_member": "",
                "child_certificate_id": "",
            })

        return artifacts
    except Exception as e:
        log.warning("Worker: ZIP expanded certification failed parent=%s error=%s", parent_cert_id, e)
        return artifacts

def process_document_upload_job(file_key: str, filename: str, email: str, suppress_email: bool = False) -> dict:
    """
    Background job: retrieve document from R2/Redis, analyze it, store result,
    create the existing certified PDF, and create a universal certified-file ZIP.
    """
    import os as _os
    import tempfile as _tempfile
    import hashlib as _hashlib
    from rq import get_current_job
    from document_detection import run_document_detection
    from database import insert_certificate, increment_user_uses, get_user_status as _gus, update_certificate_hashes
    from config import BASE_URL
    from emailer import send_certification_email

    rq_job = get_current_job()
    job_id = rq_job.id if rq_job else file_key.replace("file:", "")
    r = _get_redis()

    _log_worker_runtime_dependencies("document_job_start")

    LABEL_UI = {
        "REAL": ("REAL DOCUMENT VERIFIED", "green", True),
        "UNDETERMINED": ("DOCUMENT UNDETERMINED", "blue", False),
        "AI": ("AI / TAMPERING DETECTED", "red", False),
    }

    ext = _os.path.splitext(filename)[1].lower() or ".pdf"
    if ext not in (
        ".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt",
        ".odt", ".ods", ".odp",
        ".txt", ".md", ".csv", ".rtf", ".eml", ".msg",
        ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif",
        ".zip",
        ".vsdx", ".html", ".htm", ".mhtml", ".mht", ".xml", ".json", ".svg",
        ".yaml", ".yml", ".ini", ".log", ".sql",
        ".pst", ".ost", ".dwg", ".dxf",
    ):
        ext = ".pdf"
    tmp_path = _os.path.join(_tempfile.gettempdir(), f"{job_id}{ext}")

    try:
        if file_key.startswith("r2:"):
            r2_key = file_key[3:]
            from storage import download_video, delete_video
            download_video(r2_key, tmp_path)
            delete_video(r2_key)
            log.info("Retrieved document from R2: job=%s key=%s size=%d bytes", job_id, r2_key, _os.path.getsize(tmp_path))
            sha256 = _sha256_file(tmp_path)
        else:
            file_bytes = r.get(file_key)
            if not file_bytes:
                result = {"job_status": "error", "error": "Document expired from queue. Please re-upload."}
                _store_result(r, job_id, result)
                return result
            with open(tmp_path, "wb") as fh:
                fh.write(file_bytes)
            r.delete(file_key)
            sha256 = _hashlib.sha256(file_bytes).hexdigest()

        log.info("Worker: starting document detection job=%s filename=%s", job_id, filename)

        image_document_exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic", ".heif")
        if ext in image_document_exts:
            from photo_detection import run_photo_detection
            authenticity, label, detail = run_photo_detection(tmp_path)
            detail = dict(detail or {})
            detail.setdefault("content_type", "document")
            detail["document_type"] = ext.lstrip(".")
            detail["media_type"] = "document"
            detail.setdefault("pages", 1)
            detail.setdefault("embedded_images", 1)
            detail.setdefault("metadata_score", detail.get("signal_ai_score", 0))
            detail.setdefault("text_score", 0)
            detail.setdefault("sha256", sha256)
            log.info("Worker: image-document detection used photo engine job=%s ext=%s label=%s auth=%d", job_id, ext, label, authenticity)
        else:
            authenticity, label, detail = run_document_detection(tmp_path)

        content_credentials_report = _content_credentials_report_for_path(tmp_path, filename, "document")
        ui_text, color, certify = LABEL_UI.get(label, ("DOCUMENT UNDETERMINED", "blue", False))
        authenticity, label, detail, certify = _apply_content_credentials_ai_override(
            authenticity, label, detail, certify, content_credentials_report, "document"
        )
        ui_text, color, _default_certify = LABEL_UI.get(label, ("DOCUMENT UNDETERMINED", "blue", False))
        certify = bool(certify and _default_certify)

        increment_user_uses(email)
        insert_certificate(
            cert_id=job_id,
            email=email,
            original_file=filename,
            label=label,
            authenticity=authenticity,
            ai_score=detail["ai_score"],
            sha256=sha256,
        )

        risk_report = detail.get("document_risk_report") or detail.get("risk_report", {})
        try:
            update_certificate_hashes(job_id, original_sha256=sha256)
        except Exception as hash_e:
            log.warning("Worker: original hash persistence failed for %s: %s", job_id, hash_e)

        result = {
            "status": ui_text,
            "authenticity_score": authenticity,
            "color": color,
            "label": label,
            "gpt_reasoning": detail.get("gpt_reasoning", ""),
            "gpt_flags": detail.get("gpt_flags", []),
            "signal_score": detail.get("signal_ai_score", 0),
            "gpt_score": detail.get("gpt_ai_score", 0),
            "metadata_score": detail.get("metadata_score", 0),
            "text_score": detail.get("text_score", 0),
            "document_risk_report": risk_report,
            "risk_report": risk_report,
            "content_credentials_report": content_credentials_report,
            "overall_risk": risk_report.get("overall_risk") if isinstance(risk_report, dict) else None,
            "risk_score": risk_report.get("risk_score") if isinstance(risk_report, dict) else None,
            "metadata_integrity": risk_report.get("metadata_integrity") if isinstance(risk_report, dict) else None,
            "external_metadata_tool": detail.get("external_metadata_tool", {}),
            "secure_seal": "pending",
            "document_type": detail.get("document_type", ext.lstrip(".")),
            "pages": detail.get("pages", 0),
            "embedded_images": detail.get("embedded_images", 0),
            "sha256": detail.get("sha256", sha256),
            "media_type": "document",
            "job_status": "complete",
            "document_ready": False,
            "universal_certified_file": "pending" if certify else "not_created",
        }

        if certify:
            result["certificate_id"] = job_id
            result["download_url"] = f"{BASE_URL}/download-document/{job_id}"
            result["certification_status"] = "processing"

        _store_result(r, job_id, result)

        if certify:
            certified_path = _os.path.join(_tempfile.gettempdir(), f"cert_doc_{job_id}.pdf")
            package_path = _os.path.join(_tempfile.gettempdir(), f"verifyd_certified_file_{job_id}.zip")
            download_url = f"{BASE_URL}/download-document/{job_id}"
            certified_file_package_url = f"{BASE_URL}/download-certified-file/{job_id}"
            try:
                _log_worker_runtime_dependencies("before_stamp_document", force=True)
                from doc_certifier import stamp_document

                log.info("Worker: creating stamped certified document: job=%s src=%s dest=%s label=%s auth=%d", job_id, tmp_path, certified_path, label, authenticity)
                stamp_document(
                    src_path=tmp_path,
                    dest_path=certified_path,
                    cert_id=job_id,
                    authenticity=authenticity,
                    label=label,
                    filename=filename,
                    sha256=sha256,
                    detail=detail,
                )

                _cert_exists = _os.path.exists(certified_path)
                _cert_size = _os.path.getsize(certified_path) if _cert_exists else 0
                _src_size = _os.path.getsize(tmp_path) if _os.path.exists(tmp_path) else 0
                log.info("Worker: stamped certified document created: job=%s exists=%s size=%d original_size=%d path=%s", job_id, _cert_exists, _cert_size, _src_size, certified_path)

                if _cert_exists and _cert_size > 1000:
                    certified_document_sha256 = _sha256_file(certified_path)
                    result["certified_document_sha256"] = certified_document_sha256
                    result["certified_file_hash"] = certified_document_sha256
                    log.info("Worker: certified document sha256 calculated job=%s hash=%s", job_id, certified_document_sha256)
                    try:
                        update_certificate_hashes(
                            cert_id=job_id,
                            original_sha256=sha256,
                            certified_document_sha256=certified_document_sha256,
                            certified_file_hash=certified_document_sha256,
                        )
                    except Exception as hash_e:
                        log.warning("Worker: certified document hash persistence failed for %s: %s", job_id, hash_e)

                    try:
                        _plan = _gus(email).get("plan", "free")
                    except Exception:
                        _plan = "free"

                    # Phase 9A-1: create universal certified-file package BEFORE the
                    # certified PDF is uploaded/removed. The package includes both the
                    # exact original source file and exact issued certified PDF report.
                    #
                    # Pro/Enterprise ZIP expansion: when the uploaded source is a ZIP,
                    # create child certified reports for supported internal files and
                    # embed them in the same universal certified package.
                    zip_child_artifacts = []
                    if ext == ".zip" and str(_plan).lower() in ("pro", "enterprise"):
                        zip_child_artifacts = _create_zip_child_certified_artifacts(
                            tmp_path,
                            parent_cert_id=job_id,
                            label=label,
                            authenticity=authenticity,
                            certified_to=email,
                            detail=detail,
                        )
                        if zip_child_artifacts:
                            result["zip_child_certification"] = "created"
                            result["zip_child_artifact_count"] = len(zip_child_artifacts)
                        else:
                            result["zip_child_certification"] = "none_created"

                    try:
                        from universal_certifier import create_universal_certified_package
                        create_universal_certified_package(
                            original_path=tmp_path,
                            certified_pdf_path=certified_path,
                            package_path=package_path,
                            cert_id=job_id,
                            original_filename=filename,
                            certified_to=email,
                            label=label,
                            authenticity=authenticity,
                            ai_score=detail.get("ai_score", ""),
                            original_sha256=sha256,
                            detail=detail,
                            extra_artifacts=zip_child_artifacts,
                        )
                        result["universal_certified_file"] = "created"
                        result["certified_file_package"] = "present"
                        certified_file_package_sha256 = _sha256_file(package_path)
                        result["certified_file_package_sha256"] = certified_file_package_sha256
                        log.info("Worker: universal certified file package created: job=%s path=%s size=%d hash=%s", job_id, package_path, _os.path.getsize(package_path), certified_file_package_sha256)
                        try:
                            update_certificate_hashes(
                                cert_id=job_id,
                                original_sha256=sha256,
                                certified_document_sha256=result.get("certified_document_sha256"),
                                certified_file_package_sha256=certified_file_package_sha256,
                            )
                        except Exception as hash_e:
                            log.warning("Worker: certified file package hash persistence failed for %s: %s", job_id, hash_e)
                    except Exception as pkg_e:
                        result["universal_certified_file"] = "failed"
                        result["certified_file_package_error"] = str(pkg_e)[:200]
                        log.warning("Worker: universal certified package creation failed for %s: %s", job_id, pkg_e)

                    _stored_in_r2 = False
                    _package_stored_in_r2 = False
                    try:
                        from storage import upload_certified_document, upload_certified_file_package, r2_available
                        if r2_available():
                            log.info("Worker: uploading STAMPED certified document to R2: job=%s path=%s size=%d plan=%s", job_id, certified_path, _os.path.getsize(certified_path), _plan)
                            upload_certified_document(job_id, certified_path, _plan)
                            _os.remove(certified_path)
                            _stored_in_r2 = True
                            log.info("Worker: certified document stored in R2: job=%s plan=%s", job_id, _plan)

                            if _os.path.exists(package_path):
                                package_key = upload_certified_file_package(job_id, package_path, _plan)
                                _os.remove(package_path)
                                _package_stored_in_r2 = True
                                result["universal_certified_file"] = "stored"
                                result["certified_file_storage"] = "r2"
                                result["certified_file_key"] = package_key
                                log.info("Worker: universal certified file package stored in R2: job=%s plan=%s key=%s", job_id, _plan, package_key)
                    except Exception as _r2e:
                        log.warning("R2 document/package upload failed, falling back to Redis where needed: %s", _r2e)

                    _cert_ttl = {"free": 86400, "creator": 259200, "pro": 604800, "enterprise": 2592000}.get(_plan, 86400)

                    if not _stored_in_r2 and _os.path.exists(certified_path):
                        with open(certified_path, "rb") as df:
                            doc_bytes = df.read()
                        if str(job_id).startswith(("docs-", "docschild-")):
                            raise RuntimeError("Private Docs artifact storage failed")
                        r.setex(f"doccert:{job_id}", _cert_ttl, doc_bytes)
                        _os.remove(certified_path)
                        log.info("Worker: certified document stored in Redis: job=%s size=%d bytes plan=%s ttl=%dh", job_id, len(doc_bytes), _plan, _cert_ttl // 3600)

                    if not _package_stored_in_r2 and _os.path.exists(package_path):
                        with open(package_path, "rb") as pf:
                            pkg_bytes = pf.read()
                        if str(job_id).startswith(("docs-", "docschild-")):
                            raise RuntimeError("Private Docs artifact storage failed")
                        r.setex(f"filecert:{job_id}", _cert_ttl, pkg_bytes)
                        _os.remove(package_path)
                        result["universal_certified_file"] = "stored"
                        result["certified_file_storage"] = "redis"
                        result["certified_file_key"] = f"filecert:{job_id}"
                        log.info("Worker: universal certified file package stored in Redis: job=%s size=%d bytes plan=%s ttl=%dh", job_id, len(pkg_bytes), _plan, _cert_ttl // 3600)

                    result["document_ready"] = True
                    result["certification_status"] = "ready"
                    result["summary_pdf_url"] = download_url
                    result["secure_seal"] = "present"

                    # Default document behavior returns the certified PDF. For Pro/Enterprise
                    # ZIPs with child reports, make the primary returned download the full
                    # universal package so the user receives every certified internal file.
                    email_download_url = download_url
                    if ext == ".zip" and result.get("zip_child_certification") == "created":
                        result["download_url"] = certified_file_package_url
                        result["download_type"] = "certified_file_package_zip"
                        result["certified_file_package_url"] = certified_file_package_url
                        result["download_all_certified_files_url"] = certified_file_package_url
                        result["zip_child_certification_message"] = (
                            "Pro ZIP certification completed. Download the full certified package "
                            "to access the individually certified internal files."
                        )
                        email_download_url = certified_file_package_url
                    else:
                        result["download_url"] = download_url
                        if result.get("universal_certified_file") in ("created", "stored"):
                            result["certified_file_package_url"] = certified_file_package_url

                    _store_result(r, job_id, result)

                    if email and "@" in email:
                        try:
                            if suppress_email:
                                _sent = False
                                log.info("Worker: document certification email suppressed for child job=%s", job_id)
                            else:
                                _sent = send_certification_email(email, job_id, authenticity, filename, email_download_url, is_document=True)
                            log.info("Worker: document certification email sent=%s job=%s", _sent, job_id)
                        except Exception as _em:
                            log.warning("Worker: document certification email failed for %s: %s", job_id, _em)
                else:
                    raise RuntimeError("Stamped document output missing or too small")
            except Exception as stamp_err:
                log.error("Worker: document stamp failed for %s: %s", job_id, stamp_err)
                result["document_ready"] = False
                result["certification_status"] = "failed"
                result["certification_error"] = "Certified document generation failed, but analysis completed."
                _store_result(r, job_id, result)
            finally:
                for _cleanup_path in (certified_path, package_path):
                    try:
                        if _os.path.exists(_cleanup_path):
                            _os.remove(_cleanup_path)
                    except Exception:
                        pass

        log.info("Worker: document detection complete job=%s label=%s auth=%d", job_id, label, authenticity)
        return result
    except Exception as e:
        log.exception("Worker: document job %s failed", job_id)
        result = {"job_status": "error", "error": str(e)[:300]}
        _store_result(r, job_id, result)
        return result
    finally:
        if _os.path.exists(tmp_path):
            _os.remove(tmp_path)
            log.info("Worker: cleaned up document temp file %s", tmp_path)





# ─────────────────────────────────────────────────────────────
#  Trust Desk certified artifact embedding helpers
# ─────────────────────────────────────────────────────────────
def _trustdesk_safe_arc_name(value: str, fallback: str = "file") -> str:
    """Return a short filesystem-safe name for a Trust Desk ZIP folder/file."""
    import re
    base = str(value or "").replace("\\", "/").split("/")[-1].strip() or fallback
    base = re.sub(r"[^A-Za-z0-9._ -]+", "_", base).strip(" ._") or fallback
    return base[:120]


def _trustdesk_sha256(path: str) -> str:
    return _sha256_file(path) if path and os.path.exists(path) else ""


def _trustdesk_write_bytes(path: str, data: bytes) -> bool:
    if not data:
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)
    return os.path.exists(path) and os.path.getsize(path) > 0


def _trustdesk_download_r2_key(key: str, dest_path: str) -> bool:
    """Best-effort direct R2 object download for certified child artifacts."""
    try:
        from storage import docs_storage_key_target
        client, bucket = docs_storage_key_target(key)
        obj = client.get_object(Bucket=bucket, Key=key)
        body = obj.get("Body")
        data = body.read() if body is not None else b""
        if _trustdesk_write_bytes(dest_path, data):
            log.info("Trust Desk: embedded certified artifact from R2 key=%s size=%d", key, os.path.getsize(dest_path))
            return True
    except Exception:
        return False
    return False


def _trustdesk_download_first_r2(candidates: list[tuple[str, str]], dest_dir: str) -> tuple[str, str]:
    """Try candidate (key, filename) pairs and return (local_path, key)."""
    for key, filename in candidates:
        local_path = os.path.join(dest_dir, filename)
        if _trustdesk_download_r2_key(key, local_path):
            return local_path, key
    return "", ""


def _trustdesk_redis_bytes(key: str) -> bytes:
    try:
        data = _get_redis().get(key)
        return data if isinstance(data, bytes) else b""
    except Exception:
        return b""


def _trustdesk_certified_artifact_candidates(child_id: str, media_type: str, original_name: str) -> list[tuple[str, str]]:
    plans = ("pro", "creator", "enterprise", "free")
    media_type = (media_type or "").lower()
    base = f"VeriFYD_Certified_{_trustdesk_safe_arc_name(original_name, child_id)}"
    candidates: list[tuple[str, str]] = []

    if media_type == "video":
        for plan in plans:
            candidates.append((f"certified/{plan}/{child_id}.mp4", f"{base}_{child_id[:8]}.mp4"))
    elif media_type == "photo":
        for plan in plans:
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                candidates.append((f"certified-photos/{plan}/{child_id}{ext}", f"{base}_{child_id[:8]}{ext}"))
    elif media_type == "audio":
        for plan in plans:
            for ext in (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".webm"):
                candidates.append((f"certified-audio/{plan}/{child_id}{ext}", f"{base}_{child_id[:8]}{ext}"))
    else:
        for plan in plans:
            candidates.append((f"certified-documents/{plan}/{child_id}.pdf", f"{base}_{child_id[:8]}.pdf"))

    return candidates


def _trustdesk_download_child_certified_artifact(
    *,
    child_id: str,
    media_type: str,
    original_name: str,
    dest_dir: str,
) -> tuple[str, str, str]:
    """Download the stamped/certified child artifact from R2 or Redis fallback."""
    media_type = (media_type or "").lower()
    os.makedirs(dest_dir, exist_ok=True)

    local_path, source_key = _trustdesk_download_first_r2(
        _trustdesk_certified_artifact_candidates(child_id, media_type, original_name),
        dest_dir,
    )
    if local_path:
        return local_path, source_key, "r2"

    if child_id.startswith("docschild-"):
        return "", "", ""
    safe_base = _trustdesk_safe_arc_name(original_name, child_id)
    if media_type == "video":
        data = _trustdesk_redis_bytes(f"cert:{child_id}")
        path = os.path.join(dest_dir, f"VeriFYD_Certified_{safe_base}_{child_id[:8]}.mp4")
        if _trustdesk_write_bytes(path, data):
            return path, f"cert:{child_id}", "redis"
    elif media_type == "photo":
        data = _trustdesk_redis_bytes(f"cert:{child_id}")
        path = os.path.join(dest_dir, f"VeriFYD_Certified_{safe_base}_{child_id[:8]}.jpg")
        if _trustdesk_write_bytes(path, data):
            return path, f"cert:{child_id}", "redis"
    elif media_type == "audio":
        data = _trustdesk_redis_bytes(f"audiocert:{child_id}")
        ext = ".mp3"
        try:
            raw_ext = _get_redis().get(f"audiocert:{child_id}:ext")
            if raw_ext:
                ext = raw_ext.decode("utf-8", errors="replace") if isinstance(raw_ext, bytes) else str(raw_ext)
                if not ext.startswith("."):
                    ext = "." + ext
        except Exception:
            pass
        path = os.path.join(dest_dir, f"VeriFYD_Certified_{safe_base}_{child_id[:8]}{ext}")
        if _trustdesk_write_bytes(path, data):
            return path, f"audiocert:{child_id}", "redis"
    else:
        data = _trustdesk_redis_bytes(f"doccert:{child_id}")
        path = os.path.join(dest_dir, f"VeriFYD_Certified_{safe_base}_{child_id[:8]}.pdf")
        if _trustdesk_write_bytes(path, data):
            return path, f"doccert:{child_id}", "redis"

    return "", "", ""


def _trustdesk_download_child_evidence_package(
    *,
    child_id: str,
    original_name: str,
    dest_dir: str,
) -> tuple[str, str, str]:
    """Download a universal certified evidence package ZIP for document children, when available."""
    os.makedirs(dest_dir, exist_ok=True)
    plans = ("pro", "creator", "enterprise", "free")
    base = _trustdesk_safe_arc_name(original_name, child_id)
    candidates = [
        (f"certified-files/{plan}/{child_id}.zip", f"VeriFYD_Evidence_Package_{base}_{child_id[:8]}.zip")
        for plan in plans
    ]
    local_path, source_key = _trustdesk_download_first_r2(candidates, dest_dir)
    if local_path:
        return local_path, source_key, "r2"

    if child_id.startswith("docschild-"):
        return "", "", ""
    data = _trustdesk_redis_bytes(f"filecert:{child_id}")
    path = os.path.join(dest_dir, f"VeriFYD_Evidence_Package_{base}_{child_id[:8]}.zip")
    if _trustdesk_write_bytes(path, data):
        return path, f"filecert:{child_id}", "redis"
    return "", "", ""


def _trustdesk_collect_certified_child_artifacts(
    *,
    items: list,
    child_results: dict,
    tmp_root: str,
) -> list[dict]:
    """Collect certified child artifacts and return ZIP arcname metadata."""
    artifacts: list[dict] = []
    artifact_root = os.path.join(tmp_root, "trustdesk_certified_children")
    os.makedirs(artifact_root, exist_ok=True)

    for idx, item in enumerate(items or [], start=1):
        child_id = str(item.get("certificate_id") or "").strip()
        if not child_id:
            continue
        res = child_results.get(child_id) or {}
        if res.get("job_status") != "complete":
            continue

        media_type = str(res.get("media_type") or item.get("media_type") or "document").lower()
        original_name = str(item.get("filename") or item.get("relative_path") or child_id)
        folder = f"{idx:03d}_{_trustdesk_safe_arc_name(original_name, child_id)}"
        child_dir = os.path.join(artifact_root, child_id)

        local_path, source_key, source_type = _trustdesk_download_child_certified_artifact(
            child_id=child_id,
            media_type=media_type,
            original_name=original_name,
            dest_dir=child_dir,
        )
        if local_path:
            arcname = f"02_Certified_Files/{folder}/{os.path.basename(local_path)}"
            sha = _trustdesk_sha256(local_path)
            item["certified_file"] = arcname
            item["certified_package_path"] = arcname
            item["certified_file_sha256"] = sha
            item["certified_artifact_source"] = source_type
            artifacts.append({
                "path": local_path,
                "arcname": arcname,
                "kind": "certified_child_file",
                "certificate_id": child_id,
                "media_type": media_type,
                "sha256": sha,
                "source": source_type,
                "source_key": source_key,
            })

        # Document children can also have a universal evidence ZIP containing
        # the report, hashes, seal data, and original-file preservation metadata.
        if media_type == "document" or res.get("certified_file_package_url") or res.get("universal_certified_file") in ("created", "stored"):
            evidence_path, evidence_key, evidence_source = _trustdesk_download_child_evidence_package(
                child_id=child_id,
                original_name=original_name,
                dest_dir=child_dir,
            )
            if evidence_path:
                evidence_arcname = f"03_Evidence_Packages/{folder}/{os.path.basename(evidence_path)}"
                evidence_sha = _trustdesk_sha256(evidence_path)
                item["evidence_package"] = evidence_arcname
                item["evidence_package_sha256"] = evidence_sha
                item["evidence_package_source"] = evidence_source
                artifacts.append({
                    "path": evidence_path,
                    "arcname": evidence_arcname,
                    "kind": "child_evidence_package",
                    "certificate_id": child_id,
                    "media_type": media_type,
                    "sha256": evidence_sha,
                    "source": evidence_source,
                    "source_key": evidence_key,
                })

    return artifacts


def _trustdesk_append_artifacts_to_zip(output_zip_path: str, artifacts: list[dict]) -> None:
    """Append collected certified artifacts to the final Trust Desk ZIP."""
    if not artifacts:
        return
    import zipfile
    with zipfile.ZipFile(output_zip_path, "a", compression=zipfile.ZIP_DEFLATED) as zf:
        existing = set(zf.namelist())
        for artifact in artifacts:
            path = artifact.get("path")
            arcname = artifact.get("arcname")
            if not path or not arcname or not os.path.exists(path):
                continue
            # Avoid duplicate names if a rerun/rebuild ever appends twice.
            candidate = arcname
            n = 2
            while candidate in existing:
                root, ext = os.path.splitext(arcname)
                candidate = f"{root}_{n}{ext}"
                n += 1
            artifact["arcname"] = candidate
            zf.write(path, candidate)
            existing.add(candidate)
    log.info("Trust Desk: embedded %d certified artifact(s) in final ZIP", len(artifacts))



# ─────────────────────────────────────────────────────────────
#  Trust Desk ZIP intake + child certification routing
# ─────────────────────────────────────────────────────────────
def process_trust_desk_zip_job(
    file_key: str,
    filename: str,
    email: str,
    organization: str = "",
    submitter_name: str = "",
    case_number: str = "",
    notes: str = "",
) -> dict:
    """
    Trust Desk Phase 2B worker:
      - retrieve submitted ZIP
      - safely extract and inventory it
      - enqueue supported child files into existing certification engines
      - suppress individual child certification emails
      - wait for all child jobs to complete
      - rebuild one final Trust Desk package with completed child results
      - send one consolidated Trust Desk email
    """
    from rq import get_current_job
    from config import BASE_URL
    from database import get_user_status, increment_user_uses
    from trust_desk import build_trust_desk_package, rebuild_trust_desk_package, sha256_file
    import time as _time

    rq_job = get_current_job()
    job_id = rq_job.id if rq_job else file_key.replace("file:", "")
    r = _get_redis()

    tmp_root = tempfile.mkdtemp(prefix=f"trustdesk_{job_id}_")
    zip_path = os.path.join(tmp_root, f"source_{job_id}.zip")
    extract_dir = os.path.join(tmp_root, "extracted")
    output_zip_path = os.path.join(tmp_root, f"VeriFYD_TrustDesk_{job_id}.zip")
    os.makedirs(extract_dir, exist_ok=True)

    def _get_child_result(child_id: str) -> dict:
        try:
            data = r.get(f"result:{child_id}")
            if not data:
                return {"job_status": "not_found"}
            if isinstance(data, bytes):
                data = data.decode("utf-8", errors="replace")
            obj = json.loads(data)
            return obj if isinstance(obj, dict) else {"job_status": "error", "error": "Invalid result format"}
        except Exception as exc:
            return {"job_status": "error", "error": str(exc)[:200]}

    try:
        if file_key.startswith("r2:"):
            r2_key = file_key[3:]
            from storage import download_video, delete_video
            download_video(r2_key, zip_path)
            delete_video(r2_key)
            log.info("Trust Desk: retrieved ZIP from R2 job=%s key=%s size=%d bytes", job_id, r2_key, os.path.getsize(zip_path))
        else:
            data = r.get(file_key)
            if not data:
                raise FileNotFoundError("Trust Desk ZIP file expired or was not found")
            with open(zip_path, "wb") as fh:
                fh.write(data)
            log.info("Trust Desk: retrieved ZIP from Redis job=%s size=%d bytes", job_id, os.path.getsize(zip_path))

        if not filename.lower().endswith(".zip"):
            raise ValueError("Trust Desk intake currently accepts ZIP files only")

        original_zip_sha256 = sha256_file(zip_path)
        log.info("Trust Desk: starting ZIP intake, routing, and final assembly job=%s file=%s sha256=%s", job_id, filename, original_zip_sha256)

        try:
            increment_user_uses(email)
        except Exception as use_exc:
            log.warning("Trust Desk: usage increment failed job=%s: %s", job_id, use_exc)

        # Build initial manifest and enqueue child certification jobs. Child jobs are
        # queued with suppress_email=True so the customer receives one consolidated
        # Trust Desk response instead of one email per internal file.
        manifest = build_trust_desk_package(
            job_id=job_id,
            source_zip_path=zip_path,
            original_zip_filename=filename,
            extract_dir=extract_dir,
            output_zip_path=output_zip_path,
            organization=organization,
            submitter_name=submitter_name,
            submitter_email=email,
            case_number=case_number,
            notes=notes,
            base_url=BASE_URL,
            route_certifications=True,
        )

        items = manifest.get("items", []) if isinstance(manifest, dict) else []
        child_items = [item for item in items if item.get("certificate_id")]
        child_ids = [item.get("certificate_id") for item in child_items if item.get("certificate_id")]

        # Store an intermediate result so the frontend can show processing/in-progress.
        _store_result(r, job_id, {
            "job_status": "processing",
            "media_type": "trust_desk",
            "trust_desk_job_id": job_id,
            "status_label": "TRUST DESK CERTIFICATION IN PROGRESS",
            "label": "TRUST_DESK_IN_PROGRESS",
            "organization": organization,
            "submitter_name": submitter_name,
            "case_number": case_number,
            "original_filename": filename,
            "original_zip_sha256": original_zip_sha256,
            "summary": manifest.get("summary", {}),
            "manifest": manifest,
            "message": "Trust Desk package received. Internal files are being certified before the final package is delivered.",
        })

        wait_seconds = int(os.environ.get("TRUST_DESK_CHILD_WAIT_SECONDS", "1200"))
        poll_seconds = int(os.environ.get("TRUST_DESK_CHILD_POLL_SECONDS", "5"))
        deadline = _time.time() + max(60, wait_seconds)
        pending = set(child_ids)
        child_results = {}

        while pending and _time.time() < deadline:
            for child_id in list(pending):
                res = _get_child_result(child_id)
                if res.get("job_status") == "complete":
                    child_results[child_id] = res
                    pending.remove(child_id)
                elif res.get("job_status") == "error":
                    child_results[child_id] = res
                    pending.remove(child_id)
            if pending:
                _time.sleep(max(2, poll_seconds))

        # Update manifest rows with completed child results, or timeout status.
        completed = 0
        failed = 0
        timed_out = 0
        for item in items:
            child_id = item.get("certificate_id")
            if not child_id:
                continue
            res = child_results.get(child_id)
            if res and res.get("job_status") == "complete":
                completed += 1
                auth = res.get("authenticity_score", "")
                label = res.get("label", "")
                item["processing_status"] = "certification_complete"
                item["authenticity_score"] = auth
                try:
                    item["ai_score"] = 100 - int(auth)
                except Exception:
                    item["ai_score"] = res.get("ai_score", "")
                item["label"] = label
                item["status"] = res.get("status", "")
                item["download_url"] = "" if child_id.startswith("docschild-") else (item.get("download_url") or res.get("download_url", ""))
                item["verification_link"] = "" if child_id.startswith("docschild-") else (item.get("verification_link") or f"{BASE_URL}/verify-certificate/{child_id}")
                if res.get("certified_document_sha256"):
                    item["certified_sha256"] = res.get("certified_document_sha256")
                elif res.get("certified_audio_sha256"):
                    item["certified_sha256"] = res.get("certified_audio_sha256")
                elif res.get("certified_photo_sha256"):
                    item["certified_sha256"] = res.get("certified_photo_sha256")
                elif res.get("certified_file_hash"):
                    item["certified_sha256"] = res.get("certified_file_hash")
            elif res and res.get("job_status") == "error":
                failed += 1
                item["processing_status"] = "certification_failed"
                item["certification_error"] = res.get("error", "Child certification failed")
            else:
                timed_out += 1
                item["processing_status"] = "certification_timeout"
                item["certification_error"] = "Child certification did not complete before Trust Desk timeout"

        summary = manifest.setdefault("summary", {})
        summary["child_certifications_total"] = len(child_ids)
        summary["child_certifications_complete"] = completed
        summary["child_certifications_failed"] = failed
        summary["child_certifications_timed_out"] = timed_out
        summary["final_package_ready"] = timed_out == 0
        manifest["phase"] = "phase_2b_final_package_after_child_certification"
        manifest["finalized_at_utc"] = __import__("datetime").datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
        embedded_artifacts = _trustdesk_collect_certified_child_artifacts(
            items=items,
            child_results=child_results,
            tmp_root=tmp_root,
        )
        if job_id.startswith("docs-"):
            embedded_ids = {a["certificate_id"] for a in embedded_artifacts if a.get("kind") == "certified_child_file"}
            if any(cid not in embedded_ids for cid in child_ids) or failed or timed_out or manifest.get("summary", {}).get("certification_enqueue_failed", 0):
                raise RuntimeError("Private Docs package has incomplete certified artifacts")
        embedded_artifact_manifest = [
            {k: v for k, v in artifact.items() if k not in ("path",)}
            for artifact in embedded_artifacts
        ]
        summary["certified_artifacts_embedded"] = len(embedded_artifacts)
        manifest["certified_artifacts_embedded"] = embedded_artifact_manifest
        manifest["next_phase_note"] = "This package includes certified child artifacts in 02_Certified_Files when available, and child evidence packages in 03_Evidence_Packages when available."

        # Rebuild the Trust Desk ZIP with completed child result metadata and links,
        # then append the actual certified/stamped child artifacts.
        rebuild_trust_desk_package(
            manifest=manifest,
            extract_dir=extract_dir,
            output_zip_path=output_zip_path,
        )
        _trustdesk_append_artifacts_to_zip(output_zip_path, embedded_artifacts)
        manifest["trust_desk_package_sha256"] = sha256_file(output_zip_path)

        plan = "free"
        try:
            status = get_user_status(email)
            plan = status.get("plan") or "free"
        except Exception:
            pass

        from storage import upload_trust_desk_package
        upload_trust_desk_package(job_id, output_zip_path, plan=plan)
        download_url = "https://vfvid.com/docs/bulk" if job_id.startswith("docs-") else f"{BASE_URL}/download-trust-desk/{job_id}"

        final_status = "TRUST DESK FINAL PACKAGE READY" if timed_out == 0 else "TRUST DESK PACKAGE READY WITH PENDING ITEMS"
        try:
            from emailer import send_trust_desk_ready_email
            sent = send_trust_desk_ready_email(
                to_email=email,
                trust_desk_job_id=job_id,
                organization=organization,
                case_number=case_number,
                download_url=download_url,
                summary=summary,
            )
            log.info("Trust Desk: consolidated ready email sent=%s job=%s", sent, job_id)
        except Exception as email_exc:
            log.warning("Trust Desk: consolidated ready email failed job=%s: %s", job_id, email_exc)

        result = {
            "job_status": "complete",
            "media_type": "trust_desk",
            "trust_desk_job_id": job_id,
            "status_label": final_status,
            "label": "TRUST_DESK_READY",
            "organization": organization,
            "submitter_name": submitter_name,
            "case_number": case_number,
            "original_filename": filename,
            "original_zip_sha256": original_zip_sha256,
            "download_url": download_url,
            "trust_desk_package_sha256": manifest.get("trust_desk_package_sha256"),
            "certified_artifacts_embedded": len(embedded_artifacts),
            "embedded_artifacts": embedded_artifact_manifest,
            "summary": summary,
            "manifest": manifest,
            "message": "Trust Desk ZIP intake, file inventory, child certification, final manifest, and consolidated delivery completed.",
        }
        _store_result(r, job_id, result)
        log.info(
            "Trust Desk: final complete job=%s total=%s routed=%s complete=%s failed=%s timed_out=%s",
            job_id,
            summary.get("total_files"),
            summary.get("certification_jobs_queued"),
            completed,
            failed,
            timed_out,
        )
        return result

    except Exception as exc:
        log.exception("Trust Desk ZIP processing failed job=%s", job_id)
        result = {
            "job_status": "error",
            "media_type": "trust_desk",
            "trust_desk_job_id": job_id,
            "error": str(exc)[:500],
            "message": "Trust Desk ZIP intake failed. Please confirm the ZIP is valid and try again.",
        }
        _store_result(r, job_id, result)
        return result
    finally:
        try:
            shutil.rmtree(tmp_root, ignore_errors=True)
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────
#  Keepalive job — prevents worker cold starts
# ─────────────────────────────────────────────────────────────
def keepalive_ping():
    """Lightweight no-op job enqueued every 8 minutes by main.py scheduler."""
    import time as _time
    _log_worker_runtime_dependencies("keepalive", force=True)
    _ts = _time.strftime("%Y-%m-%d %H:%M:%S UTC", _time.gmtime())
    log.info("Keepalive ping: worker alive at %s — models cached in memory", _ts)
    return {"status": "alive", "ts": _ts}








# ─────────────────────────────────────────────────────────────
#  Phase 3B-1 — Certified Web & Social Capture MVP
# ─────────────────────────────────────────────────────────────

def process_trust_mail_job(file_key: str, filename: str, email: str, suppress_email: bool = False) -> dict:
    """Background job: parse/certify Trust Mail .eml/.msg, store PDF + ZIP result."""
    import os as _os
    import tempfile
    import shutil as _shutil
    import hashlib as _hashlib
    from rq import get_current_job
    from database import insert_certificate, increment_user_uses, get_user_status as _gus, update_certificate_hashes
    from config import BASE_URL
    rq_job = get_current_job()
    job_id = rq_job.id if rq_job else file_key.replace("file:", "")
    r = _get_redis()
    work_dir = ""
    ext = _os.path.splitext(filename or "")[1].lower() or ".eml"
    if ext not in (".eml", ".msg"):
        ext = ".eml"
    tmp_path = _os.path.join(tempfile.gettempdir(), f"{job_id}{ext}")
    try:
        if str(file_key).startswith("r2:"):
            r2_key = file_key[3:]
            from storage import download_video, delete_video
            download_video(r2_key, tmp_path)
            delete_video(r2_key)
            original_sha256 = _sha256_file(tmp_path)
        else:
            file_bytes = r.get(file_key)
            if not file_bytes:
                result = {"job_status": "error", "error": "Trust Mail file expired from queue. Please re-upload.", "media_type": "trust_mail"}
                _store_result(r, job_id, result)
                return result
            with open(tmp_path, "wb") as fh:
                fh.write(file_bytes)
            r.delete(file_key)
            original_sha256 = _hashlib.sha256(file_bytes).hexdigest()
        from trust_mail import create_certified_trust_mail
        log.info("Worker: starting Trust Mail job=%s file=%s", job_id, filename)
        tm = create_certified_trust_mail(tmp_path, job_id, email=email, filename=filename)
        work_dir = tm.get("work_dir", "") or ""
        report_path = tm.get("report_path", "")
        package_path = tm.get("package_path", "")
        report_sha256 = tm.get("report_sha256", "")
        package_sha256 = tm.get("package_sha256", "")
        try:
            increment_user_uses(email)
        except Exception as use_e:
            log.warning("Worker: Trust Mail usage increment failed job=%s: %s", job_id, type(use_e).__name__)
        insert_certificate(cert_id=job_id, email=email, original_file=f"TrustMail:{filename}", label="TRUST_MAIL", authenticity=100, ai_score=0, sha256=original_sha256, original_sha256=original_sha256, certified_document_sha256=report_sha256, certified_file_package_sha256=package_sha256)
        try:
            update_certificate_hashes(job_id, original_sha256=original_sha256, certified_document_sha256=report_sha256, certified_file_package_sha256=package_sha256)
        except Exception as hash_e:
            log.warning("Worker: Trust Mail hash persistence failed for %s: %s", job_id, hash_e)
        try:
            plan = _gus(email).get("plan", "free")
        except Exception:
            plan = "free"
        stored_in_r2 = False
        try:
            from storage import r2_available, upload_certified_document, upload_certified_file_package
            if r2_available():
                upload_certified_document(job_id, report_path, plan)
                upload_certified_file_package(job_id, package_path, plan)
                stored_in_r2 = True
        except Exception as r2_e:
            log.warning("Worker: Trust Mail R2 upload failed, falling back to Redis: %s", r2_e)
        if not stored_in_r2:
            ttl = {"free": 86400, "creator": 259200, "pro": 604800, "enterprise": 2592000}.get(plan, 86400)
            with open(report_path, "rb") as rf: r.setex(f"doccert:{job_id}", ttl, rf.read())
            with open(package_path, "rb") as pf: r.setex(f"filecert:{job_id}", ttl, pf.read())
        download_url = f"{BASE_URL}/download-trust-mail/{job_id}"
        package_url = f"{BASE_URL}/download-trust-mail-package/{job_id}"
        result = {"job_status": "complete", "media_type": "trust_mail", "status": "TRUST MAIL CERTIFIED", "result_status": "TRUST MAIL CERTIFIED", "display_status": "TRUST MAIL CERTIFIED", "color": "green", "label": "TRUST_MAIL", "certificate_id": job_id, "subject": tm.get("subject", ""), "from": tm.get("from", ""), "to": tm.get("to", ""), "cc": tm.get("cc", ""), "bcc": tm.get("bcc", ""), "reply_to": tm.get("reply_to", ""), "return_path": tm.get("return_path", ""), "message_date": tm.get("message_date", ""), "message_id": tm.get("message_id", ""), "source_type": tm.get("source_type", ""), "attachment_count": len(tm.get("attachments") or []), "attachments": tm.get("attachments") or [], "original_sha256": original_sha256, "sha256": original_sha256, "certified_document_sha256": report_sha256, "trust_mail_report_sha256": report_sha256, "certified_file_package_sha256": package_sha256, "trust_mail_evidence_package_sha256": package_sha256, "download_url": download_url, "certified_document_url": download_url, "evidence_package_url": package_url, "certified_file_package_url": package_url, "download_all_certified_files_url": package_url, "download_type": "certified_trust_mail", "trust_mail": True}
        if email and "@" in str(email):
            try:
                if suppress_email:
                    sent = False
                else:
                    from emailer import send_trust_mail_ready_email
                    sent = send_trust_mail_ready_email(to_email=email, certificate_id=job_id, subject=tm.get("subject", ""), sender=tm.get("from", ""), recipient=tm.get("to", ""), message_date=tm.get("message_date", ""), report_url=download_url, package_url=package_url, original_sha256=original_sha256, attachment_count=len(tm.get("attachments") or []))
                result["email_sent"] = bool(sent)
                log.info("Worker: Trust Mail ready email sent=%s job=%s", sent, job_id)
            except Exception as em:
                result["email_sent"] = False
                log.warning("Worker: Trust Mail ready email failed for %s: %s", job_id, em)
        _store_result(r, job_id, result)
        return result
    except Exception as exc:
        log.exception("Worker: Trust Mail job %s failed", job_id)
        result = {"job_status": "error", "error": str(exc)[:300], "media_type": "trust_mail"}
        _store_result(r, job_id, result)
        return result
    finally:
        try:
            if tmp_path and _os.path.exists(tmp_path): _os.remove(tmp_path)
        except Exception: pass
        if work_dir and _os.path.isdir(work_dir): _shutil.rmtree(work_dir, ignore_errors=True)

def process_web_capture_job(job_id: str, url: str, email: str) -> dict:
    """Background job: capture a public web page screenshot and certify it as evidence."""
    import os as _os
    import shutil as _shutil
    from database import insert_certificate, increment_user_uses, get_user_status as _gus, update_certificate_hashes
    from config import BASE_URL
    from web_capture import create_certified_web_capture

    r = _get_redis()
    work_dir = ""

    try:
        log.info("Worker: starting web capture job=%s", job_id)
        capture = create_certified_web_capture(url, job_id, email=email)
        work_dir = capture.get("work_dir", "") or ""

        screenshot_sha256 = capture.get("screenshot_sha256", "")
        report_sha256 = capture.get("report_sha256", "")
        package_sha256 = capture.get("package_sha256", "")
        report_path = capture.get("report_path", "")
        package_path = capture.get("package_path", "")

        try:
            increment_user_uses(email)
        except Exception as use_e:
            log.warning("Worker: web capture usage increment failed job=%s: %s", job_id, type(use_e).__name__)

        insert_certificate(
            cert_id=job_id,
            email=email,
            original_file=capture.get("captured_url") or url,
            label="REAL",
            authenticity=100,
            ai_score=0,
            sha256=screenshot_sha256,
            original_sha256=screenshot_sha256,
            certified_document_sha256=report_sha256,
            certified_file_package_sha256=package_sha256,
        )
        try:
            update_certificate_hashes(
                job_id,
                original_sha256=screenshot_sha256,
                certified_document_sha256=report_sha256,
                certified_file_package_sha256=package_sha256,
            )
        except Exception as hash_e:
            log.warning("Worker: web capture hash persistence failed for %s: %s", job_id, hash_e)

        plan = "free"
        try:
            plan = _gus(email).get("plan", "free")
        except Exception:
            plan = "free"

        stored_in_r2 = False
        try:
            from storage import r2_available, upload_certified_document, upload_certified_file_package
            if r2_available():
                upload_certified_document(job_id, report_path, plan)
                upload_certified_file_package(job_id, package_path, plan)
                stored_in_r2 = True
                log.info("Worker: web capture artifacts stored in R2 job=%s plan=%s", job_id, plan)
        except Exception as r2_e:
            log.warning("Worker: web capture R2 upload failed, falling back to Redis: %s", r2_e)

        if not stored_in_r2:
            ttl = {"free": 86400, "creator": 259200, "pro": 604800, "enterprise": 2592000}.get(plan, 86400)
            with open(report_path, "rb") as rf:
                if str(job_id).startswith(("docs-", "docschild-")):
                    raise RuntimeError("Private Docs artifact storage failed")
                r.setex(f"doccert:{job_id}", ttl, rf.read())
            with open(package_path, "rb") as pf:
                if str(job_id).startswith(("docs-", "docschild-")):
                    raise RuntimeError("Private Docs artifact storage failed")
                r.setex(f"filecert:{job_id}", ttl, pf.read())

        download_url = f"{BASE_URL}/download-web-capture/{job_id}"
        package_url = f"{BASE_URL}/download-web-capture-package/{job_id}"
        result = {
            "job_status": "complete",
            "media_type": "web_capture",
            "status": "CERTIFIED WEB CAPTURE CREATED",
            "result_status": "CERTIFIED WEB CAPTURE CREATED",
            "display_status": "CERTIFIED WEB CAPTURE CREATED",
            "color": "green",
            "label": "REAL",
            "authenticity_score": 100,
            "ai_score": 0,
            "certificate_id": job_id,
            "captured_url": capture.get("captured_url", ""),
            "final_url": capture.get("final_url", ""),
            "page_title": capture.get("page_title", ""),
            "captured_at": capture.get("captured_at", ""),
            "screenshot_sha256": screenshot_sha256,
            "html_sha256": capture.get("html_sha256", ""),
            "certified_document_sha256": report_sha256,
            "certified_file_package_sha256": package_sha256,
            "download_url": download_url,
            "certified_document_url": download_url,
            "evidence_package_url": package_url,
            "certified_file_package_url": package_url,
            "download_all_certified_files_url": package_url,
            "download_type": "certified_web_capture",
            "capture_report": {
                "title": "VeriFYD Certified Web Capture Report",
                "summary": "VeriFYD captured this public web page at the listed time and generated a certified evidence record.",
                "captured_url": capture.get("captured_url", ""),
                "final_url": capture.get("final_url", ""),
                "page_title": capture.get("page_title", ""),
                "captured_at": capture.get("captured_at", ""),
                "screenshot_sha256": screenshot_sha256,
            },
        }
        if email and "@" in str(email):
            try:
                from emailer import send_web_capture_ready_email
                sent = send_web_capture_ready_email(
                    to_email=email,
                    certificate_id=job_id,
                    captured_url=capture.get("captured_url", "") or url,
                    final_url=capture.get("final_url", ""),
                    page_title=capture.get("page_title", ""),
                    report_url=download_url,
                    package_url=package_url,
                    captured_at=capture.get("captured_at", ""),
                    screenshot_sha256=screenshot_sha256,
                    html_sha256=capture.get("html_sha256", ""),
                )
                result["email_sent"] = bool(sent)
                log.info("Worker: web capture ready email sent=%s job=%s", sent, job_id)
            except Exception as email_exc:
                result["email_sent"] = False
                result["email_error"] = str(email_exc)[:200]
                log.warning("Worker: web capture ready email failed job=%s error=%s", job_id, email_exc)

        _store_result(r, job_id, result)
        return result

    except Exception as exc:
        log.exception("Worker: web capture job %s failed", job_id)
        result = {"job_status": "error", "error": str(exc)[:300], "media_type": "web_capture"}
        _store_result(r, job_id, result)
        return result
    finally:
        if work_dir and _os.path.isdir(work_dir):
            _shutil.rmtree(work_dir, ignore_errors=True)
