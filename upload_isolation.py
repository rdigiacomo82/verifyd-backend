"""Local staging helpers for untrusted legacy uploads.

File bytes stay in the existing non-public upload directory for compatibility
with the existing cleanup and queue workers. A client filename is metadata only.
This module does not claim to scan, sanitize, or sandbox file contents.
"""
import os
import re
import unicodedata
import uuid

_SUFFIX = re.compile(r"\.[A-Za-z0-9]{1,16}\Z")
_JOB_ID = re.compile(r"(?:docs-)?[0-9a-f-]{36}\Z")


def safe_upload_name(filename, fallback="upload"):
    # Handle Windows and POSIX client filenames on every platform. Remove
    # control/format characters (including bidi controls) from display metadata.
    name = str(filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join("_" if unicodedata.category(c)[0] == "C" else c for c in name)
    name = name.strip(" .")
    if not name or name in {".", ".."}:
        name = fallback
    stem, suffix = os.path.splitext(name)
    if len(name.encode("utf-8")) > 180:
        # Retain a reasonable extension for existing detector dispatch, while
        # bounding metadata/header lengths with multi-byte names.
        suffix = suffix if _SUFFIX.fullmatch(suffix) else ""
        stem = stem.encode("utf-8")[:180-len(suffix)].decode("utf-8", "ignore")
        name = (stem or fallback) + suffix
    return name


def upload_staging_path(directory, job_id, filename):
    if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
        raise ValueError("Invalid generated upload job identifier.")
    uid = job_id.removeprefix("docs-")
    if str(uuid.UUID(uid)) != uid:
        raise ValueError("Invalid generated upload job identifier.")
    suffix = os.path.splitext(safe_upload_name(filename))[1]
    if not _SUFFIX.fullmatch(suffix):
        suffix = ""
    return os.path.join(directory, job_id + "_upload" + suffix)


def open_upload_exclusive(path):
    """Create a new owner-only file; never overwrite/follow an existing path."""
    def opener(filename, flags):
        return os.open(filename, flags | getattr(os, "O_NOFOLLOW", 0), 0o600)
    return open(path, "xb", opener=opener)
