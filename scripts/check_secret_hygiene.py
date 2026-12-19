"""Small, deliberately conservative committed-secret check.

Reads tracked Git blobs only, never environment variables, working-tree
untracked files, or symlink targets. CI output contains counts/rules, not paths
or credential values. A pass is not proof that all secrets are absent.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import re
import subprocess
from pathlib import PurePosixPath

MAX_BYTES = 5 * 1024 * 1024
ENV_EXAMPLES = {".env.example", ".env.sample", ".env.template", ".env.defaults"}
PRIVATE_NAMES = {"id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "credentials.json"}
PRIVATE_SUFFIXES = {".p12", ".pfx", ".jks", ".keystore", ".key"}
RULES = {
    "private_key_header": re.compile(rb"(?m)^\s*-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----\s*$"),
    "aws_access_key_id": re.compile(rb"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])"),
    "github_token": re.compile(rb"\bgh[pousr]_[A-Za-z0-9_]{30,}\b"),
    "github_fine_grained_token": re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    "stripe_live_secret": re.compile(rb"\bsk_live_[A-Za-z0-9]{20,}\b"),
    "google_service_account_key": re.compile(rb'"private_key"\s*:\s*"-----BEGIN (?:RSA )?PRIVATE KEY-----'),
}


def classify_path(name: str) -> list[str]:
    last = PurePosixPath(name).name.lower()
    if last in ENV_EXAMPLES:
        return []
    if (
        last == ".env" or last.startswith(".env.")
        or last in PRIVATE_NAMES
        or (last.startswith("service-account") and last.endswith(".json"))
        or PurePosixPath(last).suffix in PRIVATE_SUFFIXES
    ):
        return ["sensitive_filename"]
    return []


def classify_blob(data: bytes) -> list[str]:
    return [label for label, rule in RULES.items() if rule.search(data)]


def git(*args: str) -> bytes:
    # Suppress Git stderr as it can include a user-controlled path. Do not
    # forward process exceptions verbatim to a potentially public CI log.
    return subprocess.run(
        ["git", *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        check=True,
    ).stdout


def scan(base: str | None = None) -> tuple[list[tuple[str, list[str]]], Counter]:
    # Only allow an explicit commit hash from the event payload or a local
    # revision computed by the caller. Never accept flags as refs.
    selected = None
    if base is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}", base):
            raise ValueError("base must be a full commit SHA")
        selected = set(git(
            "diff", "--no-renames", "--name-only", "--diff-filter=AMT",
            "-z", base, "HEAD", "--"
        ).split(b"\0"))

    findings = []
    stats: Counter = Counter()
    for row in git("ls-tree", "-r", "-z", "--full-tree", "HEAD").split(b"\0"):
        if not row:
            continue
        metadata, name_bytes = row.split(b"\t", 1)
        if selected is not None and name_bytes not in selected:
            continue
        mode, object_type, oid = metadata.decode("ascii").split()
        name = name_bytes.decode("utf-8", errors="surrogateescape")
        stats["paths"] += 1
        reasons = classify_path(name)
        if object_type != "blob" or mode not in {"100644", "100755"}:
            stats["nonregular_paths"] += 1
        else:
            size = int(git("cat-file", "-s", oid))
            if size > MAX_BYTES:
                stats["oversize_blobs"] += 1
            else:
                reasons.extend(classify_blob(git("cat-file", "blob", oid)))
                stats["blobs_checked"] += 1
        if reasons:
            findings.append((name, reasons))
    return findings, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="scan added/modified tracked paths relative to this full commit SHA")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--show-paths", action="store_true",
                        help="local review only; never use in public CI")
    args = parser.parse_args()
    if args.show_paths and __import__("os").environ.get("CI"):
        parser.error("--show-paths is unavailable in CI")
    try:
        findings, stats = scan(args.base)
    except (subprocess.CalledProcessError, ValueError, OSError):
        print("Secret guard could not complete its Git scan.")
        return 2
    counts = Counter(reason for _, reasons in findings for reason in reasons)
    print(json.dumps({"paths": stats["paths"], "blobs_checked": stats["blobs_checked"],
                      "nonregular_paths": stats["nonregular_paths"],
                      "oversize_blobs": stats["oversize_blobs"],
                      "flagged_paths": len(findings), "rules": dict(counts)}, sort_keys=True))
    if args.show_paths:
        for name, reasons in findings:
            print(json.dumps({"path": name, "rules": reasons}, ensure_ascii=True))
    if findings:
        print("Review flagged tracked files securely; rotate any actual exposed credentials. Values suppressed.")
        return 0 if args.report_only else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
