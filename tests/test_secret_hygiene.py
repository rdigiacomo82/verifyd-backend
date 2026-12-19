import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_secret_hygiene import classify_blob, classify_path, MAX_BYTES

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_secret_hygiene.py"


class SecretGuardTests(unittest.TestCase):
    def test_sensitive_paths_and_examples(self):
        for name in ("apps/api/.env", "api/.env.production", "private/id_ed25519",
                     "tls/private.key", "keys/upload.jks", "service-account-prod.json"):
            self.assertEqual(["sensitive_filename"], classify_path(name))
        for name in (".env.example", "app/.env.template", "src/environment.py", "certs/public.crt"):
            self.assertEqual([], classify_path(name))

    def test_private_key_and_token_rules(self):
        self.assertIn("private_key_header", classify_blob(b"-----BEGIN " + b"PRIVATE KEY-----\nFAKE\n"))
        self.assertIn("github_token", classify_blob(b"gh" + b"p_" + b"X" * 36))
        self.assertIn("aws_access_key_id", classify_blob(b"AK" + b"IA" + b"A" * 16))
        self.assertIn("stripe_live_secret", classify_blob(b"sk_" + b"live_" + b"X" * 24))
        self.assertEqual([], classify_blob(b"key = os.environ.get('DATABASE_URL')"))

    def test_binary_blob_still_scanned(self):
        self.assertIn("github_token", classify_blob(b"\0\0gh" + b"p_" + b"Z" * 36 + b"\0"))

    def test_commits_only_and_diff_and_redaction(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            def run(*args):
                return subprocess.run(args, cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
            def commit(message):
                run("git", "add", "-A")
                run("git", "commit", "-qm", message)
                return run("git", "rev-parse", "HEAD")
            run("git", "init", "-q")
            run("git", "config", "user.email", "test@example.invalid")
            run("git", "config", "user.name", "Synthetic test")
            sensitive = b"gh" + b"p_" + b"Z" * 36
            (repo / "old.txt").write_bytes(sensitive)
            base = commit("synthetic baseline")
            (repo / "normal.txt").write_text("no credentials")
            commit("safe change")
            def check(*args):
                return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=repo,
                                      capture_output=True, text=True)
            result = check("--base", base)
            self.assertEqual(0, result.returncode)
            (repo / "not-tracked.txt").write_bytes(sensitive)
            self.assertEqual(0, check("--base", base).returncode)
            (repo / "not-tracked.txt").unlink()
            (repo / "bad-secret.txt").write_bytes(sensitive)
            (repo / "large.bin").write_bytes(b"x" * (MAX_BYTES + 1))
            if hasattr(os, "symlink"):
                (repo / "link").symlink_to("/etc/passwd")
            commit("synthetic changed leak")
            result = check("--base", base)
            self.assertEqual(1, result.returncode)
            self.assertNotIn(sensitive.decode(), result.stdout + result.stderr)
            self.assertNotIn("bad-secret.txt", result.stdout + result.stderr)
            self.assertIn('"oversize_blobs": 1', result.stdout)
            self.assertEqual(0, check("--report-only").returncode)


if __name__ == "__main__":
    unittest.main()
