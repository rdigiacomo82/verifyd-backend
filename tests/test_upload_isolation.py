import ast
import os
import tempfile
import unittest
import uuid
from pathlib import Path

from upload_isolation import open_upload_exclusive, safe_upload_name, upload_staging_path


class UploadIsolationTests(unittest.TestCase):
    def setUp(self):
        self.job = str(uuid.uuid4())

    def test_normal_names_preserve_metadata_and_suffix(self):
        self.assertEqual(safe_upload_name("Café notes.pdf"), "Café notes.pdf")
        self.assertEqual(Path(upload_staging_path("/staging", self.job, "Café notes.pdf")).name,
                         self.job + "_upload.pdf")

    def test_names_never_control_directory(self):
        for name in ("../../static/index.html", r"C:\Users\name\notes.pdf",
                     '/absolute/a.mp4', "a/../b/clip.mov", "name\x00.txt"):
            result = Path(upload_staging_path("/staging", self.job, name))
            self.assertEqual(result.parent, Path("/staging"))
            self.assertTrue(result.name.startswith(self.job + "_upload"))

    def test_metadata_strips_path_and_controls(self):
        self.assertEqual(safe_upload_name(r'C:\private\info.pdf'), "info.pdf")
        self.assertEqual(safe_upload_name("not\nnormal.pdf"), "not_normal.pdf")
        self.assertEqual(safe_upload_name("abc\u202E.pdf"), "abc_.pdf")

    def test_unicode_names_bounded(self):
        name = safe_upload_name("é" * 200 + ".pdf")
        self.assertLessEqual(len(name.encode("utf-8")), 180)
        self.assertTrue(name.endswith(".pdf"))

    def test_docs_job_prefix_preserved(self):
        path = upload_staging_path("/staging", "docs-" + self.job, "folder.zip")
        self.assertTrue(Path(path).name.startswith("docs-"))

    def test_invalid_job_id_rejected(self):
        for job in ("../../elsewhere", "not-a-job", "docs-" + self.job + "/file"):
            with self.assertRaises(ValueError):
                upload_staging_path("/staging", job, "sample.pdf")

    def test_distinct_users_with_same_filename_do_not_collide(self):
        a = upload_staging_path("/staging", self.job, "shared.pdf")
        b = upload_staging_path("/staging", str(uuid.uuid4()), "shared.pdf")
        self.assertNotEqual(a, b)

    def test_create_exclusive_owner_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = upload_staging_path(d, self.job, "sample.pdf")
            with open_upload_exclusive(path) as file:
                file.write(b"example")
            if os.name == "posix":
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                open_upload_exclusive(path)
            self.assertEqual(Path(path).read_bytes(), b"example")

    @unittest.skipUnless(hasattr(os, "symlink") and os.name == "posix", "POSIX only")
    def test_symlink_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            other = Path(d) / "protected"
            other.write_bytes(b"other data")
            path = upload_staging_path(d, self.job, "sample.pdf")
            os.symlink(other, path)
            with self.assertRaises(OSError):
                open_upload_exclusive(path)
            self.assertEqual(other.read_bytes(), b"other data")

    def test_seven_legacy_intakes_use_generated_paths_and_exclusive_creation(self):
        main = ast.parse((Path(__file__).resolve().parents[1] / "main.py").read_text())
        expected = {"upload", "upload_photo", "upload_audio", "_upload_trust_desk_zip",
                    "upload_trust_mail", "upload_document", "widget_upload"}
        for node in main.body:
            if getattr(node, "name", None) not in expected:
                continue
            calls = {n.func.id for n in ast.walk(node) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name)}
            self.assertIn("upload_staging_path", calls, node.name)
            self.assertIn("open_upload_exclusive", calls, node.name)
            expected.remove(node.name)
        self.assertFalse(expected)
