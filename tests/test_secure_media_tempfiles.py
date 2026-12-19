"""Focused regression tests for private temporary media conversion files.

Extract the named production functions without importing ML dependencies or
starting a network/database client. External converters and image loading
are mocked so both success and failure paths are deterministic.
"""
import ast
import logging
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_function(file, name, **extra):
    tree = ast.parse((ROOT / file).read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == name)
    scope = {"os": os, "log": logging.getLogger("media-temp-test"), **extra}
    exec(compile(ast.Module(body=[function], type_ignores=[]), file, "exec"), scope)
    return scope[name]


class MediaTempFileTest(unittest.TestCase):
    def assert_private_path(self, path):
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(os.path.getsize(path), 0)
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)

    def test_heic_conversion_keeps_private_file_until_caller_cleanup(self):
        convert = load_function("photo_detector.py", "_convert_heic_to_jpg")
        paths = []
        def fake_run(args, **kwargs):
            path = args[-1]
            self.assert_private_path(path)
            paths.append(path)
            Path(path).write_bytes(b"x" * 2048)
            return types.SimpleNamespace(returncode=0)

        with patch.object(subprocess, "run", side_effect=fake_run):
            converted = convert("example.heic")
        try:
            self.assertEqual(paths, [converted])
            self.assertEqual(Path(converted).stat().st_size, 2048)
        finally:
            Path(converted).unlink()

    def test_failed_heic_conversion_cleans_reserved_file(self):
        convert = load_function("photo_detector.py", "_convert_heic_to_jpg")
        paths = []
        def fail(args, **kwargs):
            path = args[-1]
            self.assert_private_path(path)
            paths.append(path)
            return types.SimpleNamespace(returncode=1)

        with patch.object(subprocess, "run", side_effect=fail), patch.dict(sys.modules, {"pillow_heif": None}):
            self.assertEqual(convert("example.heic"), "example.heic")
        self.assertEqual(len(set(paths)), 1)
        self.assertFalse(Path(paths[0]).exists())

    def test_photo_frames_cleans_when_image_reader_returns_none(self):
        for success in (True, False):
            with self.subTest(conversion_success=success):
                cv2 = types.SimpleNamespace(imread=lambda path: None)
                extract = load_function("photo_detection.py", "_extract_photo_frames", cv2=cv2)
                paths = []
                def run(args, **kwargs):
                    path = args[-1]
                    self.assert_private_path(path)
                    paths.append(path)
                    if success:
                        Path(path).write_bytes(b"x" * 2048)
                    return types.SimpleNamespace(returncode=0 if success else 1)

                with patch.object(subprocess, "run", side_effect=run):
                    self.assertEqual(extract("example.heic"), [])
                self.assertTrue(paths)
                self.assertTrue(all(not Path(path).exists() for path in paths))

    def test_photo_frames_cleans_when_converter_raises(self):
        cv2 = types.SimpleNamespace(imread=lambda path: None)
        extract = load_function("photo_detection.py", "_extract_photo_frames", cv2=cv2)
        paths = []
        def run(args, **kwargs):
            paths.append(args[-1])
            self.assert_private_path(args[-1])
            raise subprocess.TimeoutExpired(args, 30)
        with patch.object(subprocess, "run", side_effect=run):
            self.assertEqual(extract("example.heic"), [])
        self.assertTrue(paths)
        self.assertFalse(Path(paths[0]).exists())

    def test_legacy_media_modules_no_longer_generate_unreserved_temp_paths(self):
        for file in ("worker.py", "photo_detection.py", "photo_detector.py", "detector.py"):
            with self.subTest(file=file):
                tree = ast.parse((ROOT / file).read_text())
                self.assertFalse(any(isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "mktemp" for node in ast.walk(tree)))


if __name__ == "__main__":
    unittest.main()
