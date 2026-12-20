"""Exercise the pinned SDK's actual serialized grants without contacting a room."""
from pathlib import Path
import ast
import hashlib
import json
import unittest
import uuid
from datetime import timedelta
from typing import Literal, Optional
from unittest.mock import patch
from livekit import api


def issue(**overrides):
    path = Path(__file__).with_name("trust_voice_native_screen_share.py")
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"_issue_token", "_display_name"}]
    values = dict(globals(), _livekit_key=lambda:"local", _livekit_secret=lambda:"local",
                  TOKEN_MINUTES=20)
    exec(compile(tree, str(path), "exec"), values)
    with patch.object(api.AccessToken, "to_jwt", lambda self: self.claims.asdict()):
        return values["_issue_token"](room_name="unit-room", participant_identity="unit",
                    identity={"id":"session"}, scope_id="scope", **overrides)["video"]


class SourceTest(unittest.TestCase):
    def test_video_only(self):
        for scope in ("direct_call", "group_video"):
            claim = issue(role="publisher", scope_type=scope)
            self.assertTrue(claim["canPublish"])
            self.assertFalse(claim["canSubscribe"])
            self.assertFalse(claim["canPublishData"])
            self.assertEqual(claim["room"], "unit-room")
            self.assertEqual(claim["canPublishSources"], ["screen_share"])

    def test_view_only(self):
        claim = issue(role="viewer", scope_type="direct_call")
        self.assertTrue(claim["canSubscribe"])
        self.assertFalse(claim["canPublish"])
        self.assertFalse(claim["canPublishData"])
        self.assertNotIn("canPublishSources", claim)

if __name__ == "__main__":
    unittest.main()
