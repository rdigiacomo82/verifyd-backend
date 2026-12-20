"""Execute selected existing ACL functions against synthetic SQLite rows.

No database module import, real credentials, user files or storage network.
The SQL placeholders are adapted to SQLite; PostgreSQL, bearer verification
and device end-to-end tests remain separate requirements.
"""
import ast
import asyncio
import contextlib
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
import unittest
from unittest.mock import AsyncMock, Mock

from fastapi import File, Header, HTTPException, Query
from fastapi.responses import StreamingResponse

ROOT = Path(__file__).resolve().parents[1]

class Cursor:
    def __init__(self, db):
        self.cur = db.cursor()
    def execute(self, sql, args=()):
        self.cur.execute(sql.replace("%s", "?"), args)
    def fetchone(self):
        row = self.cur.fetchone()
        return dict(row) if row is not None else None
    def fetchall(self):
        rows = [dict(r) for r in self.cur.fetchall()]
        for row in rows:
            if isinstance(row.get("created_at"), str):
                row["created_at"] = datetime.fromisoformat(row["created_at"])
        return rows

class Connection:
    def __init__(self, db):
        self.db = db
    def cursor(self):
        return Cursor(self.db)

def definitions(namespace, filename, *names):
    tree = ast.parse((ROOT / filename).read_text())
    selected = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    assert {n.name for n in selected} == set(names), filename
    for node in selected:
        node.decorator_list = []
    prefix = ast.parse("from __future__ import annotations").body
    exec(compile(ast.fix_missing_locations(ast.Module(body=prefix+selected, type_ignores=[])), filename, "exec"), namespace)

def fail(code, msg, status=400):
    raise HTTPException(status, detail={"error": code, "message": msg})

class AccountBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.addCleanup(self.db.close)
        self.db.executescript("""
        CREATE TABLE verifyd_voice_conversation_members(conversation_id TEXT, identity_id TEXT);
        CREATE TABLE verifyd_voice_attachments(attachment_id TEXT, conversation_id TEXT, storage_key TEXT, filename TEXT);
        INSERT INTO verifyd_voice_conversation_members VALUES ('conversation-a','a'),('conversation-a','shared'),('conversation-b','b');
        INSERT INTO verifyd_voice_attachments VALUES ('a-file','conversation-a','opaque-a','same.txt'),('b-file','conversation-b','opaque-b','same.txt');
        CREATE TABLE verifyd_circle_email_messages(mail_id TEXT, owner_id TEXT);
        CREATE TABLE verifyd_circle_email_files(file_id TEXT, owner_id TEXT, mail_id TEXT, storage_key TEXT, filename TEXT, source TEXT, scan_status TEXT);
        INSERT INTO verifyd_circle_email_messages VALUES ('mail-a','a'),('mail-b','b');
        INSERT INTO verifyd_circle_email_files VALUES ('mail-file-a','a','mail-a','mail-key-a','same.txt','external','not_scanned'),('mail-file-b','b','mail-b','mail-key-b','same.txt','internal','clean');
        CREATE TABLE verifyd_circle_classes(class_id TEXT,teacher_id TEXT);
        CREATE TABLE verifyd_circle_class_members(class_id TEXT,student_id TEXT,status TEXT);
        CREATE TABLE verifyd_circle_class_assignments(assignment_id TEXT,class_id TEXT,title TEXT,instructions TEXT,due_at TEXT,publish_at TEXT,points_possible INTEGER,rank_points INTEGER,status TEXT);
        CREATE TABLE verifyd_circle_class_uploads(upload_id TEXT,assignment_id TEXT,owner_id TEXT,purpose TEXT,original_name TEXT,content_type TEXT,byte_size INTEGER,scan_status TEXT,created_at TEXT);
        INSERT INTO verifyd_circle_classes VALUES ('class-a','teacher'),('class-b','other-teacher');
        INSERT INTO verifyd_circle_class_members VALUES ('class-a','a','approved'),('class-a','b','approved'),('class-a','revoked','revoked');
        INSERT INTO verifyd_circle_class_assignments VALUES ('assignment-a','class-a','title','instruction',NULL,NULL,1,0,'published'),('assignment-b','class-b','title','instruction',NULL,NULL,1,0,'published');
        INSERT INTO verifyd_circle_class_uploads VALUES ('student-a-file','assignment-a','a','submission','same.txt','text/plain',1,'pending','2026-12-19T00:00:00+00:00'),('student-b-file','assignment-a','b','submission','same.txt','text/plain',1,'pending','2026-12-19T00:00:00+00:00');
        CREATE TABLE verifyd_safety_training_members(school_id TEXT,identity_id TEXT,role TEXT);
        CREATE TABLE verifyd_safety_training_signoffs(school_id TEXT,actor_id TEXT,kind TEXT,subject_id TEXT,policy_version TEXT,revoked_at TEXT);
        CREATE TABLE verifyd_safety_school_admin_delegations(school_id TEXT,identity_id TEXT,revoked_at TEXT,accepted_at TEXT);
        INSERT INTO verifyd_safety_training_members VALUES ('school-a','principal','principal'),('school-a','teacher','teacher'),('school-a','backup','responder'),('school-b','other-principal','principal');
        INSERT INTO verifyd_safety_training_signoffs VALUES ('school-a','principal','school','','synthetic-v1',NULL);
        INSERT INTO verifyd_safety_school_admin_delegations VALUES ('school-a','backup',NULL,'approved');
        """)
        self.storage = Mock()
        self.storage.get_object.return_value = {"Body": Mock(iter_chunks=Mock(return_value=iter([b"fixture"])))}
        self.ns = dict(HTTPException=HTTPException, Header=Header, Query=Query, File=File,
                       StreamingResponse=StreamingResponse, re=re,
                       get_db=lambda: contextlib.nullcontext(Connection(self.db)),
                       _identity_from_bearer=lambda token: {"id": token},
                       _identity=lambda token: token, _actor=lambda token: {"id": token},
                       _require_enabled=lambda: None, ensure_message_schema=lambda: None,
                       ensure_attachment_schema=lambda: None, _storage_configured=lambda: True,
                       _get_attachment_client=lambda: self.storage,
                       TRUST_VOICE_BUCKET="synthetic", feature=lambda:None, schema=lambda:None,
                       fail=fail, upload_enabled=lambda: True, _prepare_classroom_audience=lambda:None,
                       ensure_upload_schema=lambda:None, _classroom_assignment_visible=lambda cur, assignment, identity: True,
                       _teacher_allowed=lambda identity, cur: identity == "teacher",
                       _require_enrollment_enabled=lambda school:None, POLICY_VERSION="synthetic-v1",
                       _MAX_BYTES=3000000)
        definitions(self.ns,"trust_voice_messages.py","_require_conversation_member")
        definitions(self.ns,"trust_voice_attachments.py","_attachment_row","_public_attachment","_require_attachment_member","get_attachment_metadata","download_attachment")
        definitions(self.ns,"trust_voice_circle_email.py","download_file")
        definitions(self.ns,"trust_voice_classrooms.py","_approved_teacher","_member","_assignment")
        definitions(self.ns,"trust_voice_classroom_quarantine.py","list_uploads")
        definitions(self.ns,"trust_voice_school_safety_training.py","_membership")
        definitions(self.ns,"trust_voice_school_safety_consents.py","_school_accepted")
        definitions(self.ns,"trust_voice_school_safety_registration.py","_school_admin")
        definitions(self.ns,"trust_voice_school_roster_documents.py","parse_school_roster_document")

    def deny(self, code, callback, *args):
        with self.assertRaises(HTTPException) as caught:
            callback(*args)
        self.assertEqual(caught.exception.status_code, code)

    def test_circle_attachment_owner_member_unrelated_and_revoked(self):
        metadata = self.ns["get_attachment_metadata"]
        download = self.ns["download_attachment"]
        self.assertEqual(metadata("a-file","a")["attachment"]["attachment_id"],"a-file")
        self.assertEqual(metadata("a-file","shared")["attachment"]["attachment_id"],"a-file")
        self.deny(404,metadata,"a-file","b")
        self.deny(404,download,"a-file","b")
        self.storage.get_object.assert_not_called()
        self.db.execute("DELETE FROM verifyd_voice_conversation_members WHERE identity_id='shared'")
        self.deny(404,download,"a-file","shared")
        self.storage.get_object.assert_not_called()
        self.assertEqual(download("a-file","a").headers["cache-control"],"private, no-store")
        self.storage.get_object.assert_called_once_with(Bucket="synthetic",Key="opaque-a")

    def test_email_file_owner_and_acknowledgement_are_independent(self):
        download = self.ns["download_file"]
        self.deny(404,download,"mail-file-a","b",True)
        self.deny(409,download,"mail-file-a","a",False)
        self.storage.get_object.assert_not_called()
        result = download("mail-file-a","a",True)
        self.assertEqual(result.headers["x-verifyd-malware-scanned"],"false")
        self.storage.get_object.assert_called_once_with(Bucket="synthetic",Key="mail-key-a")

    def test_classroom_students_do_not_see_each_others_files(self):
        list_files = self.ns["list_uploads"]
        for owner in ("a","b"):
            result=list_files("class-a","assignment-a",owner)
            self.assertEqual([r["owner_id"] for r in result["files"]],[owner])
            self.assertFalse(result["download_available"])
        result=list_files("class-a","assignment-a","teacher")
        self.assertEqual({r["owner_id"] for r in result["files"]},{"a","b"})
        self.assertFalse(result["download_available"])
        self.deny(404,list_files,"class-a","assignment-a","revoked")
        self.deny(404,list_files,"class-a","assignment-b","a")
        self.deny(404,list_files,"class-a","assignment-a","outsider")
        self.ns["_teacher_allowed"]=lambda identity, cur:False
        self.deny(403,list_files,"class-a","assignment-a","teacher")

    def test_safety_roster_cross_school_and_revoked_admin_are_denied_before_read(self):
        admin = self.ns["_school_admin"]
        cur = Cursor(self.db)
        self.assertEqual(admin(cur,"school-a","principal"),"principal")
        self.assertEqual(admin(cur,"school-a","backup"),"backup")
        self.deny(403,admin,cur,"school-a","other-principal")
        self.deny(403,admin,cur,"school-a","teacher")
        self.db.execute("UPDATE verifyd_safety_school_admin_delegations SET revoked_at='revoked'")
        self.deny(403,admin,cur,"school-a","backup")
        file=Mock(filename="roster.pdf",read=AsyncMock(return_value=b"%PDF fixture"), close=AsyncMock())
        for uid in ("other-principal","teacher","backup"):
            with self.assertRaises(HTTPException) as caught:
                asyncio.run(self.ns["parse_school_roster_document"]("school-a",file,uid))
            self.assertEqual(caught.exception.status_code,403)
        file.read.assert_not_called()
        self.db.execute("UPDATE verifyd_safety_training_signoffs SET revoked_at='revoked'")
        self.deny(403,admin,cur,"school-a","principal")

if __name__ == "__main__":
    unittest.main()
