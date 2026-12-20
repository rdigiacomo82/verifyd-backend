import ast
from pathlib import Path
from unittest.mock import Mock
import pytest
import storage
import queue_helper

def test_private_storage_requires_separate_bucket_and_credentials(monkeypatch):
    monkeypatch.setenv("R2_DOCS_PRIVATE_BUCKET", storage.BUCKET)
    with pytest.raises(RuntimeError):
        storage.docs_storage_target("docs-example")
    monkeypatch.setenv("R2_DOCS_PRIVATE_BUCKET", "private-test")
    monkeypatch.delenv("R2_DOCS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("R2_DOCS_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        storage.docs_storage_target("docschild-example")

def test_private_storage_routes_raw_and_certified_keys(monkeypatch):
    monkeypatch.setattr(storage, "ACCOUNT_ID", "synthetic-account")
    monkeypatch.setenv("R2_DOCS_PRIVATE_BUCKET", "private-test")
    monkeypatch.setenv("R2_DOCS_ACCESS_KEY_ID", "synthetic-key")
    monkeypatch.setenv("R2_DOCS_SECRET_KEY", "synthetic-secret")
    client = Mock()
    monkeypatch.setattr(storage.boto3, "client", lambda *a, **kw: client)
    for key in ("uploads/docs-example.zip", "certified-documents/free/docschild-example.pdf"):
        assert storage.docs_storage_key_target(key) == (client, "private-test")
    storage.upload_certified_document("docschild-example", "synthetic.pdf")
    assert client.upload_file.call_args.args[1] == "private-test"

def test_private_upload_failure_does_not_fall_back(monkeypatch):
    def fail(*args):
        raise RuntimeError("synthetic failure")
    monkeypatch.setattr(storage, "upload_video", fail)
    with pytest.raises(RuntimeError):
        queue_helper._try_store_file_in_r2("docschild-example", "synthetic", "sample.pdf")

@pytest.mark.parametrize("name", ["get_download_url","get_document_download_url","get_audio_download_url","get_certified_file_package_download_url","get_trust_desk_download_url"])
def test_no_shareable_private_urls(name):
    with pytest.raises(RuntimeError):
        getattr(storage,name)("docschild-example")

def test_private_status_and_download_route_contract():
    source=Path("main.py").read_text()
    tree=ast.parse(source)
    funcs={n.name:ast.get_source_segment(source,n) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    assert 'docschild-' in funcs["job_status"]
    assert funcs["job_status"].index("require_access(job_id, authorization)") < funcs["job_status"].index("trust_desk_package_exists(job_id)")
    download=funcs["docs_bulk_download"]
    assert "get_job_result" not in download
    # Authorization must precede the actual guarded storage read. A direct
    # read here would bypass the exact-version malware containment policy.
    assert download.index("require_access(job_id, authorization)") < download.index("guarded_get_object(client, bucket,")
    assert "client.get_object" not in download
    assert "except HTTPException:\n        raise" in download
