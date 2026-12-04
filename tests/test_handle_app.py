"""Offline Handle app security contract. All accounts and codes are synthetic."""
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import APIRouter, HTTPException, Response

PATH = Path(__file__).resolve().parents[1] / "trust_voice_handle_app.py"


@pytest.fixture
def ctx(monkeypatch):
    person = {"id": "synthetic-one", "handle": "TestHandle", "handle_lower": "testhandle",
              "email_lower": "person@example.test", "email_verified": True, "status": "active"}
    cursor = Mock()
    cursor.fetchone.return_value = None
    db = Mock()
    db.__enter__ = Mock(return_value=db)
    db.__exit__ = Mock(return_value=False)
    db.cursor.return_value = cursor
    database = types.ModuleType("database")
    database.get_db = lambda: db
    registry = types.ModuleType("trust_voice_handle_registry_phase2")
    registry.enabled = Mock(return_value=True)
    registry.ensure_schema = Mock()
    registry._normalize_existing = lambda identity: (identity["id"], identity["handle_lower"])
    registry._seed_identity = Mock()
    identity = types.ModuleType("trust_voice_identity")
    identity._school_managed_handle_reserved = Mock(return_value=False)
    identity.ClaimIdentityRequest = lambda **kw: kw
    identity.claim_identity = Mock(return_value={"created": True, "identity": {"identity_id": person["id"]}})
    signaling = types.ModuleType("trust_voice_signaling")
    signaling._token_from_authorization = lambda auth: auth
    signaling._verify_token = Mock(return_value={"purpose": "trust_voice_session", "identity_id": person["id"]})
    signaling._identity_by_id = Mock(return_value=person)
    registration_router = types.ModuleType("trust_voice_handle_registration")
    registration_router.router = APIRouter()
    for module in [database, registry, identity, signaling, registration_router]:
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("VERIFYD_HANDLE_APP_ENABLED", "1")
    spec = importlib.util.spec_from_file_location("_handle_app_contract", PATH)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module, person, cursor, registry, identity, signaling


def registration(mod, **overrides):
    fields = dict(email="person@example.test", code="123456", handle="TestHandle",
                  display_name="Test person", adult_attestation=True, confirm_registration=True)
    fields.update(overrides)
    return mod.Registration(**fields)


def test_disabled_without_opt_in(ctx, monkeypatch):
    mod, _, _, registry, identity, _ = ctx
    monkeypatch.delenv("VERIFYD_HANDLE_APP_ENABLED")
    assert not mod.health()["enabled"]
    with pytest.raises(HTTPException) as exc:
        mod.register(registration(mod), Response())
    assert exc.value.status_code == 404
    identity.claim_identity.assert_not_called()
    registry._seed_identity.assert_not_called()


def test_requires_existing_registry_flag(ctx):
    mod, _, _, registry, _, _ = ctx
    registry.enabled.return_value = False
    assert not mod.health()["enabled"]


def test_registration_reuses_claim_and_no_token_or_roles(ctx):
    mod, person, _, registry, identity, _ = ctx
    response = Response()
    result = mod.register(registration(mod), response)
    identity.claim_identity.assert_called_once()
    assert identity.claim_identity.call_args.args[0]["handle"] == "TestHandle"
    registry._seed_identity.assert_called_once()
    assert result["record"]["qualified_handle"] == "@testhandle@vfvid.com"
    assert result["record"]["email"] == person["email_lower"]
    assert result["record"]["registration_expires_at"] is None
    assert not result["record"]["cross_service_permissions_granted"]
    assert result["record"]["retention"] == "while_account_active"
    assert not result["record"]["public_directory_added"]
    assert "token" not in result
    assert response.headers["Cache-Control"] == "no-store"


def test_existing_account_requires_sign_in(ctx):
    mod, _, _, registry, identity, _ = ctx
    identity.claim_identity.return_value = {"created": False}
    assert mod.register(registration(mod), Response()) == {"created": False, "sign_in_required": True}
    registry._seed_identity.assert_not_called()


def test_registration_requires_explicit_confirmation(ctx):
    mod, _, _, registry, identity, _ = ctx
    with pytest.raises(HTTPException) as exc:
        mod.register(registration(mod, adult_attestation=False), Response())
    assert exc.value.status_code == 422
    identity.claim_identity.assert_not_called()
    registry._seed_identity.assert_not_called()


def test_owner_requires_verified_ordinary_session(ctx):
    mod, person, _, registry, _, signaling = ctx
    signaling._verify_token.return_value = {"purpose": "safety_apple_review_v1", "identity_id": person["id"]}
    with pytest.raises(HTTPException) as exc:
        mod.owner(Response(), "Bearer synthetic")
    assert exc.value.status_code == 403
    registry._seed_identity.assert_not_called()


def test_owner_private_email_from_server_identity(ctx):
    mod, person, _, registry, _, _ = ctx
    response = Response()
    assert mod.owner(response, "Bearer synthetic")["record"]["email"] == person["email_lower"]
    assert response.headers["Cache-Control"] == "no-store"
    registry._seed_identity.assert_called_once()


def test_school_student_denied(ctx):
    mod, _, cursor, registry, _, _ = ctx
    cursor.fetchone.side_effect = [{"members": "verifyd_safety_training_members"}, {"one": 1}]
    with pytest.raises(HTTPException) as exc:
        mod.owner(Response(), "Bearer synthetic")
    assert exc.value.status_code == 403
    registry._seed_identity.assert_not_called()


def test_school_namespace_denied(ctx):
    mod, _, _, registry, identity, _ = ctx
    identity._school_managed_handle_reserved.return_value = True
    with pytest.raises(HTTPException) as exc:
        mod.owner(Response(), "Bearer synthetic")
    assert exc.value.status_code == 403
    registry._seed_identity.assert_not_called()


@pytest.mark.parametrize("email,verified", [("principal@vfvid.com", True), ("appreview@vfvid.com", True),
                                            ("slpdemo@vfvid.com", True), ("person@example.test", False)])
def test_review_and_unverified_accounts_denied(ctx, email, verified):
    mod, person, _, registry, _, _ = ctx
    person.update(email_lower=email, email_verified=verified)
    with pytest.raises(HTTPException) as exc:
        mod.owner(Response(), "Bearer synthetic")
    assert exc.value.status_code == 403
    registry._seed_identity.assert_not_called()
