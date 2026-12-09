import pytest
from fastapi import status
from fastapi.security import HTTPAuthorizationCredentials

from core.utils import auth
from core.utils.exceptions import APIException


@pytest.fixture(autouse=True)
def setup_auth(monkeypatch):
    monkeypatch.setattr(auth, name="BEARER_TOKEN", value="test_token")


def credentials(token: str, scheme: str = "Bearer") -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme=scheme, credentials=token)


@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER"])
def test_verify_bearer_returns_token(scheme):
    assert auth.verify_bearer(credentials("test_token", scheme)) == "test_token"


def test_verify_bearer_rejects_missing_credentials():
    with pytest.raises(APIException) as exc_info:
        auth.verify_bearer(None)

    assert exc_info.value.status_code == status.HTTP_401_UNAUTHORIZED
    assert exc_info.value.message == "Missing Auth Token"
    assert exc_info.value.headers == auth.BEARER_CHALLENGE


def test_verify_bearer_rejects_wrong_token():
    with pytest.raises(APIException) as exc_info:
        auth.verify_bearer(credentials("wrong_token"))

    assert exc_info.value.status_code == status.HTTP_401_UNAUTHORIZED
    assert exc_info.value.message == "Invalid Bearer Token"
    assert exc_info.value.headers == auth.INVALID_TOKEN_CHALLENGE


def test_verify_bearer_rejects_non_bearer_scheme():
    with pytest.raises(APIException) as exc_info:
        auth.verify_bearer(credentials("test_token", "Basic"))

    assert exc_info.value.status_code == status.HTTP_401_UNAUTHORIZED
    assert exc_info.value.message == "Invalid Bearer Token"
    assert exc_info.value.headers == auth.INVALID_TOKEN_CHALLENGE


@pytest.mark.parametrize("server_token", [None, ""])
def test_verify_bearer_rejects_missing_server_token(monkeypatch, server_token):
    monkeypatch.setattr(auth, name="BEARER_TOKEN", value=server_token)

    with pytest.raises(APIException) as exc_info:
        auth.verify_bearer(credentials("test_token"))

    assert exc_info.value.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert exc_info.value.message == "Server auth not configured"
    assert exc_info.value.headers is None
