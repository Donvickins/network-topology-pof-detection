import anyio
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.middleware.body_limit import RequestBodyLimitMiddleware
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from core.api import app
from core.middleware import ErrorEnvelopeMiddleware, RequestTimeoutMiddleware
from core.utils import auth


def _client() -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def _starlette_app(endpoint, *, body_limit: int | None = None) -> Starlette:
    test_app = Starlette(routes=[Route("/x", endpoint, methods=["GET", "POST"])])
    if body_limit is not None:
        test_app.add_middleware(RequestBodyLimitMiddleware, max_body_size=body_limit)
    test_app.add_middleware(ErrorEnvelopeMiddleware)
    return test_app


# --- OpenAPI -----------------------------------------------------------------


def test_openapi_documents_unified_errors():
    schema = app.openapi()
    responses = schema["paths"]["/pof"]["post"]["responses"]
    documented_codes = {"400", "401", "403", "413", "422", "429", "500", "503", "504"}

    assert documented_codes <= set(responses)
    for code in documented_codes:
        reference = responses[code]["content"]["application/json"]["schema"]["$ref"]
        assert reference == "#/components/schemas/ErrorResponse"

    schemas = schema["components"]["schemas"]
    assert "HTTPValidationError" not in schemas
    assert "ValidationError" not in schemas

    details = schemas["ErrorResponse"]["properties"]["details"]
    assert details["type"] == "array"
    assert details["items"]["$ref"] == "#/components/schemas/ErrorDetail"

    error_detail = schemas["ErrorDetail"]
    assert set(error_detail["required"]) == {"type", "loc", "msg"}


# --- Runtime error envelope --------------------------------------------------


def test_validation_error_uses_error_envelope(monkeypatch):
    monkeypatch.setattr(auth, name="BEARER_TOKEN", value="test-token")
    client = _client()

    response = client.post(
        "/pof",
        json={"order_id": "ORD-1", "image_base64": ""},
        headers={"Authorization": "Bearer test-token"},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["status"] == "error"
    assert body["message"] == "Validation error"
    assert body["details"]
    assert all(set(detail) == {"type", "loc", "msg"} for detail in body["details"])

    locations = [detail["loc"] for detail in body["details"]]
    assert ["body", "site_id"] in locations
    assert ["body", "image_base64"] in locations


def test_missing_token_uses_error_envelope(monkeypatch):
    monkeypatch.setattr(auth, name="BEARER_TOKEN", value="test-token")
    client = _client()

    response = client.post(
        "/pof",
        json={"site_id": "SITE1", "order_id": "ORD-1", "image_base64": ""},
    )

    assert response.status_code == 401
    assert response.json() == {
        "status": "error",
        "message": "Missing Auth Token",
        "details": [],
    }
    assert response.headers["www-authenticate"] == "Bearer"


def test_not_found_uses_error_envelope():
    client = _client()

    response = client.get("/missing")

    assert response.status_code == 404
    assert response.json() == {
        "status": "error",
        "message": "Not Found",
        "details": [],
    }


def test_method_not_allowed_uses_error_envelope():
    client = _client()

    response = client.get("/pof")

    assert response.status_code == 405
    assert response.json() == {
        "status": "error",
        "message": "Method Not Allowed",
        "details": [],
    }


# --- Middleware error responses ----------------------------------------------


def test_error_envelope_rewrites_plain_text_errors():
    async def endpoint(_):
        return PlainTextResponse(
            "Rate limit exceeded",
            status_code=429,
            headers={"Retry-After": "60"},
        )

    response = TestClient(_starlette_app(endpoint)).get("/x")

    assert response.status_code == 429
    assert response.json() == {
        "status": "error",
        "message": "Rate limit exceeded",
        "details": [],
    }
    assert response.headers["retry-after"] == "60"


def test_error_envelope_keeps_json_errors():
    async def endpoint(_):
        return JSONResponse({"detail": "already json"}, status_code=400)

    response = TestClient(_starlette_app(endpoint)).get("/x")

    assert response.status_code == 400
    assert response.json() == {"detail": "already json"}


def test_body_limit_uses_error_envelope():
    async def endpoint(_):
        return PlainTextResponse("ok")

    response = TestClient(_starlette_app(endpoint, body_limit=10)).post("/x", content=b"x" * 20)

    assert response.status_code == 413
    assert response.json() == {
        "status": "error",
        "message": "Content Too Large",
        "details": [],
    }


def test_timeout_uses_error_envelope():
    async def endpoint(_):
        await anyio.sleep(0.1)
        return PlainTextResponse("ok")

    test_app = Starlette(routes=[Route("/slow", endpoint)])
    test_app.add_middleware(RequestTimeoutMiddleware, timeout_s=0.01)

    response = TestClient(test_app, raise_server_exceptions=False).get("/slow")

    assert response.status_code == 504
    assert response.json() == {
        "status": "error",
        "message": "Request timed out",
        "details": [],
    }
