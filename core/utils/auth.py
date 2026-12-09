import secrets
from typing import Annotated

from fastapi import status, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from core.utils.constants import BEARER_TOKEN
from core.utils.exceptions import APIException

bearer_scheme = HTTPBearer(auto_error=False)

BEARER_CHALLENGE = {"WWW-Authenticate": "Bearer"}
INVALID_TOKEN_CHALLENGE = {"WWW-Authenticate": 'Bearer error="invalid_token"'}


def verify_bearer(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> str:
    if credentials is None:
        raise APIException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            message="Missing Auth Token",
            headers=BEARER_CHALLENGE,
        )

    if not BEARER_TOKEN:
        raise APIException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, message="Server auth not configured")

    if credentials.scheme.lower() != "bearer":
        raise APIException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            message="Invalid Bearer Token",
            headers=INVALID_TOKEN_CHALLENGE,
        )

    if not secrets.compare_digest(credentials.credentials, BEARER_TOKEN):
        raise APIException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            message="Invalid Bearer Token",
            headers=INVALID_TOKEN_CHALLENGE,
        )
    return credentials.credentials
