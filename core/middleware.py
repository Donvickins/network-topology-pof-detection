from http import HTTPStatus

import anyio
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from core.utils.schema import ErrorResponse


class RequestTimeoutMiddleware(BaseHTTPMiddleware):
    """Fails requests that run longer than timeout_s with a 504."""

    def __init__(self, app: ASGIApp, timeout_s: int):
        super().__init__(app)
        self.timeout_s = timeout_s

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        try:
            with anyio.fail_after(self.timeout_s):
                return await call_next(request)
        except TimeoutError:
            return JSONResponse(
                status_code=504,
                content=ErrorResponse(message='Request timed out').model_dump(),
            )


class ErrorEnvelopeMiddleware:
    """Replaces non-JSON error responses from inner middleware with ErrorResponse."""

    max_buffered_bytes = 64 * 1024

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] != 'http':
            await self.app(scope, receive, send)
            return

        rewrite = False
        status_code = 500
        response_headers: list[tuple[bytes, bytes]] = []
        body = bytearray()

        async def send_wrapper(message: Message) -> None:
            nonlocal rewrite, status_code, response_headers

            if message['type'] == 'http.response.start':
                status_code = int(message['status'])
                response_headers = list(message['headers'])
                content_type = ''
                for name, value in response_headers:
                    if name.lower() == b'content-type':
                        content_type = value.decode('latin-1')
                        break

                media_type = content_type.split(';', 1)[0].strip().lower()
                rewrite = status_code >= 400 and not media_type.endswith('json')
                if not rewrite:
                    await send(message)
                return

            if message['type'] != 'http.response.body' or not rewrite:
                if not rewrite:
                    await send(message)
                return

            chunk = message.get('body', b'')
            remaining = self.max_buffered_bytes - len(body)
            if remaining > 0:
                body.extend(chunk[:remaining])

            if message.get('more_body', False):
                return

            message_text = body.decode('utf-8', 'replace').strip()
            if not message_text:
                try:
                    message_text = HTTPStatus(status_code).phrase
                except ValueError:
                    message_text = 'Request failed'

            response = JSONResponse(
                status_code=status_code,
                content=ErrorResponse(message=message_text).model_dump(),
            )
            for name, value in response_headers:
                if name.lower() in (
                        b'content-type',
                        b'content-length',
                        b'content-encoding',
                        b'transfer-encoding',
                ):
                    continue
                response.headers.append(name.decode('latin-1'), value.decode('latin-1'))

            await response(scope, receive, send)

        await self.app(scope, receive, send_wrapper)
