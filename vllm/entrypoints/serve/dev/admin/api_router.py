# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental `GET`/`PUT /v1/admin/engine` (dev mode, VLLM_SERVER_DEV_MODE=1)."""

import hmac

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from vllm.entrypoints.serve.dev.admin.coordinator import Coordinator

router = APIRouter()


def _coord(request: Request) -> Coordinator:
    app = request.app
    if getattr(app.state, "admin_coordinator", None) is None:
        model = request.app.state.openai_serving_models.model_name()
        port = request.url.port or 8000
        app.state.admin_coordinator = Coordinator(app, port, model)
    return app.state.admin_coordinator


@router.get("/v1/admin/engine")
async def get_engine(request: Request):
    return JSONResponse(await _coord(request).get())


@router.put("/v1/admin/engine")
async def put_engine(request: Request):
    body = await request.json()
    coord = _coord(request)
    # The gate's own completions need the same API key as this request.
    coord.auth = request.headers.get("authorization")
    status, payload = await coord.put(body)
    return JSONResponse(payload, status_code=status)


class AdmissionGate:
    """ASGI middleware: while a change is in progress, hold new inference requests
    (or refuse them with 503 after an escalation). The coordinator's own gate
    requests carry its random token in `x-admin-internal`."""

    def __init__(self, app):
        self.app = app

    @staticmethod
    def _internal(scope, coord: Coordinator) -> bool:
        token = coord.internal_token.encode()
        return any(
            k == b"x-admin-internal" and hmac.compare_digest(v, token)
            for k, v in scope["headers"]
        )

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].startswith(
            ("/v1/completions", "/v1/chat/completions")
        ):
            coord = getattr(scope["app"].state, "admin_coordinator", None)
            if coord is not None and not self._internal(scope, coord):
                if coord.stopped:
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 503,
                            "headers": [(b"retry-after", b"5")],
                        }
                    )
                    await send(
                        {"type": "http.response.body", "body": b"engine restarting"}
                    )
                    return
                await coord.gate.wait()
        await self.app(scope, receive, send)


def attach_router(app: FastAPI):
    app.include_router(router)
    app.add_middleware(AdmissionGate)
