# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request checks of the dev-mode admin endpoint that need no engine."""

import asyncio
from types import SimpleNamespace

import pytest

from vllm.entrypoints.serve.dev.admin.api_router import AdmissionGate
from vllm.entrypoints.serve.dev.admin.coordinator import Coordinator

check = Coordinator._check_names


@pytest.mark.parametrize(
    "body",
    [
        {"forward": {"candidate": "noop"}},
        {"forward": {"name": "mine", "source": "def apply(m):\n    return None\n"}},
        {"code": {"name": "count_sampler", "target": "a:b", "source": ""}},
        {"scheduler": {"max_num_seqs": 8}},
    ],
)
def test_accepts_valid_names(body):
    assert check(body) is None


@pytest.mark.parametrize(
    "body",
    [
        {"forward": {"candidate": "../../etc/passwd"}},
        {"forward": {"name": "a.b", "source": "x = 1"}},
        {"code": {"name": "x/y", "target": "a:b", "source": ""}},
        {"code": {"name": 3, "target": "a:b", "source": ""}},
    ],
)
def test_refuses_names_that_are_not_identifiers(body):
    assert "identifier" in check(body)


def test_refuses_unknown_example_candidate():
    assert "no example candidate" in check({"forward": {"candidate": "nope"}})


def test_gate_requests_carry_the_put_api_key():
    sent = []

    class Response:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def json(self):
            return {}

    class Session:
        def post(self, url, json, headers, timeout):
            sent.append(headers)
            return Response()

    coord = Coordinator(SimpleNamespace(), 8000, "m")
    asyncio.run(coord._post(Session(), {}))
    coord.auth = "Bearer k"
    asyncio.run(coord._post(Session(), {}, rank=1))
    assert "Authorization" not in sent[0]
    assert sent[1]["Authorization"] == "Bearer k"
    assert sent[1]["x-admin-internal"] == coord.internal_token
    assert sent[1]["X-data-parallel-rank"] == "1"


def _run_gate(headers, stopped=True):
    """Send one /v1/completions request through the gate; return the status, or
    None when it reached the app."""
    coord = SimpleNamespace(stopped=stopped, internal_token="s3cret")
    reached = []

    async def app(scope, receive, send):
        reached.append(True)

    sent = []

    async def send(msg):
        sent.append(msg)

    scope = {
        "type": "http",
        "path": "/v1/completions",
        "headers": headers,
        "app": SimpleNamespace(state=SimpleNamespace(admin_coordinator=coord)),
    }
    asyncio.run(AdmissionGate(app)(scope, None, send))
    return None if reached else sent[0]["status"]


def test_gate_lets_its_own_requests_through():
    assert _run_gate([(b"x-admin-internal", b"s3cret")]) is None


@pytest.mark.parametrize(
    "headers", [[], [(b"x-admin-internal", b"1")], [(b"x-admin-internal", b"")]]
)
def test_gate_refuses_spoofed_header(headers):
    assert _run_gate(headers) == 503
