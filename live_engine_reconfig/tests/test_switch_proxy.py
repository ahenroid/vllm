# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

PROXY = Path(__file__).resolve().parents[1] / "switch_proxy.py"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(port: int, **env: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(PROXY), str(port), "A=http://127.0.0.1:1"],
        env={**os.environ, **env},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _status(port: int, path: str, auth: str | None = None) -> int:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
    if auth:
        req.add_header("Authorization", auth)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


@pytest.fixture
def proxy():
    procs = []

    def start(**env):
        port = _free_port()
        p = _start(port, **env)
        procs.append(p)
        assert p.stdout is not None
        line = p.stdout.readline()
        assert line.startswith("proxy up"), line
        return port, line

    yield start
    for p in procs:
        p.kill()
        p.wait()


def test_refuses_public_bind_without_token():
    p = _start(_free_port(), SWITCH_PROXY_HOST="0.0.0.0")
    out, _ = p.communicate(timeout=30)
    assert p.returncode != 0
    assert "SWITCH_PROXY_ADMIN_TOKEN" in out


def test_listens_on_loopback_by_default(proxy):
    port, line = proxy()
    assert line.split()[2] == "127.0.0.1"
    assert _status(port, "/admin/state") == 200


def test_admin_api_requires_token_when_set(proxy):
    port, _ = proxy(SWITCH_PROXY_ADMIN_TOKEN="s3cret")
    assert _status(port, "/admin/state") == 401
    assert _status(port, "/admin/state", "Bearer nope") == 401
    assert _status(port, "/admin/state", "Bearer s3cret") == 200


def test_proxied_requests_need_no_token(proxy):
    port, _ = proxy(SWITCH_PROXY_ADMIN_TOKEN="s3cret")
    # The backend is down, so the proxy answers 503 itself rather than 401.
    assert _status(port, "/v1/models") == 503
