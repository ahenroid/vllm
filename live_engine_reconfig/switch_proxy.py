# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend-switching streaming proxy for overlapping warm restarts.

Forwards every request to the current backend, tracks in-flight requests per
backend, and exposes an admin API:

- GET /admin/state: current backend, in-flight and totals, event log.
- POST /admin/backends {"name", "url"}: register a backend.
- POST /admin/switch {"backend"}: new requests go to it at once; open streams
  stay where they are.
- POST /admin/wait_idle {"backend", "timeout"}: returns when that backend has
  no request in flight.

A connection failure before any response byte was sent is retried once on the
current backend and counted as `retried`.
Usage: switch_proxy.py PORT NAME=URL [NAME=URL ...] (first backend is current).

The proxy listens on `SWITCH_PROXY_HOST` (default 127.0.0.1). If
`SWITCH_PROXY_ADMIN_TOKEN` is set, the admin API requires
`Authorization: Bearer <token>`; it must be set to listen on any other address.
"""

import asyncio
import hmac
import ipaddress
import os
import sys
import time

import aiohttp
from aiohttp import web

HOP = {
    "connection",
    "keep-alive",
    "transfer-encoding",
    "content-length",
    "host",
    "upgrade",
}


class Proxy:
    def __init__(self, backends):
        self.backends = dict(backends)
        self.current = next(iter(self.backends))
        self.inflight = {n: 0 for n in self.backends}
        self.stats = {
            n: {"started": 0, "completed": 0, "failed": {}} for n in self.backends
        }
        self.retried = 0
        self.events = []
        self.sess = None

    def ev(self, kind, **kw):
        self.events.append({"t": time.time(), "kind": kind, **kw})

    def add(self, name, url):
        self.backends[name] = url
        self.inflight.setdefault(name, 0)
        self.stats.setdefault(name, {"started": 0, "completed": 0, "failed": {}})
        self.ev("add", name=name, url=url)

    def fail(self, name, why):
        d = self.stats[name]["failed"]
        d[why] = d.get(why, 0) + 1

    async def forward(self, req: web.Request):
        body = await req.read()
        hdrs = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
        tried = 0
        while True:
            name = self.current
            url = self.backends[name] + req.rel_url.raw_path_qs
            self.inflight[name] += 1
            self.stats[name]["started"] += 1
            sent_bytes = False
            resp = None
            try:
                async with self.sess.request(
                    req.method,
                    url,
                    data=body,
                    headers=hdrs,
                    timeout=aiohttp.ClientTimeout(total=None, sock_connect=5),
                ) as up:
                    resp = web.StreamResponse(
                        status=up.status,
                        headers={
                            k: v for k, v in up.headers.items() if k.lower() not in HOP
                        },
                    )
                    await resp.prepare(req)
                    sent_bytes = True
                    async for chunk in up.content.iter_any():
                        await resp.write(chunk)
                    await resp.write_eof()
                    if up.status == 200:
                        self.stats[name]["completed"] += 1
                    else:
                        self.fail(name, f"HTTP {up.status}")
                    return resp
            except (
                TimeoutError,
                aiohttp.ClientConnectionError,
                ConnectionResetError,
            ) as e:
                self.fail(
                    name,
                    type(e).__name__
                    + (":mid-stream" if sent_bytes else ":before-response"),
                )
                if not sent_bytes and tried < 1 and self.current != name:
                    tried += 1
                    self.retried += 1
                    continue
                if sent_bytes:
                    return resp
                return web.Response(
                    status=503,
                    text=f"backend {name} unavailable: {e!r}",
                    headers={"Retry-After": "1"},
                )
            finally:
                self.inflight[name] -= 1

    def state(self):
        return {
            "current": self.current,
            "inflight": self.inflight,
            "stats": self.stats,
            "retried": self.retried,
            "events": self.events,
        }


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


async def main():
    port = int(sys.argv[1])
    host = os.environ.get("SWITCH_PROXY_HOST", "127.0.0.1")
    token = os.environ.get("SWITCH_PROXY_ADMIN_TOKEN")
    if not token and not _is_loopback(host):
        sys.exit(f"set SWITCH_PROXY_ADMIN_TOKEN to listen on {host}")
    P = Proxy([(a.split("=", 1)[0], a.split("=", 1)[1]) for a in sys.argv[2:]])
    P.sess = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0))

    @web.middleware
    async def admin_auth(req: web.Request, handler):
        if token and req.path.startswith("/admin/"):
            got = req.headers.get("Authorization", "")
            if not hmac.compare_digest(got.encode(), f"Bearer {token}".encode()):
                return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(req)

    app = web.Application(client_max_size=64 * 2**20, middlewares=[admin_auth])

    async def state(_):
        return web.json_response(P.state())

    async def backends(req):
        d = await req.json()
        P.add(d["name"], d["url"])
        return web.json_response({"ok": True})

    async def switch(req):
        d = await req.json()
        old = P.current
        P.current = d["backend"]
        P.ev("switch", old=old, new=P.current, inflight_old=P.inflight.get(old))
        return web.json_response(
            {
                "ok": True,
                "old": old,
                "new": P.current,
                "inflight_old": P.inflight.get(old),
            }
        )

    async def wait_idle(req):
        d = await req.json()
        n, t0 = d["backend"], time.time()
        while P.inflight.get(n, 0) > 0 and time.time() - t0 < d.get("timeout", 600):
            await asyncio.sleep(0.2)
        P.ev("idle", backend=n, inflight=P.inflight.get(n), waited=time.time() - t0)
        return web.json_response(
            {"inflight": P.inflight.get(n), "waited": time.time() - t0}
        )

    app.router.add_get("/admin/state", state)
    app.router.add_post("/admin/backends", backends)
    app.router.add_post("/admin/switch", switch)
    app.router.add_post("/admin/wait_idle", wait_idle)
    app.router.add_route("*", "/{tail:.*}", P.forward)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, host, port, backlog=1024).start()
    print("proxy up", host, port, flush=True)
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
