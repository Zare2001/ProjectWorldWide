"""Client side of the HTTP round protocol: join, poll, do what the round says, report.

`run_http_client` drives a `titan.round_client.DiLoCoRoundClient`: it polls the central
node for an instruction, calls `fit` or `evaluate` with the round's config, and POSTs
the result back.

Every exchange is a short request that returns, never a stream held open for the whole
job. That matters at a site reachable only through an HTTP forward proxy, where a long
stream is reaped mid-round but discrete request/response has never once failed -- the
same reason the DARL client and the blob store work there already.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

from .logging_utils import get_logger

logger = get_logger("pww.http_round")


class HttpRoundClient:
    def __init__(self, url: str, cluster_id: str, *, token: str = "",
                 use_proxy: bool = False, retries: int = 6, backoff: float = 2.0,
                 budget: float = 900.0, max_backoff: float = 10.0):
        self.url = url.rstrip("/")
        self.cluster_id = cluster_id
        self.token = token
        self.retries = retries
        self.backoff = backoff
        # How long the calls the run depends on (join, poll, report) keep retrying a
        # network fault before giving up. A count of attempts is the wrong measure
        # behind a proxy that resets every held /poll at ~20s: six resets is two
        # minutes of an otherwise healthy link, and was enough to kill Frontier jobs
        # that were simply waiting for the next round to open.
        self.budget = budget
        self.max_backoff = max_backoff
        # Same rule as the DARL client: bypass the proxy unless the site says it needs
        # one. A site that needs it for DARL needs it here too -- both are plain HTTP
        # to the same host.
        handlers = [] if use_proxy else [urllib.request.ProxyHandler({})]
        self._opener = urllib.request.build_opener(*handlers)

    def _post(self, route: str, payload: dict, *, timeout: float = 60.0,
              budget: float | None = None) -> dict:
        """POST and return the JSON reply, retrying network faults.

        With `budget` (seconds) it retries until that much wall-clock time has passed,
        however many attempts that takes; without it, `self.retries` attempts. A 401
        is never retried: a wrong token does not become right by asking again.
        """
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["X-DARL-Token"] = self.token
        started = time.monotonic()
        last: Exception | None = None
        attempt = 0
        while True:
            attempt += 1
            request = urllib.request.Request(
                f"{self.url}{route}", data=body, headers=headers, method="POST"
            )
            try:
                with self._opener.open(request, timeout=timeout) as response:
                    reply = json.loads(response.read() or b"{}")
                if attempt > 1:
                    logger.info("%s recovered after %d attempt(s), %.0fs",
                                route, attempt, time.monotonic() - started)
                return reply
            except urllib.error.HTTPError as exc:
                if exc.code == 401:
                    raise RuntimeError(
                        "the round server rejected this token; pass the value the "
                        "central node was started with"
                    ) from exc
                last = exc
            except Exception as exc:                                   # noqa: BLE001
                # The failure this whole transport exists to survive: a dropped
                # connection is one retried request, not the end of the run.
                last = exc
            wait = min(self.backoff * attempt, self.max_backoff)
            elapsed = time.monotonic() - started
            if budget is None:
                if attempt >= self.retries:
                    raise RuntimeError(
                        f"{route} failed after {self.retries} attempts: {last}")
                logger.warning("%s failed (%s), retry %d/%d in %.1fs",
                               route, last, attempt, self.retries, wait)
            else:
                if elapsed + wait >= budget:
                    raise RuntimeError(
                        f"{route} failed for {elapsed:.0f}s ({attempt} attempts, "
                        f"budget {budget:.0f}s): {last}")
                logger.warning("%s failed (%s), retry %d in %.1fs (%.0fs of %.0fs budget)",
                               route, last, attempt, wait, elapsed, budget)
            time.sleep(wait)

    def join(self, ranks: int) -> dict:
        # "fresh" marks the one join a process makes when it starts; the heartbeat
        # posts to the same route without it. It tells the central node that whatever
        # this cluster was doing in the open round died with the previous process.
        return self._post("/join", {"cluster": self.cluster_id, "ranks": ranks,
                                    "fresh": True}, budget=self.budget)

    def _post_once(self, route: str, payload: dict, *, timeout: float) -> dict:
        """One POST, no retries. Raises on any failure."""
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["X-DARL-Token"] = self.token
        request = urllib.request.Request(
            f"{self.url}{route}", data=json.dumps(payload).encode(), headers=headers,
            method="POST",
        )
        with self._opener.open(request, timeout=timeout) as response:
            return json.loads(response.read() or b"{}")

    def start_heartbeat(self, ranks: int, every: float = 10.0, *,
                        timeout: float = 15.0, max_inflight: int = 3) -> None:
        """Keep saying "still here" while the inner phase runs.

        Without this the server cannot tell a site that is training -- legitimately
        silent for the whole of H steps, minutes at a time -- from one that has died.
        Its only alternative would be to wait out round_timeout for every dead site,
        which at 1800s is half an hour of every other site idling per round.

        Each beat is an independent single attempt with a short timeout, started on
        its own every `every` seconds, rather than one call that retries. Behind the
        OLCF proxy a retrying call blocked for up to 3.5 min (six attempts at a 30s
        timeout plus backoff) while the proxy was down, and the next beat could not
        start until it gave up -- so a proxy that came back for a few seconds was
        missed, and the server's liveness window ran out mid-round (Frontier, round
        662 on 14 Dec: ~230s without a heartbeat through, dropped while training
        normally). Firing on a fixed clock means any brief window in which the proxy
        works refreshes liveness. `max_inflight` bounds the threads a hung proxy can
        pile up.
        """
        payload = {"cluster": self.cluster_id, "ranks": ranks}
        lock = threading.Lock()
        state = {"inflight": 0, "last_ok": time.monotonic(), "next_warn": 60.0}

        def attempt() -> None:
            error: Exception | None = None
            try:
                self._post_once("/join", payload, timeout=timeout)
            except Exception as exc:                                 # noqa: BLE001
                # Never fatal: the round itself is what matters, and a missed
                # heartbeat costs at most one round of membership.
                error = exc
            with lock:
                state["inflight"] -= 1
                now = time.monotonic()
                silent = now - state["last_ok"]
                if error is None:
                    if state["next_warn"] > 60.0:
                        logger.info("heartbeat reached the round server again after "
                                    "%.0fs without one", silent)
                    state["last_ok"] = now
                    state["next_warn"] = 60.0
                elif silent >= state["next_warn"]:
                    # Once a minute while it lasts, not once per failed beat.
                    logger.warning("no heartbeat has reached the round server for %.0fs "
                                   "(%s); still trying every %.0fs", silent, error, every)
                    state["next_warn"] += 60.0

        def beat() -> None:
            while True:
                time.sleep(every)
                with lock:
                    if state["inflight"] >= max_inflight:
                        continue
                    state["inflight"] += 1
                threading.Thread(target=attempt, daemon=True).start()

        threading.Thread(target=beat, daemon=True).start()

    def poll(self) -> dict:
        # The timeout is longer than the server's 20s hold (POLL_HOLD_S), so a held
        # poll returns normally rather than timing out here -- but not by much: a
        # proxy that silently drops a held connection should cost one re-poll, not
        # two minutes. Re-polling is always safe: until this site reports, every poll
        # hands back the same open round, so an answer lost to a reset is just asked
        # for again.
        return self._post("/poll", {"cluster": self.cluster_id}, timeout=45.0,
                          budget=self.budget)

    def report(self, server_round: int, kind: str, payload: dict) -> bool:
        """Send a round's result. Returns whether the central node took it.

        False means the round had already closed (or this cluster was no longer in
        it): the result is dropped there, and whatever was uploaded for it will not
        be merged. The reply used to be thrown away, so a site could not know.
        """
        message = {"cluster": self.cluster_id, "round": server_round, "kind": kind}
        message.update(payload)
        # A whole round of training rides on this one call, so it gets the same
        # budget as poll. Resending is safe: the server keeps the latest result for
        # the open round and drops one for a round that has already closed.
        reply = self._post("/result", message, budget=self.budget)
        return bool((reply or {}).get("accepted", True))

    def run_identity(self) -> str:
        """`run_id` from `GET /run` (run id plus the global state's instance id), or
        '' if the server does not say. One attempt: it is an extra safeguard for the
        error-feedback residual, not something to hold a job's start for."""
        headers = {"X-DARL-Token": self.token} if self.token else {}
        request = urllib.request.Request(f"{self.url}/run", headers=headers, method="GET")
        try:
            with self._opener.open(request, timeout=15.0) as response:
                return str((json.loads(response.read() or b"{}") or {}).get("run_id", ""))
        except Exception:                                              # noqa: BLE001
            return ""


def _scalars(metrics: dict) -> dict:
    """Metrics as JSON carries them. Anything else is dropped rather than crashing a
    round: a metric is telemetry, and losing one is never worth losing the merge."""
    out = {}
    for k, v in (metrics or {}).items():
        if isinstance(v, bool) or isinstance(v, (int, float, str)):
            out[k] = v
        else:
            logger.debug("dropping non-scalar metric %r (%s)", k, type(v).__name__)
    return out


IDLE_KEEPALIVE_S = 600.0
"""How often an idle site's leader wakes its other ranks."""


def run_http_client(client, *, url: str, cluster_id: str, ranks: int,
                    token: str = "", use_proxy: bool = False) -> None:
    """Drive `client` from the central node's HTTP round endpoint until it says stop."""
    session = HttpRoundClient(url, cluster_id, token=token, use_proxy=use_proxy)
    session.join(ranks)
    session.start_heartbeat(ranks)
    logger.info("joined the HTTP round protocol at %s as %r", url, cluster_id)
    set_identity = getattr(client, "set_run_identity", None)
    if set_identity is not None:
        set_identity(session.run_identity())

    idle_since = time.monotonic()
    while True:
        reply = session.poll()
        action = str(reply.get("action", "wait"))
        if action == "wait":
            # A site with nothing to do still has ranks blocked waiting for its
            # leader. See the client's `keepalive`.
            if time.monotonic() - idle_since >= IDLE_KEEPALIVE_S:
                keepalive = getattr(client, "keepalive", None)
                if keepalive is not None:
                    keepalive()
                    logger.info("no round for %.0f min; woke the other ranks so their "
                                "wait does not time out", IDLE_KEEPALIVE_S / 60.0)
                idle_since = time.monotonic()
            continue
        idle_since = time.monotonic()
        if action == "stop":
            logger.info("the central node has finished its rounds; disconnecting")
            return

        server_round = int(reply.get("round", 0))
        config = reply.get("config", {}) or {}
        try:
            if action == "fit":
                num_examples, metrics = client.fit(config)
                accepted = session.report(server_round, "fit", {
                    "status": "ok",
                    "num_examples": int(num_examples),
                    "metrics": _scalars(metrics),
                })
                if not accepted:
                    logger.warning(
                        "round %d: the central node did not accept this result (the "
                        "round had closed); this phase's update is not merged",
                        server_round)
                    rejected = getattr(client, "result_not_accepted", None)
                    if rejected is not None:
                        rejected(server_round)
            elif action == "evaluate":
                loss, num_examples, metrics = client.evaluate(config)
                session.report(server_round, "evaluate", {
                    "status": "ok",
                    "loss": float(loss),
                    "num_examples": int(num_examples),
                    "metrics": _scalars(metrics),
                })
            else:
                logger.warning("unknown action %r from the round server", action)
            idle_since = time.monotonic()
        except Exception as exc:                                       # noqa: BLE001
            # Tell the server rather than going quiet: it can then close the round on
            # the spot instead of waiting out round_timeout for a result that is never
            # coming, which on a 1800s timeout is half an hour of every other site idle.
            logger.exception("round %d (%s) failed locally", server_round, action)
            session.report(server_round, action, {"status": "error", "error": str(exc)})
            raise
