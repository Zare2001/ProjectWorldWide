"""HTTP round protocol: the DiLoCo round as short requests a site polls for.

Why it is shaped this way
-------------------------
A site whose compute nodes have no route to the internet reaches us only through an
HTTP forward proxy. OLCF documents this for Frontier -- "by default, the compute nodes
are closed off from the internet ... you can go through the proxy server" -- and the
proxy is provisioned for what that sentence describes: short outbound fetches, the
shape of "download a checkpoint or pre-trained model".

The DARL coordinator (small request/response) and the blob store (discrete PUT and
GET, gigabytes at a time) already fit that shape. A round protocol that holds one
bidirectional stream open for the entire job does not: carried as a CONNECT tunnel the
stream is reaped mid-round, and a closed stream ends the run -- observed repeatedly on
2026-08-20, including once *after* a 1.07 GiB delta had already uploaded successfully.

So the round is driven here: `run_rounds` asks the strategy who trains, publishes each
cluster's instruction, and collects the replies that clusters POST back. Clients poll
(`/join`, `/poll`, `/result`), exactly the pattern DARL already proves works from
behind that proxy.

Weights are not carried here
----------------------------
This plane carries only round config and result metrics -- a few hundred bytes each
way. The weights move out of band through the blob store.
"""

from __future__ import annotations

import hmac
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .. import fedproto as proto
from ..logging_utils import get_logger

logger = get_logger("pww.central.httpround")

# How long a client's poll is held open before returning "wait". Long enough that an
# idle site is not hammering the endpoint, short enough that no proxy along the way
# considers the request stalled -- the failure mode this whole module exists to avoid.
POLL_HOLD_S = 20.0


class HttpClientProxy:
    """A live cluster as the strategy sees it. The strategy only ever reads `.cid`."""

    def __init__(self, cluster_id: str):
        self.cid = cluster_id

    def __repr__(self) -> str:
        return f"HttpClientProxy({self.cid!r})"


class HttpClientManager:
    """Who is live: `sample` and `num_available`, nothing else.

    Membership is whoever has polled inside `liveness_s`. That is deliberately the same
    rule DARL uses for a cluster being live, so a site that vanishes drops out of both
    at roughly the same time instead of the two disagreeing about who is in the round.
    """

    def __init__(self, liveness_s: float = 120.0,
                 hold_file: str | os.PathLike[str] | None = None):
        self._seen: dict[str, float] = {}
        self._lock = threading.Lock()
        self.liveness_s = liveness_s
        # Operator control: cluster ids listed in this file (one per line, # for
        # comments) are not given new rounds. They stay connected and are told to
        # wait, a round they are already in is finished and merged, and removing the
        # line brings them back at the next round. For taking a site out without
        # touching its job -- maintenance, a suspect site, or a membership test.
        self.hold_file = Path(hold_file) if hold_file else None
        self._held_logged: tuple[str, ...] = ()

    def touch(self, cluster_id: str) -> bool:
        """Record a sign of life; True when the cluster was not live before it."""
        now = time.monotonic()
        with self._lock:
            last = self._seen.get(cluster_id)
            self._seen[cluster_id] = now
        return last is None or now - last >= self.liveness_s

    def live(self) -> list[str]:
        now = time.monotonic()
        with self._lock:
            return sorted(c for c, t in self._seen.items() if now - t < self.liveness_s)

    def held(self) -> set[str]:
        if self.hold_file is None:
            return set()
        try:
            lines = self.hold_file.read_text().splitlines()
        except OSError:
            return set()
        return {line.split("#")[0].strip() for line in lines} - {""}

    def available(self) -> list[str]:
        """Live and not on hold: who a new round may be given to."""
        held = self.held()
        names = tuple(sorted(held))
        if names != self._held_logged:
            self._held_logged = names
            logger.info("on hold by %s, not given new rounds: %s",
                        self.hold_file.name if self.hold_file else "?",
                        list(names) or "nobody")
        return [c for c in self.live() if c not in held]

    def num_available(self) -> int:
        return len(self.available())

    def sample(self, num_clients: int, min_num_clients: int | None = None) -> list[HttpClientProxy]:
        chosen = self.available()[:num_clients]
        return [HttpClientProxy(c) for c in chosen]


class RoundState:
    """What each cluster is currently being asked to do, and what it has returned.

    One lock guards everything: the HTTP handler threads write results into it while
    the driver thread reads them, and the round boundary is exactly the moment both
    views have to agree.
    """

    def __init__(self, journal: str | os.PathLike[str] | None = None) -> None:
        # Where the training results of the open round are kept on disk, so a server
        # that is restarted mid-round does not lose them. See `_restore`.
        self.journal = Path(journal) if journal else None
        self.lock = threading.Condition()
        self.server_round = 0
        self.kind = ""                      # "fit" | "evaluate" | ""
        self.config: dict[str, Any] = {}
        self.configs: dict[str, dict[str, Any]] = {}
        self.expected: set[str] = set()
        self.results: dict[str, dict] = {}
        self.failures: dict[str, str] = {}
        self.opened_at = time.monotonic()
        self.opened_wall = time.time()
        self.arrived: dict[str, float] = {}
        # Set once the driver has run its last round. Without it a client polls a
        # finished server forever and the job burns its remaining walltime idle.
        self.finished = False
        # Who has actually collected that stop. The endpoint has to outlive the last
        # round long enough for every site to ask once more -- tearing it down the
        # instant rounds end gives each client a connection-refused, which it retries
        # and then raises, turning a clean finish into a failed job at every site.
        self.stopped: set[str] = set()

    def open(
        self,
        server_round: int,
        kind: str,
        config: dict,
        clusters: list[str],
        *,
        per_cluster_configs: dict[str, dict] | None = None,
    ) -> None:
        with self.lock:
            self.server_round = server_round
            self.kind = kind
            self.config = config
            self.configs = dict(per_cluster_configs) if per_cluster_configs else {}
            self.expected = set(clusters)
            self.results = {}
            self.failures = {}
            self.opened_at = time.monotonic()
            self.opened_wall = time.time()
            self.arrived = {}
            if kind == "fit":
                self._restore(server_round, config)
                # Written at once, so the journal names this round and when it
                # opened even if the server dies before any site reports.
                self._save()
            self.lock.notify_all()

    def _restore(self, server_round: int, config: dict) -> None:
        """Take back the results a previous server process had already received.

        A site reports once. If the server that took the report is killed before it
        merges, the result exists nowhere, the restarted server asks the site to train
        the round again, and the delta it had uploaded -- plus the data blocks it had
        marked pending for it -- is thrown away. With the journal the restarted server
        reopens the round with those results in hand and merges them: nothing is
        retrained, and every pending block belongs to a delta that is really merged.

        Only results for this same round and this same base model are taken; anything
        else in the file is from a round that is over.
        """
        if self.journal is None:
            return
        try:
            saved = json.loads(self.journal.read_text())
        except (OSError, ValueError):
            return
        if int(saved.get("round", -1)) != int(server_round):
            return
        # The round is the one the old process opened, so its clock is kept. Timed
        # from the reopening instead, the straggler limit misfired on a restart late
        # in a round: four sites reported within 24 s of the restart, the limit
        # became 1.5 x 24 + 90 s, and the fifth, two minutes from done after six
        # minutes of training, was closed out and its round thrown away.
        try:
            age = max(0.0, time.time() - float(saved["opened"]))
        except (KeyError, TypeError, ValueError):
            age = 0.0
        self.opened_at -= age
        self.opened_wall -= age
        # The sites the old process had asked are still training this round, and
        # their results are on the way. Reopened for whoever happened to be live in
        # the first seconds after a restart (or for a hold list edited since), the
        # round refused them: four sites lost a round's work that way.
        self.expected |= {str(c) for c in saved.get("expected") or ()}
        offsets = saved.get("arrived") or {}
        base = config.get(proto.ROUND)
        restored = []
        for cluster, payload in (saved.get("results") or {}).items():
            got = (payload.get("metrics") or {}).get(proto.BASE_ROUND)
            if base is None or got is None or int(got) != int(base):
                continue
            self.results[cluster] = payload
            self.expected.add(cluster)
            try:
                self.arrived[cluster] = self.opened_at + float(offsets[cluster])
            except (KeyError, TypeError, ValueError):
                self.arrived[cluster] = self.opened_at
            restored.append(cluster)
        if restored:
            logger.info(
                "round %d: restored the result(s) of %s received before the restart; "
                "they will be merged without retraining", server_round, sorted(restored))

    def journalled_members(self, server_round: int) -> list[str]:
        """The sites the journal says were asked to train `server_round`, if it is
        the round the journal is about."""
        if self.journal is None:
            return []
        try:
            saved = json.loads(self.journal.read_text())
        except (OSError, ValueError):
            return []
        if int(saved.get("round", -1)) != int(server_round):
            return []
        return [str(c) for c in saved.get("expected") or ()]

    def _save(self) -> None:
        if self.journal is None:
            return
        try:
            staging = self.journal.with_name(self.journal.name + ".tmp")
            staging.write_text(json.dumps(
                {"round": self.server_round, "opened": self.opened_wall,
                 "expected": sorted(self.expected),
                 "arrived": {c: round(t - self.opened_at, 3)
                             for c, t in self.arrived.items() if c in self.results},
                 "results": self.results}))
            os.replace(staging, self.journal)
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("could not journal the round's results (%s); a restart "
                           "mid-round would ask the sites to train it again", exc)

    def close(self) -> None:
        with self.lock:
            self.kind = ""
            self.configs = {}
            self.expected = set()
            self.lock.notify_all()

    def _take_early(self, cluster: str, server_round: int, payload: dict) -> bool:
        """A result for the journalled round that arrives before it is reopened.

        A restarted server waits for the sites to reconnect before it reopens the
        round that was in progress. A site that finishes in those seconds reports
        to a server with no round open; the report was refused, and the site was
        then handed the same round to train again (measured: 52M tokens and 28
        blocks of one site). It belongs to the round in the journal, so it is
        written there, and the reopening picks it up like any other restored result.
        """
        if (self.journal is None or self.kind or payload.get("status") != "ok"
                or payload.get("kind") not in (None, "fit")):
            return False
        try:
            saved = json.loads(self.journal.read_text())
            if int(saved.get("round", -1)) != int(server_round):
                return False
            if cluster not in (saved.get("expected") or [cluster]):
                return False
            saved.setdefault("results", {})[cluster] = payload
            staging = self.journal.with_name(self.journal.name + ".tmp")
            staging.write_text(json.dumps(saved))
            os.replace(staging, self.journal)
        except (OSError, TypeError, ValueError):
            return False
        logger.info("round %d: took %s's result before the round was reopened",
                    int(server_round), cluster)
        return True

    def submit(self, cluster: str, server_round: int, payload: dict) -> bool:
        with self.lock:
            if not self.kind and self._take_early(cluster, server_round, payload):
                return True
            if server_round != self.server_round or cluster not in self.expected:
                # A late result from a round that has already closed. Dropping it is
                # correct: the merge it belonged to is done, and applying it now would
                # mix a delta measured against a superseded global model.
                return False
            kind = payload.get("kind")
            if kind and kind != self.kind:
                # fit and evaluate share the same server_round integer; reject a late
                # fit reply arriving during evaluate (or vice versa).
                return False
            self.arrived[cluster] = time.monotonic()
            if payload.get("status") == "ok":
                self.results[cluster] = payload
                if self.kind == "fit":
                    self._save()
            else:
                self.failures[cluster] = str(payload.get("error", "client reported failure"))
            self.lock.notify_all()
            return True

    def sit_out(self, cluster: str, grace_s: float = 30.0) -> bool:
        """A cluster's process has just started: drop it from the round that is open.

        A site that restarts mid-round and is back inside the liveness window never
        looked dead, so it used to be handed the whole round again -- and every other
        site, done long before, waited at the barrier for it to train from the start
        (measured: about six minutes of four idle sites per restart). Its part of this
        round died with the old process; the round goes on without it and it gets the
        next one. Within `grace_s` of the round opening nothing is lost by letting it
        train, and a round it is the only member of is left alone.
        """
        with self.lock:
            if (self.kind != "fit" or cluster not in self.expected
                    or cluster in self.results or cluster in self.failures
                    or len(self.expected) < 2
                    or time.monotonic() - self.opened_at < grace_s):
                return False
            self.failures[cluster] = "restarted mid-round; joins the next round"
            self.lock.notify_all()
            return True

    def wait_for_all(self, deadline: float, still_live=None, *,
                     straggler_factor: float = 0.0, straggler_slack: float = 90.0,
                     transferring=None) -> None:
        """Wait for every expected cluster, the deadline, or the last one going silent.

        `still_live` is what stops a dead site costing a full round_timeout: clients
        heartbeat while they train, so a cluster that has stopped heartbeating is gone
        rather than busy, and there is nothing left to wait for.

        `straggler_factor` bounds the case liveness cannot see: a cluster that is
        heartbeating but will not report in useful time -- a hung process whose
        heartbeat thread lives on, or a site that was restarted mid-round, came back
        under the same id within the liveness window, and was handed the whole round
        again. Measured: four sites idle for 20 minutes behind one such site, with
        round_timeout (30 minutes) the only limit. Once at least half the cohort has
        reported, the rest get until `factor` times the round's duration so far for
        the slowest reporter, plus `slack` seconds; then the round closes without
        them, and their late result is refused like any other.

        `transferring(outstanding)` exempts from that a cluster whose weights are
        moving right now: a site on a slower link than the others, an hour into a
        64 GB upload that is still advancing, is not hung.
        """
        opened = self.opened_at
        with self.lock:
            while time.monotonic() < deadline:
                answered = set(self.results) | set(self.failures)
                if answered >= self.expected:
                    return
                outstanding = self.expected - answered
                if still_live is not None:
                    if outstanding and not (outstanding & set(still_live())):
                        return
                if straggler_factor > 0 and len(answered) * 2 >= len(self.expected):
                    slowest = max((self.arrived.get(c, opened) for c in answered),
                                  default=opened) - opened
                    limit = opened + straggler_factor * slowest + straggler_slack
                    if time.monotonic() >= limit and not (
                            transferring is not None and transferring(outstanding)):
                        for cluster in sorted(outstanding):
                            self.failures[cluster] = (
                                f"no result {time.monotonic() - opened:.0f}s into the "
                                f"round, while the other {len(answered)} cluster(s) "
                                f"had reported by {slowest:.0f}s; closing without it")
                        return
                self.lock.wait(timeout=1.0)


def _jsonable(config: dict) -> dict:
    """A config value may be bytes; JSON does not allow them. Nothing in `fedproto` sends bytes,
    so this is a guard rather than an encoder -- if it ever trips, the fix is to stop
    putting bytes in the round config, not to base64 it here and hide the growth."""
    out = {}
    for k, v in config.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        else:
            raise TypeError(
                f"round config key {k!r} is {type(v).__name__}, which the HTTP round "
                f"protocol does not carry. Weights belong in the blob store."
            )
    return out


def make_handler(token: str, manager: HttpClientManager, state: RoundState,
                 run_info: Any = None):
    """`run_info`, if given, is a no-argument callable returning the run's identity
    for `GET /run` (what a standing lane probes before training; see lane_probe.py)."""
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):        # noqa: A003 - silence per-request noise
            return

        def _send(self, code: int, body: dict) -> None:
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authorised(self) -> bool:
            if not token:
                return True
            return hmac.compare_digest(self.headers.get("X-DARL-Token", ""), token)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length", 0) or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):                          # noqa: N802 - BaseHTTPRequestHandler API
            if self.path.startswith("/health"):
                self._send(200, {"ok": True, "round": state.server_round})
                return
            if self.path.startswith("/run"):
                # Token-checked: it names the run, and a lane that is refused here
                # stops its chain instead of burning allocation on a server it
                # cannot join anyway.
                if not self._authorised():
                    self._send(401, {"error": "bad token"})
                    return
                info = dict(run_info() if run_info is not None else {})
                info["state"] = "finished" if state.finished else "active"
                info["round"] = state.server_round
                self._send(200, info)
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):                         # noqa: N802
            if not self._authorised():
                self._send(401, {"error": "bad token"})
                return
            try:
                payload = self._body()
            except Exception as exc:               # noqa: BLE001
                self._send(400, {"error": f"bad json: {exc}"})
                return
            cluster = str(payload.get("cluster", ""))
            if not cluster:
                self._send(400, {"error": "cluster is required"})
                return

            if self.path.startswith("/join"):
                # /join doubles as the heartbeat (every ~10 s), so only a cluster
                # that was not live is news.
                if manager.touch(cluster):
                    logger.info("cluster %r joined the HTTP round protocol (%d rank(s))",
                                cluster, int(payload.get("ranks", 0)))
                if payload.get("fresh") and state.sit_out(cluster):
                    logger.warning(
                        "cluster %r restarted in the middle of round %d; it sits this "
                        "round out and joins the next one", cluster, state.server_round)
                self._send(200, {"ok": True, "round": state.server_round})
                return

            if self.path.startswith("/poll"):
                # Heartbeat and instruction fetch are the same call on purpose: a site
                # that is polling is by definition still alive, so membership needs no
                # separate keepalive that could disagree with it.
                manager.touch(cluster)
                deadline = time.monotonic() + POLL_HOLD_S
                reply: dict[str, Any] | None = None
                with state.lock:
                    while True:
                        if state.finished:
                            state.stopped.add(cluster)
                            state.lock.notify_all()
                            reply = {"action": "stop"}
                            break
                        if state.kind and cluster in state.expected \
                                and cluster not in state.results \
                                and cluster not in state.failures:
                            cfg = state.configs.get(cluster, state.config)
                            reply = {
                                "action": state.kind,
                                "round": state.server_round,
                                "config": _jsonable(cfg),
                            }
                            break
                        if time.monotonic() >= deadline:
                            reply = {"action": "wait"}
                            break
                        state.lock.wait(timeout=1.0)
                self._send(200, reply)
                return

            if self.path.startswith("/result"):
                manager.touch(cluster)
                accepted = state.submit(cluster, int(payload.get("round", -1)), payload)
                self._send(200, {"ok": True, "accepted": accepted})
                return

            self._send(404, {"error": "not found"})

    return Handler


RESULTS_JOURNAL = "round-results.json"
HOLD_FILE = "hold-clusters"
"""In the state directory: cluster ids, one per line, that get no new rounds."""
EVAL_TIMEOUT_S = 600.0
"""The work of an evaluation. Moving the model to the site is allowed for on top."""

TRANSFER_FLOOR_RATE = 20.0 * 2**20
"""Bytes/s a site's link is assumed to manage until the blob store has measured one:
the rate below which the blob client itself calls a connection slow."""
TRANSFER_PROGRESS_S = 60.0
"""A transfer that moved bytes within this long is alive."""
TRANSFER_EXTEND_S = 30.0
"""How far a round's deadline moves each time it finds a live transfer."""


def _transfer_allowance(strategy, config: dict, *, upload: bool) -> float:
    """Seconds this round is given for moving its blobs, on top of its timeout.

    The timeouts were constants sized for a 1.2 GB model, where the transfer is a
    rounding error. At 32B the model alone is 64 GB -- 55 minutes at 20 MiB/s, twice
    over for a fit round that also uploads -- against a round timeout of 30. So the
    allowance is the bytes this round moves (the published global model down, and at
    most as much again up) over half the rate of the slowest upload the blob store
    has recently completed, or TRANSFER_FLOOR_RATE before it has seen one.
    PWW_TRANSFER_RATE (bytes/s) overrides the rate. Zero when the weights do not
    travel through a blob store this process can see.
    """
    blob_root = getattr(strategy, "blob_root", None)
    name = _model_blob(blob_root, config)
    if blob_root is None or not name:
        return 0.0
    try:
        size = (Path(blob_root) / name).stat().st_size
    except (OSError, ValueError):
        return 0.0
    from .blobstore import observed_upload_rate

    try:
        rate = float(os.environ.get("PWW_TRANSFER_RATE", "") or 0.0)
    except ValueError:
        rate = 0.0
    if rate <= 0:
        observed = observed_upload_rate(blob_root)
        rate = 0.5 * observed if observed else TRANSFER_FLOOR_RATE
    # Under 2 MiB/s a site cannot take part at this model size at all; do not let
    # one such measurement stretch every round to days.
    rate = max(rate, 2.0 * 2**20)
    return size * (2 if upload else 1) / rate


def _model_blob(blob_root, config: dict) -> str:
    """The model-sized blob a site of this round may have to download.

    The round's global model; or, while the model is held as a base and a log of
    sparse rounds and no full model of the round is published, the base, which
    a joining site and one told to start over download.
    """
    name = str(config.get(proto.GLOBAL_BLOB, "") or "")
    if blob_root is None or proto.SPARSE_ROUND not in config:
        return name
    try:
        if name and (Path(blob_root) / name).is_file():
            return name
        return proto.global_blob(str(config.get(proto.RUN_ID, "") or ""),
                                 int(config[proto.SPARSE_BASE]))
    except (KeyError, OSError, TypeError, ValueError):
        return name


def _transferring(strategy, config: dict, outstanding) -> bool:
    """Whether a blob of this round is moving for a cluster still to report.

    Read off the blob store's own files: the mark it refreshes while it serves the
    round's global model, and the journal of each outstanding cluster's upload.
    """
    blob_root = getattr(strategy, "blob_root", None)
    if blob_root is None:
        return False
    from .blobstore import seconds_since_read, seconds_since_upload_progress

    def recent(age: float | None) -> bool:
        return age is not None and age < TRANSFER_PROGRESS_S

    try:
        names = [str(config.get(key, "") or "")
                 for key in (proto.GLOBAL_BLOB, proto.GLOBAL_DELTA_BLOB)]
        names.append(_model_blob(blob_root, config))
        for name in names:
            if name and recent(seconds_since_read(blob_root, name)):
                return True
        run_id = str(config.get(proto.RUN_ID, "") or "")
        if not run_id:
            return False
        base_round = int(config.get(proto.ROUND, 0) or 0)
        names = [proto.delta_blob(run_id, base_round, c) for c in outstanding]
        names.append(proto.init_blob(run_id))
        return any(recent(seconds_since_upload_progress(blob_root, n)) for n in names)
    except (OSError, ValueError, TypeError):
        return False

REJOIN_GRACE_S = 45.0
"""How long a resumed server waits for the clusters of the last merge to reappear.

Clusters heartbeat every ~10 s and retry a dead server with up to 10 s between
attempts, so they come back spread over that long. Without the wait the first one back
was given a round alone -- a solo outer step and a full round of idle GPUs at every
other site -- after every restart."""


MERGE_FAILURE_PAUSE_S = 20.0
"""Wait after a failed merge, so a persistent cause (a full disk) does not spin."""


def _resync(strategy) -> None:
    """After a failed merge: finish or discard it on disk, then reload the counters."""
    state = getattr(strategy, "state", None)
    if state is None:
        return
    try:
        state._recover()
        state._load_meta()
        sparse = getattr(state, "sparse", None)
        if sparse is not None:
            # A sparse round is committed by its manifest; one that got that far
            # is finished here, one that did not leaves nothing.
            sparse.pause()
            sparse.recover()
    except Exception:                                      # noqa: BLE001
        logger.exception("could not put the global state back after a failed merge; "
                         "a restart of this server will")


def _await_returning(strategy, manager, grace_s: float | None = None,
                     also=None) -> None:
    expected = set(getattr(strategy, "returning_clusters", lambda: [])())
    # And the sites of the round that was open, which may not be those of the last
    # merge (a solo round followed by a full one).
    expected |= set(also or ())
    if not expected:
        return
    grace_s = REJOIN_GRACE_S if grace_s is None else grace_s
    deadline = time.monotonic() + grace_s
    logger.info("resumed: waiting up to %.0fs for %s to rejoin before the first round",
                grace_s, sorted(expected))
    while time.monotonic() < deadline:
        missing = expected - set(manager.live())
        if not missing:
            logger.info("all %d cluster(s) of the last merge are back", len(expected))
            return
        time.sleep(1.0)
    logger.warning("%s did not rejoin within %.0fs; continuing with %s",
                   sorted(expected - set(manager.live())), grace_s,
                   manager.live() or "nobody yet")


def run_rounds(strategy, manager: HttpClientManager, state: RoundState, *,
               num_rounds: int, round_timeout: float, min_clients: int,
               straggler_factor: float = 1.5) -> None:
    """The round loop: configure_fit -> collect -> aggregate_fit ->
    configure_evaluate -> collect -> aggregate_evaluate, once per round.
    """
    from .roundtypes import EvaluateRes, FitRes

    def _collect(kind: str, server_round: int, ins) -> tuple[list, list]:
        clusters = [proxy.cid for proxy, _ in ins]
        configs = {proxy.cid: one.config for proxy, one in ins}
        first = configs[clusters[0]]
        state.open(server_round, kind, first, clusters, per_cluster_configs=configs)
        with state.lock:
            # Includes the sites a previous process had asked (see RoundState._restore).
            clusters = sorted(state.expected)
        # An evaluation is seconds of work on one or a few sites with every other
        # site idle behind it, so it does not get the training round's timeout.
        # The timeout is for the work; the time to move the weights is added from
        # their size, and a transfer still advancing at the deadline extends it.
        allowance = _transfer_allowance(strategy, first, upload=kind == "fit")
        limit = (round_timeout if kind == "fit"
                 else min(round_timeout, EVAL_TIMEOUT_S)) + allowance

        def moving(outstanding) -> bool:
            return _transferring(strategy, first, outstanding)

        deadline = time.monotonic() + limit
        while True:
            state.wait_for_all(deadline, still_live=manager.live,
                               straggler_factor=straggler_factor,
                               straggler_slack=90.0 + allowance, transferring=moving)
            if time.monotonic() < deadline:
                break
            with state.lock:
                outstanding = state.expected - set(state.results) - set(state.failures)
            if not outstanding or not moving(outstanding):
                break
            deadline = time.monotonic() + TRANSFER_EXTEND_S
            limit += TRANSFER_EXTEND_S
        with state.lock:
            got, bad = dict(state.results), dict(state.failures)
            missing = [c for c in clusters if c not in got and c not in bad]
        state.close()
        live_now = set(manager.live())
        for c in missing:
            bad[c] = ("stopped heartbeating mid-round" if c not in live_now
                      else f"no result within {limit:.0f}s")
        if kind == "fit":
            results = [
                (HttpClientProxy(c),
                 FitRes(num_examples=int(p.get("num_examples", 0)),
                        metrics=p.get("metrics", {})))
                for c, p in got.items()
            ]
        else:
            results = [
                (HttpClientProxy(c),
                 EvaluateRes(loss=float(p.get("loss", 0.0)),
                             num_examples=int(p.get("num_examples", 0)),
                             metrics=p.get("metrics", {})))
                for c, p in got.items()
            ]
        failures = [RuntimeError(f"{c}: {why}") for c, why in bad.items()]
        return results, failures

    strategy.start()
    logger.info("HTTP round protocol ready: %d round(s), timeout %.0fs, min_clients %d",
                num_rounds, round_timeout, min_clients)

    # A resumed server continues the numbering where the durable state is, so the
    # log, the DARL tags and the evaluation cadence do not restart at 1.
    first_round = int(getattr(strategy, "merge_round", 0)) + 1
    _await_returning(strategy, manager, also=state.journalled_members(first_round))

    for server_round in range(first_round, max(first_round, num_rounds) + 1):
        while manager.num_available() < min_clients:
            time.sleep(2.0)

        if getattr(strategy, "target_tokens_reached", False):
            # Also covers a server resumed after the budget was already spent.
            logger.info("target_tokens reached before round %d; stopping HTTP round "
                        "protocol cleanly", server_round)
            break
        fit_ins = strategy.configure_fit(server_round, manager)
        if not fit_ins:
            continue
        logger.info("[ROUND %d] asking %s to train", server_round,
                    [p.cid for p, _ in fit_ins])
        results, failures = _collect("fit", server_round, fit_ins)
        try:
            strategy.aggregate_fit(server_round, results, failures)
        except Exception:                                  # noqa: BLE001
            # A merge that raises (a full disk, an I/O error, a bug) used to end
            # this thread, and with it the run: the endpoint kept answering, every
            # site polled "wait" for ever, and nothing said why. The merge is
            # atomic on disk, so the damage is one round: put the state back to
            # what the files say and go on to the next one.
            logger.exception(
                "Round %d: the merge failed; the round is lost and the run continues "
                "from merge round %s", server_round,
                getattr(strategy, "merge_round", "?"))
            _resync(strategy)
            time.sleep(MERGE_FAILURE_PAUSE_S)
            continue

        eval_ins = strategy.configure_evaluate(server_round, manager)
        if eval_ins:
            e_results, e_failures = _collect("evaluate", server_round, eval_ins)
            strategy.aggregate_evaluate(server_round, e_results, e_failures)

        if getattr(strategy, "all_exhausted", False) or getattr(strategy, "target_tokens_reached", False):
            reason = (
                "target_tokens reached"
                if getattr(strategy, "target_tokens_reached", False)
                else "all participating cluster(s) reported exhausted"
            )
            logger.info(
                "%s at round %d; stopping HTTP round protocol cleanly",
                reason, server_round,
            )
            break

    with state.lock:
        state.finished = True
        state.lock.notify_all()
    logger.info("HTTP round protocol finished after %d round(s)", server_round if num_rounds > 0 else 0)


def serve(strategy, *, host: str, port: int, token: str, num_rounds: int,
          round_timeout: float, min_clients: int,
          straggler_factor: float = 1.5) -> None:
    """Start the endpoint and drive the rounds. Blocks until the run ends."""
    directory = getattr(getattr(strategy, "state", None), "dir", None)
    manager = HttpClientManager(
        hold_file=Path(directory) / HOLD_FILE if directory else None)
    state = RoundState(journal=Path(directory) / RESULTS_JOURNAL if directory else None)
    def run_info() -> dict:
        gs = getattr(strategy, "state", None)
        instance = str(getattr(gs, "instance_id", "") or "") if gs is not None else ""
        run_id = str(getattr(strategy, "run_id", "") or "")
        return {
            # What a lane keys its checkpoint on: the blob namespace AND the identity
            # of the global state, so a fresh run under the same --run-id is new.
            "run_id": f"{run_id}:{instance}" if instance else run_id,
            "cum_tokens": int(getattr(strategy, "total_tokens", 0) or 0),
            "target_tokens": int(getattr(strategy, "target_tokens", 0) or 0),
        }

    class _Server(ThreadingHTTPServer):
        request_queue_size = 256      # the default of 5 drops SYNs when every site polls at once

    httpd = _Server((host, port), make_handler(token, manager, state, run_info))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    logger.info("HTTP round endpoint on http://%s:%d | token %s",
                host, port, "enforced" if token else "DISABLED")
    try:
        run_rounds(strategy, manager, state, num_rounds=num_rounds,
                   round_timeout=round_timeout, min_clients=min_clients,
                   straggler_factor=straggler_factor)
        # Bounded: a site that has already died must not hold the node open, but one
        # that is mid-round deserves the chance to be told the run is over.
        grace = time.monotonic() + 3 * POLL_HOLD_S
        with state.lock:
            while time.monotonic() < grace:
                outstanding = [c for c in manager.live() if c not in state.stopped]
                if not outstanding:
                    break
                state.lock.wait(timeout=1.0)
            else:
                outstanding = [c for c in manager.live() if c not in state.stopped]
        if outstanding:
            logger.warning("shutting down without %s collecting the stop signal; "
                           "they will see a connection error rather than a clean end",
                           outstanding)
    finally:
        httpd.shutdown()
