"""Ask the central node whether a standing lane should train, wait, or stop.

    python3 src/pww/lane_probe.py --url http://145.38.206.143:29514 [--use-proxy]

Run by scripts/titan/job_chain_link.sh at the start of every link of a STANDING
lane (PWW_CHAIN_STANDING=1), before it resubmits itself. Standard library only and
runnable as a plain file, so it works before env.sh, the venv or the container are
set up -- on a Frontier batch node with nothing but the system python3.

The token is read from $DARL_TOKEN (never from argv, which `ps` shows to everyone).

Prints one JSON line and exits with:

    0   ACTIVE   a run is being served; stdout carries its run_id. Train.
    10  IDLE     no run right now: the round server answered idle/finished, or the
                 central node is unreachable. Resubmit after a backoff, don't train.
    11  CLOSED   the federation is closed. Stop the chain: submit nothing further.
    12  REFUSED  the central node rejected this lane's token. Stop the chain too:
                 retrying a misconfigured lane only burns the allocation.

Who answers: the round server itself while a run is live (`GET /run` ->
active/finished), and `python -m pww.central.lanestatus` on the aggregator VM
between runs (idle/closed). Either way it is the central node announcing the state
of the federation; WHETHER a lane exists, its shape, and how long it may keep
trying are fixed by the person who submitted it (PWW_CHAIN_LINKS,
PWW_CHAIN_MAX_IDLE, the stop file).
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

ACTIVE, IDLE, CLOSED, REFUSED = 0, 10, 11, 12


def probe(url, token, *, use_proxy, timeout):
    """Return (exit code, response body). Python 3.6-compatible on purpose: it runs
    on the batch node's system python3 before any venv or container exists."""
    handlers = [] if use_proxy else [urllib.request.ProxyHandler({})]
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url.rstrip("/") + "/run",
                                 headers={"X-DARL-Token": token} if token else {})
    try:
        with opener.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return REFUSED, {"state": "refused", "error": f"HTTP {exc.code}"}
        # 404: a round server that predates /run is still a live run.
        if exc.code == 404:
            return ACTIVE, {"state": "active", "run_id": "", "note": "server has no /run"}
        return IDLE, {"state": "unreachable", "error": f"HTTP {exc.code}"}
    except Exception as exc:                                          # noqa: BLE001
        return IDLE, {"state": "unreachable", "error": f"{type(exc).__name__}: {exc}"}

    state = str(body.get("state", "")).lower()
    if state == "active":
        return ACTIVE, body
    if state == "closed":
        return CLOSED, body
    return IDLE, body                       # idle, finished, or anything unknown


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", required=True, help="http://<central>:<round port>")
    ap.add_argument("--use-proxy", action="store_true",
                    help="go through $http_proxy (Frontier/LUMI compute nodes)")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--retries", type=int, default=3,
                    help="retries on UNREACHABLE only, to ride out a blip")
    args = ap.parse_args(argv)

    token = os.environ.get("DARL_TOKEN", "")
    code, body = IDLE, {}
    for attempt in range(max(1, args.retries)):
        if attempt:
            time.sleep(5.0)
        code, body = probe(args.url, token, use_proxy=args.use_proxy, timeout=args.timeout)
        if body.get("state") != "unreachable":
            break
    print(json.dumps(body, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
