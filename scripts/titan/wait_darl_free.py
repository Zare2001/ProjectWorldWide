#!/usr/bin/env python3
"""Block until the DARL coordinator no longer sees a live process under this cluster id.

    DARL_TOKEN=... python3 scripts/titan/wait_darl_free.py \
        --url http://145.38.206.143:29510 --cluster l40s [--max-wait 2400]

Why: a chained link (or a resubmitted job) re-registers under the SAME cluster id as
its predecessor. The coordinator refuses that while the predecessor still looks live
(it holds leases, or heartbeated within max(30 s, 10 x rtt)) -- correctly, because two
live processes on one id corrupt each other's leases. The client only retries that
refusal for ~30 s, so a successor that starts while the predecessor's leases are still
running out their TTL (a walltime kill that landed mid-collective), or while an
overlapping predecessor is still training (Frontier links begin before the previous
one ends), crashes and wastes the whole link.

This waits it out on the host, before any GPU process starts, so no NCCL/RCCL timeout
is involved. Nothing is force-released: an overlapping predecessor is alive and its
leases are its own.

Exit 0: free (or the cluster was never registered). Exit 1: still held after
--max-wait. Stdlib only, Python 3.6+ (Frontier's system python3). Honours http_proxy.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request


def status(url, token, timeout=20.0):
    req = urllib.request.Request(url.rstrip("/") + "/status",
                                 headers={"X-DARL-Token": token})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def held(st, cluster):
    """(blocks outstanding, liveness window in s) for this cluster id."""
    blocks = sum(int(l.get("end", 0)) - int(l.get("committed_end", 0))
                 for l in st.get("leases", []) if l.get("cluster") == cluster)
    leases = sum(1 for l in st.get("leases", []) if l.get("cluster") == cluster)
    rec = st.get("clusters", {}).get(cluster) or {}
    window = max(30.0, float(rec.get("rtt_s") or 0.0) * 10.0)
    return leases, blocks, window, bool(rec)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--url", required=True, help="DARL coordinator, http://host:port")
    p.add_argument("--cluster", required=True, help="cluster id (site[-replica])")
    p.add_argument("--max-wait", type=float, default=2400.0)
    p.add_argument("--poll", type=float, default=30.0)
    args = p.parse_args()
    token = os.environ.get("DARL_TOKEN", "")
    deadline = time.time() + args.max_wait
    last_report = 0.0

    while True:
        try:
            st = status(args.url, token)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            # Reachability is the job script's own pre-flight check; do not block on it.
            print("wait_darl_free: status unavailable ({}); not waiting".format(exc))
            return 0
        leases, blocks, window, known = held(st, args.cluster)
        if not known:
            print("wait_darl_free: {} not registered yet; free".format(args.cluster))
            return 0
        if leases == 0:
            # No leases left. The heartbeat window may still be open: sit it out once,
            # then confirm nothing re-appeared (an overlapping predecessor re-acquiring).
            time.sleep(window + 10.0)
            try:
                leases, blocks, window, _ = held(status(args.url, token), args.cluster)
            except (urllib.error.URLError, OSError, ValueError):
                leases = 0
            if leases == 0:
                print("wait_darl_free: {} is free".format(args.cluster))
                return 0
        now = time.time()
        if now >= deadline:
            print("wait_darl_free: {} still holds {} lease(s) / {} block(s) after {:.0f}s; "
                  "a second live job on this id?".format(args.cluster, leases, blocks,
                                                         args.max_wait))
            return 1
        if now - last_report >= 120.0:
            print("wait_darl_free: {} still holds {} lease(s) / {} block(s) "
                  "(predecessor ending or leases expiring); waiting".format(
                      args.cluster, leases, blocks))
            last_report = now
        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())
