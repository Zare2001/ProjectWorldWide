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
is involved. By default nothing is force-released: an overlapping predecessor is alive
and its leases are its own.

--release-silent-after S (or PWW_DARL_RELEASE_SILENT=S) is for the other case: the
predecessor is known to be DEAD -- a relaunch inside the same allocation after a crash
or a SIGKILL, which cannot release anything on its way out. Its leases would otherwise
run out their full TTL (2.5 macro-steps, about 17 minutes at 0.6B) with this site's
GPUs idle. With the option, once the coordinator has heard nothing from the cluster id
for S seconds as measured here (its `last_seen` not moving between polls, so no clock
has to agree), the leases are handed back and the wait ends. Do not set it on a chained
job whose predecessor may still be running.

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


def release(url, token, cluster, timeout=20.0, incarnation=""):
    payload = {"cluster": cluster, "count_attempt": False}
    if incarnation:
        payload["incarnation"] = incarnation
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url.rstrip("/") + "/release", data=body, method="POST",
                                 headers={"X-DARL-Token": token,
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


def release_incarnation(args, token):
    """Hand back the leases of one finished process, identified by its incarnation.

    The process itself releases on a clean exit and on SIGTERM -- when it gets the
    chance. Measured on LUMI it does not: a step-wide SIGTERM kills ranks 1-7 at once,
    the leader is stuck in a collective with dead peers, and the whole tree is gone in
    half a second without the handler ever running. The job script outlives all of
    that. The coordinator only honours the release if this incarnation is still the
    one registered under the cluster id, so a successor that has already taken the id
    over (a chained job) cannot have its leases released from under it.
    """
    try:
        with open(args.release_incarnation_file) as handle:
            incarnation = handle.read().strip()
    except (IOError, OSError):
        incarnation = ""
    if not incarnation:
        print("wait_darl_free: no incarnation recorded for {}; not releasing "
              "(its leases expire on their TTL)".format(args.cluster))
        return 0
    try:
        reply = release(args.url, token, args.cluster, timeout=10.0,
                        incarnation=incarnation)
        print("wait_darl_free: released {} block(s) of the finished {} process".format(
            reply.get("released", "?"), args.cluster))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print("wait_darl_free: could not release ({}); the leases expire on their "
              "TTL".format(exc))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--url", required=True, help="DARL coordinator, http://host:port")
    p.add_argument("--cluster", required=True, help="cluster id (site[-replica])")
    p.add_argument("--max-wait", type=float, default=2400.0)
    p.add_argument("--poll", type=float, default=30.0)
    p.add_argument("--release-silent-after", type=float,
                   default=float(os.environ.get("PWW_DARL_RELEASE_SILENT", "0") or 0),
                   help="release the id's leases once it has been silent this many "
                        "seconds (0 = never; at least 60). Only for a dead predecessor.")
    p.add_argument("--release-incarnation-file", default="",
                   help="do not wait: release the leases of the process that wrote this "
                        "file (its DARL incarnation id) and exit. For the job script, "
                        "after its training process has ended abnormally.")
    args = p.parse_args()
    if args.release_incarnation_file:
        return release_incarnation(args, os.environ.get("DARL_TOKEN", ""))
    silent_after = max(60.0, args.release_silent_after) if args.release_silent_after > 0 else 0.0
    if silent_after:
        args.poll = min(args.poll, 15.0)
    seen_value, seen_since = None, time.time()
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
        if silent_after and known and leases:
            value = (st.get("clusters", {}).get(args.cluster) or {}).get("last_seen")
            if value != seen_value:
                seen_value, seen_since = value, time.time()
            elif time.time() - seen_since >= silent_after:
                try:
                    reply = release(args.url, token, args.cluster)
                    print("wait_darl_free: {} silent for {:.0f}s; released {} block(s) of "
                          "its dead predecessor".format(
                              args.cluster, time.time() - seen_since,
                              reply.get("released", "?")))
                except (urllib.error.URLError, OSError, ValueError) as exc:
                    print("wait_darl_free: could not release ({}); waiting out the "
                          "TTL instead".format(exc))
                    silent_after = 0.0
                seen_value, seen_since = None, time.time()
                continue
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
