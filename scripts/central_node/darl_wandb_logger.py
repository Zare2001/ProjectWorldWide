#!/usr/bin/env python3
"""Mirror the DARL coordinator's lease table into Weights & Biases.

A read-only sidecar: it GETs /status from the coordinator on this machine once per
interval and logs the counts as a W&B run of its own. It never calls a route that
changes state, and neither the coordinator nor the aggregator knows it exists, so it
can be started and stopped at any point of a run.

    DARL_TOKEN=... WANDB_API_KEY=... python3 -P scripts/central_node/darl_wandb_logger.py \
        --project pww-diloco-20k-v2 --name darl-corpus-progress

Logged per poll:

    darl/committed, leased, pending, unassigned, quarantined   blocks, this pass
    darl/pass_percent        share of the current pass that is committed
    darl/passes_done         passes completed plus the fraction of the current one
    darl/run_percent         the same, as a share of all passes
    darl/tokens_committed    committed blocks across all passes, in tokens
    darl/active_leases, darl/blocks_per_s
    darl/<cluster>/granted, committed, lost, unmerged, stolen_by, stolen_from,
                   expiries, in_hand (granted - committed - lost - unmerged)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request


def fetch(url: str, token: str) -> dict:
    request = urllib.request.Request(f"{url}/status", headers={"X-DARL-Token": token})
    # No proxy: the coordinator is on this machine.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=10) as reply:
        return json.loads(reply.read())


def flatten(status: dict, block_size: int, seq_len: int) -> dict:
    blocks = int(status["num_blocks"])
    done = int(status.get("epochs_completed", 0))
    passes = int(status.get("max_epochs", 1)) or 1
    committed = int(status["committed"])
    # After the last pass the coordinator reports a complete table; do not count it twice.
    current = 0 if done >= passes else committed
    passes_done = done + (current / blocks if blocks else 0.0)
    row = {
        "darl/committed": committed,
        "darl/leased": int(status["leased"]),
        "darl/pending": int(status["pending"]),
        "darl/unassigned": int(status["unassigned"]),
        "darl/quarantined": int(status["quarantined"]),
        "darl/pass": int(status["epoch"]),
        "darl/pass_percent": 100.0 * float(status.get("progress", 0.0)),
        "darl/passes_done": passes_done,
        "darl/run_percent": 100.0 * passes_done / passes,
        "darl/tokens_committed": (done * blocks + current) * block_size * seq_len,
        "darl/active_leases": int(status.get("active_leases", 0)),
        "darl/blocks_per_s": float(status.get("blocks_per_s", 0.0)),
    }
    for name, c in (status.get("clusters") or {}).items():
        granted = int(c.get("blocks_granted", 0))
        merged = int(c.get("blocks_committed", 0))
        lost = int(c.get("blocks_lost", 0))
        unmerged = int(c.get("blocks_unmerged", 0))
        row.update({
            f"darl/{name}/granted": granted,
            f"darl/{name}/committed": merged,
            f"darl/{name}/lost": lost,
            f"darl/{name}/unmerged": unmerged,
            f"darl/{name}/stolen_by": int(c.get("blocks_stolen_by", 0)),
            f"darl/{name}/stolen_from": int(c.get("blocks_stolen_from", 0)),
            f"darl/{name}/expiries": int(c.get("expiries", 0)),
            f"darl/{name}/in_hand": granted - merged - lost - unmerged,
            f"darl/{name}/seconds_since_seen": max(0.0, time.time() - float(c.get("last_seen", 0))),
        })
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:29510")
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "pww-diloco"))
    parser.add_argument("--name", default="darl-corpus-progress")
    parser.add_argument("--interval", type=float, default=60.0, help="seconds between polls")
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--seq-len", type=int, default=2048)
    args = parser.parse_args()

    token = os.environ.get("DARL_TOKEN", "")
    first = fetch(args.url, token)          # fail before creating a W&B run, not after

    import wandb

    run = wandb.init(project=args.project, name=args.name, job_type="darl-monitor",
                     config={"url": args.url, "num_blocks": first["num_blocks"],
                             "max_epochs": first.get("max_epochs"),
                             "digest": first.get("digest"),
                             "block_size": args.block_size, "seq_len": args.seq_len})
    run.define_metric("darl/tokens_committed")
    run.define_metric("darl/*", step_metric="darl/tokens_committed")
    print(f"logging {args.url}/status to {run.url} every {args.interval:.0f}s", flush=True)

    status = first
    while True:
        try:
            run.log(flatten(status, args.block_size, args.seq_len))
        except Exception as exc:                                    # noqa: BLE001
            print(f"log failed: {exc}", file=sys.stderr, flush=True)
        time.sleep(args.interval)
        try:
            status = fetch(args.url, token)
        except Exception as exc:                                    # noqa: BLE001
            # The coordinator restarting is normal; keep the last row and try again.
            print(f"status unavailable: {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
