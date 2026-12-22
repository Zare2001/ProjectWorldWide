"""Central aggregator: FedMom with elastic membership over queued HPC sites.

    python3 -m pww.central.server --config configs/central_aggregator_titan.yaml

Three small HTTP services make up the central node, and this is the one that owns the
round: it asks the live clusters to train (`httpround`), reads the delta each uploads
to `pww.central.blobstore`, and merges them one tensor at a time into the durable
global model (`globalstate`). It needs `--state-dir`, `--blob-root` and `--blob-url`.

Elastic membership is the default rather than an option: `--min-clients 1` means the
server starts, holds the run, and merges whatever is actually present. With durable
state it also survives its own restart, so "every site is queued" and "the aggregator
was rebooted" are both ordinary states.

Two round numbers, deliberately
-------------------------------
The round driver's `server_round` counts *attempts*; it advances even for a round in
which every cluster was killed at walltime and nothing changed. The **merge round**
counts successful merges, is what deltas are validated against, and is what survives
in the state directory. `--num-rounds` bounds the former, so set it generously -- the
run ends when DARL runs out of tokens, not when the attempts run out.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

from ..config import apply_config_file
from ..logging_utils import get_logger, setup_logging
from ..wandb_utils import STEP_METRIC, MonotonicStep, bind_axes
from ..tracker import TRACKERS, init_tracker, resolve_tracker
from .. import fedproto as proto

logger = get_logger("pww.central.server")

# Held-out loss spread across clusters that triggers a warning, in nats.
#
# Deliberately loose. Clusters evaluate the same global model, so on a decent held-out
# split they should agree to well under a tenth of a nat -- but a small
# validation.steps over a re-looped fixture makes the per-site samples genuinely
# different, and then a nat of spread is data, not a bug. 1.0 catches the case that
# preceded a real failure (2.05) without firing on that noise.
EVAL_SPREAD_WARN_NATS = 1.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PWW central aggregator server (FedMom)"
    )
    parser.add_argument("--config", type=str, default=None, help="YAML config file")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address to bind")
    parser.add_argument("--port", type=int, default=None, help="Port to listen on")
    parser.add_argument("--round-port", type=int, default=None, help="Alias for --port")
    # The old name of --round-port, kept because every shipped config uses the key.
    parser.add_argument("--flower-port", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--protocol", choices=("http",), default="http", help=argparse.SUPPRESS,
    )   # accepted so existing configs and launch scripts keep working; http is the only one
    parser.add_argument("--darl-port", type=int, default=29510, help="DARL coordinator port")
    parser.add_argument(
        "--darl-settle", action=argparse.BooleanOptionalAction, default=True,
        help="Commit a cluster's DARL blocks when its update is merged, instead of "
             "letting the cluster commit them before the upload. The clusters mark "
             "their blocks pending, and after every round this server tells the "
             "coordinator on --darl-port which clusters it merged; blocks of a cluster "
             "that was not merged return to the pool. Needs the coordinator on this "
             "machine. --no-darl-settle restores commits by the clusters.",
    )
    parser.add_argument(
        "--num-samples", type=int, default=1000000, help="DARL total sample count"
    )
    parser.add_argument("--block-size", type=int, default=10000, help="DARL block size")
    parser.add_argument(
        "--darl-state-dir", type=str, default="./runs/darl", help="DARL state directory"
    )
    parser.add_argument(
        "--num-rounds", type=int, default=50,
        help="Upper bound on rounds (attempts, not merges). Set generously.",
    )
    parser.add_argument(
        "--min-clients", type=int, default=1,
        help="Clusters required before a round starts. 1 = elastic: train with "
             "whoever is out of the Slurm queue. 2 forces both sites and will block "
             "while one is queued.",
    )
    parser.add_argument(
        "--server-learning-rate", type=float, default=1.0,
        help="Outer learning rate (eta), i.e. DiLoCo's OuterOpt lr. The DiLoCo paper "
             "uses 0.7 with momentum 0.9, which is what configs/central_aggregator_"
             "titan.yaml and src/pww/diloco.py both set; the default here stays 1.0 so "
             "that leaving momentum at 0.0 gives exact FedAvg.",
    )
    parser.add_argument(
        "--server-momentum", type=float, default=0.9,
        help="Outer momentum (beta). Together with eta this is Nesterov momentum on "
             "DiLoCo's outer gradient -- algebraically identical to "
             "torch.optim.SGD(momentum=beta, nesterov=True). 0.0 reduces the outer step "
             "to plain FedAvg averaging: correct for BatchNorm models, wrong for an LLM.",
    )
    parser.add_argument(
        "--round-timeout", type=float, default=1800.0,
        help="Seconds to wait for a round's results: the time for H inner steps. The "
             "time to move the weights is added to it from the size of the published "
             "model and the upload rate the blob store has measured, and a transfer "
             "still advancing at the deadline extends it (see httpround.py).",
    )
    parser.add_argument(
        "--straggler-factor", type=float, default=1.5,
        help="Once at least half of a round's clusters have reported, the rest get "
             "until this many times the slowest reporter's round duration, plus 90 s, "
             "before the round is merged without them. Bounds a cluster that is alive "
             "(heartbeating) but hung, or that restarted mid-round and is redoing the "
             "whole round while everyone else idles. 0 waits for --round-timeout.",
    )

    g = parser.add_argument_group("experiment tracking (wandb / trackio)")
    g.add_argument(
        "--tracker", type=str, default=None, choices=TRACKERS,
        help="Experiment tracker backend: wandb, trackio, both, or none "
             "(defaults to PWW_TRACKER env var, or wandb if --enable-wandb is passed).",
    )
    g.add_argument(
        "--enable-wandb", "--wandb", action="store_true", default=False,
        help="Enable Weights & Biases logging for the central aggregator",
    )
    g.add_argument(
        "--enable-trackio", "--trackio", action="store_true", default=False,
        help="Enable Hugging Face Trackio logging (local SQLite, HF Space, or self-hosted server)",
    )
    g.add_argument(
        "--trackio-space-id", type=str, default=None,
        help="Optional Hugging Face Space ID for Trackio sync (or TRACKIO_SPACE_ID env)",
    )
    g.add_argument(
        "--trackio-server-url", type=str, default=None,
        help="Optional self-hosted Trackio server URL (or TRACKIO_SERVER_URL env)",
    )
    g.add_argument(
        "--wandb-project", "--project", type=str, default=None,
        help="Tracker project name (defaults to TRACKIO_PROJECT/WANDB_PROJECT or 'pww-diloco')",
    )
    g.add_argument(
        "--wandb-entity", type=str, default=None,
        help="WandB team or entity name",
    )
    g.add_argument(
        "--wandb-run-name", "--run-name", type=str, default=None,
        help="Tracker run name (defaults to TRACKIO_RUN_NAME/WANDB_RUN_NAME or 'central-aggregator')",
    )

    g = parser.add_argument_group("transport")
    g.add_argument(
        "--transport", type=str, default=proto.TRANSPORT_BLOB, choices=proto.TRANSPORTS,
        help=argparse.SUPPRESS,    # accepted for existing configs; blob is the only one
    )
    g.add_argument(
        "--state-dir", type=str, default=None,
        help="Durable global model, momentum buffer and membership. Required; it is "
             "also what lets the server restart without losing the run.",
    )
    g.add_argument(
        "--blob-root", type=str, default=None,
        help="Blob store directory, as seen from this machine. Put it on the same "
             "filesystem as --state-dir so publishing a global model is a hard link.",
    )
    g.add_argument(
        "--blob-url", type=str, default="",
        help="Blob store base URL as the CLUSTERS see it, e.g. http://<vm>:29512",
    )
    g.add_argument(
        "--storage-dtype", type=str, default="float32", choices=["float32", "bfloat16"],
        help="Dtype for the durable global model and momentum buffer. float32 unless "
             "disk is the binding constraint -- momentum accumulates over hundreds of "
             "rounds.",
    )
    g.add_argument(
        "--global-wire-dtype", type=str, default="bfloat16",
        choices=["float32", "bfloat16", "int8_delta"],
        help="Wire format published to the blob store for clients to download. "
             "bfloat16 halves WAN downlink vs float32; int8_delta also publishes an "
             "int8-quantized round delta (~4x smaller than fp32) for clients holding "
             "the previous global weights, with automatic bfloat16 fallback for joiners.",
    )
    g.add_argument(
        "--run-id", type=str, default="pww",
        help="Names this run's blobs so two runs can share a blob store",
    )
    g.add_argument(
        "--keep-rounds", type=int, default=1,
        help="Recent global blobs to retain, so a cluster mid-download when the round "
             "advances can still finish it",
    )

    g = parser.add_argument_group("outer step")
    g.add_argument(
        "--no-solo-full-step", dest="solo_full_step", action="store_false",
        help="Keep applying server-learning-rate on rounds with a single contributor. "
             "The default applies eta=1 there, because with nothing to average eta<1 only "
             "discards local progress; disable it if you would rather bound how far one "
             "cluster can move the global model",
    )
    parser.set_defaults(solo_full_step=True)
    g.add_argument(
        "--solo-momentum", type=float, default=0.0,
        help="Outer momentum (beta) on solo rounds when solo-full-step is active. "
             "0.0 (default) adopts the solo cluster's trained weights directly without "
             "Nesterov overshoot (avoids 1.9x round-1 overshoot and 10x gain on top of "
             "inner AdamW momentum). Set to e.g. 0.9 to restore legacy solo Nesterov.",
    )
    g.add_argument(
        "--outer-anneal-tokens", type=float, default=0.0,
        help="Anneal the outer step linearly in tokens from (--server-learning-rate, "
             "--server-momentum) to plain averaging (1.0, 0.0) over this many tokens, "
             "and keep the outer weight decay in proportion to the step. 0 = fixed "
             "step. The momentum helps early and costs loss later; see "
             "FedMom.annealed_outer_step.",
    )
    g.add_argument(
        "--outer-anneal-start-tokens", type=float, default=0.0,
        help="With --outer-anneal-tokens: hold the configured outer step up to this "
             "many tokens and anneal over the --outer-anneal-tokens after it. Set it "
             "to the start of the learning-rate cooldown to anneal during the "
             "cooldown only. 0 (default) anneals from the first token.",
    )
    g.add_argument(
        "--sparse-backlog", choices=("off", "pooled", "site"), default="off",
        help="Sparse uploads under outer momentum. A sparse upload is this round's "
             "delta plus what earlier rounds left unsent; fed to the momentum, the "
             "second part is delayed twice and the loss with sparse uploads falls "
             "well behind dense ones. 'pooled' gives that part a plain step of the "
             "momentum's whole gain eta/(1-beta) instead, split by the norms the "
             "sites report, one ratio per round; 'site' uses each site's own ratio. "
             "Such a round is merged densely. 'off' (default) changes nothing.",
    )
    g.add_argument(
        "--sparse-backlog-cap", type=float, default=0.02,
        help="With --sparse-backlog: the plain step on a tensor is at most this "
             "fraction of the tensor's norm; the backlog that does not fit goes to "
             "the momentum with the rest of the upload. 0 removes the bound, which "
             "on the 0.6B model made a step of 15-29%% of the weight norm every "
             "round and damaged the merged model.",
    )
    g.add_argument(
        "--sparse-ef-decay", type=float, default=1.0,
        help="Sparse uploads under outer momentum: announce to the sites, per round, "
             "the factor on their unsent remainder. This value at the configured "
             "--server-momentum, 1 on rounds merged without momentum (warm-up, the "
             "end of an anneal), linear in between. 1.0 (default) announces nothing "
             "and the sites use their own flower.ef_beta.",
    )
    g.add_argument(
        "--momentum-warmup-rounds", type=int, default=0,
        help="Run the first N merges with outer beta=0 (plain FedAvg while populating "
             "the momentum buffer), avoiding Nesterov extrapolation across basins from "
             "random initialization. 0 disables.",
    )
    g.add_argument(
        "--sparse-rounds", action="store_true",
        help="Record a round of plain averaging (eta=1, no momentum, no outer weight "
             "decay) whose uploads are all sparse as a sparse round: nothing is "
             "rewritten on the central node and the sites receive the other sites' "
             "uploads instead of a model or an int8 delta. Sites then hold the "
             "model in float32. Other rounds are merged and sent as before.",
    )
    g.add_argument(
        "--replicated-outer-step", action="store_true",
        help="With --sparse-rounds: also record a round that has a step size, outer "
             "momentum or outer weight decay as a sparse round, when every cluster "
             "in it keeps the outer step's state (flower.sparse_device_outer) and "
             "reproduces the step itself. The sites then need no dense download "
             "under momentum. Other rounds are merged and sent as before.",
    )
    g.add_argument(
        "--sparse-compact-every", type=int, default=8,
        help="Fold the log of sparse rounds into a new base model after this many "
             "rounds, in the background. 0: only when the size bound is reached or "
             "a full model is needed.",
    )
    g.add_argument(
        "--sparse-compact-gib", type=float, default=0.0,
        help="Also fold the log when its uploads exceed this many GiB. 0: no bound.",
    )
    g.add_argument(
        "--sparse-keep-rounds", type=int, default=8,
        help="Sparse rounds kept in the blob store after the base has moved past "
             "them, for sites that are a few rounds behind.",
    )
    g.add_argument(
        "--sparse-k-schedule", type=str, default="",
        help="Entries per block for sparse uploads by cumulative tokens, e.g. "
             "'0:64,250000000:32,500000000:16,750000000:8'. Announced to the sites "
             "every round, so all switch at the same merge. Empty: each site uses "
             "its own flower.sparse_k.",
    )
    g.add_argument(
        "--sparse-after-tokens", type=int, default=0,
        help="Dense warm-up: sites configured for sparse uploads send int8 deltas "
             "until this many cumulative tokens, sparse ones afterwards (starting "
             "with an empty remainder). 0: off.",
    )
    g.add_argument(
        "--max-outer-rel", type=float, default=0.0,
        help="Per-tensor relative outer pseudo-gradient clip: rescale any tensor whose "
             "averaged delta exceeds max_outer_rel * ||w|| before applying FedMom. "
             "0.0 disables (recommended 0.5 for LLM pre-training stability).",
    )
    g.add_argument(
        "--outer-weight-decay", type=float, default=0.0,
        help="Decoupled outer weight decay coefficient (lambda). Applied once per outer "
             "round as (1 - lambda * H * lr) to >=2D tensors on both (v_next, w_next) "
             "after Nesterov so outer momentum never compounds inner AdamW weight decay "
             "by eta/(1-beta) (7x-10x) and 1D RMSNorm weights are never decayed. Pair "
             "with optimizer.weight_decay=0.0 on the clients. 0.0 disables.",
    )
    g.add_argument(
        "--dynamic-balance", action=argparse.BooleanOptionalAction, default=False,
        help="Dynamically assign per-cluster gradient_accumulation_steps every round "
             "based on live measured step times (seeded from --throughput-registry) so "
             "heterogeneous sites finish inner phases together and adapt automatically "
             "when sites join or leave mid-run.",
    )
    g.add_argument(
        "--balance-max", type=int, default=8,
        help="Upper bound on per-site gradient accumulation assigned by --dynamic-balance.",
    )
    g.add_argument(
        "--min-site-batch", type=int, default=0,
        help="Minimum per-site sequences/step floor (e.g. 64 = 131K tok/step at seq_len=2048). "
             "Raises small sites' grad_accum (up to --balance-max) even when running solo, "
             "and composes with --dynamic-balance when multiple sites are live. 0 disables.",
    )
    g.add_argument(
        "--throughput-registry", type=str, default=None,
        help="Optional path to site_throughput.env used as cold-start step-time and batch "
             "priors for --dynamic-balance / --min-site-batch (defaults to "
             "configs/site_throughput.env when present).",
    )
    g.add_argument(
        "--target-tokens", type=int, default=0,
        help="Enable token-triggered WSD linear cooldown over this total global token budget "
             "(0 disables and uses each site's step-based schedule). Holds LR at 1.0x peak "
             "throughout the stable plateau regardless of training.steps, decays linearly over "
             "the last --wsd-decay-fraction of tokens to --wsd-min-lr-factor, and stops cleanly "
             "once cum_tokens >= target_tokens. Sites still stop at their own "
             "training.steps, so set that ABOVE what the token budget needs or the run "
             "ends (all sites exhausted) before the cooldown completes.",
    )
    g.add_argument(
        "--wsd-decay-fraction", type=float, default=0.2,
        help="Fraction of --target-tokens spent in linear WSD cooldown (default: 0.2 = last 20%%).",
    )
    g.add_argument(
        "--wsd-min-lr-factor", type=float, default=0.01,
        help="Final LR multiplier at cum_tokens == --target-tokens (default: 0.01).",
    )

    g = parser.add_argument_group("QSR + Jensen dispersion control")
    g.add_argument(
        "--qsr-h0", type=int, default=0,
        help="Enable the Quadratic Synchronization Rule (arXiv:2310.14423) with this "
             "H at eta_max -- normally the clusters' darl.inner_steps (100). The server "
             "then sets every round's inner steps to h0*(eta_max/eta)^2, growing H as "
             "the sites' LR decays, and asks each cluster to score its own phase "
             "endpoint for the Jensen gauge. 0 (default) = fixed H, exactly the old "
             "behaviour, and nothing new goes over the wire.",
    )
    g.add_argument(
        "--qsr-max", type=int, default=500,
        help="Cap on the per-round H. eta^-2 reaches four figures at the end of a "
             "cosine decay, where one round would swallow a quarter of the step budget "
             "and hand FedMom a pseudo-gradient that grows like 1/eta.",
    )
    g.add_argument(
        "--qsr-warmup-steps", type=int, default=0,
        help="Hold H at h0 until the run's global step passes this -- set it to the "
             "clusters' lr_scheduler.warmup_steps. QSR's K~eta^-2 is a decay-phase "
             "rule; during warmup it would produce a huge H exactly when the un-warmed "
             "model least tolerates long phases.",
    )
    g.add_argument(
        "--qsr-lr-max", type=float, default=0.0,
        help="Pin eta_max instead of learning it from the largest LR the clusters "
             "report. Only needed if the server joins mid-decay with no checkpoint.",
    )
    g.add_argument(
        "--jensen-lo", type=float, default=0.015,
        help="Target band for the Jensen gauge J = L(merged) - mean L(endpoints): "
             "keep J in [-jensen-hi, -jensen-lo] nats. J above -lo means the replicas' "
             "dispersion is under-used and H is nudged up 15%%; J >= 0 means they left "
             "a common basin and H is cut 30%%.",
    )
    g.add_argument(
        "--jensen-hi", type=float, default=0.06,
        help="Lower edge of the band; J below -hi means the endpoints are approaching "
             "the basin boundary and H is trimmed 15%%. Rough sizing: 0.5-2%% of the "
             "current held-out loss.",
    )
    g.add_argument(
        "--jensen-warmup-rounds", type=int, default=5,
        help="Measure and log the gauge but do NOT move H for this many two-site "
             "rounds. The rounds right after a site joins do not satisfy the gauge's "
             "premise -- the replicas are not yet in one linearly connected basin and "
             "a newcomer's optimiser moments are cold -- so they read as fracture and "
             "spend the controller's whole downward range on a transient. Observed on "
             "the first DCLT run: +0.4048 then +0.1286, multiplier floored, and the "
             "next ordinary round read -0.0571.",
    )
    g.add_argument(
        "--eval-every-tokens", type=int, default=0,
        help="Score the merged global model on the validation set at the first merge "
             "past each multiple of this many global tokens (e.g. 33554432 ~= every 50 "
             "centralized steps at gb=32, seq 2048 x 10), and always after the final "
             "merge. Token-based so arms with different H report at comparable token "
             "positions. 0 (and --eval-every-rounds 0) = every merge. Ignored under "
             "QSR/Jensen (--qsr-h0 > 0), whose gauge needs every round scored.",
    )
    g.add_argument(
        "--eval-every-rounds", type=int, default=0,
        help="Also score the global model every Nth merge. Combines with "
             "--eval-every-tokens (either triggers). 0 disables.",
    )
    g.add_argument(
        "--eval-all-sites", action="store_true",
        help="Under an eval schedule, evaluate on every live site instead of only the "
             "fastest one (they hold the same model and score the same windows).",
    )
    g = parser.add_argument_group("global model")
    g.add_argument(
        "--fresh-model", action="store_true",
        help="Ignore the durable global model and re-seed from the first cluster to "
             "connect. The counterpart of DARL_FRESH: needed when the architecture "
             "changes, since the stored tensor shapes must match the model the sites build",
    )
    # Options of the removed in-message weight transport. Still accepted, and ignored,
    # so a config or launch script that names them keeps working.
    for _name, _type in (("--pure-eval-every", int), ("--checkpoint-dir", str),
                         ("--keep-ephemeral", int), ("--persist-every", int),
                         ("--keep-persistent", int)):
        parser.add_argument(_name, type=_type, default=None, help=argparse.SUPPRESS)
    return parser


def build_metric_aggregators(
    enable_wandb: bool = False,
    enable_trackio: bool = False,
    tracker: str | None = None,
    trackio_space_id: str | None = None,
    trackio_server_url: str | None = None,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    wandb_run_name: str | None = None,
    config_dict: dict | None = None,
    control: dict | None = None,
    wandb_id_file: str | None = None,
    resume_from: dict | None = None,
):
    """The two metric aggregation callbacks, as a pair.

    `control` is the dict the strategy shares its QSR/Jensen numbers through
    (strategy writes, these closures read for wandb) -- the strategy is the single
    computer of everything in it, so the charts cannot disagree with the controller.
    """
    control = control if control is not None else {}
    state = {
        "total_tokens": 0,
        "site_tokens": {},
        "merge_round": 0,
        # Optimiser steps the *run* has taken, accumulated the same way
        # `strategy.PWWFedMom` accumulates its own authoritative counter: by the largest
        # number of steps any contributing cluster took this round.
        #
        # It used to be reconstructed instead, as `merge_round * steps_this_round` for
        # training and `merge_round * 100` for evaluation. Both are right only while
        # every round takes exactly the same number of steps and that number is 100 --
        # so the last round of a run, any round a site ended early on an exhausted
        # dataloader, and any run with a different `darl.inner_steps` put the
        # aggregator's points at a step the run was never at, on charts whose whole
        # purpose is to sit alongside the sites' own. The two formulas also disagreed
        # with each other, so `train/loss` and `eval/loss` for one round could land on
        # different x values.
        "global_step": 0,
    }
    # A resumed server continues these from the durable state. Starting at zero put
    # every point after a restart back at the origin of `train/cum_tokens` -- the
    # default x-axis -- and reported "N total tokens" as if the run had just begun.
    for key, value in (resume_from or {}).items():
        if key in state and value:
            state[key] = dict(value) if isinstance(value, dict) else int(value)

    wandb_run = None
    wandb_step = MonotonicStep()
    backend = resolve_tracker(
        tracker, enable_wandb=enable_wandb, enable_trackio=enable_trackio,
    )
    if backend != "none":
        wandb_run = init_tracker(
            backend=backend,
            project=wandb_project,
            entity=wandb_entity,
            name=wandb_run_name,
            config=config_dict or {},
            space_id=trackio_space_id,
            server_url=trackio_server_url,
            wandb_id_file=wandb_id_file,
        )
        # A resumed W&B run already holds points up to its last step, and W&B drops
        # anything logged below it.
        try:
            import wandb as _wandb
            if _wandb.run is not None and int(_wandb.run.step or 0) > 0:
                wandb_step(int(_wandb.run.step))
        except Exception:                                             # noqa: BLE001
            pass

    if wandb_run is not None:
        # Handed to the strategy through `control`, so the Jensen controller can put
        # its gauge on the same global-step axis as the round it was measured on --
        # the controller runs inside aggregate_evaluate AFTER these closures, so
        # logging it from the next round's closure would shift every point one round.
        def _log_control(payload: dict) -> None:
            try:
                wandb_run.log(payload, step=wandb_step(state["global_step"]))
            except Exception as exc:                                  # noqa: BLE001
                logger.warning("WandB log control failed: %s", exc)

        control["log"] = _log_control

    def aggregate_fit_metrics(metrics: list[tuple[int, dict]]) -> dict:
        """Token-weighted training loss, plus how far replicas drifted."""
        total = sum(n for n, _ in metrics)
        if total == 0:
            logger.info("  >> no tokens trained this round")
            return {}
        state["total_tokens"] += total
        state["merge_round"] += 1
        cum_tokens = state["total_tokens"]
        # max(), not the mean or a constant: it is what the run actually advanced by,
        # and it is the same increment `strategy.PWWFedMom` applies to the counter it
        # broadcasts as `pww_global_step`. Anything else puts these points on a
        # different axis from the sites' own.
        steps_this_round = max((int(m.get(proto.STEPS, 0)) for _, m in metrics), default=0)
        state["global_step"] += steps_this_round
        global_step = state["global_step"]

        for n, m in metrics:
            cid = str(m.get(proto.CLUSTER, "?"))
            state["site_tokens"][cid] = state["site_tokens"].get(cid, 0) + n

        avg_loss = sum(n * m.get(proto.LOSS, 0.0) for n, m in metrics) / total
        # `global_step` is returned as well as logged: the driver keeps aggregated fit metrics
        # in its history, so this is where the run's step counter is recoverable after the
        # fact -- and it is what makes the accumulation testable without a wandb install.
        out = {"loss": avg_loss, "cum_tokens": cum_tokens, "global_step": global_step}
        drifts = [float(m["drift_ratio"]) for _, m in metrics if "drift_ratio" in m]
        detail = ""
        if drifts:
            out["drift_ratio"] = sum(drifts) / len(drifts)
            out["drift_ratio_max"] = max(drifts)
            detail = f", drift {out['drift_ratio']:.4f} (max {max(drifts):.4f})"
        names = ", ".join(str(m.get(proto.CLUSTER, "?")) for _, m in metrics)
        out["perplexity"] = math.exp(min(20.0, avg_loss)) if math.isfinite(avg_loss) else float("nan")
        logger.info(
            "  >> Training loss %.4f (ppl %.2f)  (%d cluster(s) [%s], %s tokens this round | %s total tokens%s)",
            avg_loss, out["perplexity"], len(metrics), names, f"{total:,}", f"{cum_tokens:,}", detail,
        )

        rate = sum(float(m["tokens_per_s"]) for _, m in metrics if "tokens_per_s" in m)
        if rate > 0:
            out["tokens_per_s"] = rate
            slowest = max((float(m.get("seconds", 0.0)) for _, m in metrics), default=0.0)
            per_site = "; ".join(
                f"{m.get(proto.CLUSTER, '?')} {float(m.get('tokens_per_s', 0)):,.0f} tok/s"
                + (f" in {float(m['seconds']):.0f}s" if "seconds" in m else "")
                + f" ({n:,} tok round | {state['site_tokens'].get(str(m.get(proto.CLUSTER, '?')), 0):,} tok total)"
                + (f", {float(m['mfu_pct']):.1f}% MFU" if "mfu_pct" in m else "")
                + (f", {float(m['tflops_per_rank']):.1f} TFLOP/s/rank"
                   if "tflops_per_rank" in m else "")
                + (f", {float(m['peak_memory_gib']):.1f} GiB"
                   f" ({float(m.get('peak_memory_pct', 0)):.0f}%)"
                   if "peak_memory_gib" in m else "")
                + (f", {float(m['power_watts']):.0f}W" if "power_watts" in m else "")
                + (f", grad_norm {float(m['grad_norm']):.4f}" if "grad_norm" in m else "")
                for n, m in metrics
            )
            logger.info("  >> Throughput %s tok/s combined | %s", f"{rate:,.0f}", per_site)
            if slowest > 0:
                out["round_seconds"] = slowest
                logger.info("  >> Round took %.0fs (slowest site's inner phase)", slowest)

        lrs = [float(m["lr"]) for _, m in metrics if "lr" in m]
        if lrs:
            out["lr"] = lrs[0]
            if max(lrs) - min(lrs) > 1e-12:
                logger.warning("  >> learning rate differs across clusters: %s -- the "
                               "schedule is over global steps and should agree",
                               ", ".join(f"{v:.3e}" for v in lrs))

        if wandb_run is not None:
            wb_metrics = {
                "round": state["merge_round"],
                STEP_METRIC: global_step,
                "train/loss": avg_loss,
                "train/perplexity": out["perplexity"],
                "train/cum_tokens": cum_tokens,
                "train/tokens_this_round": total,
                "train/steps_this_round": steps_this_round,
            }
            # A *batch* is per optimiser step. This reported `total // 2048` -- the
            # round's whole token count over a hardcoded seq_len -- so at H=100 it
            # published 3,200 where the global batch was 32, and published nonsense
            # outright for any seq_len that is not 2048. Divide by the steps as well,
            # and take the sequence length from the clusters, which know it.
            seq_lens = {int(m[proto.SEQ_LEN]) for _, m in metrics if proto.SEQ_LEN in m}
            if len(seq_lens) > 1:
                logger.warning(
                    "  >> clusters report different seq_len %s -- a token count is still "
                    "comparable but a batch measured in sequences is not",
                    sorted(seq_lens),
                )
            if steps_this_round > 0:
                tokens_per_step = total / steps_this_round
                wb_metrics["train/global_batch_tokens"] = tokens_per_step
                if len(seq_lens) == 1:
                    wb_metrics["train/global_batch_size"] = (
                        tokens_per_step / next(iter(seq_lens))
                    )
            if "tokens_per_s" in out:
                wb_metrics["throughput/tokens_per_s_combined"] = out["tokens_per_s"]
            if "round_seconds" in out:
                wb_metrics["train/round_seconds"] = out["round_seconds"]
            if "drift_ratio" in out:
                wb_metrics["train/drift_ratio_avg"] = out["drift_ratio"]
                wb_metrics["train/drift_ratio_max"] = out["drift_ratio_max"]
            if "lr" in out:
                wb_metrics["train/lr"] = out["lr"]
            for n, m in metrics:
                cid = str(m.get(proto.CLUSTER, "?"))
                cluster_steps = int(m.get(proto.STEPS, 0))
                wb_metrics[f"cluster/{cid}/tokens_this_round"] = n
                if cluster_steps > 0:
                    wb_metrics[f"cluster/{cid}/batch_tokens"] = n / cluster_steps
                    if proto.SEQ_LEN in m:
                        wb_metrics[f"cluster/{cid}/batch_size"] = (
                            n / cluster_steps / int(m[proto.SEQ_LEN])
                        )
                # The cluster's own rank count, not one inferred from its name. The old
                # `8 if "lumi" in cid else 4 if "snellius" in cid else 1` was wrong for a
                # partial allocation, a third site, and any --replica-suffixed id -- and
                # it divided a real throughput figure by it.
                ranks = int(m.get(proto.DP_DEGREE, 0))
                if ranks > 0:
                    wb_metrics[f"cluster/{cid}/dp_degree"] = ranks
                    if "tokens_per_s" in m:
                        wb_metrics[f"cluster/{cid}/tps_per_rank"] = (
                            float(m["tokens_per_s"]) / ranks
                        )
                for k in ("tokens_per_s", "mfu_pct", "tflops_per_rank", "peak_memory_gib", "peak_memory_pct", "power_watts", "grad_norm", "drift_ratio"):
                    if k in m:
                        wb_metrics[f"cluster/{cid}/{k}"] = float(m[k])
                if (proto.LOCAL_EVAL_LOSS in m
                        and math.isfinite(float(m[proto.LOCAL_EVAL_LOSS]))):
                    wb_metrics[f"cluster/{cid}/endpoint_eval_loss"] = float(
                        m[proto.LOCAL_EVAL_LOSS])
            # QSR/Jensen numbers, computed once in the strategy and read back here:
            # the H the server just asked for, the controller's multiplier, and the
            # endpoint-mean side of the gauge (the merged side lands via control[log]).
            if "next_inner_steps" in control:
                wb_metrics["qsr/next_inner_steps"] = int(control["next_inner_steps"])
                wb_metrics["qsr/h_multiplier"] = float(control.get("h_multiplier", 1.0))
            if "local_eval_mean" in control:
                wb_metrics["jensen/endpoint_mean_loss"] = float(control["local_eval_mean"])
            try:
                wandb_run.log(wb_metrics, step=wandb_step(global_step))
            except Exception as exc:
                logger.warning("WandB log fit failed: %s", exc)

        return out

    def aggregate_eval_metrics(metrics: list[tuple[int, dict]]) -> dict:
        """Pooled held-out perplexity, and accuracy for the CIFAR path."""
        total = sum(n for n, _ in metrics)
        if total == 0:
            return {}

        reported = [(n, float(m["eval_loss"]), str(m.get(proto.CLUSTER, "?")))
                    for n, m in metrics if "eval_loss" in m]

        losses = [(n, v, c) for n, v, c in reported if math.isfinite(v)]
        dropped = [(c, v) for n, v, c in reported if not math.isfinite(v)]
        if dropped:
            logger.error(
                "  >> excluded %d non-finite held-out loss(es) from the pooled figure: "
                "%s. A site reporting this is not producing a usable model; its training "
                "loss is where to look.",
                len(dropped), ", ".join(f"{c}={v}" for c, v in dropped),
            )

        res = {}
        if losses:
            weight = sum(n for n, _, _ in losses)
            pooled_loss = sum(n * v for n, v, _ in losses) / weight
            pooled_ppl = math.exp(min(20.0, pooled_loss))
            per_cluster = ", ".join(
                f"{math.exp(min(20.0, v)):.2f}" for _, v, _ in losses
            )
            logger.info(
                "  >> Perplexity %.2f  (held-out loss %.4f; per-cluster ppl [%s], "
                "%s eval tokens)",
                pooled_ppl,
                pooled_loss, per_cluster, f"{weight:,}",
            )

            if len(losses) > 1:
                worst = max(losses, key=lambda item: item[1])
                best = min(losses, key=lambda item: item[1])
                spread = worst[1] - best[1]
                if spread > EVAL_SPREAD_WARN_NATS:
                    logger.warning(
                        "  >> held-out loss spread %.2f nats across clusters (%s=%.2f vs "
                        "%s=%.2f) on the same global model. Either %s is not applying the "
                        "weights it was sent, or the clusters are not scoring the same "
                        "data -- check validation.dataset/steps and the eval token counts "
                        "above before reading anything into the model.",
                        spread, worst[2], worst[1], best[2], best[1], worst[2],
                    )
            res = {"eval_loss": pooled_loss, "perplexity": pooled_ppl}
        elif reported:
            logger.error("  >> every cluster reported a non-finite held-out loss; "
                         "no perplexity for this round")
            res = {}
        else:
            values = [(n, float(m["accuracy"])) for n, m in metrics if "accuracy" in m]
            if values:
                weight = sum(n for n, _ in values)
                pooled = sum(n * v for n, v in values) / weight
                per_cluster = ", ".join(f"{v:.2f}%" for _, v in values)
                logger.info(
                    "  >> Test accuracy %.2f%%  (per-cluster: [%s], %s samples)",
                    pooled, per_cluster, f"{weight:,}",
                )
                res = {"accuracy": pooled}

        if wandb_run is not None and res:
            # The same counter the training half advanced, so a round's held-out point
            # lands on the same x as its training point. This was `merge_round * 100`,
            # a literal H, which put them on different axes as soon as either assumption
            # broke.
            global_step = state["global_step"]
            wb_eval = {STEP_METRIC: global_step}
            if "perplexity" in res:
                wb_eval["eval/loss"] = res["eval_loss"]
                wb_eval["eval/perplexity"] = res["perplexity"]
                for n, v, c in losses:
                    wb_eval[f"eval_cluster/{c}/perplexity"] = math.exp(min(20.0, v))
            elif "accuracy" in res:
                wb_eval["eval/accuracy"] = res["accuracy"]
            try:
                # The round driver calls aggregate_evaluate after aggregate_fit for the same
                # round, so this is normally the *same* step the training half just
                # logged; wandb merges a repeat at an equal step, and MonotonicStep
                # only intervenes if the counter ever went backwards.
                wandb_run.log(wb_eval, step=wandb_step(global_step))
            except Exception as exc:
                logger.warning("WandB log eval failed: %s", exc)

        return res

    return aggregate_fit_metrics, aggregate_eval_metrics


def make_darl_probe(port: int, token: str = "", *, timeout: float = 10.0):
    """probe() raises unless the DARL coordinator on this machine answers /health."""
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def probe() -> None:
        request = urllib.request.Request(
            f"http://127.0.0.1:{int(port)}/health", headers={"X-DARL-Token": token})
        with opener.open(request, timeout=timeout) as reply:
            reply.read()

    return probe


def make_darl_pending(port: int, token: str = "", *, timeout: float = 10.0):
    """pending(tag) -> ({cluster: blocks ever leased}, samples_per_block).

    Raises OSError when the coordinator does not answer or is too old to know the
    route; the caller then merges without the check.
    """
    import json
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{int(port)}/pending"

    def pending(tag: int) -> tuple[dict[str, int], int]:
        request = urllib.request.Request(
            url, data=json.dumps({"tag": int(tag)}).encode(), method="POST",
            headers={"Content-Type": "application/json", "X-DARL-Token": token},
        )
        with opener.open(request, timeout=timeout) as response:
            reply = json.loads(response.read() or b"{}")
        if "granted" not in reply:
            raise ValueError("the coordinator is too old to report leased blocks")
        return ({str(k): int(v) for k, v in (reply.get("granted") or {}).items()},
                int(reply.get("block_size", 0)))

    return pending


def make_darl_settler(port: int, token: str, *, timeout: float = 10.0, retries: int = 3,
                      budget: float = 240.0):
    """settle(tag, merged) -> reply, as a call to the DARL coordinator on this machine.

    The coordinator runs next to this server, so the call never crosses the network
    that the clusters use, and no proxy is involved.

    A settle that COMMITS something (`merged` is not empty) is retried for up to
    `budget` seconds. Three quick attempts used to be all: a coordinator that was
    restarting at the end of a round then missed the verdict, and at the next settle
    every block of the round it missed went back to the pool -- data already merged
    into the model, handed out and trained on a second time. The clusters cannot get
    new ranges while the coordinator is down anyway, so waiting here costs nothing.
    A settle with nothing to commit keeps the short loop; losing it only delays the
    return of blocks that expire by themselves.
    """
    import json
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{int(port)}/settle"

    def settle(tag: int, merged: list[str]) -> dict:
        body = json.dumps({"tag": int(tag), "merged": list(merged)}).encode()
        request = urllib.request.Request(
            url, data=body, method="POST",
            headers={"Content-Type": "application/json", "X-DARL-Token": token},
        )
        started = time.monotonic()
        limit = budget if merged else 0.0
        attempt = 0
        while True:
            try:
                with opener.open(request, timeout=timeout) as response:
                    reply = json.loads(response.read() or b"{}")
                if attempt >= retries:
                    logger.info("DARL settle for round tag %d got through after %.0fs",
                                int(tag), time.monotonic() - started)
                return reply
            except OSError as exc:
                # Also covers HTTPError. Settling is idempotent, so a retry after a
                # lost reply is safe.
                attempt += 1
                elapsed = time.monotonic() - started
                if attempt >= retries and elapsed >= limit:
                    raise
                if attempt == retries:
                    logger.warning(
                        "the DARL coordinator is not answering (%s); retrying the "
                        "settle of round tag %d for up to %.0fs so its merged blocks "
                        "are committed and not trained twice", exc, int(tag), limit)
                time.sleep(min(5.0, 1.0 + attempt))

    return settle


def main() -> None:
    setup_logging(rank=0)
    args = apply_config_file(build_parser())

    from .strategy import FedMom

    port = args.port or args.round_port or args.flower_port or 29511
    server_address = f"{args.host}:{port}"

    state = None
    blob_root = None
    if args.state_dir:
        import torch

        # The merge is memory-bound arithmetic on one tensor at a time; it gains little
        # past a handful of threads. Left at torch's default (every core), two stacks
        # on one node whose merges overlap do not share the cores, they fight for
        # them: measured with two stacks on 15 cores, both merges went from about
        # 50 s to about 250 s, and once that had happened the rounds stayed in step
        # and it repeated every round. PWW_MERGE_THREADS overrides.
        threads = int(os.environ.get("PWW_MERGE_THREADS", "0") or 0)
        if threads <= 0:
            threads = max(1, min(8, (os.cpu_count() or 2) // 2))
        torch.set_num_threads(threads)
        logger.info("merge arithmetic uses %d thread(s)", threads)

        from .globalstate import GlobalState

        # --fresh-model has to reach the BLOB store of the global model too, and before
        # GlobalState opens it.
        #
        # It once left the durable model in place -- so PWW_FRESH_RUN=1 printed "discarding the lease
        # table AND the global model", reset the lease table, and left the model at
        # whatever merge round it had reached. That is exactly the half-reset the
        # switch exists to prevent, and the loud half of it was the lie: every block
        # was handed out again to a model that had already trained on it.
        #
        # Moved aside rather than deleted, so a mistaken --fresh-
        # model is recoverable -- these are 2.1 GiB each and the only copy.
        if args.fresh_model:
            moved = []
            # A fresh model is a new run, so it gets a new W&B run as well.
            (Path(args.state_dir) / "wandb_run_id").unlink(missing_ok=True)
            (Path(args.state_dir) / "round-results.json").unlink(missing_ok=True)
            (Path(args.state_dir) / "meta.json.prev").unlink(missing_ok=True)
            for name in ("meta.json", "global.pww", "momentum.pww"):
                stale = Path(args.state_dir) / name
                if stale.exists():
                    try:
                        stale.replace(stale.with_suffix(stale.suffix + ".superseded"))
                        moved.append(name)
                    except OSError as exc:
                        logger.warning("could not move %s aside: %s", name, exc)
            if moved:
                logger.info("--fresh-model: moved the durable global model aside (%s); "
                            "this run starts from whichever cluster seeds it",
                            ", ".join(moved))

        dtypes = {"float32": torch.float32, "bfloat16": torch.bfloat16}
        wire_is_int8_delta = args.global_wire_dtype == "int8_delta"
        state = GlobalState(
            args.state_dir,
            storage_dtype=dtypes[args.storage_dtype],
            wire_dtype=torch.bfloat16 if wire_is_int8_delta else dtypes[args.global_wire_dtype],
            global_delta_wire=wire_is_int8_delta,
            sparse_rounds=args.sparse_rounds,
            sparse_compact_every=args.sparse_compact_every,
            sparse_compact_bytes=int(args.sparse_compact_gib * (1 << 30)),
            replicated_outer=args.replicated_outer_step,
        )

    missing = [
        name for name, value in (
            ("--state-dir", args.state_dir),
            ("--blob-root", args.blob_root),
            ("--blob-url", args.blob_url),
        ) if not value
    ]
    if missing:
        logger.error(
            "the server requires %s. It reads deltas straight off the local blob "
            "directory and tells clients where to reach the store.",
            ", ".join(missing),
        )
        sys.exit(2)
    blob_root = Path(args.blob_root)
    blob_root.mkdir(parents=True, exist_ok=True)
    if state.initialised:
        state.log_disk_budget(sites=max(1, args.min_clients))

    ignored = [name for name in ("pure_eval_every", "checkpoint_dir", "keep_ephemeral",
                                 "persist_every", "keep_persistent")
               if getattr(args, name) is not None]
    if ignored:
        logger.warning(
            "ignoring %s: these belonged to the removed in-message weight transport. "
            "The global model is kept in --state-dir.",
            ", ".join("--" + name.replace("_", "-") for name in ignored))

    logger.info("Starting the aggregator server (FedMom) on %s...", server_address)
    logger.info(
        "transport=%s | server_learning_rate=%s, server_momentum=%s | "
        "min_clients=%d%s | num_rounds=%d (attempts), round_timeout=%.0fs",
        args.transport, args.server_learning_rate, args.server_momentum,
        args.min_clients,
        " (elastic: trains with whoever is available)" if args.min_clients <= 1 else
        " (blocks until this many sites are out of the queue)",
        args.num_rounds, args.round_timeout,
    )
    logger.info(
        "durable state in %s | merge round %d | clusters known: %s",
        args.state_dir, state.round, sorted(state.clusters) or "none yet",
    )
    if args.server_momentum == 0.0:
        logger.warning(
            "server_momentum is 0.0, which makes the outer step algebraically identical "
            "to plain FedAvg averaging (v = w - 1.0*(w - w_avg) = w_avg). Correct for "
            "a BatchNorm model; for an LLM this switches FedMom off."
        )

    if args.qsr_h0 > 0:
        logger.info(
            "QSR is ON: per-round H = clamp(%d * (eta_max/eta)^2 * jensen, %d, %d), "
            "held at %d until global step %d; Jensen band [%.3f, %.3f] nats. Clusters "
            "will score their own endpoints each round.",
            args.qsr_h0, max(1, args.qsr_h0 // 2), args.qsr_max, args.qsr_h0,
            args.qsr_warmup_steps, -args.jensen_hi, -args.jensen_lo,
        )

    control: dict = {}
    aggregate_fit_metrics, aggregate_eval_metrics = build_metric_aggregators(
        enable_wandb=args.enable_wandb,
        enable_trackio=args.enable_trackio,
        tracker=args.tracker,
        trackio_space_id=args.trackio_space_id,
        trackio_server_url=args.trackio_server_url,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=args.wandb_run_name,
        config_dict=vars(args),
        control=control,
        wandb_id_file=str(Path(args.state_dir) / "wandb_run_id"),
        resume_from={
            "total_tokens": state.total_tokens,
            "global_step": state.global_step,
            "merge_round": state.round,
            "site_tokens": {name: rec.tokens_total
                            for name, rec in state.clusters.items()},
        },
    )

    darl_settle = None
    if args.darl_settle:
        darl_settle = make_darl_settler(args.darl_port, os.environ.get("DARL_TOKEN", ""))
        try:
            if state.round > 0:
                # Resuming. The round that was open is reopened under the same number,
                # and the blocks pending for it belong to results that are still
                # coming, or were journalled, and WILL be merged. They used to be
                # returned to the pool here "because no server is merging": measured
                # on a full central restart, 39 blocks of three sites went back to the
                # pool, their deltas were merged two minutes later, and that data is
                # then handed out and trained a second time. The next settle decides
                # every pending span anyway. Only check the coordinator is there.
                make_darl_probe(args.darl_port, os.environ.get("DARL_TOKEN", ""))()
                logger.info(
                    "DARL commits are settled by this server: a cluster's blocks are "
                    "committed when its update is merged (resuming: blocks pending for "
                    "the open round are kept for its settle)")
            else:
                # A new run: nothing a previous server left pending will be merged.
                # This is also the check that the coordinator knows how to settle.
                left = darl_settle(0, [])
                logger.info(
                    "DARL commits are settled by this server: a cluster's blocks are "
                    "committed when its update is merged (%d block(s) left pending by "
                    "a previous server returned to the pool)",
                    int(left.get("returned", 0)))
        except Exception as exc:                                  # noqa: BLE001
            logger.warning(
                "the DARL coordinator on port %d did not accept a settle call (%s), so "
                "this server will not settle commits and the clusters commit by "
                "themselves, before their update is merged", args.darl_port, exc)
            darl_settle = None

    strategy = FedMom(
        darl_settle=darl_settle,
        darl_pending=(make_darl_pending(args.darl_port, os.environ.get("DARL_TOKEN", ""))
                      if darl_settle is not None else None),
        min_fit_clients=args.min_clients,
        min_evaluate_clients=args.min_clients,
        min_available_clients=args.min_clients,
        server_learning_rate=args.server_learning_rate,
        server_momentum=args.server_momentum,
        fit_metrics_aggregation_fn=aggregate_fit_metrics,
        evaluate_metrics_aggregation_fn=aggregate_eval_metrics,
        transport=args.transport,
        state=state,
        blob_root=blob_root,
        blob_url=args.blob_url,
        run_id=args.run_id,
        keep_rounds=args.keep_rounds,
        sparse_keep_rounds=args.sparse_keep_rounds,
        sparse_k_schedule=args.sparse_k_schedule,
        sparse_after_tokens=args.sparse_after_tokens,
        solo_full_step=args.solo_full_step,
        solo_momentum=args.solo_momentum,
        momentum_warmup_rounds=args.momentum_warmup_rounds,
        outer_anneal_tokens=args.outer_anneal_tokens,
        outer_anneal_start_tokens=args.outer_anneal_start_tokens,
        sparse_backlog=args.sparse_backlog,
        sparse_backlog_cap=args.sparse_backlog_cap,
        sparse_ef_decay=args.sparse_ef_decay,
        max_outer_rel=args.max_outer_rel,
        outer_weight_decay=args.outer_weight_decay,
        dynamic_balance=args.dynamic_balance,
        balance_max=args.balance_max,
        min_site_batch=args.min_site_batch,
        throughput_registry=(
            args.throughput_registry
            or (
                str(Path(__file__).resolve().parents[3] / "configs" / "site_throughput.env")
                if (args.dynamic_balance or args.min_site_batch > 0) else None
            )
        ),
        target_tokens=args.target_tokens,
        wsd_decay_fraction=args.wsd_decay_fraction,
        wsd_min_lr_factor=args.wsd_min_lr_factor,
        qsr_h0=args.qsr_h0,
        qsr_max=args.qsr_max,
        qsr_warmup_steps=args.qsr_warmup_steps,
        qsr_lr_max=args.qsr_lr_max,
        jensen_lo=args.jensen_lo,
        jensen_hi=args.jensen_hi,
        jensen_warmup_rounds=args.jensen_warmup_rounds,
        eval_every_tokens=args.eval_every_tokens,
        eval_every_rounds=args.eval_every_rounds,
        eval_single_site=not args.eval_all_sites,
        num_rounds=args.num_rounds,
        control=control,
    )

    if args.min_clients <= 1:
        logger.info(
            "waiting for the first cluster; every site being queued is a normal state "
            "and nothing is lost while it lasts"
        )

    from .httpround import serve as serve_http_rounds

    serve_http_rounds(
        strategy,
        host=args.host,
        port=port,
        token=os.environ.get("DARL_TOKEN", ""),
        num_rounds=args.num_rounds,
        round_timeout=args.round_timeout,
        straggler_factor=args.straggler_factor,
        min_clients=args.min_clients,
    )
    logger.info(
        "server stopped at merge round %d; state in %s is complete and a restart "
        "resumes from it", state.round, args.state_dir,
    )


if __name__ == "__main__":
    main()
