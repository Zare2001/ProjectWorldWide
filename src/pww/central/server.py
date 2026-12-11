"""Central Flower aggregator: FedMom with elastic membership over queued HPC sites.

    python3 -m pww.central.server --config configs/central_aggregator_titan.yaml

Two transports, chosen with `--transport`:

    inline  weights ride inside the Flower gRPC message. One moving part, and hard
            capped by gRPC's 2 GiB per-message limit -- about 1B parameters in
            float16, and no setting raises it.
    blob    the message carries a blob name; the bytes move over HTTP to
            `pww.central.blobstore`, and the merge is streamed one tensor at a time.
            Required above ~1B, and needs `--state-dir`, `--blob-root` and `--blob-url`.

Elastic membership is the default rather than an option: `--min-clients 1` means the
server starts, holds the run, and merges whatever is actually present. With durable
state (`--state-dir`) it also survives its own restart, so "every site is queued" and
"the aggregator was rebooted" are both ordinary states.

Two round numbers, deliberately
-------------------------------
Flower's `server_round` counts *attempts*; it advances even for a round in which every
cluster was killed at walltime and nothing changed. The **merge round** counts
successful merges, is what deltas are validated against, and is what survives in the
state directory. `--num-rounds` bounds the former, so set it generously -- the run
ends when DARL runs out of tokens, not when Flower runs out of round numbers.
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
        description="PWW Central Node Flower Aggregator Server (FedMom)"
    )
    parser.add_argument("--config", type=str, default=None, help="YAML config file")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address to bind")
    parser.add_argument("--port", type=int, default=None, help="Port to listen on")
    parser.add_argument("--flower-port", type=int, default=None, help="Alias for --port")
    parser.add_argument(
        "--protocol", choices=("grpc", "http"), default="grpc",
        help="How the ROUND protocol reaches the sites. 'grpc' is Flower's own "
             "transport. 'http' serves the same rounds over short request/response "
             "calls instead, for a site whose compute nodes reach us only through an "
             "HTTP forward proxy -- there the gRPC stream is reaped mid-round. Weights "
             "are unaffected either way; 'http' requires --transport blob.",
    )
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
        help="Upper bound on Flower rounds (attempts, not merges). Set generously.",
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
        help="Seconds to wait for a round's results. One round is H inner steps plus "
             "a weight exchange, so minutes, not seconds.",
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
        "--transport", type=str, default=proto.TRANSPORT_INLINE, choices=proto.TRANSPORTS,
        help="inline: weights in the gRPC message (<=~1B params). blob: out of band.",
    )
    g.add_argument(
        "--state-dir", type=str, default=None,
        help="Durable global model, momentum buffer and membership. Required for "
             "blob transport; also what lets the server restart without losing the run.",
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
        "--momentum-warmup-rounds", type=int, default=0,
        help="Run the first N merges with outer beta=0 (plain FedAvg while populating "
             "the momentum buffer), avoiding Nesterov extrapolation across basins from "
             "random initialization. 0 disables.",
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
    g.add_argument(
        "--pure-eval-every", type=int, default=5,
        help="Every Nth merge, the evaluate phase scores the PLAIN token-weighted "
             "average (theta_bar) instead of the momentum-stepped global, so the "
             "Jensen gauge is periodically measured uncontaminated by the outer step "
             "-- late in a QSR run, Nesterov overshoot can otherwise mimic basin "
             "fracture. Logged as jensen/pure_* instead of eval/loss; the published "
             "global model is untouched. Inline transport + QSR only. 0 disables.",
    )

    g = parser.add_argument_group("global-model checkpoints")
    g.add_argument(
        "--checkpoint-dir", type=str, default=None,
        help="Where to snapshot the merged global model and momentum buffer. Defaults "
             "to <state-dir>/checkpoints. Without a state dir there is nowhere to put "
             "them and checkpointing is off",
    )
    g.add_argument(
        "--keep-ephemeral", type=int, default=2,
        help="Per-merge snapshots retained (crash recovery). 0 disables them",
    )
    g.add_argument(
        "--persist-every", type=int, default=5,
        help="Write a retained snapshot every N merges (rollback history). 0 disables",
    )
    g.add_argument(
        "--fresh-model", action="store_true",
        help="Ignore existing checkpoints and re-seed from the first cluster to connect. "
             "The counterpart of DARL_FRESH: needed when the architecture changes, since "
             "a checkpoint's tensor shapes must match the model the sites build",
    )
    g.add_argument(
        "--keep-persistent", type=int, default=4,
        help="Retained snapshots kept, newest first. 0 means unbounded -- at 0.6B that "
             "is ~4.8 GiB each, so 200 rounds at --persist-every 5 is ~192 GiB",
    )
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
        )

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
        # `global_step` is returned as well as logged: Flower keeps aggregated fit metrics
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

        # Set by the strategy when this round's evaluate scored the PLAIN average
        # (theta_bar) instead of the momentum-stepped global. Those measurements go
        # to jensen/pure_* below, never to eval/loss -- the headline series must be
        # one model's curve, not a mixture of two.
        pure = control.get("eval_variant") == "pure_avg"

        res = {}
        if losses:
            weight = sum(n for n, _, _ in losses)
            pooled_loss = sum(n * v for n, v, _ in losses) / weight
            pooled_ppl = math.exp(min(20.0, pooled_loss))
            per_cluster = ", ".join(
                f"{math.exp(min(20.0, v)):.2f}" for _, v, _ in losses
            )
            logger.info(
                "  >> Perplexity %.2f%s  (held-out loss %.4f; per-cluster ppl [%s], "
                "%s eval tokens)",
                pooled_ppl, " [PURE average, momentum excluded]" if pure else "",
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
            if "perplexity" in res and pure:
                wb_eval["jensen/pure_loss"] = res["eval_loss"]
                wb_eval["jensen/pure_perplexity"] = res["perplexity"]
            elif "perplexity" in res:
                wb_eval["eval/loss"] = res["eval_loss"]
                wb_eval["eval/perplexity"] = res["perplexity"]
                for n, v, c in losses:
                    wb_eval[f"eval_cluster/{c}/perplexity"] = math.exp(min(20.0, v))
            elif "accuracy" in res:
                wb_eval["eval/accuracy"] = res["accuracy"]
            try:
                # Flower calls aggregate_evaluate after aggregate_fit for the same
                # round, so this is normally the *same* step the training half just
                # logged; wandb merges a repeat at an equal step, and MonotonicStep
                # only intervenes if the counter ever went backwards.
                wandb_run.log(wb_eval, step=wandb_step(global_step))
            except Exception as exc:
                logger.warning("WandB log eval failed: %s", exc)

        return res

    return aggregate_fit_metrics, aggregate_eval_metrics


def make_darl_settler(port: int, token: str, *, timeout: float = 10.0, retries: int = 3):
    """settle(tag, merged) -> reply, as a call to the DARL coordinator on this machine.

    The coordinator runs next to this server, so the call never crosses the network
    that the clusters use, and no proxy is involved.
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
        for attempt in range(retries):
            try:
                with opener.open(request, timeout=timeout) as response:
                    return json.loads(response.read() or b"{}")
            except OSError:
                # Also covers HTTPError. Settling is idempotent, so a retry after a
                # lost reply is safe.
                if attempt == retries - 1:
                    raise
                time.sleep(1.0 + attempt)
        return {}

    return settle


def _install_init_retry(backoff: float = 2.0) -> None:
    """Stop one cluster's disconnect during INIT from ending the run for everyone.

    `FedMom.initialize_parameters` already answers without a client in three of the four
    cases (blob either way; inline once `_has_global`). The gap is inline on a cold
    start: the server cannot know the tensor shapes until some cluster tells it, so it
    returns None and Flower asks a random client for them. If that client dies
    mid-request the bridge closes, `GrpcBridgeClosed` leaves `Server.fit`, and nothing
    catches it -- observed 2026-08-19, when one cluster registered with DARL and vanished
    five minutes later, ending the run for every other site before they were out of the
    queue.

    The retry goes here, on `_get_initial_parameters`, and NOT around
    `fl.server.start_server`. start_server only calls `grpc_server.stop()` on the way out
    of a clean `run_fl`, so an exception escaping it leaks the listening socket inside
    this process: the port never frees, a rebind can never succeed, and wrapping it
    converts the crash into a slower crash. Retrying here leaves the gRPC server bound
    and serving throughout, so a site arriving mid-retry still connects normally.

    Scoping to this method also keeps the blast radius honest -- Flower calls it only
    from the INIT phase, so a bridge failure during an actual round still surfaces
    instead of being looped over.
    """
    try:
        from flwr.server.server import Server
        from flwr.server.superlink.fleet.grpc_bidi.grpc_bridge import GrpcBridgeClosed
    except ImportError:
        # Deliberately narrow: if flwr moved these, do nothing rather than fall back to a
        # broad `except Exception` that would also swallow real faults.
        logger.warning(
            "flwr does not expose Server._get_initial_parameters / GrpcBridgeClosed "
            "where this expects them, so a cluster dropping during the INIT handshake "
            "will stop the server. Check the import paths in %s.", __file__,
        )
        return

    original = Server._get_initial_parameters

    def _retrying(self, server_round, timeout):  # type: ignore[no-untyped-def]
        attempt = 0
        while True:
            try:
                return original(self, server_round=server_round, timeout=timeout)
            except GrpcBridgeClosed:
                attempt += 1
                logger.warning(
                    "a cluster disconnected while seeding the global model (INIT "
                    "attempt %d); the model is still cold, so waiting for the next "
                    "cluster instead of ending the run", attempt,
                )
                # Let the servicer unregister the dead proxy, so `sample(1)` does not
                # immediately hand back the client that just died.
                time.sleep(backoff)

    Server._get_initial_parameters = _retrying


def _install_grpc_keepalive(keepalive_ms: int) -> bool:
    """Ping the clients often enough that a proxy does not reap the idle stream.

    A site whose compute nodes reach us only through an HTTP gateway (ORNL routes
    Frontier through proxy.ccs.ornl.gov:3128) holds the Flower stream inside a CONNECT
    tunnel. The tunnel goes quiet for as long as the merge takes -- this VM has no GPU,
    so deserialising the inbound parameters, evaluating and re-serialising the outbound
    ones is a minute-plus with nothing on the wire -- and the gateway reaps it. The
    client then dies on `Stream removed (recvmsg: Connection reset by peer)`, which is
    observed as a round failure here and a dead job there. Seen 2026-08-20: the reset
    landed 92s after a 1.32 GiB upload had completed successfully.

    Flower's own default is 210000ms and its docstring says why -- it is aimed at
    cloud providers that drop idle TCP after ~4 minutes. A site gateway is far more
    aggressive than that, and start_server() does not expose the knob at all, so this
    patches the reference `flwr.compat.server.app` holds.

    BOTH options are load-bearing. `keepalive_time_ms` alone is silently clamped:
    grpc.http2.min_time_between_pings_ms defaults to 300000ms and throttles pings sent
    while no data frame has gone out -- which is exactly the idle window this is meant
    to cover, so the pings would be spaced 5 minutes apart no matter what keepalive
    asked for. flwr sets max_pings_without_data=0 (no count limit) but leaves the
    interval alone.
    """
    try:
        import grpc
        from flwr.compat.server import app as _flwr_app
    except ImportError:
        logger.warning(
            "cannot reach flwr's gRPC server factory to set a keepalive; clients behind "
            "an HTTP proxy may have their stream reaped during a long merge"
        )
        return False

    original = _flwr_app.start_grpc_server

    def _with_keepalive(*args, **kwargs):  # type: ignore[no-untyped-def]
        kwargs["keepalive_time_ms"] = keepalive_ms
        # generic_create_grpc_server builds the option list itself and offers no way to
        # extend it, so intercept the grpc.server call it makes rather than duplicating
        # flwr's list here -- that list is where max_message_length also comes from, and
        # a copy of it would rot silently the next time flwr changes a default.
        real_grpc_server = grpc.server

        def _grpc_server(*sargs, **skwargs):  # type: ignore[no-untyped-def]
            merged = dict(skwargs.get("options") or [])
            merged["grpc.keepalive_time_ms"] = keepalive_ms
            merged["grpc.http2.min_time_between_pings_ms"] = keepalive_ms
            skwargs["options"] = list(merged.items())
            return real_grpc_server(*sargs, **skwargs)

        grpc.server = _grpc_server
        try:
            return original(*args, **kwargs)
        finally:
            grpc.server = real_grpc_server

    _flwr_app.start_grpc_server = _with_keepalive
    return True


def main() -> None:
    setup_logging(rank=0)
    args = apply_config_file(build_parser())

    try:
        import flwr as fl
    except ImportError:
        logger.error(
            "Flower (`flwr`) is not installed in the environment. "
            "Please install it using: pip install flwr"
        )
        sys.exit(1)

    from .strategy import FedMom

    port = args.port or args.flower_port or 29511
    server_address = f"{args.host}:{port}"

    state = None
    blob_root = None
    if args.state_dir:
        import torch

        from .globalstate import GlobalState

        # --fresh-model has to reach the BLOB store of the global model too, and before
        # GlobalState opens it.
        #
        # It used to move only the inline checkpoints aside, and `checkpoint_dir` is
        # None under blob transport -- so PWW_FRESH_RUN=1 printed "discarding the lease
        # table AND the global model", reset the lease table, and left the model at
        # whatever merge round it had reached. That is exactly the half-reset the
        # switch exists to prevent, and the loud half of it was the lie: every block
        # was handed out again to a model that had already trained on it.
        #
        # Moved aside rather than deleted, like the npz path, so a mistaken --fresh-
        # model is recoverable -- these are 2.1 GiB each and the only copy.
        if args.fresh_model:
            moved = []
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
        )

    if args.transport == proto.TRANSPORT_BLOB:
        missing = [
            name for name, value in (
                ("--state-dir", args.state_dir),
                ("--blob-root", args.blob_root),
                ("--blob-url", args.blob_url),
            ) if not value
        ]
        if missing:
            logger.error(
                "blob transport requires %s. The server reads deltas straight off the "
                "local blob directory and tells clients where to reach the store.",
                ", ".join(missing),
            )
            sys.exit(2)
        blob_root = Path(args.blob_root)
        blob_root.mkdir(parents=True, exist_ok=True)
        if state is not None and state.initialised:
            state.log_disk_budget(sites=max(1, args.min_clients))

    # Checkpoints of the merged global model. Only inline transport needs these: the
    # blob path already writes the global model through GlobalState, while inline held
    # it purely in memory -- --state-dir was set, the startup line said "durable state
    # in ...", and the directory stayed empty through every successful merge.
    checkpoint_dir = None
    if args.checkpoint_dir:
        checkpoint_dir = Path(args.checkpoint_dir)
    elif args.state_dir and args.transport != proto.TRANSPORT_BLOB:
        checkpoint_dir = Path(args.state_dir) / "checkpoints"
    if checkpoint_dir is not None:
        logger.info(
            "global checkpoints in %s | %d ephemeral (every merge) + %s persistent "
            "(every %d merges)",
            checkpoint_dir, args.keep_ephemeral,
            args.keep_persistent or "unbounded", args.persist_every,
        )
        if not args.keep_persistent:
            logger.warning(
                "--keep-persistent 0 is unbounded: at 0.6B a checkpoint is ~4.8 GiB, so "
                "%d rounds at --persist-every %d would need ~%.0f GiB",
                args.num_rounds, max(1, args.persist_every),
                args.num_rounds / max(1, args.persist_every) * 4.8,
            )

    logger.info("Starting Flower Aggregator Server (FedMom) on %s...", server_address)
    logger.info(
        "transport=%s | server_learning_rate=%s, server_momentum=%s | "
        "min_clients=%d%s | num_rounds=%d (attempts), round_timeout=%.0fs",
        args.transport, args.server_learning_rate, args.server_momentum,
        args.min_clients,
        " (elastic: trains with whoever is available)" if args.min_clients <= 1 else
        " (blocks until this many sites are out of the queue)",
        args.num_rounds, args.round_timeout,
    )
    if state is not None:
        logger.info(
            "durable state in %s | merge round %d | clusters known: %s",
            args.state_dir, state.round, sorted(state.clusters) or "none yet",
        )
    else:
        logger.warning(
            "no --state-dir: the global model lives only in memory, so a restart of "
            "this process loses the run and the server cannot start before a cluster "
            "connects"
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
    )

    darl_settle = None
    if args.darl_settle:
        darl_settle = make_darl_settler(args.darl_port, os.environ.get("DARL_TOKEN", ""))
        try:
            # No server process is merging at this point, so whatever a previous one
            # left pending will never be merged: return it to the pool. This is also
            # the check that the coordinator is there and knows how to settle.
            left = darl_settle(0, [])
            logger.info(
                "DARL commits are settled by this server: a cluster's blocks are "
                "committed when its update is merged (%d block(s) left pending by a "
                "previous server returned to the pool)", int(left.get("returned", 0)))
        except Exception as exc:                                  # noqa: BLE001
            logger.warning(
                "the DARL coordinator on port %d did not accept a settle call (%s), so "
                "this server will not settle commits and the clusters commit by "
                "themselves, before their update is merged", args.darl_port, exc)
            darl_settle = None

    strategy = FedMom(
        darl_settle=darl_settle,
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
        checkpoint_dir=checkpoint_dir,
        keep_ephemeral=args.keep_ephemeral,
        persist_every=args.persist_every,
        keep_persistent=args.keep_persistent,
        solo_full_step=args.solo_full_step,
        solo_momentum=args.solo_momentum,
        momentum_warmup_rounds=args.momentum_warmup_rounds,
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
        pure_eval_every=args.pure_eval_every,
        eval_every_tokens=args.eval_every_tokens,
        eval_every_rounds=args.eval_every_rounds,
        eval_single_site=not args.eval_all_sites,
        num_rounds=args.num_rounds,
        control=control,
    )

    # Resume from disk before Flower's INIT, so `initialize_parameters` answers from the
    # checkpoint and no client is asked to re-seed a run that already has a model.
    if checkpoint_dir is not None and args.fresh_model:
        # Same reasoning as DARL's --fresh: not loading them is not enough, because they
        # stay on disk and the *next* restart without this flag would adopt them. Moved
        # aside rather than deleted so a mistaken --fresh-model is recoverable.
        moved = 0
        for stale in sorted(checkpoint_dir.glob("round-*.npz")):
            try:
                stale.replace(stale.with_suffix(".npz.superseded"))
                moved += 1
            except OSError as exc:
                logger.warning("could not move %s aside: %s", stale.name, exc)
        if moved:
            logger.info("--fresh-model: moved %d checkpoint(s) aside; this run starts from "
                        "whichever cluster seeds it", moved)

    if checkpoint_dir is not None and not args.fresh_model:
        resumed = strategy.resume_from_checkpoint()
        if resumed is not None:
            logger.info("resumed the global model at merge round %d from %s",
                        resumed, checkpoint_dir)
        else:
            logger.info("no usable checkpoint in %s; the first cluster to connect will "
                        "seed the global model", checkpoint_dir)

    # Both of these patch flwr's gRPC transport, so neither means anything under
    # --protocol http, where that transport is not used at all.
    if args.protocol == "grpc":
        _install_init_retry()

    # Env rather than a flag: it is a property of the least-reachable site in the
    # federation, not of this run, so it wants setting once on the VM.
    # 30s, not 60s: the only measurement of the gateway that prompted this is a single
    # reset 92s into an idle stream, so the reaper's real threshold is unknown and a
    # 60s ping would be racy against a 60s timeout. A ping frame costs nothing.
    keepalive_ms = int(os.environ.get("PWW_GRPC_KEEPALIVE_MS", "30000"))
    if args.protocol == "grpc" and _install_grpc_keepalive(keepalive_ms):
        logger.info(
            "gRPC keepalive %.0fs (flwr default 210s): proxied sites are reaped during "
            "a merge if the stream goes quiet for longer", keepalive_ms / 1000,
        )

    if args.min_clients <= 1:
        logger.info(
            "waiting for the first cluster; every site being queued is a normal state "
            "and nothing is lost while it lasts"
        )

    if args.protocol == "http":
        # The weights must already be out of band. Carrying them here would put 1.32 GiB
        # in a control message, which is the thing this protocol exists to avoid.
        if args.transport != proto.TRANSPORT_BLOB:
            logger.error(
                "--protocol http requires --transport blob: the HTTP round protocol "
                "carries round config and metrics only, and inline would put the whole "
                "model in a control message. Start the node with --transport blob."
            )
            sys.exit(2)
        from .httpround import serve as serve_http_rounds

        serve_http_rounds(
            strategy,
            host=args.host,
            port=port,
            token=os.environ.get("DARL_TOKEN", ""),
            num_rounds=args.num_rounds,
            round_timeout=args.round_timeout,
            min_clients=args.min_clients,
        )
        if state is not None:
            logger.info(
                "server stopped at merge round %d; state in %s is complete and a "
                "restart resumes from it", state.round, args.state_dir,
            )
        return

    fl.server.start_server(
        server_address=server_address,
        config=fl.server.ServerConfig(
            num_rounds=args.num_rounds, round_timeout=args.round_timeout
        ),
        strategy=strategy,
    )

    if state is not None:
        logger.info(
            "server stopped at merge round %d; state in %s is complete and a restart "
            "resumes from it", state.round, args.state_dir,
        )


if __name__ == "__main__":
    main()
