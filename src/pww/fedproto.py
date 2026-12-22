"""The contract between the central node and a cluster, in one place.

A round carries two free-form string-keyed dictionaries -- `config` on the way out and
`metrics` on the way back -- and this module names every key that travels in them.
Both sides import from here so a rename cannot desynchronise them: a typo in a key
name would otherwise show up as a cluster silently training against stale weights,
which is exactly the class of failure the generation check exists to catch.

Weights
-------
A round message carries only a blob *name*; the bytes move over plain HTTP to
`pww.central.blobstore`.

The round, and why there are two of them
----------------------------------------
`PWW_ROUND` is the central node's **merge counter** -- how many times the global model
has actually changed -- and it is not the round driver's `server_round`, which
advances even for a round in which every cluster was killed at walltime and
contributed nothing. Deltas are stamped and validated against the merge counter,
because that is the thing a delta is actually derived from.
"""

from __future__ import annotations

import re

# --- config: central node -> cluster ---------------------------------------

TRANSPORT = "pww_transport"
"""Always 'blob'."""

ROUND = "pww_round"
"""The merge counter the global model is currently at. A cluster stamps this into its
delta as `base_round`, and the merge refuses anything that does not match."""

DARL_TAG = "pww_darl_tag"
"""Present when the central node settles DARL commits: the cluster then sends this
round's commits as pending under this tag, and the central node turns them into commits
when it merges the cluster's update (`darl.table.LeaseTable.settle`). Absent from a
central node that does not settle, where a cluster commits by itself."""

RUN_ID = "pww_run_id"
"""Names the blobs for this run, so two runs sharing a blob store cannot collide."""

BLOB_URL = "pww_blob_url"
"""Base URL of the blob store, e.g. http://145.38.206.143:29512."""

GLOBAL_BLOB = "pww_global_blob"
"""Blob holding the current global weights. Absent on a cold start."""

GLOBAL_DELTA_BLOB = "pww_global_delta_blob"
"""Optional int8-quantized delta (global[r] - global[r-1]) for clients that already
hold global[r-1] cached locally. Clients without the base fall back to GLOBAL_BLOB."""

GLOBAL_DELTA_FROM = "pww_global_delta_from"
"""Round index that GLOBAL_DELTA_BLOB is measured relative to (merge_round - 1)."""

DELTA_MERGED_ROUND = "pww_delta_merged_round"
"""Per cluster: the base round of the last delta of THIS cluster that was merged, -1
if none has been. A cluster whose delta for round N was left out of the merge (late,
stale, refused) keeps the value it had, so it can tell its delta was not applied."""

SPARSE_K = "pww_sparse_k"
"""Entries per block a cluster uploading `sparseloco` sends THIS round. Decided by the
central node from the run's token count (`--sparse-k-schedule`), so every cluster
changes at the same merge and a restarted one is told the current value. Absent: the
cluster uses its own `flower.sparse_k`. The unsent remainder a cluster carries is a
dense tensor and stays valid across a change."""

EF_BETA = "pww_ef_beta"
"""Factor a cluster uploading `sparseloco` puts on its unsent remainder THIS round, in
[0, 1]. Decided by the central node from the outer step the round will be merged with
(`--sparse-ef-decay`): 1 under plain averaging, lower the more outer momentum there
is, so that it follows the momentum warm-up and an annealed step. Absent: the cluster
uses its own `flower.ef_beta`."""

WIRE_DTYPE = "pww_wire_dtype"
"""Upload format for THIS round, announced by the central node (`--sparse-after-tokens`):
'int8' during a dense warm-up. Honoured only by a cluster whose own `flower.wire_dtype`
is `sparseloco`; it uploads int8 and keeps no remainder until the key is gone."""


def parse_k_schedule(text: str, block: int = 256) -> list[tuple[int, int]]:
    """'0:64,250000000:32,...' -> [(tokens, k), ...]: from that many cumulative tokens
    on, upload k entries per block. '' -> []. Tokens strictly ascending from 0, k in
    1..block; anything else is an error at start-up, not a surprise mid-run."""
    steps: list[tuple[int, int]] = []
    for item in (text or "").replace(" ", "").split(","):
        if not item:
            continue
        tokens_text, sep, k_text = item.partition(":")
        try:
            tokens, k = int(float(tokens_text)), int(k_text)
        except ValueError:
            raise ValueError(f"sparse k schedule: {item!r} is not <tokens>:<k>") from None
        if not sep or not 1 <= k <= block:
            raise ValueError(f"sparse k schedule: k must be in 1..{block} in {item!r}")
        if tokens < 0 or (steps and tokens <= steps[-1][0]):
            raise ValueError(f"sparse k schedule: token counts must ascend ({item!r})")
        steps.append((tokens, k))
    if steps and steps[0][0] != 0:
        raise ValueError("sparse k schedule: the first entry must start at 0 tokens")
    return steps


def scheduled_k(steps: list[tuple[int, int]], tokens: int) -> int | None:
    """k in force at `tokens` cumulative tokens; None without a schedule."""
    current = None
    for start, k in steps:
        if tokens >= start:
            current = k
    return current


SPARSE = "pww_sparse"
"""'1' when the central node may record rounds as sparse rounds (`central.sparselog`).
A site that understands them keeps its last upload until the next round, to apply
its own part of that round without downloading it."""

SPARSE_ROUND = "pww_sparse_round"
"""Present, and equal to ROUND, when the global model is held as a base plus a log
of sparse rounds. A site that knows how reaches ROUND by applying the manifests of
the rounds it is missing to its own float32 copy; GLOBAL_BLOB is then only there
for sites that do not, and exists only when one of them is in the round."""

SPARSE_BASE = "pww_sparse_base"
"""The round of the base model, published as `global_blob(run, SPARSE_BASE)`. A
site with no usable copy downloads it and applies the rounds after it."""

SPARSE_LOG_FROM = "pww_sparse_log_from"
"""The oldest round whose manifest and uploads are still published. A site whose
copy is at SPARSE_LOG_FROM - 1 or later catches up from where it is."""

SPARSE_INSTANCE = "pww_sparse_instance"
"""Identity of the global state the manifests belong to (`GlobalState.instance_id`)."""

SPARSE_DIGEST = "pww_sparse_digest"
"""'<round>:<digest>': the newest model digest the central node has computed
(`sparseround.model_digest`). A site whose copy had another digest at that round
discards it and builds it again from the base."""

SPARSE_STATE_DIGEST = "pww_sparse_state_digest"
"""'<round>:<digest>' like SPARSE_DIGEST and of the same round, but of the model
and the outer step's look-ahead iterate together (`sparseround.state_digest`).
Sent only for a round whose iterate is a tensor of its own; a site that holds
both compares this one."""

SPARSE_RESYNC = "pww_sparse_resync"
"""Per cluster, '1': the digest this cluster reported was not the global model's;
discard the copy and build it again from the base."""

SPARSE_BASE_MOMENTUM = "pww_sparse_base_momentum"
"""'1' when the base round's look-ahead iterate of the outer step is a tensor of
its own, published as `sparse_momentum_blob(run, SPARSE_BASE)`. A site that
replicates outer steps downloads it with the base; absent, the iterate of the
base round is the base."""

NEED_INIT = "pww_need_init"
"""'1' when the central node has no global model yet and this cluster should upload
its freshly initialised weights to `INIT_BLOB` to become the starting point."""

INIT_BLOB = "pww_init_blob"
"""Where to put those initial weights."""

GLOBAL_STEP = "pww_global_step"
"""Server-authoritative optimiser step counter.

With per-site H (different ``darl.inner_steps`` on each cluster), a client can no
longer compute ``global_step = round * H`` locally because H varies across sites.
The server tracks the largest number of steps any contributing cluster took, and broadcasts this so every site's LR schedule stays aligned."""

INNER_STEPS = "pww_inner_steps"
"""How many inner steps THIS round should take, decided by the server per round.

Absent (or <= 0) means "use your own darl.inner_steps", which is every run before
the QSR schedule existed. When present, the client sets it on its FederatedTrainer
before the phase -- the DARL lease granularity stays whatever the config sized it
to, which is fine because the dataloader is one continuous iterator across leases
and commits are watermark-based, not lease-based (see darl_dataloader's module
docstring and LeaseSession.commit_all)."""

LOCAL_EVAL = "pww_local_eval"
"""'1' asks the cluster to validate its OWN phase endpoint before returning it.

This is the theta_i term of the Jensen gauge J = L(theta_bar) - mean_i L(theta_i):
the ordinary evaluate round scores the *merged* model, so without this the server
can see the harvest's minuend but never its subtrahend. Costs one extra validation
pass per round per site."""

GRAD_ACCUM = "pww_grad_accum"
"""Per-cluster gradient accumulation multiplier decided by the server per round
under `--dynamic-balance`. Absent (or <= 0) leaves the cluster's local setting
untouched. Sent back in fit metrics so the server can normalise measured step
time back to a 1-microbatch baseline."""

LR_MULT = "pww_lr_mult"
"""Server-driven WSD learning-rate multiplier in (0, 1] under `--target-tokens`.
Holds at 1.0 across the stable plateau regardless of `training.steps`, then decays
linearly to `wsd_min_lr_factor` over the last `wsd_decay_fraction` of `target_tokens`.
Absent (or <= 0) leaves the cluster's local step-based LR schedule active."""

LR_MULT_END = "pww_lr_mult_end"
"""Predicted WSD multiplier at the END of this round (from the previous round's token
count). Clients interpolate linearly from `LR_MULT` to this across their inner steps,
so large-H rounds get a smooth cooldown. Absent falls back to a flat `LR_MULT`."""

# --- metrics: cluster -> central node --------------------------------------

DELTA_BLOB = "pww_delta_blob"
"""Blob the cluster wrote its parameter delta to."""

BASE_ROUND = "pww_base_round"
"""Merge counter the delta was computed against. Checked, not trusted."""

CLUSTER = "pww_cluster"
"""Which cluster produced it -- used for the membership record and for log lines."""

SPARSE_OK = "pww_sparse_ok"
"""1 from a site that can follow sparse rounds. A cluster that has never sent it is
given a full model every round."""

REF_DIGEST = "pww_ref_digest"
"""'<round>:<digest>' of the float32 copy this site trained from, when it follows
the model by sparse rounds. The central node merges only uploads whose digest is
the global model's."""

SPARSE_OUTER_OK = "pww_sparse_outer_ok"
"""1 from a site that keeps the outer step's state and can follow a round with
outer momentum from its sparse aggregate (`sparseround.OuterStep`). The central
node records such a round only when every cluster in it has said so."""

UPLOADED_INIT = "pww_uploaded_init"
"""'1' if this cluster wrote INIT_BLOB during a cold start."""

TOKENS = "tokens"
EXHAUSTED = "exhausted"
STEPS = "steps"
LOSS = "loss"

LOCAL_EVAL_LOSS = "local_eval_loss"
"""Held-out loss of this cluster's own phase endpoint (theta_i), measured just
before the endpoint is returned. Only sent when the round's config asked for it
with LOCAL_EVAL. Non-finite values are sent as-is; the server filters them."""

LOCAL_EVAL_TOKENS = "local_eval_tokens"
"""Tokens that loss was measured over -- the weight it carries in the cross-site
mean, for the same reason evaluate()'s num_examples is a real token count."""

SEQ_LEN = "seq_len"
"""Sequence length this cluster trained at, so the central node can convert a token
count into a batch of *sequences* without hardcoding one.

It divided by a literal 2048, which silently reports a wrong batch size for any other
seq_len and is one of the numbers a fair central-vs-DiLoCo comparison rests on."""

DP_DEGREE = "dp_degree"
"""Data-parallel ranks in this cluster.

The central node used to infer it from the cluster id -- 8 for anything containing
'lumi', 4 for 'snellius', 1 otherwise -- which is wrong for a partial allocation, a
third site, or a `--replica`-suffixed id, and is what per-rank throughput is divided
by."""

TRANSPORT_BLOB = "blob"
TRANSPORTS = (TRANSPORT_BLOB,)
"""The only weight transport. The key is still sent each round so that a cluster
running older code, which checks it, keeps working."""

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


def sanitise(text: str, fallback: str = "x") -> str:
    """Reduce a name to what `blobstore.safe_name` accepts.

    Applied to run ids and cluster ids, which come from CLI flags and site names, so
    they are trusted-ish -- but they end up in a filesystem path on a public VM, and
    validating at both ends is cheaper than reasoning about which end was careless.
    """
    cleaned = _UNSAFE.sub("-", text or "").strip("-.")
    return cleaned or fallback


def global_blob(run_id: str, round_index: int) -> str:
    return f"{sanitise(run_id, 'run')}-global-r{int(round_index)}.pww"


def global_delta_blob(run_id: str, round_index: int) -> str:
    return f"{sanitise(run_id, 'run')}-gdelta-r{int(round_index)}.pww"


def sparse_manifest_blob(run_id: str, round_index: int) -> str:
    """The manifest of the sparse round that produced model `round_index`."""
    return f"{sanitise(run_id, 'run')}-sround-r{int(round_index)}.json"


def sparse_upload_blob(run_id: str, round_index: int, cluster: str) -> str:
    """One cluster's upload as merged into sparse round `round_index`. A name of
    the central node's own: the cluster's `delta_blob` can be overwritten by a
    late retry, and a manifest names exact bytes."""
    return (
        f"{sanitise(run_id, 'run')}-sround-r{int(round_index)}-"
        f"{sanitise(cluster, 'cluster')}.pww"
    )


def sparse_momentum_blob(run_id: str, round_index: int) -> str:
    """The outer step's look-ahead iterate at the base round `round_index`."""
    return f"{sanitise(run_id, 'run')}-smomentum-r{int(round_index)}.pww"


def init_blob(run_id: str) -> str:
    return f"{sanitise(run_id, 'run')}-init.pww"


def delta_blob(run_id: str, round_index: int, cluster: str) -> str:
    """Named by round *and* cluster, so a retried upload overwrites rather than
    accumulating, and two clusters in the same round cannot collide."""
    return (
        f"{sanitise(run_id, 'run')}-delta-r{int(round_index)}-"
        f"{sanitise(cluster, 'cluster')}.pww"
    )
