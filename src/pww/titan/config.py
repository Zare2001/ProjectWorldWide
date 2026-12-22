"""The `[darl]` and `[flower]` (cross-site round) sections added to torchtitan's JobConfig.

torchtitan merges this module's `JobConfig` with its own when a run sets
``job.custom_config_module = "pww.titan.config"`` (see
`torchtitan/config/manager.py::_merge_configs`). Extra top-level sections come
through as new fields, and tyro exposes every one on the CLI as
``--darl.<field>`` / ``--flower.<field>``, so anything here can be overridden per
site without touching the TOML.
"""

# Deliberately no `from __future__ import annotations`. torchtitan's
# ConfigManager._merge_configs inspects `dataclasses.fields(...)[i].type` and calls
# `is_dataclass()` on it to decide whether to merge a section recursively. With
# postponed evaluation those types are strings, `is_dataclass("DARL")` is False,
# and the merged config ends up with unresolvable string annotations -- which
# surfaces as `NameError: name 'DARL' is not defined` when tyro builds the CLI.
# torchtitan's own custom config module omits it for the same reason.

from dataclasses import dataclass, field


@dataclass
class DARL:
    """Dynamic dataset leasing: which tokens this cluster is allowed to train on."""

    url: str = ""
    """Coordinator base URL, e.g. http://145.38.206.143:29510. Required when
    training.dataset is 'pww_tokens'."""

    token: str = ""
    """Shared secret the coordinator was started with. Falls back to $DARL_TOKEN."""

    site: str = ""
    """Site name used to derive this cluster's coordinator identity (lumi, snellius)."""

    cluster_id: str = ""
    """Overrides the derived identity outright. Keep it stable across requeues --
    the coordinator sizes grants from a cluster's measured throughput, and a new
    id on every resubmission throws that history away."""

    block_size: int = 1024
    """Windows per leasable block. The leasing granularity: too small and the
    coordinator becomes the bottleneck, too large and the tail of an epoch is
    lumpy. At seq_len 2048 this is ~2M tokens per block."""

    blocks_per_phase: int = 0
    """Blocks leased per inner phase. 0 derives it from inner_steps and the batch
    geometry via darl.space.blocks_for_phase, which is what makes a lease boundary
    land exactly on an outer step. Set it explicitly only to debug."""

    inner_steps: int = 100
    """H: optimiser steps between outer aggregations. Also sizes the lease."""

    epochs: int = 1
    """Passes over the corpus. Reaching the end of the last one ends training."""

    space_seed: int = 42
    """Seeds the global block permutation. Must be identical on every site --
    BlockSpace.digest makes a mismatch a registration error rather than silent
    duplicate work."""

    commit_policy: str = "checkpoint"
    """When this cluster tells the coordinator a leased span is finished.

    'checkpoint' is the exact one: spans are committed only after the work is
    inside a durable checkpoint, so {weights, committed blocks} fail together and a
    crash loses the same work from both sides. The cost is that a cluster holds
    every lease since its last checkpoint, so `checkpoint.interval` should stay a
    small multiple of `inner_steps` -- otherwise a cluster accumulates uncommitted
    leases and can drain the pool for everyone else near the end of an epoch.

    'consumption' commits at the end of each phase instead. One fewer dependency
    and spans recycle sooner, at the cost of an exactness window of one lease: a
    crash after committing but before checkpointing drops those windows from the
    epoch. See darl.client.CommitPolicy."""

    shuffle: bool = True
    """False gives the identity permutation, so a lease maps to a readable window
    range. Debugging only."""

    use_proxy: bool = False
    """Route coordinator RPCs through http_proxy. Needed only when the coordinator
    is outside the facility and the site forces egress through a gateway."""

    stream_url: str = ""
    """Read the token shards from an object store instead of local disk, for a corpus
    no single site can hold. ``https://host/bucket/prefix`` (range requests against a
    public-read or gateway-fronted bucket), ``s3://bucket/prefix`` (boto3, credentials
    from the AWS_* environment) or a directory. The store must hold the same
    ``manifest.json`` and shard files `tokenize_corpus` wrote. Empty keeps the local
    reader and `training.dataset_path`. See titan/stream.py."""

    stream_cache_dir: str = ""
    """Where leased blocks are cached while they are trained. Holds about two leases.
    Empty uses $PWW_STREAM_CACHE, else $TMPDIR/pww-stream-$USER. A directory shared by
    all nodes lets one rank's download (and the leader's prefetch) serve every rank;
    node-local storage works too, each node then fetching its own copy."""

    stream_threads: int = 16
    """Concurrent range requests per rank."""

    stream_timeout_s: float = 300.0
    """How long one phase may wait for its blocks before the phase is handed back.
    Keep it under the collective timeout the span broadcast runs on."""

    stream_max_failures: int = 5
    """Consecutive phases that could not be staged before the job gives up. Above
    DARL's max_attempts (3), so a single corrupt block is quarantined and the run
    continues instead of dying on it."""

    stream_use_proxy: bool = False
    """Route object-store requests through http_proxy."""


@dataclass
class Flower:
    """Cross-site outer step: the round protocol with the central node, where the
    FedMom strategy merges the sites' updates.

    The section is still called `[flower]` because every site config and launch script
    names it; nothing in it uses Flower any more."""

    enable: bool = False
    """False runs plain single-cluster torchtitan, DARL still leasing. Useful for
    validating a site before involving the WAN."""

    server_address: str = ""
    """host:port of the central aggregator's round endpoint, e.g. 145.38.206.143:29511."""

    protocol: str = "http"
    """Accepted for existing configs. 'http' is the only round protocol: short
    request/response calls that a site polls, which is what survives an HTTP forward
    proxy. Any other value is a startup error."""

    transport: str = "blob"
    """Accepted for existing configs. 'blob' is the only weight transport: a round
    message names a blob, and the bytes move through the central blob store, one tensor
    at a time. Any other value is a startup error."""

    rounds: int = 0
    """Outer rounds this client will participate in before disconnecting. 0 means
    follow the server, which is the normal case."""

    max_message_length: int = 2_147_483_647
    """Unused. Accepted so existing configs that set it still load."""

    wire_dtype: str = "float16"
    """Dtype a cluster's delta is uploaded in: 'int8', 'sparseloco', 'bfloat16',
    'float16' or 'float32'. See `round_client._blob_delta_dtype`; an unrecognised
    value means bfloat16.

    The shipped configs set int8 or bfloat16. bfloat16 is what `training.dtype`
    already is, so the round trip introduces no dtype the model was not already living
    in, and it cannot flush a small weight to zero the way float16 can.

    Either way the central node holds its momentum state and the authoritative global
    model in its own storage dtype (see central/globalstate.py)."""

    sparse_block: int = 256
    """`wire_dtype = "sparseloco"` only: entries per block. At most 256, because the
    position inside a block travels as one byte."""

    sparse_k: int = 8
    """`wire_dtype = "sparseloco"` only: entries sent per block (8 of 256 is 3.125%)."""

    ef_beta: float = 1.0
    """`wire_dtype = "sparseloco"` only: factor on the unsent remainder carried into the
    next round's delta. 1.0 loses nothing; below 1 forgets old remainder."""

    ef_max_age: int = 8
    """`wire_dtype = "sparseloco"` only: a remainder older than this many merges is
    dropped instead of being added to a model that has moved on."""

    ef_max_ratio: float = 64.0
    """`wire_dtype = "sparseloco"` only: a carried remainder whose norm exceeds this
    many times the median delta norm of the last 8 rounds is scaled down to that
    before it is added. A healthy run stays near 5-20x. 0 disables."""

    ef_outlier_factor: float = 10.0
    """`wire_dtype = "sparseloco"` only: a round whose delta norm exceeds this many
    times that median is uploaded but its unsent remainder is not carried forward
    (one diverged phase is then one bad upload, not thirty). 0 disables."""

    sparse_device: bool = False
    """Keep the float32 reference of sparse rounds on the training devices, each
    rank its own rows (4 bytes a parameter spread over the ranks), instead of in
    a file: a round is applied there, the parameters are set from it by a copy on
    the device, and the delta is taken against it. Nothing model-sized is written
    or read per round. Falls back to the file when a rank cannot do it (memory,
    an unknown placement, a device that fails the start-up check).
    `PWW_SPARSE_DEVICE=1` / `0` overrides. See `pww.sparsedevice`."""

    sparse_device_budget_gib: float = 0.0
    """`sparse_device` only: device memory, per rank, the reference (and the
    outer-step state) may take. 0 lets it take up to a quarter of a CUDA device;
    above the budget the mode refuses and the file is used."""

    sparse_device_outer: bool = False
    """`sparse_device` only: also keep the outer step's look-ahead iterate on the
    devices (another 4 bytes a parameter) and reproduce the central node's outer
    step from a round's sparse aggregate, so a round with outer momentum needs
    no dense download. The central node uses such rounds only with
    `--replicated-outer-step`."""

    sparse_device_snapshot_every: int = 0
    """`sparse_device` only: every this many rounds the ranks write their rows of
    the reference to the staging directory while they train, and a restarted job
    starts from that instead of downloading the base. 0: no snapshots; a
    restarted job rebuilds from the central node."""

    sparse_device_verify_every: int = 0
    """`sparse_device` only: every this many rounds the digest of the reference
    is recomputed from the values on the devices and compared with the one kept
    round by round. 0: only what each round changed is digested."""

    staging_lock_stale_s: float = 120.0
    """Seconds without a refresh after which another host's lock on the staging
    directory (`<dump_folder>/blob-staging/owner.lock`) is taken over; a second job
    started in a directory whose lock is kept fresh fails at start-up."""

    staging_lock_beat_s: float = 20.0
    """How often the owner of the staging directory refreshes its lock."""

    inner_momentum_decay: float = 1.0
    """Factor in [0.0, 1.0] multiplying AdamW's first moment (`exp_avg`) after
    applying new global weights at an outer boundary, while preserving `exp_avg_sq`.
    1.0 (default) leaves `exp_avg` untouched; 0.5 or 0.0 damps stale inner direction
    after an outer Nesterov jump. Under Muon the same factor is applied to the Muon
    momentum buffer as well as to `exp_avg` of the AdamW groups."""

    rejoin_warmup_steps: int = 0
    """Local linear LR ramp (steps) applied when a cluster starts a phase at
    `global_step > 0` with empty optimizer state (`exp_avg_sq` not yet warmed),
    preventing a cold-AdamW sign-SGD shock on late joiners. 0 disables."""


@dataclass
class Titan:
    """Model-build settings that torchtitan's own sections have no field for."""

    pad_vocab_to_multiple_of: int = 256
    """Round the embedding up to a multiple of this after taking the vocabulary
    size from the tokenizer.

    Not cosmetic. OpenEuroLLM's 128k tokenizer reports 131073 ids (131072 plus one
    added token) -- an odd number, which misaligns every embedding and output-projection
    GEMM, and is not divisible by any tensor-parallel degree above 1, so
    `parallelism.tensor_parallel_degree > 1` would fail outright. Padding to 256
    gives 131328 here: 255 rows no token can ever index, ~0.2% of the embedding,
    against correct sharding and aligned matmuls.

    Set to 0 or 1 to use the tokenizer's count verbatim."""

    exclude_1d_weight_decay: bool = False
    """Exclude 1D parameters (RMSNorm scales and biases, ndim < 2) from AdamW's
    inner weight decay. torchtitan's stock build_optimizers puts all parameters in
    a single group with weight_decay=0.1, decaying RMSNorm weights too. Under Muon
    the 1D tensors already have a group of their own, and this zeroes its decay."""


@dataclass
class Optimizer:
    """Fields added to torchtitan's own `[optimizer]` section, for `name = "Muon"`.

    torchtitan merges a section that exists on both sides field by field
    (`ConfigManager._merge_configs` recurses when both types are dataclasses), so
    these sit next to `name`, `lr`, `beta1`, `beta2`, `eps` and `weight_decay` and are
    overridden the same way: `--optimizer.muon_momentum 0.95`. They live here rather
    than in a section of their own because `build_optimizers_fn` is handed
    `job_config.optimizer` and nothing else.

    `name` is a plain `str` upstream, so `name = "Muon"` passes config validation; it
    is `pww.titan.optimizers.build_optimizers` that understands it. With any other
    name every field below is ignored.

    What the torchtitan fields mean under Muon:

        lr            Muon learning rate (before the per-matrix shape factor)
        weight_decay  decoupled weight decay, all groups (see titan.exclude_1d_weight_decay)
        beta1, beta2  AdamW betas for the embedding / head / 1-D groups only
        eps           AdamW epsilon for those groups

    `beta2` is also how the pure-AdamW baseline gets the paper's 0.99: torchtitan's
    default is 0.95 and no shipped AdamW config sets it.
    """

    muon_momentum: float = 0.9
    """Muon momentum mu in m <- mu * m + g. Separate from beta1, as in the release."""

    muon_nesterov: bool = False
    """Orthogonalise mu * m + g instead of m."""

    muon_ns_steps: int = 5
    """Newton-Schulz iterations."""

    muon_ns_coefficients: str = "paper"
    """'paper': (3.4445, -4.7750, 2.0315) every iteration, as the paper states.
    'release': the five per-iteration triples the MuLoCo code release actually runs
    (requires muon_ns_steps = 5)."""

    muon_ns_dtype: str = "auto"
    """Dtype Newton-Schulz runs in: 'bfloat16', 'float32', or 'auto' (bfloat16 on an
    accelerator, float32 on CPU). $PWW_MUON_NS_DTYPE overrides it."""

    muon_adjust_lr: str = "spectral_norm"
    """Per-matrix LR factor. 'spectral_norm': sqrt(fan_out / fan_in), the release's
    setting; 'rms_norm': 0.2 * sqrt(max(fan_out, fan_in)); 'none': 1."""

    muon_distributed: str = "auto"
    """Where a sharded hidden matrix is orthogonalised. 'all': on every rank (the
    reference scheme). 'owner': on one rank, rows exchanged before and after -- an
    eighth of the arithmetic per rank on eight ranks. 'auto': owner when the model is
    sharded over more than one rank and the backend passes the start-up probe, else
    all. $PWW_MUON_DISTRIBUTED overrides it; see muon.py."""

    muon_adamw_lr: float = 0.0
    """Absolute base LR of the AdamW groups. 0 (default) uses optimizer.lr, which is
    what the release does -- and at Muon's 0.02-0.09 that is a very large AdamW rate
    for an embedding, so this is the first thing to sweep."""

    muon_embedding_lr_factor: float = 1.0
    """Multiplier on the AdamW base LR for the embedding / output head."""

    muon_scalar_lr_factor: float = 1.0
    """Multiplier on the AdamW base LR for 1-D tensors (norm scales)."""


@dataclass
class JobConfig:
    darl: DARL = field(default_factory=DARL)
    flower: Flower = field(default_factory=Flower)
    titan: Titan = field(default_factory=Titan)
    optimizer: Optimizer = field(default_factory=Optimizer)
