"""Sparse uploads under outer momentum: the backlog bypass of the outer step.

    python3 tests/test_sparse_momentum.py

A sparse upload is `Q(delta + carried)`: this round's delta plus what earlier rounds
left unsent in the site's error-feedback residual. With `backlog` on, the central
node feeds the momentum only the fresh part of the weighted mean and gives the
carried part a plain step of the momentum's whole gain (`GlobalState._merge_pass`).
The split is one ratio per upload, from two norms every site already reports.

What is held here:

  bookkeeping  the ratios; the merged model and iterate against the definition
               written out in float64; every delta ends up with the same total
               weight eta/(1-beta) whichever part it travelled in; nothing changes
               when the option is off, when there is no momentum, or for tensors
               sent whole
  durability   a central node restarted between rounds, or killed at any rename
               of such a merge, is on one round with the right tensors
  rounds       real round clients and the real strategy: a site that misses a
               round, a round merged without a site that uploaded, and the
               residual each site holds afterwards

CPU only; no GPU, no WAN, no torchtitan.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "torchtitan"))

try:
    from pww.titan.round_client import DELTA_MERGED_ROUND, DiLoCoRoundClient
except ModuleNotFoundError:
    # No torchtitan here: the round client only needs the trainer's type name.
    for name in [m for m in sys.modules if m.startswith("pww.titan")]:
        del sys.modules[name]
    package = types.ModuleType("pww.titan")
    package.__path__ = [str(ROOT / "src" / "pww" / "titan")]
    sys.modules["pww.titan"] = package
    stand_in = types.ModuleType("pww.titan.trainer")
    stand_in.FederatedTrainer = object
    sys.modules["pww.titan.trainer"] = stand_in
    from pww.titan.round_client import DELTA_MERGED_ROUND, DiLoCoRoundClient

from pww import fedproto as proto                                  # noqa: E402
from pww.central import globalstate as gs                          # noqa: E402
from pww.central.globalstate import (                              # noqa: E402
    BACKLOG_CAP,
    BACKLOG_MAX_SHARE,
    Contribution,
    GlobalState,
    backlog_shares,
)
from pww.tensorio import TensorFile, TensorWriter, write_state_dict  # noqa: E402

PASSED, FAILED = [], []


def check(name: str):
    def decorator(fn):
        try:
            fn()
            PASSED.append(name)
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            FAILED.append((name, exc))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        return fn

    return decorator


def scratch() -> tempfile.TemporaryDirectory:
    base = os.environ.get("PWW_TEST_TMPDIR") or os.environ.get("PWW_SCRATCH")
    if base and Path(base).is_dir():
        return tempfile.TemporaryDirectory(dir=base)
    return tempfile.TemporaryDirectory()


# --- a model, uploads, and the outer step written out ---------------------------

SHAPES = {
    "emb.weight": (40, 64),       # 10 whole blocks of 256
    "block.0.w": (33, 100),       # 12 blocks and a short one
    "norm.scale": (64,),          # below the sparse threshold: sent whole
}
SPARSE_KEYS = ("emb.weight", "block.0.w")
ETA, BETA = 0.7, 0.9
KAPPA = ETA / (1.0 - BETA)


def model(seed: int = 7) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {key: (torch.ones(shape) if key.startswith("norm")
                  else torch.randn(shape, generator=g))
            for key, shape in SHAPES.items()}


def update(seed: int, scale: float = 0.01) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {key: torch.randn(shape, generator=g) * scale for key, shape in SHAPES.items()}


def write_upload(path: Path, tensors: dict, *, base_round: int, kind: str = "sparse",
                 cluster: str = "a") -> Path:
    with TensorWriter(path, meta={"kind": "delta", "base_round": base_round,
                                  "cluster": cluster, "tokens": 1000}) as writer:
        for key, tensor in tensors.items():
            if kind == "sparse":
                writer.add_sparseloco_2bit(key, tensor.clone())
            else:
                writer.add_quantized_int8(key, tensor)
    return path


def tensors_of(path: Path) -> dict[str, torch.Tensor]:
    with TensorFile(path) as handle:
        return {key: handle.get(key, torch.float32).clone() for key in handle.keys}


def sparse_keys_of(path: Path) -> set[str]:
    with TensorFile(path) as handle:
        return {key for key in handle.keys if handle.is_sparse(key)}


def new_state(root: Path, **options) -> GlobalState:
    write_state_dict(root / "init.pww", model())
    state = GlobalState(root / "state", **options)
    state.initialise_from_file(root / "init.pww")
    return state


def contribution(cluster: str, path: Path, base_round: int, weight: float = 1.0,
                 delta_norm: float = 0.0, carried_norm: float = 0.0) -> Contribution:
    return Contribution(cluster, path, weight=weight, tokens=1000, steps=10,
                        base_round=base_round, delta_norm=delta_norm,
                        carried_norm=carried_norm)


def reference_step(w, v_prev, uploads, shares, stale, *, eta=ETA, beta=BETA, wd=0.0,
                   cap=0.0):
    """One outer step with the backlog bypass, in float64, from its definition.

    `uploads` is a list of (decoded tensors, keys sent sparse); `stale` the part of
    each upload that is backlog; `cap` the bound on the bypass step of a tensor
    relative to the tensor's norm (0: none), what exceeds it going to the momentum."""
    kappa = eta / (1.0 - beta)
    w_next, v_next = {}, {}
    for key, weight in w.items():
        w64 = weight.double()
        fresh = torch.zeros_like(w64)
        backlog = torch.zeros_like(w64)
        for (decoded, sparse), share, part in zip(uploads, shares, stale):
            part = part if key in sparse else 0.0
            fresh += share * (1.0 - part) * decoded[key].double()
            backlog += share * part * decoded[key].double()
        step, bound = kappa * float(backlog.norm()), cap * float(w64.norm())
        if cap > 0.0 and step > bound:
            moved = backlog * (1.0 - bound / step)
            fresh, backlog = fresh + moved, backlog - moved
        v = w64 + eta * fresh
        previous = v_prev[key].double() if v_prev is not None else w64
        new = (1.0 + beta) * v - beta * previous
        new, v = new + kappa * backlog, v + kappa * backlog
        if wd > 0.0 and weight.ndim >= 2:
            new, v = new * (1.0 - wd), v * (1.0 - wd)
        w_next[key], v_next[key] = new, v
    return w_next, v_next


def close(got: torch.Tensor, want: torch.Tensor, what: str, rel: float = 4.0e-6) -> None:
    error = (got.double() - want.double()).abs()
    bound = rel * (1.0 + want.double().abs())
    assert bool((error <= bound).all()), f"{what}: off by up to {float(error.max()):.3g}"


def pooled_share(norms: list[tuple[float, float]], shares: list[float]) -> float:
    fresh = math.sqrt(sum(s * d * d for s, (d, _) in zip(shares, norms)))
    carried = math.sqrt(sum(s * c * c for s, (_, c) in zip(shares, norms)))
    return carried / (fresh + carried)


def leftovers(state_dir: Path) -> list[str]:
    return sorted(p.name for p in state_dir.iterdir()
                  if p.name.endswith((".next", ".tmp", ".commit")))


# --- bookkeeping ------------------------------------------------------------------


@check("the backlog ratio: pooled, per site, absent norms, and its bound")
def _():
    here = Path(".")
    items = [contribution("a", here, 0, delta_norm=1.0, carried_norm=3.0),
             contribution("b", here, 0, delta_norm=2.0, carried_norm=2.0),
             contribution("c", here, 0)]                       # reported nothing
    shares = [0.5, 0.25, 0.25]
    assert backlog_shares(items, shares, "off") == [0.0, 0.0, 0.0]
    site = backlog_shares(items, shares, "site")
    assert site == [0.75, 0.5, 0.0], site
    pooled = backlog_shares(items, shares, "pooled")
    want = pooled_share([(1.0, 3.0), (2.0, 2.0)], [0.5, 0.25])
    assert pooled[2] == 0.0 and abs(pooled[0] - want) < 1e-12 and pooled[0] == pooled[1]

    # A site with no residual yet has no backlog; a first round has none anywhere.
    first = [contribution("a", here, 0, delta_norm=1.0, carried_norm=0.0)]
    assert backlog_shares(first, [1.0], "pooled") == [0.0]
    assert backlog_shares(first, [1.0], "site") == [0.0]

    # Norms that are not usable numbers count as not reported, never as a ratio.
    for bad in (float("nan"), float("inf"), -1.0):
        odd = [contribution("a", here, 0, delta_norm=1.0, carried_norm=bad),
               contribution("b", here, 0, delta_norm=bad, carried_norm=1.0),
               contribution("c", here, 0, delta_norm=0.0, carried_norm=5.0)]
        for mode in ("pooled", "site"):
            assert backlog_shares(odd, [0.4, 0.3, 0.3], mode) == [0.0, 0.0, 0.0], (bad, mode)

    # Momentum is never switched off entirely by a site's word.
    huge = [contribution("a", here, 0, delta_norm=1e-9, carried_norm=1e9)]
    for mode in ("pooled", "site"):
        assert backlog_shares(huge, [1.0], mode) == [BACKLOG_MAX_SHARE]
    try:
        backlog_shares(items, shares, "sometimes")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown mode was accepted")


def run_rounds(root: Path, mode: str, kinds: list[str], *, rounds: int = 5,
               wd: float = 0.0, options: dict | None = None,
               reopen: bool = False, cap: float = 0.0) -> GlobalState:
    """Merge `rounds` rounds with invented norms and hold each to the reference."""
    state = new_state(root, **(options or {}))
    weights = [1000.0 + 500.0 * i for i in range(len(kinds))]
    shares = [w / sum(weights) for w in weights]
    for index in range(rounds):
        if reopen:
            state = GlobalState(root / "state", **(options or {}))
        w = tensors_of(state.global_path)
        v_prev = tensors_of(state.momentum_path) if state.momentum_path.is_file() else None
        items, uploads, norms = [], [], []
        for site, kind in enumerate(kinds):
            path = write_upload(root / f"d{index}-{site}.pww", update(100 * index + site),
                                base_round=index, kind=kind, cluster=f"site{site}")
            uploads.append((tensors_of(path), sparse_keys_of(path)))
            # The first round carries nothing; an int8 site never reports a residual.
            pair = (1.0 + site, 0.0 if index == 0 else 2.0 + index + site)
            norms.append(pair)
            items.append(contribution(
                f"site{site}", path, index, weights[site], delta_norm=pair[0],
                carried_norm=pair[1] if kind == "sparse" else -1.0))
        sparse_sites = [i for i, kind in enumerate(kinds) if kind == "sparse"]
        if mode == "off" or index == 0 or not sparse_sites:
            stale = [0.0] * len(kinds)
        elif mode == "site":
            stale = [norms[i][1] / sum(norms[i]) if i in sparse_sites else 0.0
                     for i in range(len(kinds))]
        else:
            ratio = pooled_share([norms[i] for i in sparse_sites],
                                 [shares[i] for i in sparse_sites])
            stale = [ratio if i in sparse_sites else 0.0 for i in range(len(kinds))]
        state.merge(items, server_learning_rate=ETA, server_momentum=BETA,
                    outer_wd_factor=wd, max_weight_growth=1.0e3, backlog=mode,
                    backlog_cap=cap)
        assert state.round == index + 1 and not leftovers(state.dir)
        told = state.last_backlog_shares
        if any(stale):
            assert all(abs(told[f"site{i}"] - stale[i]) < 1e-12 for i in range(len(kinds)))
        else:
            assert told == {}, told
        want_w, want_v = reference_step(w, v_prev, uploads, shares, stale, wd=wd, cap=cap)
        if any(stale):
            took = state.last_backlog_step
            assert took["tensors"] == len(SPARSE_KEYS), took
            if cap > 0.0:
                assert took["step_rel"] <= cap * (1.0 + 1e-6), took
        got_w, got_v = tensors_of(state.global_path), tensors_of(state.momentum_path)
        for key in SHAPES:
            close(got_w[key], want_w[key], f"{mode} round {index + 1} model {key}")
            close(got_v[key], want_v[key], f"{mode} round {index + 1} iterate {key}")
    return state


@check("the merged model and iterate are the definition's, round after round")
def _():
    for mode in ("pooled", "site"):
        with scratch() as tmp:
            run_rounds(Path(tmp), mode, ["sparse", "sparse", "sparse"])
        with scratch() as tmp:
            run_rounds(Path(tmp), mode, ["sparse", "sparse"], wd=1.0e-3)


@check("the bypass step on a tensor is held to a fraction of the tensor's norm")
def _():
    """What exceeds the bound goes to the momentum; nothing of an upload is lost."""
    for cap in (0.005, 0.001):
        for mode in ("pooled", "site"):
            with scratch() as tmp:
                state = run_rounds(Path(tmp), mode, ["sparse", "sparse", "sparse"],
                                   wd=1.0e-3, cap=cap)
                assert state.last_backlog_step["capped"] > 0, \
                    "the bound never applied: the case tests nothing"
    # A bound next to nothing is the ordinary momentum step.
    with scratch() as tmp:
        root = Path(tmp)
        results = []
        for label, kwargs in (("plain", {}), ("bound", {"backlog": "pooled",
                                                         "backlog_cap": 1.0e-12})):
            (root / label).mkdir()
            state = new_state(root / label)
            for index in range(3):
                paths = [write_upload(root / label / f"d{index}-{s}.pww",
                                      update(10 * index + s), base_round=index)
                         for s in range(2)]
                state.merge([contribution(f"s{s}", paths[s], index, delta_norm=1.0,
                                          carried_norm=4.0) for s in range(2)],
                            server_learning_rate=ETA, server_momentum=BETA, **kwargs)
            results.append(tensors_of(state.global_path))
        for key in SHAPES:
            close(results[1][key], results[0][key], f"bound of nothing {key}")
    with scratch() as tmp:
        state = new_state(Path(tmp))
        path = write_upload(Path(tmp) / "d.pww", update(1), base_round=0)
        for bad in (-0.1, float("nan"), float("inf")):
            try:
                state.merge([contribution("a", path, 0, delta_norm=1.0, carried_norm=2.0),
                             contribution("b", path, 0, delta_norm=1.0, carried_norm=2.0)],
                            server_learning_rate=ETA, server_momentum=BETA,
                            backlog="pooled", backlog_cap=bad)
            except ValueError:
                assert state.round == 0 and not leftovers(state.dir)
            else:
                raise AssertionError(f"a bound of {bad} was accepted")


@check("an int8 site in the round has no backlog and is not counted in the ratio")
def _():
    for mode in ("pooled", "site"):
        with scratch() as tmp:
            run_rounds(Path(tmp), mode, ["sparse", "int8", "sparse"])


@check("tensors a site sends whole take the ordinary momentum step")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        twins = []
        for mode in ("off", "pooled"):
            (root / mode).mkdir()
            state = new_state(root / mode)
            for index in range(3):
                path = write_upload(root / mode / f"d{index}.pww", update(index),
                                    base_round=index)
                assert "norm.scale" not in sparse_keys_of(path)
                state.merge([contribution("a", path, index, delta_norm=1.0,
                                          carried_norm=4.0),
                             contribution("b", path, index, delta_norm=1.0,
                                          carried_norm=4.0)],
                            server_learning_rate=ETA, server_momentum=BETA, backlog=mode)
            twins.append((tensors_of(state.global_path), tensors_of(state.momentum_path)))
        (off_w, off_v), (on_w, on_v) = twins
        assert torch.equal(off_w["norm.scale"], on_w["norm.scale"])
        assert torch.equal(off_v["norm.scale"], on_v["norm.scale"])
        assert not torch.equal(off_w["emb.weight"], on_w["emb.weight"])


@check("off, without momentum, or without reported norms, not one bit changes")
def _():
    cases = {
        "off": dict(backlog="off", beta=BETA, norms=(1.0, 4.0)),
        "no momentum": dict(backlog="pooled", beta=0.0, norms=(1.0, 4.0)),
        "no norms": dict(backlog="pooled", beta=BETA, norms=(0.0, 0.0)),
        "nothing carried": dict(backlog="site", beta=BETA, norms=(1.0, 0.0)),
    }
    for name, case in cases.items():
        with scratch() as tmp:
            root = Path(tmp)
            results = []
            for label in ("plain", "option"):
                (root / label).mkdir()
                state = new_state(root / label)
                for index in range(3):
                    paths = [write_upload(root / label / f"d{index}-{s}.pww",
                                          update(10 * index + s), base_round=index)
                             for s in range(2)]
                    kwargs = {} if label == "plain" else {"backlog": case["backlog"],
                                                          "backlog_cap": 0.0}
                    norms = (0.0, 0.0) if label == "plain" else case["norms"]
                    state.merge([contribution(f"s{s}", paths[s], index,
                                              delta_norm=norms[0], carried_norm=norms[1])
                                 for s in range(2)],
                                server_learning_rate=ETA, server_momentum=case["beta"],
                                **kwargs)
                    assert state.last_backlog_shares == {}, (name, label)
                results.append((tensors_of(state.global_path),
                                tensors_of(state.momentum_path)))
            for key in SHAPES:
                assert torch.equal(results[0][0][key], results[1][0][key]), (name, key)
                assert torch.equal(results[0][1][key], results[1][1][key]), (name, key)


TOTAL = 2.0e-4
"""Float32 rounding of 150 outer steps on weights of order one, against a total
movement of about kappa * 0.01. A part counted twice or dropped is off by 0.07."""


@check("every delta gets the momentum's whole gain once, whichever part it was in")
def _():
    """One upload, then rounds of nothing. With no backlog the model creeps to
    w0 + kappa*mean over about 1/(1-beta) rounds; the backlog part is there after
    the first round and is not carried on by the iterate."""
    zeros = {key: torch.zeros(shape) for key, shape in SHAPES.items()}
    ends = {}
    tight = 0.02            # a bound this impulse exceeds on every sparse tensor
    for carried, cap in ((0.0, 0.0), (3.0, 0.0), (1.0e9, 0.0), (3.0, tight)):
        with scratch() as tmp:
            root = Path(tmp)
            state = new_state(root)
            w0 = tensors_of(state.global_path)
            path = write_upload(root / "impulse.pww", update(5), base_round=0)
            sent = tensors_of(path)
            items = [contribution(name, path, 0, delta_norm=1.0, carried_norm=carried)
                     for name in ("a", "b")]
            state.merge(items, server_learning_rate=ETA, server_momentum=BETA,
                        backlog="pooled", backlog_cap=cap)
            part = min(BACKLOG_MAX_SHARE, carried / (1.0 + carried))
            first = tensors_of(state.global_path)
            for key in SPARSE_KEYS:
                if cap > 0.0:
                    # Bounded: the first step is smaller, the total below is not.
                    assert state.last_backlog_step["capped"] == len(SPARSE_KEYS)
                    continue
                gain = ETA * (1.0 + BETA) * (1.0 - part) + KAPPA * part
                close(first[key], w0[key].double() + gain * sent[key].double(),
                      f"carried {carried}: first step of {key}")
            rounds = 150
            for index in range(1, rounds):
                quiet = write_upload(root / "quiet.pww", zeros, base_round=index)
                state.merge([contribution(name, quiet, index) for name in ("a", "b")],
                            server_learning_rate=ETA, server_momentum=BETA,
                            backlog="pooled", backlog_cap=cap)
            end = tensors_of(state.global_path)
            iterate = tensors_of(state.momentum_path)
            for key in SHAPES:
                close(end[key], w0[key].double() + KAPPA * sent[key].double(),
                      f"carried {carried}: total of {key}", rel=TOTAL)
                close(iterate[key], end[key], f"carried {carried}: iterate {key}",
                      rel=TOTAL)
            ends[(carried, cap)] = end
    for key in SHAPES:
        close(ends[(0.0, 0.0)][key], ends[(3.0, 0.0)][key], f"same total {key}",
              rel=2 * TOTAL)
        close(ends[(0.0, 0.0)][key], ends[(3.0, tight)][key],
              f"same total under the bound {key}", rel=2 * TOTAL)


# --- durability -------------------------------------------------------------------


@check("a central node restarted between rounds merges to the same tensors")
def _():
    with scratch() as tmp:
        for label in ("a", "b"):
            (Path(tmp) / label).mkdir()
        through = run_rounds(Path(tmp) / "a", "pooled", ["sparse", "sparse"], rounds=4)
        again = run_rounds(Path(tmp) / "b", "pooled", ["sparse", "sparse"], rounds=4,
                           reopen=True)
        for name in ("global.pww", "momentum.pww"):
            one, two = tensors_of(through.dir / name), tensors_of(again.dir / name)
            for key in SHAPES:
                assert torch.equal(one[key], two[key]), (name, key)


@check("a central node killed at any rename of such a merge resumes on one round")
def _():
    options = dict(wire_dtype=torch.bfloat16, global_delta_wire=True)
    files = ("global.pww", "momentum.pww", "global-wire.pww", "global-delta-wire.pww")

    def items(root: Path, index: int) -> list[Contribution]:
        paths = [write_upload(root / f"u{index}-{s}.pww", update(10 * index + s),
                              base_round=index) for s in range(2)]
        return [contribution(f"s{s}", paths[s], index, delta_norm=1.0 + s,
                             carried_norm=0.0 if index == 0 else 3.0)
                for s in range(2)]

    def merge(state: GlobalState, root: Path, index: int) -> None:
        state.merge(items(root, index), server_learning_rate=ETA,
                    server_momentum=BETA, backlog="pooled")

    for crash_after in (None, 0, 1, 2, 3, 4):
        with scratch() as tmp:
            root = Path(tmp)
            state = new_state(root, **options)
            for index in range(2):
                merge(state, root, index)
            before = tensors_of(state.dir / "global.pww")
            shutil.copytree(state.dir, root / "twin")
            twin = GlobalState(root / "twin", **options)
            merge(twin, root, 2)
            assert twin.last_backlog_shares, "the twin's round had no backlog"
            after = {name: tensors_of(root / "twin" / name) for name in files}

            real_replace, calls = os.replace, [0]

            def dying_replace(src, dst):
                if str(src).endswith(".next") or str(src).endswith(gs.COMMIT_NAME):
                    if calls[0] == crash_after:
                        raise KeyboardInterrupt("killed")
                    calls[0] += 1
                return real_replace(src, dst)

            gs.os.replace = dying_replace
            try:
                merge(state, root, 2)
            except KeyboardInterrupt:
                pass
            finally:
                gs.os.replace = real_replace
            again = GlobalState(root / "state", **options)
            assert again.round == 3, (crash_after, again.round)
            assert not leftovers(again.dir), crash_after
            for name in files:
                got = tensors_of(again.dir / name)
                for key in SHAPES:
                    assert torch.equal(got[key], after[name][key]), (crash_after, name, key)
            assert any(not torch.equal(before[key], after["global.pww"][key])
                       for key in SHAPES)


@check("a round with a backlog is merged densely where rounds can be recorded sparse")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        state = new_state(root, sparse_rounds=True, replicated_outer=True)
        state.sparse.outer_capable.update({"site0", "site1"})
        w = tensors_of(state.global_path)
        paths = [write_upload(root / f"d{s}.pww", update(s), base_round=0,
                              cluster=f"site{s}") for s in range(2)]
        uploads = [(tensors_of(p), sparse_keys_of(p)) for p in paths]
        items = [contribution(f"site{s}", paths[s], 0, delta_norm=1.0,
                              carried_norm=3.0) for s in range(2)]
        # The control: the same round without the option is one a manifest carries.
        shutil.copytree(root / "state", root / "twin")
        twin = GlobalState(root / "twin", sparse_rounds=True, replicated_outer=True)
        twin.sparse.outer_capable.update({"site0", "site1"})
        twin.merge(items, server_learning_rate=ETA, server_momentum=BETA)
        assert twin.round == 1 and twin.sparse.active, \
            "the control round was not recorded as a sparse round"
        state.merge(items, server_learning_rate=ETA, server_momentum=BETA,
                    backlog="pooled")
        assert state.round == 1 and not state.sparse.active, \
            "the round was recorded as a sparse round"
        want_w, want_v = reference_step(w, None, uploads, [0.5, 0.5], [0.75, 0.75],
                                        cap=BACKLOG_CAP)
        got_w, got_v = tensors_of(state.global_path), tensors_of(state.momentum_path)
        for key in SHAPES:
            close(got_w[key], want_w[key], f"model {key}")
            close(got_v[key], want_v[key], f"iterate {key}")


# --- rounds: real round clients, the real strategy --------------------------------

RUN_ID = "mom"
STEPS, SEQ_LEN = 4, 8


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(24, 256))
        self.small = nn.Parameter(torch.zeros(4, 8))


def site_update(seed: int, scale: float = 1e-3) -> dict:
    gen = torch.Generator().manual_seed(seed)
    return {key: torch.randn(param.shape, generator=gen) * scale
            for key, param in Net().named_parameters()}


class Store:
    def __init__(self, root: Path) -> None:
        self.root = root

    def get(self, name: str, path) -> int:
        shutil.copyfile(self.root / name, path)
        return Path(path).stat().st_size

    def put(self, name: str, path) -> int:
        shutil.copyfile(path, self.root / name)
        return Path(path).stat().st_size


class Phase:
    """The part of the trainer the round client calls: one phase adds `update`."""

    def __init__(self, dump: Path, cluster: str) -> None:
        self.trainer = types.SimpleNamespace(model_parts=[Net()])
        self.job_config = types.SimpleNamespace(
            flower=types.SimpleNamespace(wire_dtype="sparseloco"),
            darl=types.SimpleNamespace(cluster_id=cluster, site=cluster, token="",
                                       use_proxy=False),
            job=types.SimpleNamespace(dump_folder=str(dump)),
            training=types.SimpleNamespace(seq_len=SEQ_LEN),
        )
        self.inner_steps = STEPS
        self.update: dict = {}

    def set_pending_tag(self, tag) -> None: ...
    def set_grad_accum(self, value) -> None: ...
    def set_token_lr_mult(self, *args) -> None: ...
    def decay_inner_momentum(self) -> None: ...
    def align_to_global_step(self, step) -> None: ...

    def dp_degree(self) -> int:
        return 1

    def _accum_steps(self) -> int:
        return 1

    def run_inner_phase(self) -> dict:
        with torch.no_grad():
            for key, param in self.trainer.model_parts[0].named_parameters():
                param.add_(self.update[key])
        return {"loss": 2.0, "steps": STEPS, "tokens": STEPS * SEQ_LEN,
                "exhausted": False, "tokens_per_s": 1.0, "blocks_committed": 1,
                "seconds": 1.0}


class Site:
    def __init__(self, root: Path, cluster: str, store: Store) -> None:
        self.root, self.cluster, self.store = root, cluster, store
        self.sent = {key: torch.zeros_like(t) for key, t in site_update(0).items()}
        self.intended = {key: torch.zeros_like(t) for key, t in site_update(0).items()}
        self.start()

    def start(self) -> None:
        """A site process starting: nothing carries over but the dump folder."""
        self.phase = Phase(self.root / self.cluster, self.cluster)
        self.client = DiLoCoRoundClient(self.phase)
        self.client._client_for = lambda config: self.store

    def fit(self, config: dict, seed: int):
        self.last = site_update(seed)
        self.phase.update = {key: t.clone() for key, t in self.last.items()}
        return self.client.fit(config)

    def residual(self, base_round: int, merged_round: int) -> dict:
        state = self.client._error_feedback(RUN_ID)
        state.begin_round(base_round, merged_round)
        if not state.path.is_file():
            return {}
        with TensorFile(state.path) as handle:
            return {key: handle.get(key, torch.float32) for key in handle.keys}


class Lab:
    """Three sites, a blob directory, and `FedMom` over a `GlobalState`."""

    def __init__(self, root: Path, mode: str = "pooled", *, cap: float = BACKLOG_CAP,
                 ef_decay: float = 1.0, warmup: int = 0) -> None:
        self.cap, self.ef_decay, self.warmup = cap, ef_decay, warmup
        self.root = root
        self.blobs = root / "blobs"
        self.blobs.mkdir()
        init = {key: t.clone() for key, t in site_update(999, scale=0.02).items()}
        write_state_dict(root / "init.pww", init)
        self.mode = mode
        self.state = GlobalState(root / "state")
        self.state.initialise_from_file(root / "init.pww")
        self.strategy = self.make_strategy()
        self.store = Store(self.blobs)
        self.sites = {name: Site(root, name, self.store) for name in ("a", "b", "c")}
        self.seed = 0
        self.checked = 0
        self.publish()

    def make_strategy(self):
        from pww.central.strategy import FedMom

        return FedMom(state=self.state, blob_root=self.blobs, blob_url="http://vm:1",
                      run_id=RUN_ID, keep_rounds=0, server_learning_rate=ETA,
                      server_momentum=BETA, sparse_backlog=self.mode,
                      sparse_backlog_cap=self.cap, sparse_ef_decay=self.ef_decay,
                      momentum_warmup_rounds=self.warmup)

    def restart_central(self) -> None:
        self.state = GlobalState(self.root / "state")
        self.strategy = self.make_strategy()

    def publish(self) -> None:
        name = proto.global_blob(RUN_ID, self.state.round)
        if not (self.blobs / name).is_file():
            shutil.copyfile(self.state.global_path, self.blobs / name)

    def config(self, cluster: str) -> dict:
        record = self.state.clusters.get(cluster)
        config = {proto.ROUND: self.state.round, proto.RUN_ID: RUN_ID, proto.BLOB_URL: "x",
                  proto.GLOBAL_BLOB: proto.global_blob(RUN_ID, self.state.round),
                  DELTA_MERGED_ROUND: (record.last_merged_base_round
                                       if record is not None else -1)}
        self.strategy._attach_ef_decay(config)      # as `configure_fit` does
        return config

    def round(self, training: tuple[str, ...] = ("a", "b", "c"),
              withheld: tuple[str, ...] = ()) -> dict:
        """One round. `training` sites fit and upload; the results of `withheld`
        ones never reach the merge (they arrived after the round closed)."""
        from pww.central.roundtypes import FitRes

        base = self.state.round
        w = tensors_of(self.state.global_path)
        v_prev = (tensors_of(self.state.momentum_path)
                  if self.state.momentum_path.is_file() else None)
        results, merged, reported = [], [], {}
        uploads, norms = [], []
        for name in training:
            self.seed += 1
            tokens, metrics = self.sites[name].fit(self.config(name), self.seed)
            reported[name] = metrics
            if name in withheld:
                continue
            merged.append(name)
            results.append((None, FitRes(num_examples=tokens, metrics=metrics)))
            # Read now: the strategy prunes a round's uploads once it has merged.
            path = self.blobs / metrics[proto.DELTA_BLOB]
            uploads.append((tensors_of(path), sparse_keys_of(path)))
            norms.append((float(metrics["delta_norm"]), float(metrics["ef_carried_norm"])))
        ok, _ = self.strategy.aggregate_fit(base + 1, results, [])
        assert ok is True and self.state.round == base + 1
        assert self.state.last_merged_clusters == merged
        for name, (decoded, _) in zip(merged, uploads):
            site = self.sites[name]
            for key in decoded:
                site.sent[key] += decoded[key]
                site.intended[key] += site.last[key]
        shares = [1.0 / len(merged)] * len(merged)
        solo = len(merged) == 1
        plain = solo or base < self.warmup
        if plain or self.mode == "off" or not any(c > 0.0 for _, c in norms):
            stale = [0.0] * len(merged)
        elif self.mode == "site":
            stale = [c / (d + c) for d, c in norms]
        else:
            stale = [pooled_share(norms, shares)] * len(merged)
        told = self.state.last_backlog_shares
        assert set(told) == (set(merged) if any(stale) else set()), (told, merged)
        want_w, want_v = reference_step(
            w, v_prev, uploads, shares, stale, cap=self.cap,
            eta=1.0 if solo else ETA, beta=0.0 if plain else BETA)
        got_w = tensors_of(self.state.global_path)
        got_v = tensors_of(self.state.momentum_path)
        for key in got_w:
            close(got_w[key], want_w[key], f"round {base + 1} model {key}")
            close(got_v[key], want_v[key], f"round {base + 1} iterate {key}")
        self.checked += 1 if any(stale) else 0
        self.publish()
        return {"stale": stale, "norms": dict(zip(merged, norms)), "reported": reported}

    def site_gap(self, name: str) -> float:
        """How far (what the site's merged uploads decode to + the residual it
        holds) is from the sum of its merged deltas, in units of one delta."""
        site = self.sites[name]
        record = self.state.clusters.get(name)
        held = site.residual(self.state.round,
                             record.last_merged_base_round if record else -1)
        gap = sum(float((site.sent[key] + held.get(key, 0.0) - site.intended[key])
                        .double().pow(2).sum()) for key in site.sent)
        unit = sum(float(t.double().pow(2).sum()) for t in site_update(1).values())
        return (gap / unit) ** 0.5


@check("rounds: the sites' own norms drive the split, and each merge is the definition's")
def _():
    for mode in ("pooled", "site"):
        with scratch() as tmp:
            lab = Lab(Path(tmp), mode)
            first = lab.round()
            assert first["stale"] == [0.0, 0.0, 0.0], "a first round has no backlog"
            for index in range(5):
                out = lab.round()
                assert all(0.0 < part < BACKLOG_MAX_SHARE for part in out["stale"]), out
                for name, (fresh, carried) in out["norms"].items():
                    # What the site reports as carried is the residual it holds.
                    assert fresh > 0.0 and carried > 0.0, (name, fresh, carried)
            assert lab.checked == 5
            for name in lab.sites:
                assert lab.site_gap(name) < 0.02, (mode, name, lab.site_gap(name))


@check("rounds: a site that misses a round, and a round merged without a site")
def _():
    with scratch() as tmp:
        lab = Lab(Path(tmp), "pooled")
        lab.round()
        lab.round()
        held_by_c = float(lab.round()["reported"]["c"]["ef_norm"])

        # c sits a round out: the ratio is the other two sites', the model moves by
        # their uploads alone, and c's residual waits for it.
        out = lab.round(training=("a", "b"))
        assert set(lab.state.last_backlog_shares) == {"a", "b"}
        want = pooled_share([out["norms"]["a"], out["norms"]["b"]], [0.5, 0.5])
        assert abs(lab.state.last_backlog_shares["a"] - want) < 1e-9

        back = lab.round()
        carried_back = back["norms"]["c"][1]
        assert abs(carried_back - held_by_c) < 1e-6 * held_by_c, \
            "c did not come back with the residual of its last merged round"

        # b trains and uploads, and the round is merged without it: its residual
        # of that round is not the one it carries next, and the central node
        # never counted its norms.
        out = lab.round(withheld=("b",))
        assert set(lab.state.last_backlog_shares) == {"a", "c"}
        unmerged = float(out["reported"]["b"]["ef_norm"])
        after = lab.round()
        carried_b = after["norms"]["b"][1]
        assert abs(carried_b - unmerged) > 1e-6 * unmerged, \
            "b carried the residual of an upload that was not merged"
        assert abs(carried_b - float(out["reported"]["b"]["ef_carried_norm"])) \
            < 1e-6 * carried_b, "b did not fall back to the residual it held before"

        # Two sites out: a solo round is a plain step whatever the option says.
        lab.round(training=("a",))
        assert lab.state.last_backlog_shares == {}
        lab.round()
        for name in lab.sites:
            assert lab.site_gap(name) < 0.03, (name, lab.site_gap(name))


@check("rounds: site and central node restarted mid-run, the bookkeeping holds")
def _():
    with scratch() as tmp:
        lab = Lab(Path(tmp), "pooled")
        for _ in range(3):
            lab.round()
        lab.restart_central()
        lab.sites["a"].start()                      # a new process: only files remain
        out = lab.round()
        assert all(part > 0.0 for part in out["stale"]), out
        assert out["norms"]["a"][1] > 0.0, "the restarted site lost its residual"
        lab.restart_central()
        lab.round()
        assert lab.checked >= 4
        for name in lab.sites:
            assert lab.site_gap(name) < 0.02, (name, lab.site_gap(name))


@check("rounds: with the option off the strategy merges as it always did")
def _():
    with scratch() as tmp:
        lab = Lab(Path(tmp), "off")
        for _ in range(4):
            out = lab.round()
            assert out["stale"] == [0.0, 0.0, 0.0]
            assert lab.state.last_backlog_shares == {}
        assert lab.checked == 0


@check("rounds: the remainder factor follows the outer step and the sites obey it")
def _():
    from pww.central.strategy import FedMom

    with scratch() as tmp:
        root = Path(tmp)
        (root / "b").mkdir()
        state = new_state(root)

        def strategy(**kw):
            return FedMom(state=state, blob_root=root / "b", blob_url="http://vm:1",
                          run_id="t", server_learning_rate=ETA, server_momentum=BETA, **kw)

        # Off: nothing is announced and a site keeps its own setting.
        config: dict = {}
        strategy()._attach_ef_decay(config)
        assert proto.EF_BETA not in config
        # Warm-up rounds are plain averaging: the remainder is kept whole.
        warm = strategy(sparse_ef_decay=0.5, momentum_warmup_rounds=3)
        assert warm.ef_decay_for_round() == 1.0
        # An annealed step: the factor moves to 1 with the momentum.
        annealed = strategy(sparse_ef_decay=0.5, outer_anneal_tokens=1000.0)
        for tokens, want in ((0, 0.5), (500, 0.75), (1000, 1.0), (5000, 1.0)):
            state.total_tokens = tokens
            assert abs(annealed.ef_decay_for_round() - want) < 1e-9, (tokens, want)
        state.total_tokens = 0
        # No momentum configured: nothing to follow.
        plain = FedMom(state=state, blob_root=root / "b", blob_url="http://vm:1",
                       run_id="t", server_learning_rate=1.0, server_momentum=0.0,
                       sparse_ef_decay=0.5)
        assert plain.ef_decay_for_round() == 1.0
        for bad in (-0.1, 1.5):
            try:
                strategy(sparse_ef_decay=bad)
            except ValueError:
                continue
            raise AssertionError(f"sparse_ef_decay {bad} was accepted")
        for bad in (-1.0, float("nan")):
            try:
                strategy(sparse_backlog="pooled", sparse_backlog_cap=bad)
            except ValueError:
                continue
            raise AssertionError(f"sparse_backlog_cap {bad} was accepted")

    with scratch() as tmp:
        lab = Lab(Path(tmp), "pooled", ef_decay=0.5, warmup=2)
        held = {}
        for index in range(5):
            out = lab.round()
            for name in lab.sites:
                carried = float(out["reported"][name]["ef_carried_norm"])
                if index == 0:
                    assert carried == 0.0
                else:
                    # Whole through the warm-up (merge rounds 0 and 1), halved after.
                    factor = 1.0 if index < 2 else 0.5
                    assert abs(carried - factor * held[name]) < 1e-6 * held[name], \
                        (index, name, carried, held[name])
                held[name] = float(out["reported"][name]["ef_norm"])
            assert (out["stale"] == [0.0] * 3) == (index < 2), (index, out["stale"])
        assert lab.checked == 3

        # A factor that is not one is ignored, not obeyed and not fatal.
        site = lab.sites["a"]
        for bad in ("x", -0.5, 3.0, float("nan")):
            assert site.client._round_ef_beta({proto.EF_BETA: bad}) == site.client.ef_beta
        assert site.client._round_ef_beta({}) == site.client.ef_beta
        assert site.client._round_ef_beta({proto.EF_BETA: 0.25}) == 0.25


@check("the strategy refuses an unknown mode when it is built")
def _():
    from pww.central.strategy import FedMom

    with scratch() as tmp:
        root = Path(tmp)
        (root / "blobs").mkdir()
        state = new_state(root)
        try:
            FedMom(state=state, blob_root=root / "blobs", blob_url="http://vm:1",
                   run_id="t", sparse_backlog="sometimes")
        except ValueError:
            return
        raise AssertionError("an unknown sparse_backlog was accepted")


def main() -> int:
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    if FAILED:
        print()
        for name, exc in FAILED:
            print(f"FAILED  {name}")
            print(f"        {type(exc).__name__}: {exc}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
