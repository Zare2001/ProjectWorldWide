"""The DARL span broadcast survives a long leader wait (two real processes, gloo).

REGRESSION. At the end of a pass the leader can sit in `LeaseSession.acquire` for
minutes ("pool drained" while another site finishes the last blocks mid-round), with
the followers waiting for it inside the span broadcast. On the default group that
wait was bounded by the CUDA watchdog (300 s) and the followers were SIGABRTed.
`darl_broadcast_group` moves the broadcast to a gloo group with the control plane's
budget. Here the default group's timeout stands in for the watchdog: 3 s, with the
leader waiting 6 s. The control run shows the test can fail.

    python3 tests/test_darl_broadcast_group.py
"""

from __future__ import annotations

import datetime
import os
import socket
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "torchtitan"))

DEFAULT_TIMEOUT_S = 3
LEADER_WAIT_S = 6


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _worker(rank: int, world: int, port: int, use_darl_group: bool, out: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=DEFAULT_TIMEOUT_S))
    result = "?"
    try:
        from pww.darl.space import BlockSpace
        from pww.darl.torch_data import DARLDataSource
        from pww.titan.darl_dataloader import darl_broadcast_group

        cfg = SimpleNamespace(comm=SimpleNamespace(train_timeout_seconds=15))
        group = darl_broadcast_group(cfg, dp_world_size=world) if use_darl_group else None
        if use_darl_group:
            assert group is not None, "dp == world must get a gloo group"
            # And the fallback: a DP layout that is not the whole world keeps the
            # default group rather than guessing which ranks to group.
            assert darl_broadcast_group(cfg, dp_world_size=world - 1) is None

        space = BlockSpace(num_samples=8, block_size=4)
        # Only `_broadcast` is exercised; the leader just has to hold *a* session.
        source = DARLDataSource(space, object() if rank == 0 else None, rank=rank,
                                world_size=world, group=group)
        if rank == 0:
            time.sleep(LEADER_WAIT_S)               # the drained-pool wait
            got = source._broadcast({"epoch": 2, "spans": []})
        else:
            got = source._broadcast(None)
        result = "ok" if got == {"epoch": 2, "spans": []} else f"wrong payload {got!r}"
    except Exception as exc:  # noqa: BLE001
        result = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
    finally:
        Path(out, f"rank{rank}").write_text(result)
        try:
            dist.destroy_process_group()
        except Exception:  # noqa: BLE001
            pass


def _run(use_darl_group: bool, tmp: str) -> dict[int, str]:
    for f in Path(tmp).glob("rank*"):
        f.unlink()
    ctx = mp.start_processes(_worker, args=(2, _free_port(), use_darl_group, tmp),
                             nprocs=2, join=False, start_method="spawn")
    deadline = time.monotonic() + 60
    while not ctx.join(timeout=1):
        if time.monotonic() > deadline:
            for p in ctx.processes:
                p.kill()
            break
    return {r: (Path(tmp, f"rank{r}").read_text() if Path(tmp, f"rank{r}").exists()
                else "no result (hung or killed)") for r in range(2)}


def main() -> int:
    import tempfile

    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        try:
            darl = _run(True, tmp)
            assert darl == {0: "ok", 1: "ok"}, darl
            print("  PASS  a leader wait longer than the default timeout survives on the "
                  "DARL gloo group")
        except Exception as exc:  # noqa: BLE001
            failed.append(exc)
            print(f"  FAIL  DARL group: {exc}")
        try:
            control = _run(False, tmp)
            assert control[1] != "ok", (
                f"control: the follower survived on the default group too ({control}); "
                "the test does not discriminate")
            print("  PASS  control: the same wait on the default group times the "
                  f"follower out ({control[1][:60]})")
        except Exception as exc:  # noqa: BLE001
            failed.append(exc)
            traceback.print_exc()
            print(f"  FAIL  control: {exc}")
    print(f"\n{2 - len(failed)} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
