"""Checkpoint-directory housekeeping that does not need torchtitan.

torchtitan names checkpoints `step-<N>` and keeps the `keep_latest_k` with the
HIGHEST N. That equals "the newest" only while the step counter never moves back.
In a federation it does: a site is realigned to the run's global step, backwards by
one round whenever a round it trained was not merged, and by thousands of steps when
a run is forked or resumed from an older state. From then on every checkpoint the
site writes has a lower number than the ones already on disk and is purged seconds
after it is saved, so the directory keeps only checkpoints from a timeline the run
has left. Measured on a site realigned from step 38201 to 34913: nine rounds, nine
checkpoints written, none kept.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

_STEP_DIR = re.compile(r"^step-(\d+)$")


def checkpoints_ahead(folder: str | Path, step: int) -> list[Path]:
    """The `step-<N>` directories in `folder` with N greater than `step`."""
    root = Path(folder)
    if not root.is_dir():
        return []
    ahead = []
    for entry in root.iterdir():
        match = _STEP_DIR.match(entry.name)
        if match and entry.is_dir() and int(match.group(1)) > int(step):
            ahead.append(entry)
    return sorted(ahead, key=lambda p: int(_STEP_DIR.match(p.name).group(1)))


def drop_checkpoints_ahead(folder: str | Path, step: int) -> list[str]:
    """Remove the checkpoints numbered above `step`; returns the names removed.

    Call it immediately before writing the checkpoint for `step`: what is numbered
    above the step being saved was written before the counter moved back and would
    otherwise outrank, and so evict, the checkpoint about to be written.
    """
    removed = []
    for entry in checkpoints_ahead(folder, step):
        shutil.rmtree(entry, ignore_errors=True)
        if not entry.exists():
            removed.append(entry.name)
    return removed
