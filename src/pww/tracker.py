"""Unified experiment tracker adapter supporting Weights & Biases, Hugging Face
Trackio, or both simultaneously.

Selected via ``PWW_TRACKER`` (or ``--tracker`` on the central aggregator):

    wandb     Weights & Biases only (default, preserves existing behaviour)
    trackio   Hugging Face Trackio only (local SQLite/Parquet, self-hosted
              ``TRACKIO_SERVER_URL`` + ``TRACKIO_WRITE_TOKEN``, or HF Space
              ``TRACKIO_SPACE_ID``)
    both      Fan out every ``log()`` call to both W&B and Trackio
    none      Disabled

Keeping this in one small module avoids forking ``third_party/torchtitan``:
the central aggregator calls ``init_tracker()`` directly, and
``pww.titan.wandb_metrics.install_metric_hooks()`` attaches a ``Trackio`` sink
to ``trainer.metrics_processor.logger`` whenever ``PWW_TRACKER`` includes
``trackio``.
"""

from __future__ import annotations

import atexit
import inspect
import os
from typing import Any

from .logging_utils import get_logger
from .wandb_utils import bind_axes

logger = get_logger("pww.tracker")

TRACKERS = ("wandb", "trackio", "both", "none")


def resolve_tracker(explicit: str | None = None, *, enable_wandb: bool = False,
                    enable_trackio: bool = False) -> str:
    """Resolve the active tracker backend from flags and environment."""
    if explicit:
        choice = explicit.strip().lower()
    else:
        env_choice = os.getenv("PWW_TRACKER", "").strip().lower()
        if env_choice:
            choice = env_choice
        elif enable_wandb and enable_trackio:
            choice = "both"
        elif enable_trackio or os.getenv("ENABLE_TRACKIO", "0") == "1":
            choice = "trackio"
        elif enable_wandb:
            choice = "wandb"
        else:
            choice = "none"
    if choice not in TRACKERS:
        raise ValueError(f"unknown tracker {choice!r}; expected one of {TRACKERS}")
    return choice


def _filter_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Pass only kwargs accepted by `fn` (unless it accepts `**kwargs`)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {k: v for k, v in kwargs.items() if v is not None}
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {k: v for k, v in kwargs.items() if v is not None}
    return {k: v for k, v in kwargs.items() if v is not None and k in params}


class TrackerRun:
    """Uniform `.log(payload, step=...)` / `.finish()` handle over 1 or 2 backends."""

    def __init__(self, handles: list[tuple[str, Any, Any]]) -> None:
        # Each entry is (backend_name, module, run_object_or_None)
        self._handles = handles
        self._finished = False

    @property
    def backends(self) -> list[str]:
        return [name for name, _, _ in self._handles]

    def log(self, payload: dict[str, Any], *, step: int | None = None) -> None:
        for name, mod, run in self._handles:
            try:
                target = run if (run is not None and hasattr(run, "log")) else mod
                if step is None:
                    target.log(payload)
                else:
                    target.log(payload, step=int(step))
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s log failed: %s", name, exc)

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        for name, mod, run in self._handles:
            try:
                if run is not None and hasattr(run, "finish"):
                    run.finish()
                elif hasattr(mod, "finish"):
                    mod.finish()
            except Exception as exc:  # noqa: BLE001
                logger.warning("%s finish failed: %s", name, exc)


def init_tracker(
    *,
    backend: str = "wandb",
    project: str | None = None,
    name: str | None = None,
    entity: str | None = None,
    config: dict[str, Any] | None = None,
    space_id: str | None = None,
    server_url: str | None = None,
    wandb_id_file: str | os.PathLike[str] | None = None,
) -> TrackerRun | None:
    """Initialize W&B, Trackio, or both. Returns None if disabled or unavailable.

    `wandb_id_file` makes the W&B run survive a restart of the process: the run id is
    kept in that file and the run is resumed under it, so a restarted aggregator
    continues its charts instead of opening a second run with the same name.
    """
    choice = backend.strip().lower()
    if choice == "none":
        return None
    if choice not in TRACKERS:
        raise ValueError(f"unknown tracker {choice!r}; expected one of {TRACKERS}")

    handles: list[tuple[str, Any, Any]] = []
    cfg = dict(config or {})

    if choice in ("wandb", "both"):
        try:
            import wandb

            wb_project = project or os.getenv("WANDB_PROJECT", "pww-diloco")
            wb_entity = entity or os.getenv("WANDB_ENTITY") or os.getenv("WANDB_TEAM") or None
            wb_name = name or os.getenv("WANDB_RUN_NAME", "central-aggregator")
            resume_kwargs: dict[str, Any] = {}
            if wandb_id_file is not None:
                id_path = os.fspath(wandb_id_file)
                try:
                    with open(id_path, encoding="utf-8") as fh:
                        wb_id = fh.read().strip()
                except OSError:
                    wb_id = ""
                if not wb_id:
                    wb_id = wandb.util.generate_id()
                    with open(id_path, "w", encoding="utf-8") as fh:
                        fh.write(wb_id + "\n")
                else:
                    logger.info("resuming WandB run %s (%s)", wb_id, id_path)
                resume_kwargs = {"id": wb_id, "resume": "allow"}
            wb_run = wandb.init(
                project=wb_project,
                entity=wb_entity,
                name=wb_name,
                config=cfg,
                **resume_kwargs,
            )
            bind_axes(wandb)
            handles.append(("wandb", wandb, wb_run))
            logger.info("WandB logging enabled (%s/%s)", wb_project, wb_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to initialize WandB: %s", exc)

    if choice in ("trackio", "both"):
        try:
            import trackio

            tr_project = (
                project
                or os.getenv("TRACKIO_PROJECT")
                or os.getenv("WANDB_PROJECT")
                or "pww-diloco"
            )
            tr_name = (
                name
                or os.getenv("TRACKIO_RUN_NAME")
                or os.getenv("WANDB_RUN_NAME")
                or "central-aggregator"
            )
            tr_space = space_id or os.getenv("TRACKIO_SPACE_ID") or None
            tr_server = server_url or os.getenv("TRACKIO_SERVER_URL") or None
            kwargs = _filter_kwargs(
                trackio.init,
                {
                    "project": tr_project,
                    "name": tr_name,
                    "config": cfg,
                    "space_id": tr_space,
                    "server_url": tr_server,
                },
            )
            tr_run = trackio.init(**kwargs)
            handles.append(("trackio", trackio, tr_run))
            dest = tr_server or tr_space or "local sqlite"
            logger.info("Trackio logging enabled (%s/%s -> %s)", tr_project, tr_name, dest)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to initialize Trackio: %s", exc)

    if not handles:
        return None
    tracker_run = TrackerRun(handles)
    atexit.register(tracker_run.finish)
    return tracker_run
