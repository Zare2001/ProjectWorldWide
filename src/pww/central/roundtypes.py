"""The plain values a round passes between the round driver and the strategy.

The driver (`httpround.run_rounds`) asks the strategy who trains and with what config,
collects each cluster's reply over HTTP, and hands the replies back for the merge.
Weights never travel in these: they go through the blob store, and a reply names the
blob it uploaded in its metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Union

Scalar = Union[bool, bytes, float, int, str]
Config = dict[str, Scalar]
Metrics = dict[str, Any]


@dataclass
class FitIns:
    """What one cluster is asked to do in a training round."""
    config: Config = field(default_factory=dict)


@dataclass
class EvaluateIns:
    """What one cluster is asked to do in an evaluation round."""
    config: Config = field(default_factory=dict)


@dataclass
class FitRes:
    """One cluster's reply to a training round. `num_examples` is tokens trained."""
    num_examples: int = 0
    metrics: Metrics = field(default_factory=dict)


@dataclass
class EvaluateRes:
    """One cluster's reply to an evaluation round."""
    loss: float = 0.0
    num_examples: int = 0
    metrics: Metrics = field(default_factory=dict)


class Client(Protocol):
    """A live cluster as the strategy sees it: only its id."""
    cid: str


class ClientManager(Protocol):
    """Who is live right now. `httpround.HttpClientManager` is the implementation."""

    def num_available(self) -> int: ...

    def sample(self, num_clients: int, min_num_clients: int | None = None) -> list[Any]: ...
