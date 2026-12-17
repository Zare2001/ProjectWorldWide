"""Central node / aggregator for multi-cluster training with the FedMom strategy.

This package contains:
  - server.py:      the aggregator entrypoint (round endpoint on port 29511).
  - httpround.py:   the HTTP round protocol the sites poll, and the round loop.
  - strategy.py:    FedMom (Huo et al., 2020): who trains, and the merge.
  - globalstate.py: the durable global model and the streamed outer step.
  - blobstore.py:   the HTTP store the weights travel through.
"""

from __future__ import annotations

from .strategy import FedMom

__all__ = ["FedMom"]
