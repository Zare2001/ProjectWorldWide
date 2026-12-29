# Concepts

This page explains the ideas behind ProjectWorldWide in plain terms. It assumes you know
how a neural network is trained, and nothing about federated or distributed training.
For commands, see [RUNBOOK.md](../RUNBOOK.md). For settings, see [RECIPES.md](RECIPES.md).

## The one-paragraph version

Several supercomputers each hold a copy of the same model. Each one trains its copy on
its own share of the data for a few minutes. Then all of them send what changed to a
small central server. The server averages the changes, applies them to a shared
"global" model, and sends the result back. Everyone continues from the new global model.
This repeats until the data runs out.

## Why not train normally?

Normal multi-GPU training averages gradients after **every step**. A step takes well
under a second, so the GPUs need a very fast link between them. Inside one supercomputer
that link exists. Between two supercomputers in different countries it does not: one
exchange takes longer than the step itself.

The fix is to exchange far less often. That is the idea of
[DiLoCo](https://arxiv.org/abs/2311.08105), which this project builds on.

## Sites, rounds and the two loops

- A **site** is one training job at one HPC centre: for example one LUMI node with
  8 GPU devices. Two jobs at the same centre count as two sites.
- A **round** is one cycle of "train locally, upload, merge, download".
- Training has two loops:

| | Inner loop | Outer loop |
|---|---|---|
| Where | Inside one site | On the central server |
| How often | Every step | Once per round (every *H* steps) |
| What it does | Normal training with AdamW or Muon | Combines the sites' results |
| Network | Local, fast interconnect | Internet, one upload and one download |

*H* is the number of inner steps per round. We use 200, which is about 5.5 minutes on a
LUMI node.

## What a site sends: the update

At the end of a round, a site does not send its whole model. It sends the **update**
(also called delta): the difference between its weights after local training and the
global model it started the round from.

Updates are compressed before upload:

- **8-bit (default).** Each number is stored in one byte instead of four. For the 0.6 B
  model that is 0.54 GiB per site per round.
- **Sparse (optional).** Only the largest few entries of each block of 256 are sent, in
  2 bits each. What was not sent is remembered at the site and added to the next round's
  update, so nothing is lost for good. This is about 13 times smaller.

## What the server does: the outer step

The server averages the updates of all sites that finished the round, weighted by how
many tokens each trained. Then it applies an **outer step**.

The simplest outer step is plain averaging: add the averaged update to the global model.
Plain averaging is what classic federated learning (FedAvg) does.

DiLoCo adds **outer momentum**. The server remembers the direction of previous rounds and
keeps moving that way, like a second, slower optimiser on top of the sites' own
optimisers. Two numbers control it:

- the **outer learning rate**: how much of the averaged update to apply (1.0 = all of it);
- the **outer momentum**: how much of the previous rounds' direction to keep (0 = none).

We write a setting as "0.7 / 0.9": outer learning rate 0.7, outer momentum 0.9. Over many
rounds an update is effectively applied with a gain of
*learning rate / (1 − momentum)*. For 0.7 / 0.9 that is 7. For 1.0 / 0.6 it is 2.5.
Too much gain overshoots; see [RESULTS.md](RESULTS.md).

## Who trains on what: data leasing (DARL)

If two sites ran the same training script, they would both read the same data, and the
run would be two copies of one job. A small **coordinator** on the central server
prevents this:

1. The corpus is cut into numbered blocks.
2. Before each round a site asks for blocks. The coordinator hands out blocks nobody else
   has and marks them **leased**.
3. When the site's update has been merged, the blocks are marked **committed**.
4. If a site dies, its leases expire and the blocks go back into the pool.

The result is that every block is trained exactly once, no matter how many sites join,
leave or crash.

## Sites come and go: elastic membership

HPC jobs wait in queues and are killed at their wall-time limit. A run that needs all
sites present at all times would rarely make progress. So:

- **The server merges whoever finished the round.** One site is enough.
- **A round with a single site uses plain averaging.** With nothing to average, outer
  momentum would only overshoot.
- **A site that joins later starts from the current global model.**
- **An update against an old global model is rejected.** A job that was killed and
  restarted hours later cannot damage the model with stale work.
- **The server saves its state after every merge**, so it can be restarted too.

## The learning-rate schedule

All sites follow the same schedule, driven by the server from the total number of tokens
trained so far: a short warm-up, a long constant phase, and a linear **cooldown** to 1%
of the peak rate over the last part of the run. Because the server drives it, a site
that joins late is at the right point of the schedule immediately.

## Glossary

| Term | Meaning |
|---|---|
| Site, cluster | One training job at one HPC centre |
| Round | Train locally for *H* steps, upload, merge, download |
| *H*, inner steps | Optimiser steps per round at each site |
| Inner optimiser | The optimiser a site uses locally: AdamW or Muon |
| Outer step | What the server does with the averaged update |
| Update, delta | A site's weights after the round minus the global model before it |
| Global model | The shared model kept by the server |
| Plain averaging, FedAvg | Outer step with learning rate 1 and no momentum |
| DiLoCo | Local training plus an outer step with Nesterov momentum |
| MuLoCo | DiLoCo with Muon as the inner optimiser |
| DARL | The data-leasing coordinator |
| Lease | A site's temporary claim on a block of data |
| Solo round | A round in which only one site contributed |
| Cooldown | The final phase in which the learning rate falls to 1% |
| Held-out loss | Loss on validation text the model never trains on |
| Perplexity | *e* to the power of the held-out loss; lower is better |
| Central VM | The small server without GPUs that runs coordinator, aggregator and blob store |
| Blob store | The file service through which models and updates travel |
