# ProjectWorldWide

**Pre-training one language model across several supercomputers at once.**

ProjectWorldWide trains a single LLM from scratch on independent HPC systems that share
no filesystem, run different GPU vendors, and sit behind different batch queues. Each
site trains locally and exchanges weights with a small central server only once every
few hundred optimiser steps. Sites can join and leave between rounds, so a job stuck in
a queue does not hold up the others.

- **Paper:** [Cross-Facility LLM Pre-training on HPC: Elastic Aggregation, Lease-Based Data Allocation, and Queue-Aware Placement](https://arxiv.org/abs/2610.03457) (arXiv 2610.03457)
- **Sites used so far:** Snellius (SURF, Netherlands), LUMI (EuroHPC, Finland), Frontier (OLCF, USA)
- **Model and data:** Qwen3 0.6B (575 M parameters) trained from scratch on C4 with the OpenEuroLLM 128k tokenizer

---

## Contents

1. [Why](#why)
2. [How it works](#how-it-works)
3. [Results](#results)
4. [What we researched](#what-we-researched)
5. [Related work](#related-work)
6. [Limitations](#limitations)
7. [Future work](#future-work)
8. [Repository guide](#repository-guide)
9. [Citation](#citation)

---

## Why

Compute for AI in research is fragmented. A research group typically holds several
medium-sized allocations at different HPC centres rather than one large one, and each
centre has its own queue, hardware and network policy. Europe alone is building 19 AI
Factories. No single allocation may be enough for a pre-training run, but together they
are.

Standard data-parallel training cannot combine them. It exchanges gradients at every
step, which needs a fast, low-latency link between all GPUs. Between two supercomputers
1,500 km or 7,400 km apart, that link does not exist.

Three problems have to be solved, and each has its own answer in this project:

| Problem | Why it happens | Our answer |
|---|---|---|
| Exchanging gradients every step is too slow over a WAN | A step takes tens of milliseconds; a round trip takes up to 350 ms | **DiLoCo**: sites train locally and synchronise every *H* steps |
| Sites would train on the same data | Each site only shards data among its own GPUs | **DARL**: a coordinator leases disjoint blocks of the corpus to each site |
| Sites are rarely available at the same time | Batch queues: one site waits hours while another runs | **Elastic membership**: zero, one or many live sites are all normal states |

## How it works

```mermaid
flowchart TB
    subgraph VM["Central VM (15 CPU cores, no GPU)"]
        D["DARL coordinator<br/>which data blocks are free, leased or done"]
        A["Aggregator<br/>global model, outer step, membership"]
        B["Blob store<br/>global model down, updates up"]
    end
    S["Snellius<br/>4 x NVIDIA H100 per node"] -->|outbound HTTPS only| VM
    L["LUMI<br/>8 x AMD MI250X devices per node"] -->|outbound HTTPS only| VM
    F["Frontier<br/>8 x AMD MI250X devices per node<br/>HTTP proxy only"] -->|outbound HTTPS only| VM
```

The sites never talk to each other. Each one opens outbound connections to the central
VM, which works even where compute nodes sit behind a NAT or an HTTP proxy.

**One round, from a site's point of view:**

1. **Lease data.** Ask the coordinator for a block of the corpus that no other site has.
2. **Load the global model** as it stands now.
3. **Train locally** for *H* steps (100 in the paper, 200 in later runs) with a normal
   optimiser. Inside a site this is ordinary multi-GPU training with torchtitan and FSDP2.
4. **Checkpoint, then commit** the data blocks, in that order, so a crash loses the same
   work on both sides.
5. **Upload the weight update.** The server averages the updates of all sites that
   finished, applies an outer optimiser step (Nesterov momentum), and publishes the new
   global model.

**What makes it robust:**

- **Elastic rounds.** The server merges whoever finished. A site that drops out is
  skipped; a site that joins late starts from the current global model.
- **Stale updates are rejected.** A job killed at its wall-time limit and restarted hours
  later cannot push an update computed against an old model.
- **Exactly-once data.** Leases expire and are re-issued if a site dies. In a 23.8-hour
  three-site run, 1.2% of granted blocks were re-issued and none was trained twice or
  lost.
- **Durable server.** The global model, momentum and membership are written to disk
  after every merge, so the server can restart mid-run.
- **Balanced sites.** Fast sites accumulate gradients so that all sites finish a round at
  about the same time. This cut end-of-round waiting from 75% to 8%.

## Results

All numbers are held-out (validation) loss or perplexity on C4. Lower is better.

### 1. Published runs (paper, about 4 B tokens, 20,000 steps)

| Run | Sites | Perplexity | Wall-clock |
|---|---|---|---|
| Centralised | Snellius | 28.2 | 5 h 41 m |
| Centralised | LUMI | 28.9 | 14 h 34 m |
| One site through the server, plain averaging | Snellius | 27.9 | 10 h 21 m |
| One site through the server, outer momentum 0.7 / 0.9 | Snellius | 34.4 | 10 h 9 m |
| Two sites | LUMI + Snellius | 32.6 | 21 h 20 m |
| Three sites | Snellius + LUMI + Frontier | 33.4 | 23.8 h |

What this shows:

- **The system works across three supercomputers on two continents**, with sites joining
  and leaving, on two GPU vendors.
- **The federation layer itself costs no quality.** One site through the server with
  plain averaging matches centralised training (27.9 against 28.2).
- **The multi-site runs were worse than centralised** (32.6 to 33.4 against 28.2). The
  one-site test shows the same gap with the same outer-step settings, so the cause is the
  untuned outer step, not the distance between sites.

### 2. Follow-up: closing the gap (2.8 B tokens)

After the paper we retuned the recipe (200 steps per round, peak learning rate 4.5e-4,
warm-up, constant phase and a server-driven cooldown, 8-bit weight updates). All runs
below use LUMI nodes as separate sites through the central VM.

| Run | Loss | Perplexity |
|---|---|---|
| Single job, one node, batch 128, plain averaging | 3.329 | 27.9 |
| Two sites, batch 64 each, outer step 0.7 / 0.9 | 3.336 | 28.1 |
| Two sites, outer momentum faded out during the cooldown | 3.300 | 27.1 |
| Two sites, outer step 1.0 / 0.6 | 3.209 | 24.8 |
| Two sites, higher inner learning rate (1.8e-3) | 3.194 | 24.4 |
| Two sites, Muon inner optimiser, outer step 0.7 / 0.9 | 3.168 | 23.8 |
| Two sites, Muon inner optimiser, outer step 1.0 / 0.6 | 3.000 | 20.1 |

What this shows:

- **Two federated sites now match a single job with the same total batch size**
  (3.336 against 3.329).
- **Tuning the outer step matters more than anything else we tried.** A lower outer
  momentum (1.0 / 0.6) improves the loss by 0.13.
- **Muon as the inner optimiser (MuLoCo) is the best setting found**, at about 3% lower
  throughput.

The two Muon runs stopped at 2.73 B tokens instead of 2.83 B because the site allocation
ended. Each setting is one run with one seed.

### 3. Communication cost

| Quantity | Value |
|---|---|
| Local training per round (200 steps) | about 5.5 minutes |
| Merge on the central server | 12 seconds, about 4% of the round |
| Upload per site per round, 8-bit | 0.54 GiB |
| Upload per site per round, sparse | 0.04 GiB (13 times smaller) |
| Throughput per LUMI node | about 78,000 tokens per second |

The sparse format reached the same final loss as the 8-bit format in a full-length run
(3.331 against 3.336, one run each).

### 4. Resources of the three-site run

| Site | Compute per job | Batch per step | Rounds joined | Tokens trained |
|---|---|---|---|---|
| Frontier | 1 node, 8 AMD MI250X GPU devices | 64 sequences | 187 of 199 | 2.45 B |
| LUMI | 1 node, 8 AMD MI250X GPU devices | 64 sequences | 103 of 199 | 1.35 B |
| Snellius | 1 node, 4 NVIDIA H100 | 32 sequences | 67 of 199 | 0.44 B |
| Central VM | 15 CPU cores, 185 GB RAM, no GPU | n/a | all | n/a |

## What we researched

| Topic | Question | Finding |
|---|---|---|
| **Elastic aggregation** | Can sites join and leave between rounds without breaking the run? | Yes. The server merges whoever finished and rejects stale updates. |
| **Data leasing (DARL)** | Can several sites share one corpus without overlap or loss? | Yes. Disjoint leases with expiry; 1.2% of blocks re-issued in a run with four site departures. |
| **Site balancing** | How to pair a fast H100 site with slower MI250X sites? | Gradient accumulation on the fast site; waiting dropped from 75% to 8%. |
| **Queue-aware placement** | Which sites to submit to, and when? | A planner using scheduler start-time estimates is projected to reach a token target 18 to 43% sooner. This is a simulation, not a live result. |
| **Transport** | How to move weights where long-lived connections are cut? | Short HTTP requests plus a blob store. It works behind Frontier's proxy and is 8% faster per round than inline gRPC. |
| **Outer optimiser** | Are the DiLoCo defaults (0.7 / 0.9) right for this model? | No. They overshoot; 1.0 / 0.6, or fading the momentum out during the learning-rate cooldown, is better. |
| **Inner optimiser** | Does Muon help, as the MuLoCo paper reports? | Yes, in every setting we tried, on loss per token. |
| **Compressed updates** | Can uploads be much smaller? | 8-bit works by default. A sparse top-k format with error feedback is 13 times smaller; it needed a server-side fix to work together with outer momentum. |
| **Weight precision** | Does keeping weights in float32 help? | Yes, about 0.18 lower loss at 2.5 B tokens, at the same speed. |

## Related work

**Low-communication training.**
[DiLoCo](https://arxiv.org/abs/2311.08105) (Google DeepMind, 2023) showed that workers
can train locally for hundreds of steps and still match synchronous training while
communicating 500 times less.
[Streaming DiLoCo](https://arxiv.org/abs/2501.18512) reduces the peak bandwidth further,
and [Scaling Laws for DiLoCo](https://arxiv.org/abs/2503.09799) reports that a well-tuned
DiLoCo scales better with model size than data-parallel training. These works run inside
one organisation's infrastructure.

**Decentralised training over the internet.**
[OpenDiLoCo](https://arxiv.org/abs/2407.07852) and
[INTELLECT-1](https://arxiv.org/abs/2412.01152) (Prime Intellect) trained a 10 B-parameter
model on 1 trillion tokens with up to 14 nodes from 30 compute providers on three
continents. Their participants are cloud machines that can start on demand; ours are
batch jobs that start when a queue allows.

**Federated pre-training.**
[Photon](https://arxiv.org/abs/2411.02908) (MLSys 2025) pre-trains models of up to 7 B
parameters in a cross-silo federated setting, and
[WorldLM](https://arxiv.org/abs/2405.14446) studies federations of federations for
worldwide language-model training.

**Federated training on supercomputers.**
[xFFL](https://doi.org/10.1016/j.procs.2024.07.003) (University of Torino, 2024) trained
LLaMA-2 7B across two EuroHPC systems, Leonardo and Karolina, using a workflow manager.
US national laboratories have reported federated
[fine-tuning across four DOE supercomputers](https://arxiv.org/abs/2603.19544) and
[continued pre-training of Llama 3 models across three laboratories](https://arxiv.org/abs/2609.39803).

**Better optimisers and compression.**
[MuLoCo](https://arxiv.org/abs/2505.23725) (Meta FAIR, Mila) uses Muon as the inner
optimiser, and [SparseLoCo](https://arxiv.org/abs/2508.15706) sends sparse, quantised
updates with error feedback. We implemented both and tested them in our setting.

**Where this project sits.** Earlier HPC work federates existing models (fine-tuning or
continued pre-training) and accepts whatever delay the queues impose. Earlier DiLoCo work
assumes machines that are available on demand. This project combines the two:
DiLoCo-style pre-training from scratch on batch-scheduled supercomputers with different
hardware, with the queue, site departures and proxy-only networking treated as part of
the design.

## Limitations

- **Small model, short runs.** 0.6 B parameters and 3 to 4 B tokens. There is no
  downstream evaluation, only held-out loss.
- **The follow-up results are not yet shown across different HPC centres.** They use
  LUMI nodes as separate sites. The published three-site run used the older recipe.
- **No plain centralised control of the new recipe.** The single-job baseline in the
  follow-up runs through the server; a plain torchtitan run with the same settings is
  still to be done.
- **One seed per setting.** Small differences (below about 0.02 in loss) are not
  established.
- **Wall-clock cost.** At this model size, a multi-site run costs more time and GPU hours
  than a centralised run. The benefit is using allocations that could not be combined
  otherwise.
- **Compute nodes need outbound connections** to the central VM, directly or through a
  proxy.

## Future work

- **Repeat the tuned recipe across real sites** (Snellius, LUMI, Frontier and others),
  with a plain centralised control run.
- **Larger models** (1.7 B and 4 B configurations are prepared) and longer runs.
- **Membership changes with Muon**, which have not been exercised in a real run.
- **Float32 weights** together with the tuned outer step and Muon.
- **Sparse updates** with the tuned outer step, and smaller downloads as well as uploads.
- **Live test of queue-aware placement**, which so far is a projection.
- **Object storage** as the transport and checkpoint layer, compared with site
  filesystems (GPFS, Lustre).
- **Downstream evaluation** of the trained models.

## Repository guide

| Document | Content |
|---|---|
| [docs/CONCEPTS.md](docs/CONCEPTS.md) | The ideas in plain terms, with a glossary. Start here. |
| [docs/RECIPES.md](docs/RECIPES.md) | Every training setting we studied: what it does, how to switch it on, what to use |
| [docs/RESULTS.md](docs/RESULTS.md) | All measurements, and what is and is not shown |
| [docs/TECHNICAL.md](docs/TECHNICAL.md) | Full technical documentation: design, site setup, DiLoCo and DARL details |
| `RUNBOOK.md` | Step-by-step commands for a run |
| `FEDERATION_GUIDE.md` | Reference for the round protocol and its guards |
| `ADDING_A_CLUSTER.md` | How to bring a new HPC site in |
| `PLANNER.md` | Queue-aware placement |
| `scripts/titan/README.md` | The torchtitan training environment |

| Code | Role |
|---|---|
| `src/pww/darl/` | Data leasing: coordinator, lease table, site client |
| `src/pww/central/` | Central server: aggregator, outer step, blob store |
| `src/pww/titan/` | Site side: trainer, round client, Muon optimiser |
| `configs/` | Server and site configurations |
| `scripts/<site>/` | Job scripts per HPC site |
| `tests/` | CPU-only tests of leasing, the round protocol and the optimisers |

Live runs can be followed on the project dashboards:
<http://pwwgui.advisorssrcdemo.src.surf-hosted.nl:8080/> and
<http://pwwgui.advisorssrcdemo.src.surf-hosted.nl:8081/>.

## Citation

```bibtex
@article{palanciyan2026crossfacility,
  title   = {Cross-Facility LLM Pre-training on HPC: Elastic Aggregation,
             Lease-Based Data Allocation, and Queue-Aware Placement},
  author  = {Palanciyan, Zar{\`e} and van Osch, Thomas and van der Wal, Douwe and
             Kotevska, Olivera and Kok, Tim},
  journal = {arXiv preprint arXiv:2610.03457},
  year    = {2026}
}
```

## Acknowledgements

This work used Snellius (SURF), LUMI (EuroHPC Joint Undertaking, hosted by CSC) and
Frontier (Oak Ridge Leadership Computing Facility). The code is released under the
Apache-2.0 licence.
