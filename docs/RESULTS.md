# Results

This page collects the measurements behind the summary in the [README](../README.md).
Terms are explained in [CONCEPTS.md](CONCEPTS.md); settings in [RECIPES.md](RECIPES.md).

## How to read the numbers

- **Metric.** Held-out loss on C4 validation text: 512 windows of 2048 tokens per site.
  Lower is better. Perplexity is *e* to the power of the loss.
- **Model.** Qwen3 0.6B, 575 M parameters, trained from scratch.
- **One run per setting.** No setting was repeated with a second seed except where
  stated. Differences below about 0.02 are within what a repeat can change.
- **Two groups of runs.** The published runs (August to October 2026) and the follow-up
  recipe study (December 2026) use different recipes and different token budgets. Do
  not compare numbers across the two groups.

## A. Published runs

About 4 B tokens, 20,000 steps, 100 steps per round, peak learning rate 3e-4, outer step
0.7 / 0.9 unless stated. Numbers are from the paper.

| Run | Sites | Perplexity | Wall-clock | GPU time |
|---|---|---|---|---|
| Centralised | Snellius | 28.2 | 5 h 41 m | 23 H100-hours |
| Centralised | LUMI | 28.9 | 14 h 34 m | 117 device-hours |
| One site, plain averaging | Snellius | 27.9 | 10 h 21 m | |
| One site, 0.7 / 0.9 | Snellius | 34.4 | 10 h 9 m | 41 H100-hours |
| Two sites | LUMI + Snellius | 32.6 | 21 h 20 m | 91 H100-hours + 171 device-hours |
| Three sites | Snellius + LUMI + Frontier | 33.4 | 23.8 h | 33 H100-hours + 280 device-hours |

A "device" is one of the 8 GPU devices of a LUMI or Frontier node (each AMD MI250X card
holds two).

**Reading.** One site through the server with plain averaging equals centralised
training, so the federation machinery costs no quality. The gap of the multi-site runs is
already present with one site as soon as the outer step is 0.7 / 0.9. It is a tuning
problem, not a distance problem.

**System measurements from the same runs:**

| Measurement | Value |
|---|---|
| Data blocks granted / committed / re-issued (three sites, 23.8 h) | 2,070 / 2,045 / 25 (1.2%) |
| Blocks trained twice or lost | 0 |
| Waiting at the end of a round, before and after balancing | 75% → 8% |
| Per-round overhead inside one site | 107 to 116 s, independent of *H* |
| Overhead share at *H* = 100, 1,000, 2,000 | 32%, 5.7%, 3.1% |
| HTTP + blob store against inline gRPC | 8% faster per round |

## B. Follow-up recipe study

200 steps per round, peak learning rate 4.5e-4, warm-up and server-driven cooldown, 8-bit
uploads, bfloat16. Sites are LUMI nodes (8 devices, 64 sequences per step each) connected
through the central VM. "Baseline" means outer step 0.7 / 0.9 with AdamW.

### B1. Full-length runs (2.83 B tokens, 54 rounds with two sites)

| Run | Final loss | Perplexity | Note |
|---|---|---|---|
| Single job, batch 128, plain averaging | 3.329 | 27.9 | one node, through the server |
| Two sites, baseline | 3.336 | 28.1 | best 3.318 at 2.5 B, then rises |
| Two sites, fade during cooldown (0.8 B) | 3.300 | 27.1 | |
| Two sites, quick fade (0.2 B) | 3.304 | 27.2 | |
| Two sites, fade from the first token | 3.340 | 28.2 | no gain |
| Two sites, outer step 1.0 / 0.6 | 3.209 | 24.8 | |
| Two sites, AdamW 1.8e-3 | 3.194 | 24.4 | best 3.156 at 2.6 B |
| Two sites, sparse uploads, bound 10% | 3.331 | 28.0 | |
| Two sites, sparse uploads, bound 5% | 3.335 | 28.1 | |
| Two sites, Muon 0.08 | 3.168 | 23.8 | stopped at 2.73 B |
| Two sites, Muon 0.08, outer step 1.0 / 0.6 | 3.000 | 20.1 | stopped at 2.73 B |
| Two sites, Muon 0.08, sparse uploads | 3.165 | 23.7 | stopped at 2.73 B |

The three Muon runs ended early because the site allocation ended. Their values are from
the last evaluation at 2.73 B tokens.

**Reading.**
- Two sites equal the single job (3.336 against 3.329).
- The baseline's loss rises during the cooldown. Fading the momentum, or using less of
  it, removes the rise.
- Muon is better than AdamW in every pairing we ran.
- Sparse uploads cost nothing measurable in final loss.

### B2. Inner optimiser, short runs (1.05 B tokens, 20 rounds)

| Optimiser and rate | Two sites | One site |
|---|---|---|
| AdamW 4.5e-4 | 3.636 | |
| AdamW 9e-4 | 3.463 | |
| AdamW 1.28e-3 | 3.408 | 3.320 |
| AdamW 1.8e-3 | 3.370 | 3.266 |
| Muon 0.02 | 3.374 | |
| Muon 0.04 | 3.327 | |
| Muon 0.08 | 3.304 | 3.174 |
| Muon 0.16 | | 3.170 |

The AdamW 4.5e-4 run was repeated once: 3.636 and 3.633.

### B3. Sparse uploads with outer momentum (1.05 B tokens, two sites, AdamW 4.5e-4)

| Server handling | Loss |
|---|---|
| 8-bit uploads (reference) | 3.636 |
| Sparse, no fix | 4.027 |
| Sparse, remainder factor only | 3.826 |
| Sparse, factor + bounded step 2% | 3.729 |
| Sparse, factor + bounded step 5% | 3.659 |
| Sparse, factor + bounded step 10% | 3.643 |
| Sparse, factor + bounded step 20% | 3.642 |

With plain averaging the same comparison gives 3.792 for 8-bit and 3.928 for sparse.

**Reading.** Sparse uploads and outer momentum do not work together without help: the
part of an update that arrives late is delayed again by the momentum. Applying that part
directly, within a bound of 10% of each tensor's norm, recovers almost all of the loss.

### B4. Weight precision (two sites, baseline otherwise)

| Tokens | Both sites bfloat16 | One site bfloat16, one with float32 weights | Both sites with float32 weights |
|---|---|---|---|
| 1.05 B | 3.633 | 3.573 | 3.540 |
| 2.0 B | 3.350 | 3.252 | 3.214 |
| 2.52 B | 3.318 | 3.193 | 3.138 |

"Float32 weights" means weights kept in float32 with arithmetic in bfloat16. It runs at
the same speed and uses 0.3 GiB more memory per GPU. The float32 runs lost a round near
the end and restarted, so values after 2.52 B are left out.

### B5. Throughput and communication (LUMI node, 8 devices)

| Quantity | AdamW | Muon |
|---|---|---|
| Tokens per second per site | 78,400 | 76,100 |
| GPU memory per device | 42.5 GiB | 42.6 GiB |

| Quantity | 8-bit | Sparse |
|---|---|---|
| Upload per site per round | 0.54 GiB | 0.04 GiB (16 of 256 entries) |
| Server merge time | 12.3 s | 18.3 s |
| Local training phase (200 steps) | 336 s | 336 s |

## C. Federated against centralised: what is and is not shown

| Claim | Evidence | Status |
|---|---|---|
| One site through the server equals centralised training | Perplexity 27.9 against 28.2 (section A) | Shown |
| Two sites equal one job with the same total batch | 3.336 against 3.329 (section B1) | Shown, on LUMI nodes |
| Two sites with a tuned outer step beat that single job | 3.209 against 3.329 | Shown, one run each; the single job was not run with the tuned step |
| Multi-site across different HPC centres equals centralised | Published runs: 32.6 to 33.4 against 28.2 | Not shown; needs the tuned recipe across real sites |
| The follow-up recipe equals plain centralised torchtitan | No such control run yet | Open |

## D. Known disturbances

- **Lost round in the float32 runs.** Both runs lost round 49, restarted from checkpoints
  and took one single-site round.
- **Site allocation ended on 22 December.** Five runs stopped before their token target:
  three two-site Muon runs at 2.73 to 2.78 B tokens and two single-site runs at about
  1.5 B.
- **LUMI file-system problems** during the published two-site run (see the paper).
