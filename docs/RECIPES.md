# Recipes: the settings that matter

This page lists the training settings we studied, what each one does, how to switch it
on, and what we measured. Read [CONCEPTS.md](CONCEPTS.md) first if terms such as "outer
step" are new. All measurements are in [RESULTS.md](RESULTS.md).

## Where settings live

There are two places, because there are two kinds of process.

| Process | Where its settings are | How to change one |
|---|---|---|
| **Central server** (aggregator) | A YAML file, e.g. `configs/central_aggregator_v2_28b.yaml`. Each key is a server option without the leading `--`. | Edit the YAML, or pass `--option value` to `pww.central.server`. |
| **Site** (training job) | A TOML file, e.g. `configs/titan/qwen3_0.6b_c4_diloco_v2_28b.toml`. | Edit the TOML, or append `--section.key=value` to the job command. |

Every option below is **off by default**. A run that sets none of them is plain DiLoCo
with AdamW and 8-bit uploads.

## The baseline recipe

This is the reference all comparisons use. Change one thing at a time against it.

| Setting | Value | Where |
|---|---|---|
| Model | Qwen3 0.6B (575 M parameters), sequence length 2048 | site |
| Inner optimiser | AdamW, learning rate 4.5e-4, no weight decay, gradient clip 1.0 | site `[optimizer]` |
| Inner steps per round | 200 | site `darl.inner_steps` |
| Batch | 64 sequences per step per site (8 devices × 8) | site `training.local_batch_size` |
| Schedule | 300 warm-up steps, constant, linear cooldown to 1% | server `target-tokens`, `wsd-decay-fraction`, `wsd-min-lr-factor` |
| Outer step | 0.7 / 0.9, first 3 rounds without momentum | server `server-learning-rate`, `server-momentum`, `momentum-warmup-rounds` |
| Outer weight decay | 0.1 | server `outer-weight-decay` |
| Outer update clip | 0.5 of each tensor's norm | server `max-outer-rel` |
| Upload format | 8-bit | site `flower.wire_dtype = "int8"` |
| Precision | bfloat16 | site `training.dtype` |
| Inner momentum at round start | halved | site `flower.inner_momentum_decay = 0.5` |

The `[flower]` section name is historical. The code no longer uses Flower.

## 1. Outer step

**What it is.** How strongly the server applies the averaged update, and how much
direction it keeps from earlier rounds.

**How to set it** (server YAML):

```yaml
server-learning-rate: 1.0
server-momentum: 0.6
```

**What we measured** (two sites, 2.8 B tokens): 0.7 / 0.9 ends at loss 3.336; 1.0 / 0.6
ends at 3.209.

**Recommendation.** Use 1.0 / 0.6. The DiLoCo default of 0.7 / 0.9 overshoots on this
model, and its loss rises again during the cooldown. 1.0 / 0.6 is the best of the
settings we tried, not the result of a full search.

## 2. Fading the outer momentum during the cooldown

**What it is.** The server moves the outer step linearly from its configured value to
plain averaging (1.0 / 0) while the learning rate cools down. Large momentum is too much
for the small updates at the end of a run.

**How to set it** (server YAML; example for a 2.8 B-token run whose cooldown starts at
2.0 B):

```yaml
outer-anneal-start-tokens: 2000000000   # hold the configured step until here
outer-anneal-tokens: 800000000          # then fade over this many tokens
```

**What we measured:** 3.300 with the fade against 3.336 without, both with 0.7 / 0.9.
The late rise in loss disappears.

**Recommendation.** Use it whenever the outer momentum is 0.9. With 1.0 / 0.6 no late
rise was seen, and the combination has not been run.

## 3. Muon as the inner optimiser (MuLoCo)

**What it is.** The sites use [Muon](https://arxiv.org/abs/2505.23725) for the weight
matrices and AdamW for the embedding and one-dimensional parameters. Only the sites
change; the server is the same.

**How to set it.** Start the sites with the Muon configuration
`configs/titan/qwen3_0.6b_c4_muloco.toml` and set two learning rates:

```bash
--optimizer.lr=0.08 \
--optimizer.muon_adamw_lr=0.00045
```

The server's outer weight decay must be rescaled, because it is multiplied by the
learning rate the sites report, and Muon's rate is much larger:

```yaml
outer-weight-decay: 0.0005625    # 0.1 × 4.5e-4 / 0.08
```

**What we measured** (two sites, 2.7 B tokens): 3.168 with outer step 0.7 / 0.9 and
3.000 with 1.0 / 0.6, against 3.336 and 3.209 for AdamW. Throughput is about 3% lower.

**Recommendation.** Muon at 0.08 with outer step 1.0 / 0.6 is the best setting found.
A run in which sites join and leave while using Muon has not been done yet.

## 4. Higher AdamW learning rate

**How to set it** (site): `--optimizer.lr=0.0018`

**What we measured:** 3.194 against 3.336 at the baseline rate of 4.5e-4, both with
0.7 / 0.9. The loss still rises during the cooldown (best value 3.156 at 2.6 B tokens).

**Recommendation.** If you stay with AdamW, raise the rate and add the fade (section 2).

## 5. Sparse uploads

**What it is.** Sites upload only the largest entries of their update
([SparseLoCo](https://arxiv.org/abs/2508.15706)). The remainder stays at the site and is
added to the next round.

**How to set it.** At the sites:

```bash
--flower.wire_dtype=sparseloco
```

At the server, for a run with outer momentum:

```yaml
sparse-backlog: pooled
sparse-backlog-cap: 0.10
sparse-ef-decay: 0.5
sparse-k-schedule: "0:64,700000000:32,1400000000:16,2100000000:8"
```

- `sparse-k-schedule` sets how many of each 256 entries are sent, by tokens trained:
  dense early, sparser later.
- `sparse-backlog` and `sparse-ef-decay` are needed with outer momentum. Without them
  the late-arriving remainder is delayed twice, once at the site and once in the
  momentum, and the loss falls behind (4.03 against 3.64 at 1 B tokens).

**What we measured:** upload size 0.04 GiB against 0.54 GiB at 16 of 256 entries. Final
loss 3.331 against 3.336 for 8-bit uploads (one run each).

**Limits.** Downloads stay at 0.54 GiB when outer momentum is on. Sparse uploads
together with the outer step 1.0 / 0.6 over a full run, and with the fade, have not been
run.

## 6. Weight precision

**What it is.** By default weights and arithmetic are bfloat16. Keeping the weights in
float32 and only the arithmetic in bfloat16 avoids rounding away small updates late in
training.

**How to set it** (site):

```bash
--training.dtype float32 --training.mixed_precision_param bfloat16
```

**What we measured:** 0.18 lower loss at 2.5 B tokens (3.138 against 3.318), at the same
speed and 0.3 GiB more memory per GPU. Sites with different weight precision can train
one model together. The ends of these runs were disturbed by a lost round, so the final
values are not a clean comparison.

## 7. Settings to leave alone

| Setting | Why |
|---|---|
| `momentum-warmup-rounds: 3` | Momentum from a random start points nowhere useful. |
| Solo rounds use plain averaging (default) | With one site there is nothing to average, and momentum only overshoots. |
| `flower.inner_momentum_decay = 0.5` | The site's optimiser momentum was built on the old model; halve it when the new global model arrives. |
| `max-outer-rel: 0.5` | Stops one bad round from moving a tensor by more than half its norm. |
| `min-clients: 1` | Lets the run continue when only one site is up. Use 2 only for controlled comparisons. |

## Recommended starting point

| Goal | Settings |
|---|---|
| Best loss found so far | Muon 0.08, outer step 1.0 / 0.6, 8-bit uploads |
| Best with AdamW | Learning rate 1.8e-3, outer step 1.0 / 0.6 (each tested separately, not together) |
| Lowest bandwidth | Baseline plus sparse uploads with the server options above |
| Reproduce the paper | H = 100, learning rate 3e-4, outer step 0.7 / 0.9, bfloat16 uploads |
