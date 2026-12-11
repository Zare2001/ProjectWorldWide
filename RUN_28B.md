# 28B-token DiLoCo v2 run: Liza 4x L40S + Frontier (6 h) + GH200 (later)

Qwen3 0.6B on C4 (OpenEuroLLM 128k tokenizer, seq_len 2048), H=200, outer Nesterov
0.7/0.9, token-triggered WSD cooldown over the last 5.6B tokens, 5 DARL epochs
(28B tokens = 4.96 passes over the 5.65B-token corpus).

| file | role |
|---|---|
| `configs/central_aggregator_v2_28b.yaml` | aggregator (min-clients 1, target 28B, eval every 128M tokens) |
| `configs/titan/qwen3_0.6b_c4_diloco_v2_28b.toml` | every site (H=200, epochs 5, steps cap 250k) |
| `scripts/liza/start_l40s_lane.sh` | Liza L40S standing lane, 4 h links |
| `scripts/frontier/start_standing_lane.sh` | Frontier standing lane, 2 h links |
| `scripts/liza/job_titan_diloco_gh200.sh` | GH200 join (4 h max per job) |

## 0. Central VM (once, before anything else)

```bash
cd ~/ProjectWorldWide && git pull          # needs the /run route + these configs
PWW_FRESH_RUN=1 TRANSPORT=blob PROTOCOL=http \
AGGREGATOR_CONFIG=configs/central_aggregator_v2_28b.yaml \
NUM_SAMPLES=2756597 BLOCK_SIZE=1024 SEED=42 DARL_EPOCHS=5 \
RUN_ID=v2-28b \
    ./scripts/central_node/start_central_services.sh
cat runs/darl/token                         # hand this to each site as DARL_TOKEN
```

`BLOCK_SIZE=1024` is required: the launcher's default is 1000, the sites use 1024.

## 1. Liza L40S (start first; it runs alone until others join)

```bash
DARL_TOKEN=<token> ./scripts/liza/start_l40s_lane.sh
```

## 2. Frontier (colleague, for 6 h = 3 links of 2 h)

Before the day: shards at `c4-tokenizer-128k-2048` must report `num_windows`
2756597 in `manifest.json`; venv at torch 2.9.1+rocm6.4; one short smoke job.

```bash
PWW_CHAIN_LINKS=3 DARL_TOKEN=<token> ./scripts/frontier/start_standing_lane.sh
```

Frontier runs eager + selective AC (its calibrated 1.61 s/step). After the third link
the chain ends by itself; the server notices the missing heartbeat and carries on.

## 3. GH200 (whenever it is free)

```bash
DARL_TOKEN=<token> sbatch scripts/liza/job_titan_diloco_gh200.sh
```

All site job scripts (L40S, GH200, Frontier) default to
`configs/titan/qwen3_0.6b_c4_diloco_v2_28b.toml`, so every site runs H=200; override
with `CONFIG=...` only deliberately. One GH200 job is at most 4 h; resubmit (or chain
it like the L40S lane) to keep it in.

## Stopping

- one lane: `touch logs/chain-<lane>.stop` (+ `scancel` to cut the running link)
- the whole run: it stops itself at 28B tokens; afterwards the lanes see
  "finished", go idle and end their chains.

## Expected timing

4x L40S alone: 101.9k tok/s raw, ~90k effective (merge/eval ~9%, 4 h link restarts
~2.5%) = ~325M tokens/h. Started Friday ~17:30: ~29.4B by Tuesday 12:00 on the L40S
alone, ~31B with 6 h of Frontier. The 28B target finishes around Tuesday 08:00-10:00
(cooldown from 22.4B, Monday evening); earlier if the GH200 joins.
