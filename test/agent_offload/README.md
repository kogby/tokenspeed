# Agent KV offload

This study is called tool_offload_verify: it checks whether choosing which
idle agent's context leaves first by the tool it is waiting on beats LRU and
dropping, once memory runs out. `GB10_TEST_PLAN.md` holds the plan and the
results; later work is listed there as the next stage.

These tools replay coding-agent sessions against one engine whose Device KV
pool holds only some of the agents' contexts. An agent that is running a tool
or waiting for a person keeps its context in the prefix cache, where it
competes with the agents that are working. The runs compare where an evicted
context goes (dropped, Host L2, or the Disk tier) and which agent's context
leaves first.

The workload and the residency policies come from a study that used
llama.cpp's slot save and restore
([kogby/pp-final-project](https://github.com/kogby/pp-final-project)). There,
saved slots stayed in the page cache, and every save or restore stopped the
whole server. Here the engine does the moving: write-back to Host L2,
O_DIRECT writes to the Disk tier, and reads before admission. The client only
sends cache hints.

Run the commands from the repository root with the serving environment
activated. The unit tests need only pandas, NumPy and pytest:

```bash
python -m pytest test/agent_offload
```

## Files

| File | Responsibility |
| --- | --- |
| `run_offload.py` | One run: a tier layout, a residency mode and a number of agents on a fresh engine |
| `monitor.py` | The run's memory timeline and the watchdog that ends it under a memory floor |
| `sweep.py` | The GB10 sweep: every run in a fresh container after `reset_env.py`, resumable |
| `reset_env.py` | Host-side reset before each run (Disk tier, page cache, TRIM, baseline) |
| `aggregate.py` | The sweep's tables: mean ± sd per setting and number of agents |
| `Dockerfile.gb10` | The image the GB10 runs use |
| `kv_move.py` | Microbenchmark: rebuild vs. move out and back, and the stall it causes |
| `engine.py` | Drives a headless engine from one asyncio loop over `WireDriver`'s frontend |
| `residency.py` | Seats and demotion hints: the residency modes |
| `replay.py` | The agents, the replay loop and the run summary |
| `tiers.py` | Engine arguments of the `none`, `host` and `disk` layouts |
| `workload.py` | Trace requests turned into scripts, scaled down by `Shape` |
| `tracelab.py` | The TraceLab trace as one row per model step |
| `tools.py`, `kernels/` | The programs that stand in for tool calls, and their fitted costs |
| `metrics.py` | Prometheus samples and a decoding neighbour's token gaps |
| `configs/` | Engine configs, such as `gb10_qwen38_27b.json`, and the sweep's config |

## How the study maps onto TokenSpeed

| llama.cpp study | Here |
| --- | --- |
| One slot per agent | One cache group per agent (`cache_group_id = agent-<i>`) |
| KV capacity of S slots | `--kv-tokens`: the Device pool in tokens (`--max-total-tokens`) |
| S slots also limit who runs | `--seats S`: at most S agents in a model step |
| Keep-resident | `none:resident` (no eviction happens) |
| Drop-and-recompute | `none:lru` |
| LRU offload | `disk:lru` (or `host:lru`) |
| Tool-aware offload | `disk:tool` (client timers) or `disk:engine-tool` (engine timers) |
| Oracle offload | `disk:oracle` |
| Save and restore files | Write-back, Disk cleaning and Disk prefetch inside the engine |

A run is `TIER:MODE`. The tier is a server layout (`tiers.py`):

- `none`: Device only; an evicted prefix is computed again.
- `host`: Host L2, written back on eviction.
- `disk`: a small Host L2 that stages the Disk tier.

The mode is a client policy (`residency.py`):

- `resident`: an agent holds its seat until it leaves.
- `lru`: no hints.
- `tool`: demote at once for web, subagent and human waits, after `--tau-s`
  for other tools, and never for read, edit and plan.
- `engine-tool`: the same policy, timed by the engine. Each model request
  carries `cache_demote_after_s` for the wait that follows it, and the engine
  demotes the group that long after the request ends unless the agent's next
  request arrives first (`docs/design/cache-concepts.md`, "Session cache
  hints"). The client sends no demotion, so `demotes` and `demoted_blocks`
  stay 0. A replay knows the next wait's category when it sends the request;
  a live agent learns it only from the response. The engine refuses the field
  unless its scheduler replica has one member, as on a single GPU.
- `oracle`: knows each wait's length; demotes, then warms the cache
  `--warm-lead-s` before the wait ends.

Demotion uses `DemoteCacheGroupsReqInput` with `ended = false`. It lowers the
LRU rank of the group's idle cached blocks and never discards anything: an
eviction writes them back and cleaning writes them to Disk like any other
block. Upstream TokenSpeed drops them instead; the engine bundles this
branch's scheduler, which keeps them (`docs/design/cache-concepts.md`, session
demotion). It is therefore softer
than the study's Tool-aware policy, which refused to take a slot from a read,
edit or plan agent; here such an agent is only not moved ahead in the
eviction order.

A client demotion travels apart from the agent's requests. The engine applies
one whether or not the group runs, and only the group's next admission lifts
it, so a demotion that arrived after the agent's next request would hold the
agent's cache demoted while it runs. The agent's next request, and the
oracle's warming request, therefore wait for its demotion to be answered;
`demote_order_waits` and `demote_order_wait_s` count those waits.

Demotion also moves no data, unlike the study's slot save, which wrote a
slot to a file when the policy chose to. A demoted block stays on the Device
until another request needs its pages; it is evicted first then, written
back to Host L2, and written to Disk when Host L2 runs low on free and clean
space and cleaning picks its oldest dirty entries. The policy therefore sets
the order of eviction, not when bytes move. Without pressure on both the
Device pool and Host L2 nothing reaches the Disk; and when cleaning falls
behind, Host L2 drops dirty entries instead, which are computed again.

On a unified-memory machine (GB10), Host L2 is the same DRAM as the Device
pool, so `host` adds no capacity. It reproduces what the llama.cpp study
measured. Only `disk` takes evicted contexts out of memory, and its Host L2
should stay small (`--host-l2-gb`).

## Prepare

1. Download the trace: `gh release download v0.0.1 -R uw-syfi/TraceLab -p '*.duckdb'`.
   The first run caches its steps in a Parquet file beside it.
2. Write the deployment's engine config: `{"args": [...], "env": {...}}`, the
   engine arguments without the model, the tier flags, `--max-total-tokens` or
   the metrics flags, which the tools add, and the environment the engine
   starts with, such as kernel overrides. `configs/gb10_qwen38_27b.json`
   serves Qwen3.8-27B BF16 on GB10 without prefill CUDA graphs: on its unified
   memory they held about 5 GiB and did not speed up a 128K-token prefill.
   `--max-model-len` must cover `--context`.
3. For the `disk` tier, choose a directory on a local NVMe file system that
   supports O_DIRECT (ext4 or XFS), and a write budget for the drive. A
   hybrid model such as Qwen3.8-27B resumes only from a State checkpoint, so
   its Disk tier moves an agent's whole context, every KV page under the
   checkpoint and the State, at once. Three engine defaults are too small for
   that; each flag is a `--disk-tier-config` key:
   - `--disk-host-blocks-fraction` (`host_blocks_fraction`, 0.25 by
     default): the share of Host L2 a Disk read may hold. With 11 GB of Host
     L2, a 128K-token context (8.6 GB of KV and its State) needs at least
     0.75; with the default the Disk tier never reads it back.
   - `--disk-write-host-blocks-fraction` (`write_host_blocks_fraction`, 0.5):
     of that share, the part cleaning writes may hold. It also sets the clean
     reserve, the part of Host L2 that cleaning keeps free or already on
     Disk. An evicted context lands in Host L2 whole, so the reserve must
     hold one too. With a read share of 0.9 and the default 0.5, it held 64
     of the 142 Host blocks of 11 GB, less than one 100K-token context (79):
     each eviction dropped part of the previous context before cleaning
     wrote it, and most contexts never reached the Disk. 1.0 keeps 127.
   - `--disk-ready-timeout-ms` (`ready_timeout_ms`, 5000): how long a
     finished read waits for its request. The request may queue behind
     another agent's whole prefill, about 200 s for 128K tokens on GB10;
     when the read expires first, the context is computed again.
4. Fit the tools' costs once, on an otherwise idle machine; every run replays
   the same work units from this file:

   ```bash
   python -m test.agent_offload.tools --toolbox-dir /tmp/agent-tools \
       --repeats 3 --output results/tool_costs.json
   ```

`--toolbox-dir` receives the compiled stream kernel.

## Run one run

A run is one `TIER:MODE` with one number of agents, on a freshly started
engine. The requests of `--sampled-agents` agents are drawn and the run
replays the first `--agents`, so runs with different numbers of agents share
their agents:

```bash
python -m test.agent_offload.run_offload --model Qwen/Qwen3.8-27B \
    --engine-config test/agent_offload/configs/gb10_qwen38_27b.json \
    --trace-db data/syfi_coding_trace.duckdb --toolbox-dir /tmp/agent-tools \
    --tool-costs results/tool_costs.json --output-dir results/disk-tool-n16 \
    --run disk:tool --agents 16 --sampled-agents 16 --seats 4 \
    --kv-tokens 530000 --initial-context 98304 --context 131072 \
    --max-out 256 --requests-per-agent 2 --metrics-port 18090 \
    --host-l2-gb 11 --disk-dir /nvme/ts-disk --disk-gb 256 --disk-io io_uring \
    --disk-write-mbps 2000 --disk-host-blocks-fraction 0.9 \
    --disk-write-host-blocks-fraction 1.0 --disk-ready-timeout-ms 300000
```

`--kv-tokens` must hold `--seats` full contexts: the retraction snapshot pool
is off, so a seated request that found no Device room would abort. While the
agents run, `memory.csv` records `MemAvailable`, the engine's load, the
resident share of its Device KV pages and the Disk bytes every second, and a
`MemAvailable` under `--mem-floor-gb` ends the run as failed.

`status.json` says `ok` or `failed` with the reason. A finished run's
`summary.csv` has one row:

- `throughput_tok_s`, `throughput_rpm`, and `request_p50_s` /
  `request_p95_s`: request time including tools, waits and queueing.
- `decode_tok_s`: the decode rate one agent sees.
- `ttft_p50_s` / `ttft_p95_s`.
- `prefill_tokens`: prompt tokens the cache did not serve.
- `prefix_unresumable_kv_tokens`: matched KV tokens past the last State
  checkpoint, which a hybrid model cannot resume from.
- `prefix_host_hit_tokens`, `disk_write_bytes`, `disk_read_bytes` (empty
  without a Disk tier).
- `evict_writeback_wait_s`: device seconds the engine's steps waited for
  evicted pages to reach Host L2, past the forwards they waited on anyway
  (`tokenspeed:cache_write_back_fence_seconds_total`; empty without Host
  L2). `preemptions` should be 0: a retraction's copy would count too.
- `seat_wait_s`, `demotes`, `demoted_blocks`, `warms`, `demote_order_waits`
  and `demote_order_wait_s`.
- `min_mem_available_gb` and `peak_kv_resident_usage` from the timeline.
- `kv_cache_tokens`: the Device pool the engine reports.

`all_tokens_decoded` checks that every step decoded its requested tokens.
`log.csv` has every event, and `metrics.json` the growth of every
`tokenspeed:` sample.

## Run the GB10 sweep

`GB10_TEST_PLAN.md` describes the experiments. Build the image on the GB10
(`docker build -f test/agent_offload/Dockerfile.gb10 -t agent-offload:gb10 .`),
then once:

1. Record the idle machine, with the resident service stopped:
   `sudo python3 -m test.agent_offload.reset_env baseline --output results/baseline.json`.
2. Mark the Disk tier's root, which the reset empties as root:
   `touch <nvme>/agent-offload/.agent-offload-disk-root`.
3. Copy `configs/sweep_gb10_qwen38_27b.json` and fill in its null values, the
   host paths. Its `kv-tokens`, `host-l2-gb` and `disk-write-mbps` come from
   GB10's E0, E1 and pilot runs; measure them again on another machine.

Then, from the repository root:

```bash
sudo python3 -m test.agent_offload.sweep --config <sweep config> \
    --results /work/results
python -m test.agent_offload.aggregate --runs-dir /work/results/runs \
    --output-dir /work/results/tables
```

Each run resets the machine and starts a fresh container; the same command
resumes a stopped sweep. `aggregate.py` writes `table.csv` and `tables.md`.

## Measure moving vs. recomputing

```bash
python -m test.agent_offload.kv_move --model Qwen/Qwen3-8B \
    --engine-config test/agent_offload/configs/gb10_qwen3_8b.json \
    --tier disk --host-l2-gb 8 --disk-dir /nvme/ts-disk --disk-gb 64 \
    --disk-io io_uring --disk-write-mbps 2000 --disk-host-blocks-fraction 0.9 \
    --disk-write-host-blocks-fraction 1.0 --disk-ready-timeout-ms 300000 \
    --metrics-port 18090 --kv-tokens 40960 --host-filler-tokens 60000 \
    --contexts 1024 4096 16384 32768 --repeats 3 --output-dir results/kv-move
```

`--host-filler-tokens` must reach Host L2's size in tokens: Qwen3-8B BF16
keeps 147,456 bytes per token, so 8 GB is about 54K tokens. Each row gives
the cold TTFT (the cost of rebuilding), the restore TTFT, and the hot TTFT
from Device. It also gives the cached tokens and Disk bytes of the restore,
and the longest token gap of a request decoding alongside.

## Check on a first run

Some behavior can be confirmed only on a GPU:

- `demoted_blocks` above 0 confirms that the requests' cache groups own
  their prefixes.
- In `kv_move`, `restore_cached_tokens` near the context and
  `restore_disk_read_bytes` near its KV size confirm that the restore came
  from the Disk tier. If demoted blocks are dropped before cleaning writes
  them, `disk:tool` shows more `prefill_tokens` than `disk:lru`.
- `kv_cache_tokens` should match `--kv-tokens`.
- `engine-tool` demotes inside the engine. Run it with
  `TS_HOST_LOG=info,ts_control=debug` to log a `deferred cache demotion` line
  for each, with the number of blocks it demoted.
