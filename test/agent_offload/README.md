# Agent KV offload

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
| `run_offload.py` | The sweep: tier layouts × residency modes × agent counts |
| `kv_move.py` | Microbenchmark: rebuild vs. move out and back, and the stall it causes |
| `engine.py` | Drives a headless engine from one asyncio loop over `WireDriver`'s frontend |
| `residency.py` | Seats and demotion hints: the residency modes |
| `replay.py` | The agents, the replay loop and the run summary |
| `tiers.py` | Engine arguments of the `none`, `host` and `disk` layouts |
| `workload.py` | Trace requests turned into scripts, scaled down by `Shape` |
| `tracelab.py` | The TraceLab trace as one row per model step |
| `tools.py`, `kernels/` | The programs that stand in for tool calls |
| `metrics.py` | Prometheus samples and a decoding neighbour's token gaps |
| `configs/` | Deployment arguments, such as `gb10_qwen3_8b.json` |

## How the study maps onto TokenSpeed

| llama.cpp study | Here |
| --- | --- |
| One slot per agent | One cache group per agent (`cache_group_id = agent-<i>`) |
| KV capacity of S slots | `--kv-agents K`: a Device pool of K full contexts (`--max-total-tokens`) |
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
2. Write the deployment's engine arguments as a JSON list, without the model,
   the tier flags, `--max-total-tokens` or the metrics flags, which the tools
   add. `configs/gb10_qwen3_8b.json` serves Qwen3-8B BF16 on GB10.
   `--max-model-len` must cover `--context`.
3. For the `disk` tier, choose a directory on a local NVMe file system that
   supports O_DIRECT (ext4 or XFS), and a write budget for the drive.

`--toolbox-dir` receives the compiled stream kernel. The first step of
`run_offload.py` times each tool program alone (`--calibration-repeats`), so
run it on an otherwise idle machine.

## Run the sweep

The study's main setting is 32K contexts, two requests per agent, tool calls
and waits capped at 120 s, and a Device pool and seats for two agents:

```bash
python -m test.agent_offload.run_offload --model Qwen/Qwen3-8B \
    --engine-args test/agent_offload/configs/gb10_qwen3_8b.json \
    --trace-db data/syfi_coding_trace.duckdb --toolbox-dir /tmp/agent-tools \
    --output-dir results/offload-e3 \
    --runs none:resident none:lru host:tool disk:lru disk:tool disk:engine-tool \
    disk:oracle \
    --agents 4 6 --seats 2 --kv-agents 2 --metrics-port 18090 \
    --host-l2-gb 8 --disk-dir /nvme/ts-disk --disk-gb 64 --disk-io io_uring \
    --disk-write-mbps 2000
```

The engine starts once per tier, and the cache is flushed before every run.
`summary.csv` has one row per run:

- `throughput_rpm`, and `request_p50_s` / `request_p95_s`: request time
  including tools, waits and queueing.
- `decode_tok_s`: the decode rate one agent sees.
- `ttft_p50_s` / `ttft_p95_s`.
- `prefill_tokens`: prompt tokens the cache did not serve.
- `seat_wait_s`.
- `demotes`, `demoted_blocks` and `warms`.
- `kv_cache_tokens`: the Device pool the engine reports.
- `disk_io_bytes_total.*`.

`all_tokens_decoded` checks that every step decoded its requested tokens.
`log_<run>.csv` has every event, and `metrics_<run>.json` the growth of every
`tokenspeed:` sample.

## Measure moving vs. recomputing

```bash
python -m test.agent_offload.kv_move --model Qwen/Qwen3-8B \
    --engine-args test/agent_offload/configs/gb10_qwen3_8b.json \
    --tier disk --host-l2-gb 8 --disk-dir /nvme/ts-disk --disk-gb 64 \
    --disk-io io_uring --disk-write-mbps 2000 --metrics-port 18090 \
    --kv-tokens 40960 --host-filler-tokens 60000 \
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
- `kv_cache_tokens` should match `--kv-agents` × `--context`.
- `engine-tool` demotes inside the engine. Run it with
  `TS_HOST_LOG=info,ts_control=debug` to log a `deferred cache demotion` line
  for each, with the number of blocks it demoted.
