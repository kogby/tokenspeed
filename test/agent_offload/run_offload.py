# MIT License
#
# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""One run: agents sharing one engine whose Device KV holds only some of
their contexts, with one cache tier layout and one residency mode.

    python -m test.agent_offload.run_offload --model <model> \
        --engine-config test/agent_offload/configs/gb10_qwen38_27b.json \
        --trace-db <syfi_coding_trace.duckdb> --toolbox-dir <dir> \
        --tool-costs tool_costs.json --output-dir <dir> \
        --run disk:tool --agents 16 --sampled-agents 16 --seats 4 \
        --kv-tokens 530000 --initial-context 98304 --context 131072 \
        --max-out 256 --requests-per-agent 2 --metrics-port 18090 \
        --host-l2-gb 11 --disk-dir /ts-disk --disk-gb 256 --disk-io io_uring \
        --disk-write-mbps 2000 --disk-host-blocks-fraction 0.9 \
        --disk-write-host-blocks-fraction 1.0 --disk-ready-timeout-ms 300000

The run replays trace requests (``workload.py``) with the tier layout of
``tiers.py`` and the residency mode of ``residency.py``, on a freshly
started engine whose Device pool holds ``--kv-tokens`` tokens. A sweep runs
one process, in a fresh container, per run (``sweep.py``). The requests of
``--sampled-agents`` agents are drawn and the run replays the first
``--agents`` of them, so runs with different numbers of agents share their
agents; ``--tool-costs`` fixes the tools' work units (``tools.py``), so
repeats replay the same workload. While the agents run, ``monitor.py``
records the memory timeline and ends the run if ``MemAvailable`` falls
under ``--mem-floor-gb``.

Writes to ``--output-dir``: ``config.json``; ``status.json``, ``ok`` or
``failed`` with the reason; ``memory.csv`` once the agents start; and for a
finished run ``log.csv``, ``metrics.json`` (the growth of every
``tokenspeed:`` sample) and ``summary.csv`` (one row).
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import time
from pathlib import Path
from test.agent_offload.engine import Engine
from test.agent_offload.events import EventLog
from test.agent_offload.metrics import (
    DISK_IO_BYTES,
    NUM_PREEMPTIONS,
    PREFIX_HOST_HIT_TOKENS,
    PREFIX_UNRESUMABLE_KV_TOKENS,
    WRITE_BACK_FENCE_SECONDS,
    metric_deltas,
    metric_total,
)
from test.agent_offload.monitor import MemoryMonitor, run_watched, summarize_timeline
from test.agent_offload.replay import replay, summarize
from test.agent_offload.residency import MODES
from test.agent_offload.tiers import TIERS, TierSizes, engine_args, load_engine_config
from test.agent_offload.tools import Toolbox, load_costs
from test.agent_offload.tracelab import load_steps
from test.agent_offload.workload import (
    Request,
    Shape,
    build_requests,
    check_fits,
    sample_requests,
)

import pandas as pd


def parse_run(value: str) -> tuple[str, str]:
    tier, _, mode = value.partition(":")
    if tier not in TIERS or mode not in MODES:
        raise argparse.ArgumentTypeError(
            f"a run is TIER:MODE with TIER in {TIERS} and MODE in {MODES}"
        )
    return tier, mode


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument(
        "--engine-config",
        type=Path,
        required=True,
        help="the deployment's other engine arguments and environment (tiers.EngineConfig)",
    )
    p.add_argument("--trace-db", type=Path, required=True)
    p.add_argument("--toolbox-dir", type=Path, required=True)
    p.add_argument(
        "--tool-costs",
        type=Path,
        required=True,
        help="the tools' fitted costs (python -m test.agent_offload.tools)",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--run", type=parse_run, required=True, help="TIER:MODE")
    p.add_argument("--agents", type=int, required=True)
    p.add_argument(
        "--sampled-agents",
        type=int,
        required=True,
        help="agents whose requests are drawn; the run replays the first --agents",
    )
    p.add_argument(
        "--seats",
        type=int,
        required=True,
        help="agents that may run a model step at once",
    )
    p.add_argument(
        "--kv-tokens",
        type=int,
        required=True,
        help="tokens the Device pool holds (--max-total-tokens)",
    )
    p.add_argument("--metrics-port", type=int, required=True)
    p.add_argument("--host-l2-gb", type=int)
    p.add_argument("--disk-dir", type=Path)
    p.add_argument("--disk-gb", type=float)
    p.add_argument("--disk-io", choices=("io_uring", "psync"))
    p.add_argument("--disk-write-mbps", type=int)
    p.add_argument("--disk-host-blocks-fraction", type=float)
    p.add_argument("--disk-write-host-blocks-fraction", type=float)
    p.add_argument("--disk-ready-timeout-ms", type=int)
    # The workload.
    p.add_argument(
        "--initial-context",
        type=int,
        required=True,
        help="tokens of each agent's first prompt",
    )
    p.add_argument("--context", type=int, required=True, help="an agent's context cap")
    p.add_argument("--requests-per-agent", type=int, default=1)
    p.add_argument("--max-out", type=int, default=256)
    p.add_argument("--max-tool-s", type=float, default=120.0)
    p.add_argument("--human-cap-s", type=float, default=120.0)
    p.add_argument("--gap-cap-s", type=float, default=120.0)
    p.add_argument("--seed", type=int, default=0, help="picks the requests")
    p.add_argument("--tau-s", type=float, default=2.0)
    p.add_argument("--warm-lead-s", type=float, default=1.0)
    # The memory watchdog.
    p.add_argument("--mem-floor-gb", type=float, default=8.0)
    p.add_argument("--monitor-interval-s", type=float, default=1.0)
    p.add_argument("--startup-timeout-s", type=float, default=1800.0)
    p.add_argument("--idle-timeout-s", type=float, default=600.0)
    return p


def workload_shape(args: argparse.Namespace) -> Shape:
    return Shape(
        context_cap=args.context,
        summary_tokens=1024,
        system_tokens=args.initial_context,
        max_new_tokens=min(2048, args.context // 4),
        max_out_tokens=args.max_out,
        max_tool_s=args.max_tool_s,
        max_human_s=args.human_cap_s,
        max_gap_s=args.gap_cap_s,
    )


async def measure(
    engine: Engine,
    per_agent: list[list[Request]],
    args: argparse.Namespace,
    shape: Shape,
    toolbox: Toolbox,
) -> dict:
    """Replay the agents under the memory watchdog; the summary row."""
    tier, mode = args.run
    out = args.output_dir
    async with engine:
        kv_cache_tokens = engine.kv_cache_size_tokens()
        log = EventLog()
        monitor = MemoryMonitor(
            engine,
            path=out / "memory.csv",
            meminfo=Path("/proc/meminfo"),
            floor_bytes=int(args.mem_floor_gb * 2**30),
            interval_s=args.monitor_interval_s,
            log=log,
        )
        before = await engine.metrics()
        events = await run_watched(
            replay(
                engine,
                toolbox,
                per_agent,
                shape=shape,
                mode=mode,
                seats=args.seats,
                tau_s=args.tau_s,
                warm_lead_s=args.warm_lead_s,
                log=log,
            ),
            monitor,
        )
        await engine.wait_idle(args.idle_timeout_s)
        grown = metric_deltas(before, await engine.metrics(), "tokenspeed:")
    events.to_csv(out / "log.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(grown, indent=1))
    return {
        "tier": tier,
        "mode": mode,
        "seats": args.seats,
        "kv_tokens": args.kv_tokens,
        "kv_cache_tokens": kv_cache_tokens,
        "initial_context": args.initial_context,
        "context": args.context,
        **summarize(events),
        **summarize_timeline(pd.read_csv(out / "memory.csv")),
        # None where the engine reported no sample, as without a Disk tier.
        "disk_write_bytes": metric_total(grown, DISK_IO_BYTES, direction="write"),
        "disk_read_bytes": metric_total(grown, DISK_IO_BYTES, direction="read"),
        "prefix_host_hit_tokens": metric_total(grown, PREFIX_HOST_HIT_TOKENS),
        "prefix_unresumable_kv_tokens": metric_total(
            grown, PREFIX_UNRESUMABLE_KV_TOKENS
        ),
        # None without Host L2 (device tier): nothing is written back.
        "evict_writeback_wait_s": metric_total(grown, WRITE_BACK_FENCE_SECONDS),
        "preemptions": metric_total(grown, NUM_PREEMPTIONS),
    }


def write_status(out: Path, status: str, reason: str | None, started: float) -> None:
    (out / "status.json").write_text(
        json.dumps(
            {"status": status, "reason": reason, "elapsed_s": time.time() - started},
            indent=1,
        )
    )


def main() -> None:
    started = time.time()
    args = parser().parse_args()
    tier, _ = args.run
    sizes = TierSizes(
        host_gb=args.host_l2_gb,
        disk_dir=args.disk_dir,
        disk_gb=args.disk_gb,
        disk_io=args.disk_io,
        disk_write_mbps=args.disk_write_mbps,
        disk_host_blocks_fraction=args.disk_host_blocks_fraction,
        disk_write_host_blocks_fraction=args.disk_write_host_blocks_fraction,
        disk_ready_timeout_ms=args.disk_ready_timeout_ms,
    )
    sizes.validate({tier})
    check_fits(
        agents=args.agents,
        sampled_agents=args.sampled_agents,
        seats=args.seats,
        kv_tokens=args.kv_tokens,
        context=args.context,
        initial_context=args.initial_context,
        max_out=args.max_out,
    )
    config = load_engine_config(args.engine_config)
    costs = load_costs(args.tool_costs)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    shape = workload_shape(args)
    steps = load_steps(args.trace_db, rebuild=False)
    k = args.requests_per_agent
    request_ids = sample_requests(
        steps, args.sampled_agents * k, seed=args.seed, min_tools=1, max_steps=12
    )
    requests = build_requests(steps, request_ids, costs, shape, args.seed)
    per_agent = [requests[i * k : (i + 1) * k] for i in range(args.agents)]
    server_args = engine_args(
        model=args.model,
        base_args=config.args,
        tier=tier,
        sizes=sizes,
        kv_tokens=args.kv_tokens,
        metrics_port=args.metrics_port,
    )
    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                "args": {key: str(value) for key, value in vars(args).items()},
                "engine_args": server_args,
                "engine_env": config.env,
                "shape": dataclasses.asdict(shape),
                "request_ids": request_ids,
                "tool_costs": {
                    tool: dataclasses.asdict(cost) for tool, cost in costs.items()
                },
            },
            indent=1,
        )
    )

    try:
        toolbox = Toolbox.build(args.toolbox_dir)
        engine = Engine.start(
            server_args,
            env=config.env,
            startup_timeout_s=args.startup_timeout_s,
            metrics_port=args.metrics_port,
        )
        try:
            row = asyncio.run(measure(engine, per_agent, args, shape, toolbox))
        finally:
            engine.shutdown()
    except BaseException as error:
        write_status(
            args.output_dir, "failed", f"{type(error).__name__}: {error}", started
        )
        raise
    pd.DataFrame([row]).to_csv(args.output_dir / "summary.csv", index=False)
    write_status(args.output_dir, "ok", None, started)
    print(pd.DataFrame([row]).round(2).T.to_string(header=False))


if __name__ == "__main__":
    main()
