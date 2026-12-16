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

"""Agents sharing one engine whose Device KV holds only some of their
contexts, across cache tier layouts and residency modes.

    python -m test.agent_offload.run_offload --model <model> \
        --engine-args test/agent_offload/configs/gb10_qwen3_8b.json \
        --trace-db <syfi_coding_trace.duckdb> --toolbox-dir <dir> \
        --output-dir <dir> --runs none:resident none:lru disk:lru disk:tool \
        --agents 2 4 6 --seats 2 --kv-agents 2 --metrics-port 18090 \
        --host-l2-gb 8 --disk-dir <nvme dir> --disk-gb 64 --disk-io io_uring \
        --disk-write-mbps 2000

Each ``TIER:MODE`` run replays the same requests (``workload.py``) with the
tier layout of ``tiers.py`` and the residency mode of ``residency.py``. The
engine starts once per tier, with a Device pool of ``--kv-agents`` full
contexts, and its cache is flushed before every run. Writes ``config.json``,
``summary.csv`` and per run ``log_<run>.csv`` and ``metrics_<run>.json`` (the
growth of every ``tokenspeed:`` sample) to ``--output-dir``.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
from pathlib import Path
from test.agent_offload.engine import Engine
from test.agent_offload.metrics import flat_name, metric_deltas
from test.agent_offload.replay import replay, summarize
from test.agent_offload.residency import MODES
from test.agent_offload.tiers import TIERS, TierSizes, engine_args
from test.agent_offload.tools import TOOL_NAMES, Toolbox
from test.agent_offload.tracelab import load_steps
from test.agent_offload.workload import (
    Request,
    Shape,
    build_requests,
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
        "--engine-args",
        type=Path,
        required=True,
        help="JSON list of the deployment's other engine arguments",
    )
    p.add_argument("--trace-db", type=Path, required=True)
    p.add_argument("--toolbox-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--runs", type=parse_run, nargs="+", required=True)
    p.add_argument("--agents", type=int, nargs="+", required=True)
    p.add_argument(
        "--seats",
        type=int,
        required=True,
        help="agents that may run a model step at once",
    )
    p.add_argument(
        "--kv-agents",
        type=int,
        required=True,
        help="full contexts the Device KV pool holds (--max-total-tokens)",
    )
    p.add_argument("--metrics-port", type=int, required=True)
    p.add_argument("--host-l2-gb", type=int)
    p.add_argument("--disk-dir", type=Path)
    p.add_argument("--disk-gb", type=float)
    p.add_argument("--disk-io", choices=("io_uring", "psync"))
    p.add_argument("--disk-write-mbps", type=int)
    # The workload; the defaults are the baseline of the llama.cpp study.
    p.add_argument("--requests-per-agent", type=int, default=2)
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--max-out", type=int, default=512)
    p.add_argument("--max-tool-s", type=float, default=120.0)
    p.add_argument("--human-cap-s", type=float, default=120.0)
    p.add_argument("--gap-cap-s", type=float, default=120.0)
    p.add_argument("--seed", type=int, default=0, help="picks the requests")
    p.add_argument("--tau-s", type=float, default=2.0)
    p.add_argument("--warm-lead-s", type=float, default=1.0)
    p.add_argument("--calibration-repeats", type=int, default=3)
    p.add_argument("--startup-timeout-s", type=float, default=1800.0)
    p.add_argument("--idle-timeout-s", type=float, default=120.0)
    return p


async def run_tier(
    engine: Engine,
    tier: str,
    modes: list[str],
    per_agent: list[list[Request]],
    args: argparse.Namespace,
    shape: Shape,
    toolbox: Toolbox,
    rows: list[dict],
) -> None:
    async with engine:
        kv_cache_tokens = engine.kv_cache_size_tokens()
        for mode in modes:
            for n in args.agents:
                name = f"{tier}_{mode}_S{args.seats}_K{args.kv_agents}_N{n}"
                await engine.flush_cache(args.idle_timeout_s)
                before = await engine.metrics()
                log = await replay(
                    engine,
                    toolbox,
                    per_agent[:n],
                    shape=shape,
                    mode=mode,
                    seats=args.seats,
                    tau_s=args.tau_s,
                    warm_lead_s=args.warm_lead_s,
                )
                await engine.flush_cache(args.idle_timeout_s)
                grown = metric_deltas(before, await engine.metrics(), "tokenspeed:")
                log.to_csv(args.output_dir / f"log_{name}.csv", index=False)
                (args.output_dir / f"metrics_{name}.json").write_text(
                    json.dumps(grown, indent=1)
                )
                disk = {
                    flat_name(key): value
                    for key, value in grown.items()
                    if key.startswith("tokenspeed:disk_io_bytes_total")
                }
                rows.append(
                    {
                        "tier": tier,
                        "mode": mode,
                        "seats": args.seats,
                        "kv_agents": args.kv_agents,
                        "kv_cache_tokens": kv_cache_tokens,
                        **summarize(log),
                        **disk,
                    }
                )
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(args.output_dir / "summary.csv", index=False)


def main() -> None:
    args = parser().parse_args()
    sizes = TierSizes(
        host_gb=args.host_l2_gb,
        disk_dir=args.disk_dir,
        disk_gb=args.disk_gb,
        disk_io=args.disk_io,
        disk_write_mbps=args.disk_write_mbps,
    )
    tiers = list(dict.fromkeys(tier for tier, _ in args.runs))
    sizes.validate(set(tiers))
    if args.kv_agents < args.seats:
        raise ValueError("--kv-agents must hold every seated agent's context")
    base_args = json.loads(args.engine_args.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=False)

    shape = Shape(
        context_cap=args.context,
        summary_tokens=1024,
        system_tokens=min(2048, args.context // 4),
        max_new_tokens=min(2048, args.context // 4),
        max_out_tokens=args.max_out,
        max_tool_s=args.max_tool_s,
        max_human_s=args.human_cap_s,
        max_gap_s=args.gap_cap_s,
    )
    steps = load_steps(args.trace_db, rebuild=False)
    request_ids = sample_requests(
        steps,
        max(args.agents) * args.requests_per_agent,
        seed=args.seed,
        min_tools=1,
        max_steps=12,
    )
    toolbox = Toolbox.build(args.toolbox_dir)
    costs = toolbox.calibrate(list(TOOL_NAMES), args.calibration_repeats)
    requests = build_requests(steps, request_ids, costs, shape, args.seed)
    k = args.requests_per_agent
    per_agent = [requests[i * k : (i + 1) * k] for i in range(max(args.agents))]
    kv_tokens = args.kv_agents * args.context
    (args.output_dir / "config.json").write_text(
        json.dumps(
            {
                "args": {key: str(value) for key, value in vars(args).items()},
                "engine_args": {
                    tier: engine_args(
                        model=args.model,
                        base_args=base_args,
                        tier=tier,
                        sizes=sizes,
                        kv_tokens=kv_tokens,
                        metrics_port=args.metrics_port,
                    )
                    for tier in tiers
                },
                "shape": dataclasses.asdict(shape),
                "request_ids": request_ids,
                "tool_costs": {
                    tool: dataclasses.asdict(cost) for tool, cost in costs.items()
                },
            },
            indent=1,
        )
    )

    rows: list[dict] = []
    for tier in tiers:
        engine = Engine.start(
            engine_args(
                model=args.model,
                base_args=base_args,
                tier=tier,
                sizes=sizes,
                kv_tokens=kv_tokens,
                metrics_port=args.metrics_port,
            ),
            startup_timeout_s=args.startup_timeout_s,
            metrics_port=args.metrics_port,
        )
        try:
            modes = [mode for run_tier_name, mode in args.runs if run_tier_name == tier]
            asyncio.run(
                run_tier(engine, tier, modes, per_agent, args, shape, toolbox, rows)
            )
        finally:
            engine.shutdown()
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
