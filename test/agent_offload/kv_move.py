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

"""What moving one agent's KV cache out and back costs, against computing it
again, and how much either stalls another agent's decode.

    python -m test.agent_offload.kv_move --model <model> \
        --engine-config test/agent_offload/configs/gb10_qwen3_8b.json \
        --tier disk --host-l2-gb 8 --disk-dir <nvme dir> --disk-gb 64 \
        --disk-io io_uring --disk-write-mbps 2000 --disk-host-blocks-fraction 0.9 \
        --disk-write-host-blocks-fraction 1.0 --disk-ready-timeout-ms 300000 \
        --metrics-port 18090 \
        --kv-tokens 40960 --host-filler-tokens 60000 \
        --contexts 1024 4096 16384 32768 --repeats 3 --output-dir <dir>

For each context length and repeat, after flushing the cache:

1. ``cold``: prefill the context with nothing cached: the cost of rebuilding.
2. Push it out: demote its cache group, then prefill filler prompts until the
   Device pool has turned over, which writes it back to Host L2. With the
   disk tier, wait ``--settle-s`` for cleaning to write it to Disk, then
   turn Host L2 over too (``--host-filler-tokens``: at least Host L2's size
   in tokens, its bytes divided by the model's KV bytes per token).
3. ``restore``: the context plus 16 new tokens; the engine reads it back.
4. ``hot``: the context plus 16 other new tokens, now on Device.

Steps 1 and 3 run while another request decodes; its longest gap between
tokens shows how long the step stalled other agents. ``restore_cached_tokens``
and the Disk bytes read show where the restored prefix came from. Writes
``kv_move.csv`` and per repeat the growth of the ``tokenspeed:`` samples.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from test.agent_offload.engine import Engine
from test.agent_offload.events import Generation
from test.agent_offload.metrics import (
    DISK_IO_BYTES,
    metric_deltas,
    metric_total,
    stall_ms,
)
from test.agent_offload.tiers import TIERS, TierSizes, engine_args, load_engine_config

import pandas as pd

# Filler prompts are sent in pieces of at most this many tokens.
_FILLER_PIECE = 8192
_NEIGHBOUR_CONTEXT = 512


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--engine-config", type=Path, required=True)
    p.add_argument("--tier", choices=TIERS, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--metrics-port", type=int, required=True)
    p.add_argument(
        "--kv-tokens",
        type=int,
        required=True,
        help="Device pool size; must hold the longest context and the decoding neighbour",
    )
    p.add_argument("--contexts", type=int, nargs="+", required=True)
    p.add_argument("--repeats", type=int, required=True)
    p.add_argument("--host-filler-tokens", type=int)
    p.add_argument("--host-l2-gb", type=int)
    p.add_argument("--disk-dir", type=Path)
    p.add_argument("--disk-gb", type=float)
    p.add_argument("--disk-io", choices=("io_uring", "psync"))
    p.add_argument("--disk-write-mbps", type=int)
    p.add_argument("--disk-host-blocks-fraction", type=float)
    p.add_argument("--disk-write-host-blocks-fraction", type=float)
    p.add_argument("--disk-ready-timeout-ms", type=int)
    p.add_argument("--settle-s", type=float, default=5.0)
    p.add_argument(
        "--neighbour-max-tokens",
        type=int,
        default=4096,
        help="the decoding neighbour stops when the step ends, or after this many tokens",
    )
    p.add_argument("--startup-timeout-s", type=float, default=1800.0)
    p.add_argument("--idle-timeout-s", type=float, default=120.0)
    return p


class Bench:
    def __init__(self, engine: Engine, args: argparse.Namespace):
        self.engine = engine
        self.args = args
        self.rng = random.Random(0)

    def fresh(self, n: int) -> list[int]:
        return [self.rng.randrange(1000, 30000) for _ in range(n)]

    async def beside_neighbour(
        self, step: Callable[[], Awaitable[Generation]]
    ) -> tuple[Generation, dict]:
        """Run ``step`` while another request decodes, from 1 s before it
        until 0.5 s after it."""
        stop = asyncio.Event()
        neighbour = asyncio.create_task(
            self.engine.decode_until(
                self.fresh(_NEIGHBOUR_CONTEXT),
                self.args.neighbour_max_tokens,
                "neighbour",
                stop,
            )
        )
        await asyncio.sleep(1.0)
        start_s = time.perf_counter()
        result = await step()
        end_s = time.perf_counter()
        await asyncio.sleep(0.5)
        stop.set()
        stall = stall_ms((await neighbour).chunk_times_s, start_s, end_s)
        return result, stall

    async def fill(self, tokens: int) -> None:
        """Prefill ``tokens`` tokens of filler prompts, one piece at a time."""
        while tokens > 0:
            piece = min(tokens, _FILLER_PIECE)
            await self.engine.generate(
                self.fresh(piece),
                1,
                "filler",
                keep_chunk_times=False,
                cache_demote_after_s=None,
            )
            tokens -= piece

    async def once(self, context: int, repeat: int) -> tuple[dict, dict]:
        args = self.args
        await self.engine.flush_cache(args.idle_timeout_s)
        group = f"kv-{context}-{repeat}"
        prompt = self.fresh(context)
        m0 = await self.engine.metrics()
        cold, cold_stall = await self.beside_neighbour(
            lambda: self.engine.generate(
                prompt, 1, group, keep_chunk_times=False, cache_demote_after_s=None
            )
        )

        push_start = time.perf_counter()
        await self.engine.demote([group], False)
        device_tokens = self.engine.kv_cache_size_tokens()
        await self.fill(device_tokens)
        if args.tier == "disk":
            await asyncio.sleep(args.settle_s)
            await self.fill(args.host_filler_tokens + device_tokens)
        push_s = time.perf_counter() - push_start
        m1 = await self.engine.metrics()

        restore, restore_stall = await self.beside_neighbour(
            lambda: self.engine.generate(
                prompt + self.fresh(16),
                1,
                group,
                keep_chunk_times=False,
                cache_demote_after_s=None,
            )
        )
        m2 = await self.engine.metrics()
        hot = await self.engine.generate(
            prompt + self.fresh(16),
            1,
            group,
            keep_chunk_times=False,
            cache_demote_after_s=None,
        )

        def ttft(generation: Generation) -> float:
            return generation.first_token_s - generation.submitted_s

        pushed = metric_deltas(m0, m1, "tokenspeed:")
        restored = metric_deltas(m1, m2, "tokenspeed:")
        row = {
            "tier": args.tier,
            "context": context,
            "repeat": repeat,
            "cold_ttft_s": ttft(cold),
            "cold_cached_tokens": cold.cached_tokens,
            "push_s": push_s,
            "push_disk_write_bytes": metric_total(
                pushed, DISK_IO_BYTES, direction="write"
            ),
            "restore_ttft_s": ttft(restore),
            "restore_cached_tokens": restore.cached_tokens,
            "restore_disk_read_bytes": metric_total(
                restored, DISK_IO_BYTES, direction="read"
            ),
            "hot_ttft_s": ttft(hot),
            "hot_cached_tokens": hot.cached_tokens,
            "neighbour_base_gap_ms": cold_stall["base_gap_ms"],
            "cold_neighbour_max_gap_ms": cold_stall["max_gap_ms"],
            "restore_neighbour_max_gap_ms": restore_stall["max_gap_ms"],
        }
        return row, {"push": pushed, "restore": restored}

    async def run(self) -> None:
        rows = []
        async with self.engine:
            for context in self.args.contexts:
                for repeat in range(self.args.repeats):
                    row, grown = await self.once(context, repeat)
                    rows.append(row)
                    print(row, flush=True)
                    pd.DataFrame(rows).to_csv(
                        self.args.output_dir / "kv_move.csv", index=False
                    )
                    (
                        self.args.output_dir / f"metrics_{context}_{repeat}.json"
                    ).write_text(json.dumps(grown, indent=1))


def main() -> None:
    args = parser().parse_args()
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
    sizes.validate({args.tier})
    if args.tier == "disk" and args.host_filler_tokens is None:
        raise ValueError("the disk tier needs --host-filler-tokens")
    if (
        max(args.contexts) + _NEIGHBOUR_CONTEXT + args.neighbour_max_tokens
        > args.kv_tokens
    ):
        raise ValueError("--kv-tokens must hold the longest context and the neighbour")
    config = load_engine_config(args.engine_config)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    server_args = engine_args(
        model=args.model,
        base_args=config.args,
        tier=args.tier,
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
            },
            indent=1,
        )
    )
    engine = Engine.start(
        server_args,
        env=config.env,
        startup_timeout_s=args.startup_timeout_s,
        metrics_port=args.metrics_port,
    )
    try:
        asyncio.run(Bench(engine, args).run())
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
