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

"""A run's memory timeline, and the watchdog that ends the run before the
machine runs out of memory.

On a unified-memory machine such as GB10 the Device pool, Host L2, the
tools and the OS share one DRAM; running it out stalls the whole machine.
Every ``interval_s`` the monitor appends a row to its CSV file: the kernel's
``MemAvailable``, the engine's load, the resident share of its Device KV
pages (reclaimable prefix entries included) and the bytes its Disk tier has
moved. Below ``floor_bytes`` of ``MemAvailable`` it raises
``MemoryFloorReached``, and ``run_watched`` cancels the run.
"""

from __future__ import annotations

import asyncio
import csv
from collections.abc import Awaitable
from pathlib import Path
from test.agent_offload.events import EngineLoad, EventLog
from test.agent_offload.metrics import DISK_IO_BYTES, KV_RESIDENT_USAGE, metric_total
from typing import Protocol, TypeVar

import pandas as pd

T = TypeVar("T")

COLUMNS = (
    "t_s",
    "mem_available_bytes",
    "num_running",
    "num_waiting",
    "kv_active_pages",
    "kv_total_pages",
    "kv_resident_usage",
    "disk_read_bytes",
    "disk_write_bytes",
)


class MemoryFloorReached(RuntimeError):
    pass


class MonitoredEngine(Protocol):
    def load(self) -> EngineLoad: ...

    async def metrics(self) -> dict[str, float]: ...


def mem_available_bytes(meminfo: str) -> int:
    """``MemAvailable`` from the text of ``/proc/meminfo``, in bytes."""
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            _, value, unit = line.split()
            if unit != "kB":
                raise ValueError(f"unexpected MemAvailable unit {unit!r}")
            return int(value) * 1024
    raise ValueError("no MemAvailable line in /proc/meminfo")


class MemoryMonitor:
    def __init__(
        self,
        engine: MonitoredEngine,
        *,
        path: Path,
        meminfo: Path,
        floor_bytes: int,
        interval_s: float,
        log: EventLog,
    ):
        self.engine = engine
        self.path = path
        self.meminfo = meminfo
        self.floor_bytes = floor_bytes
        self.interval_s = interval_s
        # The run's clock, so the timeline lines up with its event log.
        self.log = log

    async def run(self) -> None:
        """Sample until cancelled or under the floor."""
        with self.path.open("w", newline="") as file:
            writer = csv.DictWriter(file, COLUMNS)
            writer.writeheader()
            while True:
                # MemAvailable and the load are local reads; check the floor
                # before the metrics fetch, which can take a while.
                row = {"t_s": self.log.now()}
                row["mem_available_bytes"] = mem_available_bytes(
                    self.meminfo.read_text()
                )
                load = self.engine.load()
                row |= {
                    "num_running": load.num_running,
                    "num_waiting": load.num_waiting,
                    "kv_active_pages": load.kv_active_pages,
                    "kv_total_pages": load.kv_total_pages,
                }
                if row["mem_available_bytes"] < self.floor_bytes:
                    writer.writerow(row)
                    raise MemoryFloorReached(
                        f"MemAvailable {row['mem_available_bytes']} B is under "
                        f"the {self.floor_bytes} B floor"
                    )
                samples = await self.engine.metrics()
                row |= {
                    "kv_resident_usage": metric_total(samples, KV_RESIDENT_USAGE),
                    "disk_read_bytes": metric_total(
                        samples, DISK_IO_BYTES, direction="read"
                    ),
                    "disk_write_bytes": metric_total(
                        samples, DISK_IO_BYTES, direction="write"
                    ),
                }
                writer.writerow(row)
                file.flush()
                await asyncio.sleep(self.interval_s)


async def run_watched(work: Awaitable[T], monitor: MemoryMonitor) -> T:
    """Await ``work`` while ``monitor`` samples. A monitor that fails, or
    reaches the floor, cancels ``work`` and raises its error."""
    work_task = asyncio.ensure_future(work)
    watch = asyncio.create_task(monitor.run())
    try:
        await asyncio.wait({work_task, watch}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        work_task.cancel()
        watch.cancel()
        await asyncio.gather(work_task, watch, return_exceptions=True)
    if not watch.cancelled() and watch.exception() is not None:
        raise watch.exception()
    return work_task.result()


def summarize_timeline(timeline: pd.DataFrame) -> dict:
    """The lowest ``MemAvailable`` and the highest resident Device KV share
    a run's timeline saw."""
    return {
        "min_mem_available_gb": float(timeline.mem_available_bytes.min()) / 2**30,
        "peak_kv_resident_usage": float(timeline.kv_resident_usage.max()),
    }
