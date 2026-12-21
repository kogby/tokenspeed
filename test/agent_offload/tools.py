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

"""The programs that stand in for trace tool calls.

The trace records each tool call's name and duration but not its input, so a
call becomes one of these programs, picked by category and sized by duration
(``workload.build_requests``). Each takes a number of work units, so under
contention a call takes longer instead of doing less:

* ``sleep``: units are milliseconds; for waits on the web, a subagent or a
  person, and calls too short for any other tool.
* ``spin``: one core, a million Python loop iterations per unit.
* ``stream``: every core, one pass over three 256 MiB arrays per unit
  (``kernels/stream.c``), which competes with decode for memory bandwidth.
* ``pandas-small``: one core, a join/group/sort pass over 8M rows per unit
  (``kernels/pandas_job.py``).

Each tool's ``Cost`` is fitted once on the machine and saved, so repeated
runs replay the same work units (``run_offload --tool-costs``):

    python -m test.agent_offload.tools --toolbox-dir <dir> --repeats 3 \
        --output tool_costs.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

KERNELS = Path(__file__).resolve().with_name("kernels")
_SPIN = "import sys\nfor _ in range(int(sys.argv[1]) * 1_000_000): pass"
TOOL_NAMES = ("sleep", "spin", "stream", "pandas-small")


@dataclass(frozen=True, slots=True)
class Cost:
    """Wall time of ``k`` work units run alone: ``s0 + k * u`` seconds."""

    s0: float
    u: float

    def units(self, seconds: float) -> int:
        """The number of units whose time alone is closest to ``seconds``."""
        return max(0, round((seconds - self.s0) / self.u))

    def wall(self, units: int) -> float:
        return self.s0 + units * self.u


def save_costs(costs: dict[str, Cost], path: Path) -> None:
    path.write_text(
        json.dumps(
            {tool: {"s0": c.s0, "u": c.u} for tool, c in costs.items()}, indent=1
        )
    )


def load_costs(path: Path) -> dict[str, Cost]:
    """The costs ``save_costs`` wrote; every tool but ``sleep`` must be there."""
    costs = {
        tool: Cost(float(cost["s0"]), float(cost["u"]))
        for tool, cost in json.loads(path.read_text()).items()
    }
    missing = set(TOOL_NAMES) - {"sleep"} - set(costs)
    if missing:
        raise ValueError(f"{path} has no cost for {sorted(missing)}")
    return costs


@dataclass(frozen=True, slots=True)
class Toolbox:
    """The tool programs, with the stream kernel built into ``bin_dir``."""

    bin_dir: Path

    @classmethod
    def build(cls, bin_dir: Path) -> Toolbox:
        """Compile the stream kernel into ``bin_dir`` unless it is there."""
        bin_dir.mkdir(parents=True, exist_ok=True)
        stream = bin_dir / "stream"
        if not stream.exists():
            subprocess.run(
                ["cc", "-O2", "-pthread", str(KERNELS / "stream.c"), "-o", str(stream)],
                check=True,
            )
        return cls(bin_dir)

    def argv(self, tool: str, units: int) -> list[str]:
        """The command line that runs ``units`` units of ``tool``."""
        n = str(units)
        if tool == "spin":
            return [sys.executable, "-c", _SPIN, n]
        if tool == "stream":
            return [str(self.bin_dir / "stream"), str(os.cpu_count()), "256", n]
        if tool == "pandas-small":
            return [sys.executable, str(KERNELS / "pandas_job.py"), "8", n]
        raise ValueError(f"no program for tool {tool!r}")

    def calibrate(self, tools: list[str], repeats: int) -> dict[str, Cost]:
        """Fit each tool's ``Cost`` from runs alone at two sizes, the median of
        ``repeats`` runs each. ``sleep`` needs no fit."""
        low_high = {"spin": (50, 500), "stream": (150, 1500), "pandas-small": (1, 14)}
        costs = {}
        for tool in sorted(set(tools) - {"sleep"}):
            lo, hi = low_high[tool]
            wall_lo = statistics.median(self._time(tool, lo) for _ in range(repeats))
            wall_hi = statistics.median(self._time(tool, hi) for _ in range(repeats))
            u = (wall_hi - wall_lo) / (hi - lo)
            costs[tool] = Cost(max(0.0, wall_lo - lo * u), u)
        return costs

    def _time(self, tool: str, units: int) -> float:
        t0 = time.perf_counter()
        subprocess.run(self.argv(tool, units), capture_output=True, check=True)
        return time.perf_counter() - t0

    async def run(self, tool: str, units: int) -> None:
        """Run ``units`` units of ``tool``; a cancelled run kills its program."""
        if tool == "sleep":
            await asyncio.sleep(units / 1000)
            return
        process = await asyncio.create_subprocess_exec(
            *self.argv(tool, units),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            returncode = await process.wait()
        except asyncio.CancelledError:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
        if returncode != 0:
            raise RuntimeError(f"tool {tool} exited with {returncode}")


def main() -> None:
    p = argparse.ArgumentParser(description="Fit and save every tool's Cost.")
    p.add_argument("--toolbox-dir", type=Path, required=True)
    p.add_argument("--repeats", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; the runs share one fit")
    toolbox = Toolbox.build(args.toolbox_dir)
    save_costs(toolbox.calibrate(list(TOOL_NAMES), args.repeats), args.output)
    print(args.output.read_text())


if __name__ == "__main__":
    main()
