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

"""Bring the machine back to the same state before every E4 run, and record
that state (``GB10_TEST_PLAN.md``, E4).

Runs on the host as root, which dropping the page cache and TRIM need:
``sweep.py`` calls ``reset`` before each run, and by hand

    sudo python3 -m test.agent_offload.reset_env baseline --output baseline.json
    sudo python3 -m test.agent_offload.reset_env reset --baseline baseline.json \
        --disk-root /mnt/nvme/agent-offload --output env.json

``baseline`` records ``MemAvailable`` and the GPU temperature of the idle
machine, with the resident service stopped (E0). ``reset``:

1. checks that no run container (label ``agent-offload.run``) and no GPU
   compute process is left;
2. empties the Disk tier directory, ``<disk root>/ts-disk``. It deletes as
   root, so it refuses a disk root without the marker file
   ``.agent-offload-disk-root``;
3. drops the page cache, so every run reads from the drive;
4. TRIMs the drive, which slows down as stale blocks pile up;
5. waits for ``MemAvailable`` to come within 2 GiB of the baseline (5 min,
   else ``ResetFailed``: memory leaked, and the sweep stops), and for the
   GPU to cool to within 5 °C of its idle temperature (15 min, else the run
   goes ahead marked ``env_warm``);
6. returns the starting state: ``MemAvailable``, GPU temperature and SM
   clock, the drive's free space and temperature.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from test.agent_offload.meminfo import mem_available_bytes

RUN_LABEL = "agent-offload.run"
DISK_ROOT_MARKER = ".agent-offload-disk-root"
DISK_TIER_DIR = "ts-disk"
MEM_TOLERANCE_BYTES = 2 << 30
MEM_TIMEOUT_S = 300.0
TEMP_TOLERANCE_C = 5.0
TEMP_TIMEOUT_S = 900.0
MEMINFO = Path("/proc/meminfo")


class ResetFailed(RuntimeError):
    pass


def _output(argv: list[str]) -> str:
    return subprocess.run(argv, capture_output=True, text=True, check=True).stdout


def parse_gpu_query(text: str) -> dict:
    """``nvidia-smi --query-gpu=temperature.gpu,clocks.sm`` without header
    or units, for one GPU."""
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ResetFailed(f"expected one GPU, nvidia-smi listed {len(lines)}")
    temp, clock = (field.strip() for field in lines[0].split(","))
    return {"gpu_temp_c": float(temp), "gpu_sm_clock_mhz": float(clock)}


def gpu_status() -> dict:
    return parse_gpu_query(
        _output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,clocks.sm",
                "--format=csv,noheader,nounits",
            ]
        )
    )


def leftovers() -> list[str]:
    """Run containers and GPU compute processes still alive."""
    containers = _output(["docker", "ps", "-q", "--filter", f"label={RUN_LABEL}"])
    processes = _output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name",
            "--format=csv,noheader",
        ]
    )
    return [
        *(f"container {c}" for c in containers.split()),
        *(f"GPU process {p}" for p in processes.splitlines() if p.strip()),
    ]


def clear_disk_tier(disk_root: Path) -> Path:
    """Empty ``<disk_root>/ts-disk``, the run's Disk tier directory."""
    if not (disk_root / DISK_ROOT_MARKER).is_file():
        raise ResetFailed(
            f"{disk_root} has no {DISK_ROOT_MARKER}; create it to let the reset "
            f"delete {disk_root / DISK_TIER_DIR}"
        )
    tier_dir = disk_root / DISK_TIER_DIR
    if tier_dir.exists():
        shutil.rmtree(tier_dir)
    tier_dir.mkdir()
    return tier_dir


def drop_page_cache() -> None:
    os.sync()
    Path("/proc/sys/vm/drop_caches").write_text("3\n")


def mount_point(path: Path) -> str:
    return _output(["findmnt", "-n", "-o", "TARGET", "--target", str(path)]).strip()


def trim(path: Path) -> str:
    return _output(["fstrim", "-v", mount_point(path)]).strip()


def drive_temperature_c(path: Path) -> float | None:
    """The NVMe controller's temperature, or None for a drive without one."""
    source = _output(["findmnt", "-n", "-o", "SOURCE", "--target", str(path)])
    match = re.search(r"nvme\d+", source)
    if match is None:
        return None
    sensors = sorted(
        Path(f"/sys/class/nvme/{match.group()}").glob("hwmon*/temp1_input")
    )
    if not sensors:
        return None
    return int(sensors[0].read_text()) / 1000


def wait_until(
    settled: Callable[[], bool],
    timeout_s: float,
    interval_s: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Poll ``settled`` until it holds; False if ``timeout_s`` passed first."""
    deadline = clock() + timeout_s
    while not settled():
        if clock() > deadline:
            return False
        sleep(interval_s)
    return True


def memory_settled(available_bytes: int, baseline_bytes: int) -> bool:
    return available_bytes >= baseline_bytes - MEM_TOLERANCE_BYTES


def gpu_cooled(temp_c: float, baseline_c: float) -> bool:
    return temp_c <= baseline_c + TEMP_TOLERANCE_C


def record_baseline() -> dict:
    return {
        "mem_available_bytes": mem_available_bytes(MEMINFO.read_text()),
        **gpu_status(),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def reset(baseline: dict, disk_root: Path) -> dict:
    """Run the reset steps (see the module docstring); the starting state."""
    left = leftovers()
    if left:
        raise ResetFailed(f"left from an earlier run: {left}")
    tier_dir = clear_disk_tier(disk_root)
    drop_page_cache()
    trimmed = trim(tier_dir)

    def available() -> int:
        return mem_available_bytes(MEMINFO.read_text())

    if not wait_until(
        lambda: memory_settled(available(), baseline["mem_available_bytes"]),
        MEM_TIMEOUT_S,
        5.0,
    ):
        raise ResetFailed(
            f"MemAvailable {available()} B stayed more than {MEM_TOLERANCE_BYTES} B "
            f"under the baseline {baseline['mem_available_bytes']} B"
        )
    cooled = wait_until(
        lambda: gpu_cooled(gpu_status()["gpu_temp_c"], baseline["gpu_temp_c"]),
        TEMP_TIMEOUT_S,
        10.0,
    )
    usage = shutil.disk_usage(tier_dir)
    return {
        "mem_available_bytes": available(),
        **gpu_status(),
        "env_warm": not cooled,
        "disk_free_bytes": usage.free,
        "drive_temp_c": drive_temperature_c(tier_dir),
        "fstrim": trimmed,
        "reset_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    base = sub.add_parser("baseline", help="record the idle machine's state")
    base.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("reset", help="reset before a run")
    run.add_argument("--baseline", type=Path, required=True)
    run.add_argument("--disk-root", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.command == "baseline":
        state = record_baseline()
    else:
        state = reset(json.loads(args.baseline.read_text()), args.disk_root)
    args.output.write_text(json.dumps(state, indent=1))
    print(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
