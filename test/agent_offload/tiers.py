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

"""The engine arguments of the cache tier layouts the runs compare.

* ``none``: Device only. An evicted prefix is dropped, and the agent's next
  request computes it again.
* ``host``: Device and Host L2, which evicted prefixes are written back to.
  On a discrete GPU Host L2 is separate memory; on a unified-memory machine
  such as GB10 it is the same DRAM as the Device pool, so it adds no
  capacity. It matches what llama.cpp's slot files measured there: they
  never left the page cache.
* ``disk``: Device, a small Host L2 and the Disk tier on a local NVMe drive
  (``docs/configuration/cache-tiers.md``, "Local Disk tier"). Host L2 stages
  what the Disk tier writes and reads; the Disk tier uses O_DIRECT, so what
  it holds leaves memory.

Every layout also turns the retraction snapshot pool off: a request the
Device pool cannot hold aborts, and the replay fails, instead of moving to
Host memory unseen.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

TIERS = ("none", "host", "disk")


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """A deployment's own engine arguments and the environment its processes
    start with (``configs/*.json``)."""

    args: list[str]
    # Over the harness's environment, such as kernel overrides
    # (``TOKENSPEED_KERNEL_OVERRIDE_*``).
    env: dict[str, str]


def load_engine_config(path: Path) -> EngineConfig:
    """Read ``{"args": [...], "env": {...}}``; both keys are required."""
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) != {"args", "env"}:
        raise ValueError(f"{path}: an engine config has exactly args and env")
    args, env = data["args"], data["env"]
    if not all(isinstance(arg, str) for arg in args):
        raise ValueError(f"{path}: args must be strings")
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise ValueError(f"{path}: env must map strings to strings")
    return EngineConfig(args=list(args), env=dict(env))


@dataclass(frozen=True, slots=True)
class TierSizes:
    """The sizes the ``host`` and ``disk`` layouts need; None where unused."""

    # Host L2 per rank, in GB (``--kvstore-size``).
    host_gb: int | None
    # A directory on a local NVMe file system with O_DIRECT (ext4 or XFS).
    disk_dir: Path | None
    disk_gb: float | None
    # "io_uring" or "psync".
    disk_io: str | None
    # The write budget, which protects the drive's endurance.
    disk_write_mbps: int | None
    # The share of Host L2 blocks Disk operations may hold at once
    # (``--disk-tier-config`` ``host_blocks_fraction``). A hybrid model
    # resumes only from a State checkpoint, so one read holds every KV page
    # under the checkpoint it reaches: unless an agent's whole context and
    # State fit in this share, the Disk tier never reads it back.
    disk_host_blocks_fraction: float | None
    # Of that share, the part cleaning writes may hold
    # (``write_host_blocks_fraction``). It also sets how much of Host L2
    # cleaning keeps free or already on Disk. Host L2 takes an evicted
    # context whole, so unless that reserve holds an agent's whole context
    # and State, each eviction drops part of the previous context before
    # cleaning wrote it, and the Disk tier loses that context.
    disk_write_host_blocks_fraction: float | None
    # How long a finished Disk read waits for its request
    # (``ready_timeout_ms``). The request may queue behind another agent's
    # whole prefill; if the read expires first, the context is computed
    # again.
    disk_ready_timeout_ms: int | None

    def validate(self, tiers: set[str]) -> None:
        if tiers & {"host", "disk"} and self.host_gb is None:
            raise ValueError("the host and disk tiers need --host-l2-gb")
        disk = (
            self.disk_dir,
            self.disk_gb,
            self.disk_io,
            self.disk_write_mbps,
            self.disk_host_blocks_fraction,
            self.disk_write_host_blocks_fraction,
            self.disk_ready_timeout_ms,
        )
        if "disk" in tiers and any(value is None for value in disk):
            raise ValueError(
                "the disk tier needs --disk-dir, --disk-gb, --disk-io, "
                "--disk-write-mbps, --disk-host-blocks-fraction, "
                "--disk-write-host-blocks-fraction and --disk-ready-timeout-ms"
            )

    def disk_tier_config(self) -> dict:
        """The Disk tier's tuning keys (``--disk-tier-config``)."""
        return {
            "host_blocks_fraction": self.disk_host_blocks_fraction,
            "write_host_blocks_fraction": self.disk_write_host_blocks_fraction,
            "ready_timeout_ms": self.disk_ready_timeout_ms,
        }


def tier_args(tier: str, sizes: TierSizes) -> list[str]:
    """The engine arguments that select ``tier``'s cache layout."""
    if tier == "none":
        return ["--disable-kvstore", "--retraction-snapshot-ratio", "0"]
    host = [
        "--kvstore-size",
        str(sizes.host_gb),
        "--kvstore-write-policy",
        "write_back",
        "--retraction-snapshot-ratio",
        "0",
    ]
    if tier == "host":
        return host
    if tier == "disk":
        return [
            *host,
            "--disk-tier-paths",
            str(sizes.disk_dir),
            "--disk-tier-size-gb",
            str(sizes.disk_gb),
            "--disk-tier-io",
            str(sizes.disk_io),
            "--disk-tier-write-mbps",
            str(sizes.disk_write_mbps),
            "--disk-tier-config",
            json.dumps(sizes.disk_tier_config()),
        ]
    raise ValueError(f"unknown tier {tier!r}")


def engine_args(
    *,
    model: str,
    base_args: list[str],
    tier: str,
    sizes: TierSizes,
    kv_tokens: int,
    metrics_port: int,
) -> list[str]:
    """A run's full engine command line: the model, the deployment's own
    arguments, the tier layout, a Device pool of ``kv_tokens`` tokens and
    Prometheus metrics on ``metrics_port``."""
    return [
        "--model",
        model,
        *base_args,
        *tier_args(tier, sizes),
        "--max-total-tokens",
        str(kv_tokens),
        "--enable-metrics",
        "--metrics-port",
        str(metrics_port),
    ]
