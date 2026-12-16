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

"""Reading the engine's Prometheus samples and a decoding neighbour's token
times."""

from __future__ import annotations

import statistics


def parse_metrics(text: str) -> dict[str, float]:
    """Prometheus text samples keyed by name and labels as written
    (``name{label="value"}``)."""
    samples = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            key, _, value = line.rpartition(" ")
            samples[key] = float(value)
    return samples


def metric_deltas(
    before: dict[str, float], after: dict[str, float], prefix: str
) -> dict[str, float]:
    """How much each sample whose key starts with ``prefix`` grew."""
    return {
        key: value - before.get(key, 0.0)
        for key, value in after.items()
        if key.startswith(prefix)
    }


def flat_name(key: str) -> str:
    """A sample key as a column name: ``tokenspeed:disk_io_bytes_total{direction="read"}``
    becomes ``disk_io_bytes_total.direction=read``."""
    name, _, labels = key.removeprefix("tokenspeed:").partition("{")
    labels = labels.rstrip("}").replace('"', "").replace(",", ".")
    return f"{name}.{labels}" if labels else name


def disk_bytes(direction: str) -> str:
    """The sample of the bytes a rank moved to (``write``) or from (``read``)
    its Disk file."""
    return f'tokenspeed:disk_io_bytes_total{{direction="{direction}"}}'


def stall_ms(chunk_times_s: list[float], start_s: float, end_s: float) -> dict:
    """A decoding neighbour's median gap between tokens before ``start_s``,
    and its longest gap ending between ``start_s`` and 0.5 s after
    ``end_s``; None when it stopped decoding before ``end_s``."""
    gaps = list(zip(chunk_times_s, chunk_times_s[1:]))
    before = [b - a for a, b in gaps if b < start_s]
    during = [b - a for a, b in gaps if start_s <= b <= end_s + 0.5]
    covered = bool(chunk_times_s) and chunk_times_s[-1] > end_s
    return {
        "base_gap_ms": statistics.median(before) * 1000 if before else None,
        "max_gap_ms": max(during) * 1000 if during and covered else None,
    }
