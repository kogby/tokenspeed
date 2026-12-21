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

import re
import statistics

# One ``label="value"`` pair of a sample key; values escape ``"`` and ``\``.
_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')

# Bytes a rank's Disk executor moved to (``direction="write"``) or from
# (``direction="read"``) its file.
DISK_IO_BYTES = "tokenspeed:disk_io_bytes_total"
# Matched KV tokens past the last point a request could resume from, which
# for a hybrid model is the last State checkpoint (docs/design/scheduler.md).
PREFIX_UNRESUMABLE_KV_TOKENS = "tokenspeed:prefix_unresumable_kv_tokens_total"
# Admitted prompt tokens loaded from Host L2, including what Disk supplied.
PREFIX_HOST_HIT_TOKENS = "tokenspeed:prefix_host_hit_tokens_total"
# Resident Device KV pages, reclaimable prefix entries included, over the
# usable pages (0-1).
KV_RESIDENT_USAGE = "tokenspeed:kv_cache_resident_usage_perc"
# Device seconds the engine's steps waited for the stream-ordered copies of
# evicted pages to Host L2 (write_back policy) beyond the forwards they
# waited on anyway; a retraction image's L2 copy counts too. Present on an
# engine with Host L2 and metrics, from its first forward.
WRITE_BACK_FENCE_SECONDS = "tokenspeed:cache_write_back_fence_seconds_total"
# Requests a capacity retraction suspended; zero means the fence time above
# is all eviction.
NUM_PREEMPTIONS = "tokenspeed:num_preemptions_total"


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


def split_key(key: str) -> tuple[str, dict[str, str]]:
    """A sample key's metric name and labels."""
    name, _, labels = key.partition("{")
    return name, dict(_LABEL.findall(labels))


def metric_total(samples: dict[str, float], name: str, **labels: str) -> float | None:
    """The sum of the samples of ``name`` whose labels include ``labels``, or
    None when the engine reported no such sample."""
    values = []
    for key, value in samples.items():
        sample_name, sample_labels = split_key(key)
        if sample_name == name and labels.items() <= sample_labels.items():
            values.append(value)
    return sum(values) if values else None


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
