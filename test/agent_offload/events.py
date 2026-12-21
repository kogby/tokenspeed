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

"""The replay's event log, with one row per model step, tool call, wait or
cache hint and times in seconds from the log's start, and the record of a
finished request."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class EventLog:
    start: float = field(default_factory=time.perf_counter)
    rows: list[dict] = field(default_factory=list)

    def now(self) -> float:
        return time.perf_counter() - self.start

    def add(self, **row) -> None:
        self.rows.append(row)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


@dataclass(frozen=True, slots=True)
class Generation:
    """One finished request, with ``time.perf_counter`` timestamps."""

    output_ids: list[int]
    prompt_tokens: int
    # Prompt tokens served from the prefix cache (any tier).
    cached_tokens: int
    completion_tokens: int
    submitted_s: float
    first_token_s: float
    finished_s: float
    # The arrival time of every output chunk, when the caller asked for them.
    chunk_times_s: list[float]


@dataclass(frozen=True, slots=True)
class EngineLoad:
    """An engine's latest reported load."""

    num_running: int
    num_waiting: int
    # Device KV pages that running requests hold.
    kv_active_pages: int
    kv_total_pages: int
