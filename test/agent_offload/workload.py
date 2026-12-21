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

"""Trace requests turned into scripts an agent replays.

Each step prefills the step's new tokens, decodes the recorded number of
output tokens, then runs a tool in place of the recorded tool call
(``tools.py``). Requests are scaled down to fit a local model (``Shape``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from test.agent_offload.tools import Cost
from test.agent_offload.tracelab import category, tool_names

import pandas as pd


@dataclass(frozen=True, slots=True)
class Step:
    new_tokens: int
    out_tokens: int
    # The tool replayed after the model step, or None for a request's last step.
    tool: str | None
    # Work units of the tool; milliseconds for "sleep".
    units: int
    # The trace category of the wait, such as "shell", "web" or "human".
    category: str
    # The recorded duration after the caps; only the oracle policy reads it.
    duration_s: float


@dataclass(frozen=True, slots=True)
class Request:
    request_id: int
    steps: list[Step]
    # Time before the session's next request (a wait on a person).
    gap_s: float


@dataclass(frozen=True, slots=True)
class Shape:
    """How trace requests are scaled down to fit a local model."""

    # Shrink an agent's context when it would pass this many tokens.
    context_cap: int
    # Context size after shrinking.
    summary_tokens: int
    # Prompt size of an agent's first step.
    system_tokens: int
    # Most new tokens per step.
    max_new_tokens: int
    # Most decoded tokens per step.
    max_out_tokens: int
    # Longest tool call.
    max_tool_s: float
    # Longest wait on a person; 0 drops them.
    max_human_s: float
    # Longest gap between a session's requests; 0 drops them.
    max_gap_s: float


def check_fits(
    *,
    agents: int,
    sampled_agents: int,
    seats: int,
    kv_tokens: int,
    context: int,
    initial_context: int,
    max_out: int,
) -> None:
    """Refuse a run the Device pool of ``kv_tokens`` tokens cannot hold."""
    if not 1 <= agents <= sampled_agents:
        raise ValueError("--agents must be between 1 and --sampled-agents")
    if seats < 1:
        raise ValueError("--seats must be positive")
    # A seated agent must never wait on another for Device room: the
    # retraction snapshot pool is off (tiers.py), so its request would abort.
    if seats * context > kv_tokens:
        raise ValueError("--kv-tokens must hold --seats full contexts (--context)")
    if initial_context + max_out > context:
        raise ValueError("an agent's first step must fit in --context")


# The tools that replay each trace category; other categories sleep.
TOOL_MIX = {"shell": ["spin", "stream", "pandas-small"], "read": ["spin"]}


def build_requests(
    steps: pd.DataFrame,
    request_ids: list[int],
    costs: dict[str, Cost],
    shape: Shape,
    seed: int,
) -> list[Request]:
    """Turn trace requests into scripts to replay; ``costs`` holds each
    non-sleep tool's ``Cost``."""
    rng = random.Random(seed)
    gaps = request_gaps(steps) if shape.max_gap_s > 0 else {}
    requests = []
    for request_id in request_ids:
        script = []
        for row in steps[steps.request_id == request_id].itertuples():
            new_tokens = min(int(row.new_tokens or 0), shape.max_new_tokens)
            out_tokens = max(1, min(int(row.output_tokens or 1), shape.max_out_tokens))
            tool, units, cat, duration_s = None, 0, "", 0.0
            waits = not row.is_last and row.T_s > 0
            if waits and row.human_wait and shape.max_human_s > 0:
                cat = "human"
                duration_s = min(row.T_s, shape.max_human_s)
                tool, units = "sleep", int(duration_s * 1000)
            elif waits and not row.human_wait:
                names = tool_names(row.tools)
                cat = category(names[0]) if names else "shell"
                duration_s = min(row.T_s, shape.max_tool_s)
                tool = rng.choice(TOOL_MIX.get(cat, ["sleep"]))
                if tool != "sleep":
                    units = costs[tool].units(duration_s)
                    if units >= 1:
                        duration_s = costs[tool].wall(units)
                    else:
                        tool = "sleep"  # too short for the tool
                if tool == "sleep":
                    units = int(duration_s * 1000)
            script.append(Step(new_tokens, out_tokens, tool, units, cat, duration_s))
        gap_s = min(gaps.get(int(request_id), 0.0), shape.max_gap_s)
        requests.append(Request(int(request_id), script, gap_s))
    return requests


def request_gaps(steps: pd.DataFrame) -> dict[int, float]:
    """Seconds between each request and the next one in the same session."""
    first = (
        steps.groupby("request_id")
        .agg(
            session=("session_id", "first"),
            t_in=("t_in", "min"),
            t_out=("t_out", "max"),
        )
        .sort_index()
    )
    next_same_session = first.session.eq(first.session.shift(-1))
    gap = (first.t_in.shift(-1) - first.t_out).dt.total_seconds().clip(lower=0)
    return gap.where(next_same_session, 0.0).fillna(0.0).to_dict()


def sample_requests(
    steps: pd.DataFrame, n: int, seed: int, min_tools: int, max_steps: int
) -> list[int]:
    """``n`` request ids drawn uniformly from those with at least ``min_tools``
    tool calls and at most ``max_steps`` steps."""
    per_request = steps.groupby("request_id").agg(
        n=("step", "size"), tools=("n_tool_calls", "sum")
    )
    eligible = per_request[
        (per_request.tools >= min_tools) & (per_request.n <= max_steps)
    ].index.to_list()
    return [int(r) for r in random.Random(seed).sample(eligible, n)]
