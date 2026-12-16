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

"""TraceLab's coding-agent trace as one row per model step.

A request runs from one user message to the next. For each step:

* ``L_s``: model time, from the step's input to the model's last output.
* ``T_s``: tool time, from that output to the next step's input (0 for a
  request's last step). It also includes harness overhead and the time a
  person spent approving the tool.

The trace is the ``syfi_coding_trace.duckdb`` release of
https://github.com/uw-syfi/TraceLab (``gh release download v0.0.1 -R
uw-syfi/TraceLab -p '*.duckdb'``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Trace tool names by category. "human" is a person answering a question.
CATEGORIES = {
    "shell": {
        "exec_command",
        "Bash",
        "shell",
        "shell_command",
        "write_stdin",
        "BashOutput",
        "KillShell",
        "local_shell",
    },
    "read": {"Read", "Grep", "Glob", "LS", "view_image", "NotebookRead"},
    "edit": {"Edit", "Write", "MultiEdit", "apply_patch", "NotebookEdit"},
    "web": {"WebFetch", "WebSearch", "web_search"},
    "subagent": {"Agent", "Task", "TaskOutput", "wait_agent", "spawn_agent"},
    "human": {"AskUserQuestion", "request_user_input"},
    "plan": {
        "TaskUpdate",
        "TaskCreate",
        "TaskList",
        "TaskGet",
        "TodoWrite",
        "update_plan",
        "ExitPlanMode",
        "EnterPlanMode",
    },
}
_CATEGORY_OF = {name: cat for cat, names in CATEGORIES.items() for name in names}


def tool_names(value) -> list[str]:
    """A step's tool names: the trace stores a list, or null for none."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(name) for name in value]
    return []


def category(tool_name: str | None) -> str:
    """The category of a trace tool name: a key of ``CATEGORIES``, ``mcp`` or
    ``other``."""
    if tool_name is None:
        return "other"
    if tool_name.startswith("mcp__"):
        return "mcp"
    return _CATEGORY_OF.get(tool_name, "other")


_INPUT_EVENTS = "('user_message', 'tool_result')"
_OUTPUT_EVENTS = "('reasoning', 'text', 'tool_call')"

_STEPS_SQL = f"""
with ev as (
  select round_pk,
         min(timestamp) filter (where event_type in {_INPUT_EVENTS})  as t_in,
         max(timestamp) filter (where event_type in {_OUTPUT_EVENTS}) as t_out,
         min(timestamp) as t_first,
         count(*) filter (where event_type = 'tool_call') as n_tool_calls
  from timing_events group by round_pk
),
tc as (
  select round_pk, list(tool_name order by tool_index) as tools,
         sum(result_chars) as tool_result_chars
  from tool_calls group by round_pk
)
select r.round_pk, r.provider, r.model, r.session_id, r.round_index,
       r.current_user_message_count > 0 as is_user_turn,
       coalesce(ev.t_in, ev.t_first) as t_in, ev.t_out, ev.n_tool_calls,
       r.input_tokens_total as ctx_tokens, r.newly_append_tokens as new_tokens,
       r.output_tokens, tc.tools, tc.tool_result_chars
from rounds r join ev using (round_pk) left join tc using (round_pk)
order by r.session_id, r.round_index
"""


def steps_from_rounds(rounds: pd.DataFrame) -> pd.DataFrame:
    """Add request ids and step timings to the trace's rounds, in session order.

    A request starts at the first round of a session or at any user turn.
    """
    df = rounds.copy()
    first = df.session_id.ne(df.session_id.shift())
    df["request_id"] = (first | df.is_user_turn).cumsum() - 1
    df["step"] = df.groupby("request_id").cumcount()
    df["L_s"] = (df.t_out - df.t_in).dt.total_seconds().clip(lower=0).fillna(0)
    next_same_request = df.request_id.eq(df.request_id.shift(-1))
    gap = (df.t_in.shift(-1) - df.t_out).dt.total_seconds().clip(lower=0)
    df["T_s"] = gap.where(next_same_request, 0.0).fillna(0)
    df["is_last"] = ~next_same_request
    human = CATEGORIES["human"]
    df["human_wait"] = df.tools.map(
        lambda tools: any(t in human for t in tool_names(tools))
    )
    return df


def load_steps(db_path: Path, *, rebuild: bool) -> pd.DataFrame:
    """The trace's steps, cached in a Parquet file beside the database."""
    cache = db_path.with_suffix(".steps.parquet")
    if cache.exists() and not rebuild:
        return pd.read_parquet(cache)
    import duckdb

    with duckdb.connect(str(db_path), read_only=True) as con:
        rounds = con.execute(_STEPS_SQL).df()
    steps = steps_from_rounds(rounds)
    steps.to_parquet(cache, index=False)
    return steps
