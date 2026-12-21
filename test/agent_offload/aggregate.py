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

"""The E4 tables: every finished run's summary, as mean ± sd per setting and
number of agents (``GB10_TEST_PLAN.md``, E4).

    python -m test.agent_offload.aggregate --runs-dir /work/results/runs \
        --output-dir /work/results/tables

Reads each run directory ``sweep.py`` wrote whose ``status.json`` says
``ok``. Writes ``table.csv``, one row per setting, number of agents and
metric with mean, sd, min, max, n and the runs that started warm
(``env_warm``), and ``tables.md``, one table per metric: settings by row,
numbers of agents by column. A cell with fewer runs than the others shows
its n.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

# The table rows, in the order of the plan.
SETTINGS = (
    "none:resident",
    "none:lru",
    "disk:lru",
    "disk:tool",
    "disk:engine-tool",
    "disk:oracle",
)
# The metrics: the column of summary.csv (or derived in ``load_runs``) and
# the table's title.
METRICS = {
    "throughput_tok_s": "Throughput (output tok/s)",
    "request_p50_s": "Request p50 (s)",
    "request_p95_s": "Request p95 (s)",
    "ttft_p95_s": "TTFT p95 (s)",
    "prefill_tokens": "Prefill tokens (recomputed)",
    "prefix_unresumable_kv_tokens": "Unresumable KV tokens",
    "seat_wait_s": "Seat wait (s)",
    "evict_writeback_wait_s": "Eviction write-back wait (s)",
    "preemptions": "Preemptions (expect 0)",
    "demote_order_wait_s": "Demotion order wait (s)",
    "disk_write_gb": "Disk written (GB)",
    "disk_read_gb": "Disk read (GB)",
    "peak_kv_resident_usage": "Peak Device KV resident share",
}


def load_runs(runs_dir: Path) -> pd.DataFrame:
    """One row per finished run: its summary, setting, round and
    ``env_warm``."""
    rows = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        status = run_dir / "status.json"
        if not status.exists() or json.loads(status.read_text())["status"] != "ok":
            continue
        summary = pd.read_csv(run_dir / "summary.csv").iloc[0].to_dict()
        run = json.loads((run_dir / "run.json").read_text())
        env = json.loads((run_dir / "env.json").read_text())
        rows.append(
            {
                **summary,
                "setting": f"{summary['tier']}:{summary['mode']}",
                "round": run["round"],
                "env_warm": bool(env["env_warm"]),
            }
        )
    runs = pd.DataFrame(rows)
    if runs.empty:
        raise ValueError(f"no finished run under {runs_dir}")
    for column in ("disk_write_bytes", "disk_read_bytes"):
        runs[column.replace("_bytes", "_gb")] = runs[column] / 1e9
    # A metric no run reported, as before the engine counted it, is NaN.
    for metric in METRICS:
        if metric not in runs:
            runs[metric] = float("nan")
    return runs


def long_table(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (setting, agents), cell in runs.groupby(["setting", "agents"]):
        for metric in METRICS:
            values = cell[metric].astype(float)
            rows.append(
                {
                    "setting": setting,
                    "agents": int(agents),
                    "metric": metric,
                    "mean": values.mean(),
                    "sd": values.std(ddof=1),
                    "min": values.min(),
                    "max": values.max(),
                    "n": int(values.notna().sum()),
                    "warm_runs": int(cell.env_warm.sum()),
                }
            )
    return pd.DataFrame(rows)


def _cell(row: pd.Series | None, full_n: int) -> str:
    if row is None or row.n == 0:
        return "—"
    text = f"{row['mean']:.3g}"
    if row.n > 1:
        text += f" ± {row.sd:.2g}"
    if row.n < full_n:
        text += f" (n={row.n})"
    return text


def markdown_tables(table: pd.DataFrame) -> str:
    agents = sorted(table.agents.unique())
    full_n = int(table.n.max())
    out = []
    for metric, title in METRICS.items():
        rows = table[table.metric == metric].set_index(["setting", "agents"])
        out.append(f"## {title}\n")
        out.append("| setting | " + " | ".join(f"N={n}" for n in agents) + " |")
        out.append("| --- |" + " ---: |" * len(agents))
        for setting in SETTINGS:
            cells = [
                _cell(
                    rows.loc[(setting, n)] if (setting, n) in rows.index else None,
                    full_n,
                )
                for n in agents
            ]
            out.append(f"| `{setting}` | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    table = long_table(load_runs(args.runs_dir))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "table.csv", index=False)
    (args.output_dir / "tables.md").write_text(markdown_tables(table))
    print(markdown_tables(table))


if __name__ == "__main__":
    main()
