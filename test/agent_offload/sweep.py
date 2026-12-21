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

"""The E4 sweep: every setting, number of agents and round, each run in a
fresh container after a full reset (``GB10_TEST_PLAN.md``, E4).

    sudo python3 -m test.agent_offload.sweep \
        --config test/agent_offload/configs/sweep_gb10_qwen38_27b.json \
        --results /work/results

It runs on the host as root, since the reset (``reset_env.py``) drops the
page cache and TRIMs the drive, and starts each run (``run_offload.py``) with
``docker run --rm`` from the image ``Dockerfile.gb10`` builds. Under
``--results``:

* ``runs/<name>/``: what the run wrote, plus ``run.json`` (its setting and
  round) and ``env.json`` (the machine's state the reset left);
* ``logs/<name>.attempt<k>.log``: the container's output;
* ``order_round<k>.json``: round ``k``'s run order, shuffled with ``k`` as
  the seed and kept, so a resumed sweep keeps it;
* ``sweeps.jsonl``: per start of the sweep, the config, the host
  checkout's commit and the image id.

A run whose directory says ``ok`` is skipped, so the same command resumes a
stopped sweep. A failed run is retried once at the end of its round, after
another reset; its failed attempt moves to ``runs/<name>.attempt<k>``. A
reset that cannot bring ``MemAvailable`` back stops the sweep.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from test.agent_offload.reset_env import DISK_TIER_DIR, RUN_LABEL, reset


@dataclass(frozen=True, slots=True)
class SweepConfig:
    # The image Dockerfile.gb10 built.
    image: str
    # Paths on the host.
    model_dir: str
    trace_db: str
    tool_costs: str
    baseline: str
    disk_root: str
    # Kept across runs: the JIT compile caches (Triton and others), warmed by
    # the pilot, so no run compiles kernels while it is measured.
    cache_dir: str
    # The engine config, a path inside the image.
    engine_config: str
    # TIER:MODE settings and numbers of agents; every pair runs each round.
    runs: list[str]
    agents: list[int]
    # A run seats min(max_seats, agents).
    max_seats: int
    rounds: int
    # Wall time after which a run's container is killed and the run failed.
    run_timeout_s: float
    # The remaining run_offload flags without their dashes, the same for
    # every run, such as {"kv-tokens": 580000}.
    run_args: dict[str, object]


def load_config(path: Path) -> SweepConfig:
    """Read a sweep config; every value must be set (the repository's config
    leaves the machine's paths and the E0 and E1 results null)."""
    config = SweepConfig(**json.loads(path.read_text()))
    unset = [key for key, value in asdict(config).items() if value is None]
    unset += [key for key, value in config.run_args.items() if value is None]
    if unset:
        raise ValueError(f"{path}: set {unset} before the sweep")
    return config


@dataclass(frozen=True, slots=True)
class Run:
    tier: str
    mode: str
    agents: int
    seats: int
    round: int

    @property
    def name(self) -> str:
        return f"{self.tier}_{self.mode}_N{self.agents}_r{self.round}"


def round_runs(config: SweepConfig, round_: int) -> list[Run]:
    """Round ``round_``'s runs, in the config's order."""
    runs = []
    for setting in config.runs:
        tier, _, mode = setting.partition(":")
        for n in config.agents:
            runs.append(Run(tier, mode, n, min(config.max_seats, n), round_))
    return runs


def round_order(config: SweepConfig, round_: int, results: Path) -> list[Run]:
    """Round ``round_``'s runs shuffled with the round as the seed; the order
    first saved under ``results`` wins, so a resumed sweep keeps it."""
    path = results / f"order_round{round_}.json"
    runs = {run.name: run for run in round_runs(config, round_)}
    if path.exists():
        names = json.loads(path.read_text())
        if sorted(names) != sorted(runs):
            raise ValueError(f"{path} lists other runs than the config")
        return [runs[name] for name in names]
    order = list(runs.values())
    random.Random(round_).shuffle(order)
    path.write_text(json.dumps([run.name for run in order], indent=1))
    return order


def docker_command(config: SweepConfig, run: Run, runs_dir: Path) -> list[str]:
    """The ``docker run`` command line of ``run``."""
    flags = [
        "--model",
        "/models/model",
        "--engine-config",
        config.engine_config,
        "--trace-db",
        "/data/trace.duckdb",
        "--toolbox-dir",
        "/tmp/toolbox",
        "--tool-costs",
        "/data/tool_costs.json",
        "--output-dir",
        f"/work/runs/{run.name}",
        "--run",
        f"{run.tier}:{run.mode}",
        "--agents",
        str(run.agents),
        "--sampled-agents",
        str(max(config.agents)),
        "--seats",
        str(run.seats),
        "--disk-dir",
        "/ts-disk",
    ]
    for key, value in config.run_args.items():
        flags += [f"--{key}", str(value)]
    disk_dir = Path(config.disk_root) / DISK_TIER_DIR
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        f"agent-offload-{run.name}",
        "--label",
        f"{RUN_LABEL}={run.name}",
        "--gpus",
        "all",
        "--ipc=host",
        "--ulimit",
        "memlock=-1",
        # Docker's default seccomp profile blocks io_uring, which the Disk
        # tier's --disk-io io_uring needs.
        "--security-opt",
        "seccomp=unconfined",
        "-v",
        f"{config.model_dir}:/models/model:ro",
        "-v",
        f"{config.trace_db}:/data/trace.duckdb:ro",
        "-v",
        f"{config.tool_costs}:/data/tool_costs.json:ro",
        "-v",
        f"{runs_dir}:/work/runs",
        "-v",
        f"{disk_dir}:/ts-disk",
        "-v",
        f"{config.cache_dir}:/root/.cache",
        "-e",
        "TRITON_CACHE_DIR=/root/.cache/triton",
        config.image,
        "python3",
        "-m",
        "test.agent_offload.run_offload",
        *flags,
    ]


def run_status(run_dir: Path) -> str | None:
    """``ok`` or ``failed`` from the run's ``status.json``, None without one."""
    path = run_dir / "status.json"
    return json.loads(path.read_text())["status"] if path.exists() else None


def next_attempt(results: Path, run: Run) -> int:
    k = 1
    while (results / "logs" / f"{run.name}.attempt{k}.log").exists():
        k += 1
    return k


def run_once(config: SweepConfig, run: Run, results: Path, baseline: dict) -> str:
    """Reset, run ``run`` in a fresh container; its status."""
    runs_dir = results / "runs"
    run_dir = runs_dir / run.name
    attempt = next_attempt(results, run)
    if run_dir.exists():
        run_dir.rename(runs_dir / f"{run.name}.attempt{attempt - 1}")
    env = reset(baseline, Path(config.disk_root))
    log_path = results / "logs" / f"{run.name}.attempt{attempt}.log"
    reason = None
    with log_path.open("w") as log:
        try:
            done = subprocess.run(
                docker_command(config, run, runs_dir),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=config.run_timeout_s,
            )
            if done.returncode != 0:
                reason = f"container exited with {done.returncode}"
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", f"agent-offload-{run.name}"])
            reason = f"killed after {config.run_timeout_s} s"
    run_dir.mkdir(exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps({**asdict(run), "name": run.name, "attempt": attempt}, indent=1)
    )
    (run_dir / "env.json").write_text(json.dumps(env, indent=1))
    status = run_status(run_dir)
    if status is None or (reason is not None and status == "ok"):
        # The run never wrote its status, or the container failed after it.
        (run_dir / "status.json").write_text(
            json.dumps({"status": "failed", "reason": reason or "no status"})
        )
        status = "failed"
    print(f"{run.name} attempt {attempt}: {status}", flush=True)
    return status


def sweep(config: SweepConfig, results: Path) -> None:
    baseline = json.loads(Path(config.baseline).read_text())
    for round_ in range(1, config.rounds + 1):
        failed = []
        for run in round_order(config, round_, results):
            if run_status(results / "runs" / run.name) == "ok":
                continue
            if run_once(config, run, results, baseline) != "ok":
                failed.append(run)
        for run in failed:
            run_once(config, run, results, baseline)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    args = p.parse_args()
    config = load_config(args.config)
    for sub in ("runs", "logs"):
        (args.results / sub).mkdir(parents=True, exist_ok=True)
    # As root, git trusts the user's checkout only when told to.
    commit = subprocess.run(
        ["git", "-c", f"safe.directory={Path.cwd()}", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    image = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", config.image],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    with (args.results / "sweeps.jsonl").open("a") as starts:
        record = {
            "config": asdict(config),
            "commit": commit,
            "image_id": image,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        starts.write(json.dumps(record) + "\n")
    sweep(config, args.results)


if __name__ == "__main__":
    main()
