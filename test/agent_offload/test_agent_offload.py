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

"""CPU behavioral tests of the agent offload harness.

The engine is the one thing these tests replace: ``PrefixCacheEngine``
serves prompts from a small LRU prefix cache with demotion, as the engine's
Device tier does, so the replay and the residency modes run end to end
without a GPU.
"""

import asyncio
import json
import subprocess
import sys
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from test.agent_offload.aggregate import load_runs, long_table, markdown_tables
from test.agent_offload.events import EngineLoad, EventLog, Generation
from test.agent_offload.meminfo import mem_available_bytes
from test.agent_offload.metrics import (
    DISK_IO_BYTES,
    metric_deltas,
    metric_total,
    parse_metrics,
    stall_ms,
)
from test.agent_offload.monitor import (
    MemoryFloorReached,
    MemoryMonitor,
    run_watched,
    summarize_timeline,
)
from test.agent_offload.replay import replay, summarize
from test.agent_offload.reset_env import (
    DISK_ROOT_MARKER,
    ResetFailed,
    clear_disk_tier,
    gpu_cooled,
    memory_settled,
    parse_gpu_query,
    wait_until,
)
from test.agent_offload.residency import Residency, cache_group, demote_delay
from test.agent_offload.sweep import (
    docker_command,
    load_config,
    round_order,
    round_runs,
    run_status,
)
from test.agent_offload.tiers import (
    TierSizes,
    engine_args,
    load_engine_config,
    tier_args,
)
from test.agent_offload.tools import Cost, Toolbox, load_costs, save_costs
from test.agent_offload.tracelab import steps_from_rounds
from test.agent_offload.workload import (
    Request,
    Shape,
    Step,
    build_requests,
    check_fits,
    request_gaps,
)

import numpy as np
import pandas as pd
import pytest


class Hints:
    """Records demotions; fails them all when ``fail`` is set."""

    def __init__(self, fail: bool = False):
        self.calls: list[tuple[list[str], bool, float]] = []
        self.fail = fail

    async def demote(self, cache_group_ids: list[str], ended: bool) -> int:
        if self.fail:
            raise ConnectionError("engine gone")
        self.calls.append((cache_group_ids, ended, time.monotonic()))
        return 1


class PrefixCacheEngine(Hints):
    """Keeps the contexts of ``capacity`` cache groups; evicts demoted groups
    first, then the least recently used."""

    def __init__(self, capacity: int):
        super().__init__()
        self.capacity = capacity
        self.cached: OrderedDict[str, list[int]] = OrderedDict()
        self.demoted: set[str] = set()
        # Each request's group and cache_demote_after_s, in order.
        self.demote_after: list[tuple[str, float | None]] = []

    async def generate(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        cache_group_id: str,
        *,
        keep_chunk_times: bool,
        cache_demote_after_s: float | None,
    ) -> Generation:
        self.demote_after.append((cache_group_id, cache_demote_after_s))
        submitted = time.perf_counter()
        held = self.cached.pop(cache_group_id, [])
        self.demoted.discard(cache_group_id)
        hit = 0
        while hit < min(len(held), len(input_ids)) and held[hit] == input_ids[hit]:
            hit += 1
        await asyncio.sleep(0.001)
        first = time.perf_counter()
        output = [7] * max_new_tokens
        await asyncio.sleep(0.001)
        while len(self.cached) >= self.capacity:
            victims = [g for g in self.cached if g in self.demoted] or list(self.cached)
            self.cached.pop(victims[0])
        self.cached[cache_group_id] = input_ids + output
        return Generation(
            output_ids=output,
            prompt_tokens=len(input_ids),
            cached_tokens=hit,
            completion_tokens=max_new_tokens,
            submitted_s=submitted,
            first_token_s=first,
            finished_s=time.perf_counter(),
            chunk_times_s=[],
        )

    async def demote(self, cache_group_ids: list[str], ended: bool) -> int:
        await super().demote(cache_group_ids, ended)
        self.demoted.update(g for g in cache_group_ids if g in self.cached)
        return len(cache_group_ids)


def residency(engine, mode, seats=1, tau_s=0.05, warm_lead_s=0.05):
    return Residency(
        engine,
        mode=mode,
        seats=seats,
        tau_s=tau_s,
        warm_lead_s=warm_lead_s,
        log=EventLog(),
    )


async def acquired_within(r: Residency, agent: int, timeout_s: float) -> bool:
    try:
        await asyncio.wait_for(r.acquire(agent, 0, 0), timeout_s)
        return True
    except asyncio.TimeoutError:
        return False


async def nothing() -> None:
    pass


def test_demote_delay_follows_the_wait_category():
    assert demote_delay("tool", "web", 0.0, 2.0) == 0.0
    assert demote_delay("tool", "human", 0.0, 2.0) == 0.0
    assert demote_delay("tool", "shell", 50.0, 2.0) == 2.0
    assert demote_delay("tool", "edit", 50.0, 2.0) is None
    assert demote_delay("oracle", "edit", 5.0, 2.0) == 0.0
    assert demote_delay("oracle", "web", 1.0, 2.0) is None
    assert demote_delay("lru", "web", 50.0, 2.0) is None
    # The engine times engine-tool's demotions; the client sends none.
    assert demote_delay("engine-tool", "web", 50.0, 2.0) is None
    with pytest.raises(ValueError):
        demote_delay("drop", "web", 1.0, 2.0)


def test_resident_agent_keeps_its_seat_until_it_leaves():
    async def go():
        hints = Hints()
        r = residency(hints, "resident")
        await r.acquire(0, 0, 0)
        r.release(0)
        r.away(0, "web", 10.0, nothing)
        assert not await acquired_within(r, 1, 0.05)
        r.leave(0)
        assert await acquired_within(r, 1, 0.05)
        await r.close()
        assert [(ids, ended) for ids, ended, _ in hints.calls] == [(["agent-0"], True)]

    asyncio.run(go())


def test_tool_mode_demotes_long_waits_at_once_and_shell_after_tau():
    async def go():
        hints = Hints()
        r = residency(hints, "tool", seats=None, tau_s=0.1)
        await r.acquire(0, 0, 0)
        r.release(0)
        t0 = time.monotonic()
        r.away(0, "subagent", 5.0, nothing)
        await asyncio.sleep(0.01)
        assert len(hints.calls) == 1 and hints.calls[0][2] - t0 < 0.05
        await r.acquire(0, 0, 1)
        r.release(0)
        t0 = time.monotonic()
        r.away(0, "shell", 5.0, nothing)
        await asyncio.sleep(0.2)
        assert len(hints.calls) == 2 and hints.calls[1][2] - t0 >= 0.09
        await r.acquire(0, 0, 2)
        r.release(0)
        r.away(0, "read", 5.0, nothing)
        await asyncio.sleep(0.2)
        assert len(hints.calls) == 2
        await r.close()

    asyncio.run(go())


def test_an_agent_back_before_tau_is_not_demoted():
    async def go():
        hints = Hints()
        r = residency(hints, "tool", seats=None, tau_s=0.1)
        r.away(0, "shell", 5.0, nothing)
        await asyncio.sleep(0.03)
        await r.acquire(0, 0, 1)
        await asyncio.sleep(0.15)
        assert hints.calls == []
        await r.close()

    asyncio.run(go())


def test_oracle_warms_the_cache_before_the_wait_ends():
    async def go():
        hints = Hints()
        warmed = []

        async def warm():
            warmed.append(time.monotonic())

        r = residency(hints, "oracle", seats=1, tau_s=0.05, warm_lead_s=0.1)
        t0 = time.monotonic()
        r.away(0, "shell", 0.3, warm)
        await asyncio.sleep(0.35)
        assert len(hints.calls) == 1
        assert len(warmed) == 1 and 0.15 <= warmed[0] - t0 <= 0.3
        await r.close()

    asyncio.run(go())


def test_oracle_does_not_warm_while_other_agents_wait_for_a_seat():
    async def go():
        warmed = []

        async def warm():
            warmed.append(1)

        r = residency(Hints(), "oracle", seats=1, tau_s=0.05, warm_lead_s=0.1)
        r.away(0, "shell", 0.3, warm)
        await r.acquire(1, 0, 0)  # agent 1 holds the only seat
        await asyncio.sleep(0.35)
        assert warmed == []
        r.release(1)
        await r.close()

    asyncio.run(go())


def test_a_failed_hint_fails_the_next_model_step():
    async def go():
        r = residency(Hints(fail=True), "tool", seats=None)
        r.away(0, "web", 5.0, nothing)
        await asyncio.sleep(0.01)
        with pytest.raises(RuntimeError, match="cache hint failed"):
            await r.acquire(1, 0, 0)
        with pytest.raises(RuntimeError):
            await r.close()

    asyncio.run(go())


def shape(**overrides) -> Shape:
    fields = dict(
        context_cap=4096,
        summary_tokens=64,
        system_tokens=128,
        max_new_tokens=256,
        max_out_tokens=16,
        max_tool_s=1.0,
        max_human_s=0.0,
        max_gap_s=0.0,
    )
    return Shape(**{**fields, **overrides})


def test_replay_serves_each_agents_context_from_the_prefix_cache():
    async def go(mode):
        engine = PrefixCacheEngine(capacity=2)
        script = [
            Step(32, 4, "sleep", 30, "web", 0.03),
            Step(32, 4, "sleep", 10, "read", 0.01),
            Step(32, 4, None, 0, "", 0.0),
        ]
        per_agent = [[Request(a, script, 0.0)] for a in range(3)]
        log = await replay(
            engine,
            Toolbox(Path("unused")),
            per_agent,
            shape=shape(),
            mode=mode,
            seats=2,
            tau_s=0.05,
            warm_lead_s=0.01,
            log=EventLog(),
        )
        return engine, summarize(log)

    engine, lru = asyncio.run(go("lru"))
    assert lru["requests"] == 3 and lru["all_tokens_decoded"]
    assert lru["demotes"] == 0
    # Every agent ends its group when it leaves.
    assert sorted(ids[0] for ids, ended, _ in engine.calls if ended) == [
        cache_group(a) for a in range(3)
    ]
    assert lru["cached_tokens"] > 0
    assert lru["prefill_tokens"] == lru["prompt_tokens"] - lru["cached_tokens"]

    _, tool = asyncio.run(go("tool"))
    # Only the web waits are demoted; read waits never are.
    assert tool["demotes"] == 3


def test_engine_tool_mode_asks_the_engine_to_time_each_wait():
    async def go():
        engine = PrefixCacheEngine(capacity=2)
        script = [
            Step(32, 4, "sleep", 30, "web", 0.03),
            Step(32, 4, "sleep", 10, "read", 0.01),
            Step(32, 4, "sleep", 10, "shell", 0.01),
            Step(32, 4, None, 0, "", 0.0),
        ]
        per_agent = [[Request(0, script, 0.02), Request(1, script[-1:], 0.02)]]
        log = await replay(
            engine,
            Toolbox(Path("unused")),
            per_agent,
            shape=shape(),
            mode="engine-tool",
            seats=None,
            tau_s=0.05,
            warm_lead_s=0.01,
            log=EventLog(),
        )
        return engine, summarize(log)

    engine, summary = asyncio.run(go())
    assert summary["requests"] == 2 and summary["all_tokens_decoded"]
    # Each model request carries the delay for the wait after it: the web
    # wait at once, the read wait never, the shell wait after tau, the human
    # gap between the requests at once, nothing before the agent leaves.
    assert engine.demote_after == [
        ("agent-0", 0.0),
        ("agent-0", None),
        ("agent-0", 0.05),
        ("agent-0", 0.0),
        ("agent-0", None),
    ]
    # The client sends no demotion; it only ends the group as the agent leaves.
    assert summary["demotes"] == 0
    assert [(ids, ended) for ids, ended, _ in engine.calls] == [(["agent-0"], True)]


def test_summarize_counts_what_the_cache_did_not_serve():
    rows = [
        dict(
            agent=0,
            kind="model",
            t0=0.0,
            first_token=0.5,
            t1=1.5,
            prompt_tokens=100,
            cached_tokens=80,
            out_tokens=11,
            completion_tokens=11,
        ),
        dict(agent=0, kind="tool", t0=1.5, t1=3.0),
        dict(agent=0, kind="request", t0=0.0, t1=3.0),
        dict(agent=1, kind="seat_wait", t0=0.0, t1=1.0),
        dict(
            agent=1,
            kind="model",
            t0=1.0,
            first_token=2.0,
            t1=3.0,
            prompt_tokens=50,
            cached_tokens=0,
            out_tokens=11,
            completion_tokens=11,
        ),
        dict(agent=1, kind="demote", blocks=4, t0=3.0, t1=3.1),
        dict(agent=1, kind="demote_order_wait", t0=3.1, t1=3.4),
        dict(agent=1, kind="request", t0=0.0, t1=6.0),
    ]
    s = summarize(pd.DataFrame(rows))
    assert s["requests"] == 2 and s["makespan_s"] == 6.0
    assert s["throughput_rpm"] == pytest.approx(20.0)
    assert s["throughput_tok_s"] == pytest.approx(22 / 6.0)
    assert s["demote_order_waits"] == 1
    assert s["demote_order_wait_s"] == pytest.approx(0.3)
    assert s["prefill_tokens"] == 70 and s["cached_tokens"] == 80
    assert s["decode_tok_s"] == pytest.approx(20 / 2.0)
    assert s["seat_wait_s"] == pytest.approx(1.0)
    assert s["demotes"] == 1 and s["demoted_blocks"] == 4
    assert s["all_tokens_decoded"]


def test_build_requests_keeps_human_waits_and_gaps():
    t = pd.Timestamp("2026-01-01")
    s = pd.Timedelta(seconds=1)
    steps = pd.DataFrame(
        {
            "request_id": [0, 0, 1],
            "session_id": ["a", "a", "a"],
            "step": [0, 1, 0],
            "T_s": [40.0, 0.0, 0.0],
            "human_wait": [True, False, False],
            "is_last": [False, True, True],
            "new_tokens": [10, 10, 10],
            "output_tokens": [5, 5, 5],
            "tools": [np.array(["AskUserQuestion"]), None, None],
            "t_in": [t, t + 41 * s, t + 300 * s],
            "t_out": [t + s, t + 42 * s, t + 301 * s],
        }
    )
    assert request_gaps(steps) == {0: 258.0, 1: 0.0}
    dropped = build_requests(steps, [0], {}, shape(), seed=0)
    assert dropped[0].steps[0].tool is None and dropped[0].gap_s == 0.0
    kept = build_requests(
        steps, [0], {}, shape(max_human_s=30.0, max_gap_s=120.0), seed=0
    )
    first = kept[0].steps[0]
    assert (first.tool, first.category, first.units, first.duration_s) == (
        "sleep",
        "human",
        30000,
        30.0,
    )
    assert kept[0].gap_s == 120.0


def test_steps_from_rounds_splits_requests_at_user_turns():
    t = pd.Timestamp("2026-01-01")
    s = pd.Timedelta(seconds=1)
    rounds = pd.DataFrame(
        {
            "session_id": ["a", "a", "a", "b"],
            "is_user_turn": [True, False, True, True],
            "t_in": [t, t + 5 * s, t + 20 * s, t],
            "t_out": [t + 2 * s, t + 6 * s, t + 21 * s, t + s],
            "tools": [np.array(["Bash"]), None, None, None],
        }
    )
    steps = steps_from_rounds(rounds)
    assert steps.request_id.to_list() == [0, 0, 1, 2]
    assert steps.step.to_list() == [0, 1, 0, 0]
    assert steps.T_s.to_list() == [3.0, 0.0, 0.0, 0.0]
    assert steps.is_last.to_list() == [False, True, True, True]


def test_stall_ms_reads_the_neighbours_gaps_around_a_step():
    times = [0.0, 0.1, 0.2, 0.3, 1.5, 1.6, 1.7]
    stall = stall_ms(times, start_s=0.35, end_s=1.4)
    assert stall["base_gap_ms"] == pytest.approx(100.0)
    assert stall["max_gap_ms"] == pytest.approx(1200.0)
    # The neighbour stopped before the step ended: its gaps say nothing.
    assert stall_ms(times, start_s=0.35, end_s=2.0)["max_gap_ms"] is None


def test_metric_samples_and_their_growth():
    before = parse_metrics(
        "# HELP x\n"
        'tokenspeed:disk_io_bytes_total{direction="read"} 100\n'
        "other_total 5\n"
    )
    after = parse_metrics(
        'tokenspeed:disk_io_bytes_total{direction="read"} 4196\n'
        'tokenspeed:disk_io_bytes_total{direction="write"} 8192\n'
        "other_total 9\n"
    )
    grown = metric_deltas(before, after, "tokenspeed:")
    assert grown == {
        'tokenspeed:disk_io_bytes_total{direction="read"}': 4096.0,
        'tokenspeed:disk_io_bytes_total{direction="write"}': 8192.0,
    }


def test_metric_total_matches_a_subset_of_the_labels():
    # The engine labels Disk samples with its rank as well as the direction.
    rank = 'model_name="Qwen/Qwen3.8-27B",app_key="",dp_rank="0",tp_rank="0"'
    samples = parse_metrics(
        f'tokenspeed:disk_io_bytes_total{{{rank},direction="read"}} 4096\n'
        f'tokenspeed:disk_io_bytes_total{{{rank},direction="write"}} 8192\n'
        f'tokenspeed:disk_io_queued_bytes{{{rank},state="queued"}} 7\n'
    )
    assert metric_total(samples, DISK_IO_BYTES, direction="read") == 4096.0
    assert metric_total(samples, DISK_IO_BYTES) == 12288.0
    # No such sample, as without a Disk tier: None, not zero.
    assert metric_total(samples, DISK_IO_BYTES, direction="trim") is None
    assert metric_total({}, DISK_IO_BYTES) is None


def test_tier_layouts_select_their_cache_tiers():
    sizes = TierSizes(
        host_gb=8,
        disk_dir=Path("/nvme/ts"),
        disk_gb=64.0,
        disk_io="io_uring",
        disk_write_mbps=2000,
        disk_host_blocks_fraction=0.9,
        disk_write_host_blocks_fraction=1.0,
        disk_ready_timeout_ms=300000,
    )
    assert "--disable-kvstore" in tier_args("none", sizes)
    host = tier_args("host", sizes)
    assert host[host.index("--kvstore-size") + 1] == "8"
    assert "--disk-tier-paths" not in host
    disk = tier_args("disk", sizes)
    assert disk[disk.index("--disk-tier-paths") + 1] == "/nvme/ts"
    assert disk[disk.index("--kvstore-write-policy") + 1] == "write_back"
    # The Host shares and the read hold reach the engine as its tuning keys.
    config = json.loads(disk[disk.index("--disk-tier-config") + 1])
    assert config == {
        "host_blocks_fraction": 0.9,
        "write_host_blocks_fraction": 1.0,
        "ready_timeout_ms": 300000,
    }
    args = engine_args(
        model="m",
        base_args=["--attention-backend", "triton"],
        tier="none",
        sizes=sizes,
        kv_tokens=65536,
        metrics_port=18090,
    )
    assert args[:2] == ["--model", "m"]
    assert args[args.index("--max-total-tokens") + 1] == "65536"
    unset = TierSizes(None, None, None, None, None, None, None, None)
    with pytest.raises(ValueError):
        unset.validate({"disk"})
    # Left out, each falls back to an engine default that silently keeps a
    # hybrid model's long contexts from coming back from Disk: the read
    # share caps a read below a whole context, the clean reserve drops
    # evicted contexts before they reach Disk, and the read hold expires
    # while the request queues behind another agent's prefill.
    for field, flag in (
        ("disk_host_blocks_fraction", "--disk-host-blocks-fraction"),
        ("disk_write_host_blocks_fraction", "--disk-write-host-blocks-fraction"),
        ("disk_ready_timeout_ms", "--disk-ready-timeout-ms"),
    ):
        with pytest.raises(ValueError, match=flag):
            replace(sizes, **{field: None}).validate({"disk"})
    unset.validate({"none"})


class SlowHints(Hints):
    """Answers each demotion after ``delay_s``, as a busy engine would."""

    def __init__(self, delay_s: float):
        super().__init__()
        self.delay_s = delay_s

    async def demote(self, cache_group_ids: list[str], ended: bool) -> int:
        await asyncio.sleep(self.delay_s)
        return await super().demote(cache_group_ids, ended)


def test_an_agents_next_request_waits_for_its_demotion_in_flight():
    async def go():
        engine = SlowHints(delay_s=0.2)
        r = residency(engine, "tool", seats=None)
        r.away(0, "web", 0.0, nothing)
        await asyncio.sleep(0.01)  # the demotion is sent
        t0 = time.monotonic()
        await r.acquire(0, 0, 0)
        back = time.monotonic()
        await r.close()
        return engine, r.log.frame(), back - t0

    engine, log, waited_s = asyncio.run(go())
    # The engine answered the demotion before the agent's next step began.
    assert len(engine.calls) == 1 and waited_s >= 0.15
    assert (log.kind == "demote_order_wait").sum() == 1


def test_an_agent_back_before_its_demotion_is_sent_sends_none():
    async def go():
        engine = SlowHints(delay_s=0.2)
        r = residency(engine, "tool", seats=None)
        r.away(0, "web", 0.0, nothing)
        t0 = time.monotonic()
        await r.acquire(0, 0, 0)  # before the demotion task ran
        back = time.monotonic()
        await r.close()
        return engine, back - t0

    engine, waited_s = asyncio.run(go())
    assert engine.calls == [] and waited_s < 0.1


class MonitoredEngine:
    """Reports a fixed load and these metric samples."""

    def __init__(self, samples: dict[str, float]):
        self.samples = samples

    def load(self) -> EngineLoad:
        return EngineLoad(
            num_running=2, num_waiting=1, kv_active_pages=30, kv_total_pages=100
        )

    async def metrics(self) -> dict[str, float]:
        return self.samples


def meminfo(path: Path, available_kb: int) -> Path:
    path.write_text(
        f"MemTotal:       131072000 kB\nMemAvailable:   {available_kb} kB\n"
    )
    return path


def test_mem_available_reads_proc_meminfo():
    assert mem_available_bytes("MemTotal: 10 kB\nMemAvailable:  2048 kB\n") == 2 << 20
    with pytest.raises(ValueError):
        mem_available_bytes("MemTotal: 10 kB\n")


def test_the_host_tools_run_without_third_party_packages():
    # sweep.py and reset_env.py run on the host as root, where only the
    # standard library is installed: importing them must not need pandas.
    repo_root = Path(__file__).resolve().parents[2]
    blocked = "import sys; [sys.modules.__setitem__(m, None) for m in ('pandas', 'numpy', 'duckdb')]"
    subprocess.run(
        [sys.executable, "-c", f"{blocked}; import test.agent_offload.sweep"],
        cwd=repo_root,
        check=True,
    )


def test_the_monitor_records_the_timeline_while_the_run_goes(tmp_path):
    samples = parse_metrics(
        'tokenspeed:kv_cache_resident_usage_perc{dp_rank="0"} 0.97\n'
        'tokenspeed:disk_io_bytes_total{dp_rank="0",direction="write"} 8192\n'
    )
    monitor = MemoryMonitor(
        MonitoredEngine(samples),
        path=tmp_path / "memory.csv",
        meminfo=meminfo(tmp_path / "meminfo", 40 << 20),
        floor_bytes=8 << 30,
        interval_s=0.01,
        log=EventLog(),
    )

    async def work():
        await asyncio.sleep(0.1)
        return "done"

    assert asyncio.run(run_watched(work(), monitor)) == "done"
    timeline = pd.read_csv(tmp_path / "memory.csv")
    assert len(timeline) >= 3
    row = timeline.iloc[0]
    assert row.mem_available_bytes == 40 << 30 and row.kv_active_pages == 30
    assert row.disk_write_bytes == 8192 and row.kv_resident_usage == 0.97
    summary = summarize_timeline(timeline)
    assert summary["min_mem_available_gb"] == pytest.approx(40.0)
    assert summary["peak_kv_resident_usage"] == pytest.approx(0.97)


def test_the_watchdog_ends_a_run_under_the_memory_floor(tmp_path):
    monitor = MemoryMonitor(
        MonitoredEngine({}),
        path=tmp_path / "memory.csv",
        meminfo=meminfo(tmp_path / "meminfo", 4 << 20),
        floor_bytes=8 << 30,
        interval_s=0.01,
        log=EventLog(),
    )
    cancelled = []

    async def work():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    with pytest.raises(MemoryFloorReached):
        asyncio.run(run_watched(work(), monitor))
    assert cancelled == [True]
    # The sample under the floor is on the timeline.
    assert pd.read_csv(tmp_path / "memory.csv").mem_available_bytes.to_list() == [
        4 << 30
    ]


def test_engine_configs_carry_arguments_and_environment(tmp_path):
    path = tmp_path / "engine.json"
    path.write_text(
        '{"args": ["--max-num-seqs", "4"],'
        ' "env": {"TOKENSPEED_KERNEL_OVERRIDE_CONV_CAUSAL_CONV1D_PREFILL": "triton"}}'
    )
    config = load_engine_config(path)
    assert config.args == ["--max-num-seqs", "4"]
    assert config.env == {
        "TOKENSPEED_KERNEL_OVERRIDE_CONV_CAUSAL_CONV1D_PREFILL": "triton"
    }
    path.write_text('["--max-num-seqs", "4"]')
    with pytest.raises(ValueError):
        load_engine_config(path)


def test_the_repository_engine_configs_load():
    for path in (Path(__file__).parent / "configs").glob("gb10_*.json"):
        load_engine_config(path)


def test_saved_tool_costs_round_trip(tmp_path):
    costs = {
        "spin": Cost(0.02, 0.01),
        "stream": Cost(0.1, 0.03),
        "pandas-small": Cost(0.5, 0.4),
    }
    save_costs(costs, tmp_path / "costs.json")
    assert load_costs(tmp_path / "costs.json") == costs
    save_costs({"spin": Cost(0.02, 0.01)}, tmp_path / "partial.json")
    with pytest.raises(ValueError, match="stream"):
        load_costs(tmp_path / "partial.json")


def fits(**overrides) -> None:
    sizes = dict(
        agents=16,
        sampled_agents=16,
        seats=4,
        kv_tokens=580_000,
        context=131_072,
        initial_context=98_304,
        max_out=256,
    )
    check_fits(**{**sizes, **overrides})


def test_a_run_needs_room_for_every_seated_context():
    fits()
    with pytest.raises(ValueError, match="--kv-tokens"):
        fits(kv_tokens=500_000)
    with pytest.raises(ValueError, match="first step"):
        fits(initial_context=131_000)
    with pytest.raises(ValueError, match="--sampled-agents"):
        fits(agents=17)


def sweep_config(tmp_path: Path, **overrides):
    data = json.loads(
        (Path(__file__).parent / "configs" / "sweep_gb10_qwen38_27b.json").read_text()
    )
    data |= {
        "model_dir": "/models/qwen",
        "trace_db": "/data/trace.duckdb",
        "tool_costs": "/data/costs.json",
        "baseline": "/data/baseline.json",
        "disk_root": "/nvme/agent-offload",
        "cache_dir": "/work/cache",
    }
    data["run_args"] |= {"kv-tokens": 580000, "disk-write-mbps": 2000}
    data |= overrides
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps(data))
    return load_config(path)


def test_the_repository_sweep_config_must_be_filled_in():
    # It leaves the machine's paths unset.
    with pytest.raises(ValueError, match="model_dir"):
        load_config(Path(__file__).parent / "configs" / "sweep_gb10_qwen38_27b.json")


def test_every_round_runs_each_setting_and_number_of_agents(tmp_path):
    config = sweep_config(tmp_path)
    runs = [run for k in range(1, config.rounds + 1) for run in round_runs(config, k)]
    assert len(runs) == 6 * 5 * 3
    assert len({run.name for run in runs}) == len(runs)
    assert {(run.agents, run.seats) for run in runs} == {
        (2, 2),
        (4, 4),
        (8, 4),
        (12, 4),
        (16, 4),
    }


def test_each_round_has_its_own_order_and_keeps_it(tmp_path):
    config = sweep_config(tmp_path)
    first = round_order(config, 1, tmp_path)
    assert round_order(config, 1, tmp_path) == first
    assert json.loads((tmp_path / "order_round1.json").read_text()) == [
        run.name for run in first
    ]
    second = round_order(config, 2, tmp_path)
    assert [r.name.rsplit("_", 1)[0] for r in second] != [
        r.name.rsplit("_", 1)[0] for r in first
    ]
    assert sorted(r.name for r in first) == sorted(
        r.name for r in round_runs(config, 1)
    )


def test_a_run_starts_in_a_fresh_container_with_its_setting(tmp_path):
    config = sweep_config(tmp_path)
    run = next(
        r for r in round_runs(config, 2) if r.mode == "engine-tool" and r.agents == 8
    )
    cmd = docker_command(config, run, Path("/work/results/runs"))
    assert cmd[:3] == ["docker", "run", "--rm"]
    assert "/nvme/agent-offload/ts-disk:/ts-disk" in cmd
    assert "/work/results/runs:/work/runs" in cmd
    # Every run reuses the JIT caches the pilot warmed.
    assert "/work/cache:/root/.cache" in cmd

    def flag(name):
        return cmd[cmd.index(name) + 1]

    assert flag("--run") == "disk:engine-tool"
    assert (flag("--agents"), flag("--seats"), flag("--sampled-agents")) == (
        "8",
        "4",
        "16",
    )
    assert flag("--kv-tokens") == "580000"
    assert flag("--output-dir") == "/work/runs/disk_engine-tool_N8_r2"
    assert flag("--engine-config") == config.engine_config


def test_run_status_reads_the_runs_status_file(tmp_path):
    assert run_status(tmp_path) is None
    (tmp_path / "status.json").write_text('{"status": "ok"}')
    assert run_status(tmp_path) == "ok"


def finished_run(runs_dir: Path, name: str, round_: int, warm: bool, **summary) -> None:
    run_dir = runs_dir / name
    run_dir.mkdir(parents=True)
    (run_dir / "status.json").write_text('{"status": "ok"}')
    (run_dir / "run.json").write_text(json.dumps({"round": round_}))
    (run_dir / "env.json").write_text(json.dumps({"env_warm": warm}))
    row = {"disk_write_bytes": None, "disk_read_bytes": None, **summary}
    pd.DataFrame([row]).to_csv(run_dir / "summary.csv", index=False)


def test_aggregate_tables_hold_each_cells_mean_and_spread(tmp_path):
    for k, tok_s in enumerate((10.0, 12.0, 14.0), start=1):
        finished_run(
            tmp_path,
            f"disk_tool_N16_r{k}",
            k,
            warm=k == 3,
            tier="disk",
            mode="tool",
            agents=16,
            throughput_tok_s=tok_s,
            disk_write_bytes=2e9,
            disk_read_bytes=1e9,
        )
    finished_run(
        tmp_path,
        "none_lru_N16_r1",
        1,
        warm=False,
        tier="none",
        mode="lru",
        agents=16,
        throughput_tok_s=5.0,
    )
    failed = tmp_path / "none_lru_N16_r2"
    failed.mkdir()
    (failed / "status.json").write_text('{"status": "failed"}')

    table = long_table(load_runs(tmp_path)).set_index(["setting", "agents", "metric"])
    tool = table.loc[("disk:tool", 16, "throughput_tok_s")]
    assert (tool["mean"], tool.sd, tool.n, tool.warm_runs) == (12.0, 2.0, 3, 1)
    assert table.loc[("disk:tool", 16, "disk_write_gb")]["mean"] == 2.0
    # Without a Disk tier the run reported no Disk bytes, and no run has
    # counted the eviction write-back wait yet.
    assert table.loc[("none:lru", 16, "disk_read_gb")].n == 0
    assert table.loc[("disk:tool", 16, "evict_writeback_wait_s")].n == 0

    md = markdown_tables(table.reset_index())
    assert "| `disk:tool` | 12 ± 2 |" in md
    assert "| `none:lru` | 5 (n=1) |" in md
    assert "| `disk:oracle` | — |" in md


def test_the_reset_clears_only_a_marked_disk_root(tmp_path):
    with pytest.raises(ResetFailed, match=DISK_ROOT_MARKER):
        clear_disk_tier(tmp_path)
    (tmp_path / DISK_ROOT_MARKER).write_text("")
    (tmp_path / "ts-disk" / "shard").mkdir(parents=True)
    (tmp_path / "ts-disk" / "shard" / "blocks").write_bytes(b"x" * 16)
    tier_dir = clear_disk_tier(tmp_path)
    assert tier_dir == tmp_path / "ts-disk" and list(tier_dir.iterdir()) == []
    assert (tmp_path / DISK_ROOT_MARKER).exists()


def test_the_reset_compares_against_the_baseline():
    gib = 1 << 30
    assert memory_settled(100 * gib, 101 * gib)
    assert not memory_settled(98 * gib, 101 * gib)
    assert gpu_cooled(44.0, 40.0) and not gpu_cooled(46.0, 40.0)
    assert parse_gpu_query("41, 2418\n") == {
        "gpu_temp_c": 41.0,
        "gpu_sm_clock_mhz": 2418.0,
    }
    with pytest.raises(ResetFailed):
        parse_gpu_query("41, 2418\n42, 2418\n")


def test_wait_until_gives_up_after_its_timeout():
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    checks = iter([False, False, True])
    assert wait_until(lambda: next(checks), 10.0, 1.0, lambda: now[0], sleep)
    assert not wait_until(lambda: False, 3.0, 1.0, lambda: now[0], sleep)
