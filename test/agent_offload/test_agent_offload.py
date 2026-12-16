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
import time
from collections import OrderedDict
from pathlib import Path
from test.agent_offload.events import EventLog, Generation
from test.agent_offload.metrics import (
    flat_name,
    metric_deltas,
    parse_metrics,
    stall_ms,
)
from test.agent_offload.replay import replay, summarize
from test.agent_offload.residency import Residency, cache_group, demote_delay
from test.agent_offload.tiers import TierSizes, engine_args, tier_args
from test.agent_offload.tools import Toolbox
from test.agent_offload.tracelab import steps_from_rounds
from test.agent_offload.workload import (
    Request,
    Shape,
    Step,
    build_requests,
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
        dict(agent=1, kind="request", t0=0.0, t1=6.0),
    ]
    s = summarize(pd.DataFrame(rows))
    assert s["requests"] == 2 and s["makespan_s"] == 6.0
    assert s["throughput_rpm"] == pytest.approx(20.0)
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
    assert (
        flat_name('tokenspeed:disk_io_bytes_total{direction="read"}')
        == "disk_io_bytes_total.direction=read"
    )


def test_tier_layouts_select_their_cache_tiers():
    sizes = TierSizes(
        host_gb=8,
        disk_dir=Path("/nvme/ts"),
        disk_gb=64.0,
        disk_io="io_uring",
        disk_write_mbps=2000,
    )
    assert "--disable-kvstore" in tier_args("none", sizes)
    host = tier_args("host", sizes)
    assert host[host.index("--kvstore-size") + 1] == "8"
    assert "--disk-tier-paths" not in host
    disk = tier_args("disk", sizes)
    assert disk[disk.index("--disk-tier-paths") + 1] == "/nvme/ts"
    assert disk[disk.index("--kvstore-write-policy") + 1] == "write_back"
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
    with pytest.raises(ValueError):
        TierSizes(None, None, None, None, None).validate({"disk"})
    TierSizes(None, None, None, None, None).validate({"none"})
