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

"""Replay several agents' trace requests against one engine.

For each step an agent sends its whole context plus the step's new tokens
(random ids: only the counts matter), greedily decodes the recorded number
of tokens, then runs a tool in place of the recorded tool call. The prefix
cache serves the context the agent sent before, from whichever tier holds
it; ``Residency`` decides who may run and whose cache leaves first.
"""

from __future__ import annotations

import asyncio
import random
from test.agent_offload.events import EventLog
from test.agent_offload.residency import Residency, cache_group
from test.agent_offload.tools import Toolbox
from test.agent_offload.workload import Request, Shape, Step
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    # The replay needs only generate and demote, so tests can drive it
    # without a GPU.
    from test.agent_offload.engine import Engine


class Agent:
    def __init__(
        self,
        agent: int,
        *,
        engine: Engine,
        residency: Residency,
        toolbox: Toolbox,
        log: EventLog,
        shape: Shape,
    ):
        self.agent = agent
        self.engine = engine
        self.residency = residency
        self.toolbox = toolbox
        self.log = log
        self.shape = shape
        self.context: list[int] = []
        self.rng = random.Random(agent)

    def _fresh(self, n: int) -> list[int]:
        return [self.rng.randrange(1000, 30000) for _ in range(n)]

    async def run(self, requests: list[Request]) -> None:
        """Replay the requests in order, then leave."""
        try:
            for request in requests:
                t0 = self.log.now()
                gap_follows = request.gap_s > 0 and request is not requests[-1]
                for index, step in enumerate(request.steps):
                    # The wait after this model step, if any.
                    if step.tool is not None:
                        after = step.category
                    elif gap_follows:
                        after = "human"
                    else:
                        after = None
                    await self._model_step(request.request_id, index, step, after)
                    if step.tool is not None:
                        await self._tool_step(request.request_id, index, step)
                self.log.add(
                    agent=self.agent,
                    request_id=request.request_id,
                    step=-1,
                    kind="request",
                    t0=t0,
                    t1=self.log.now(),
                    context_tokens=len(self.context),
                )
                if gap_follows:
                    g0 = self.log.now()
                    self.residency.away(self.agent, "human", request.gap_s, self._warm)
                    await asyncio.sleep(request.gap_s)
                    self.log.add(
                        agent=self.agent,
                        request_id=request.request_id,
                        step=-1,
                        kind="gap",
                        t0=g0,
                        t1=self.log.now(),
                    )
        finally:
            self.residency.leave(self.agent)

    async def _model_step(
        self, request_id: int, index: int, step: Step, after: str | None
    ) -> None:
        new = self._fresh(
            self.shape.system_tokens if not self.context else step.new_tokens
        )
        if len(self.context) + len(new) + step.out_tokens > self.shape.context_cap:
            # Compaction: the agent continues from a short summary.
            self.context = self._fresh(self.shape.summary_tokens)
            self.log.add(
                agent=self.agent,
                request_id=request_id,
                step=index,
                kind="compact",
                t0=self.log.now(),
                t1=self.log.now(),
            )
        self.context += new
        await self.residency.acquire(self.agent, request_id, index)
        try:
            generation = await self.engine.generate(
                self.context,
                step.out_tokens,
                cache_group(self.agent),
                keep_chunk_times=False,
                cache_demote_after_s=self.residency.demote_after_s(after),
            )
        finally:
            self.residency.release(self.agent)
        self.context += generation.output_ids
        start = self.log.start
        self.log.add(
            agent=self.agent,
            request_id=request_id,
            step=index,
            kind="model",
            t0=generation.submitted_s - start,
            first_token=generation.first_token_s - start,
            t1=generation.finished_s - start,
            prompt_tokens=generation.prompt_tokens,
            cached_tokens=generation.cached_tokens,
            out_tokens=step.out_tokens,
            completion_tokens=generation.completion_tokens,
        )

    async def _tool_step(self, request_id: int, index: int, step: Step) -> None:
        assert step.tool is not None
        t0 = self.log.now()
        self.residency.away(self.agent, step.category, step.duration_s, self._warm)
        await self.toolbox.run(step.tool, step.units)
        self.log.add(
            agent=self.agent,
            request_id=request_id,
            step=index,
            kind="tool",
            tool=step.tool,
            category=step.category,
            units=step.units,
            duration_s=step.duration_s,
            t0=t0,
            t1=self.log.now(),
        )

    async def _warm(self) -> None:
        """Bring the agent's context back to Device with a one-token request;
        its output is not part of the context."""
        await self.engine.generate(
            self.context,
            1,
            cache_group(self.agent),
            keep_chunk_times=False,
            cache_demote_after_s=None,
        )


async def replay(
    engine: Engine,
    toolbox: Toolbox,
    per_agent: list[list[Request]],
    *,
    shape: Shape,
    mode: str,
    seats: int | None,
    tau_s: float,
    warm_lead_s: float,
    log: EventLog,
) -> pd.DataFrame:
    """Run one agent per entry of ``per_agent``, recording into ``log``; the
    event log."""
    residency = Residency(
        engine, mode=mode, seats=seats, tau_s=tau_s, warm_lead_s=warm_lead_s, log=log
    )
    agents = [
        Agent(
            agent,
            engine=engine,
            residency=residency,
            toolbox=toolbox,
            log=log,
            shape=shape,
        )
        for agent in range(len(per_agent))
    ]
    try:
        async with asyncio.TaskGroup() as group:
            for agent, requests in zip(agents, per_agent, strict=True):
                group.create_task(agent.run(requests))
    finally:
        await residency.close()
    return log.frame()


def summarize(log: pd.DataFrame) -> dict:
    """A run's totals. ``prefill_tokens`` counts the prompt tokens the prefix
    cache did not serve, which the engine computed."""
    requests = log[log.kind == "request"]
    durations = requests.t1 - requests.t0
    model = log[log.kind == "model"]
    makespan_s = float(log.t1.max())
    decode_s = model.t1 - model.first_token
    ttft = model.first_token - model.t0

    def seconds(kind: str) -> float:
        rows = log[log.kind == kind]
        return float((rows.t1 - rows.t0).sum())

    def count(kind: str) -> int:
        return int((log.kind == kind).sum())

    hints = log[log.kind == "demote"]
    return {
        "agents": int(log.agent.nunique()),
        "requests": len(requests),
        "makespan_s": makespan_s,
        "throughput_rpm": len(requests) / makespan_s * 60,
        # Output tokens of every agent per second of the run.
        "throughput_tok_s": float(model.completion_tokens.sum() / makespan_s),
        "request_p50_s": float(durations.median()),
        "request_p95_s": float(durations.quantile(0.95)),
        "ttft_p50_s": float(ttft.median()),
        "ttft_p95_s": float(ttft.quantile(0.95)),
        # Decode rate one agent sees, excluding its first token.
        "decode_tok_s": float((model.completion_tokens - 1).sum() / decode_s.sum()),
        "prompt_tokens": int(model.prompt_tokens.sum()),
        "cached_tokens": int(model.cached_tokens.sum()),
        "prefill_tokens": int((model.prompt_tokens - model.cached_tokens).sum()),
        "tool_s": seconds("tool"),
        "seat_wait_s": seconds("seat_wait"),
        "demotes": count("demote"),
        "demoted_blocks": int(hints.blocks.sum()) if len(hints) else 0,
        # Next requests held until their agent's demotion was answered.
        "demote_order_waits": count("demote_order_wait"),
        "demote_order_wait_s": seconds("demote_order_wait"),
        "warms": count("warm"),
        "all_tokens_decoded": bool((model.completion_tokens == model.out_tokens).all()),
    }
