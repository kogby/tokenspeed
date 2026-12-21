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

"""Client-side control of whose KV cache stays on Device when agents share
one engine.

N agents share an engine whose Device KV holds only some of their contexts.
Two levers decide what stays:

* Seats: at most ``seats`` agents run a model step at once. In the
  ``resident`` mode an agent keeps its seat from its first step until it
  leaves, so the others wait and no agent's cache is evicted.
* Demotion: when an agent starts a tool call or a wait, the ``tool`` and
  ``oracle`` modes may demote its cache group (one group per agent,
  ``cache_group``). Demotion lowers the LRU rank of the group's idle cached
  blocks, so the engine evicts them before other agents' blocks
  (``docs/design/cache-concepts.md``, "Session cache hints"). It discards
  nothing itself: whether an evicted block moves to Host L2 and Disk or is
  dropped depends on the engine's tiers (``tiers.py``). The agent's next
  request finds its prefix wherever it is, which promotes it again.

The modes:

* ``resident``: seats held for an agent's lifetime; no demotion.
* ``lru``: seats per model step; no demotion, so the engine's LRU decides.
* ``tool``: seats per step; demote at once for web, subagent and human waits,
  after ``tau_s`` for other tools, never for read, edit and plan.
* ``engine-tool``: the ``tool`` policy, timed by the engine instead: each model
  request carries ``cache_demote_after_s`` for the wait that follows it, and
  the engine demotes the group that long after the request ends unless the
  agent's next request arrives first. The client sends no demotion. A replay
  knows the next wait's category when it sends the request; a live agent
  learns it only from the response.
* ``oracle``: seats per step; knows each wait's duration, demotes a wait of at
  least ``tau_s`` at once, and ``warm_lead_s`` before it ends warms the cache
  with a one-token request, which brings it back to Device.

Every mode ends an agent's cache group when the agent leaves.

A demotion the client sends travels apart from the agent's requests, so an
agent whose wait ends at once could reach the engine first. The engine
applies a demotion whether or not the owner runs, and only the owner's next
admission lifts it (``SessionRegistry::demote``), so a late one would leave
the agent's cache demoted while it runs, and the blocks its request
publishes too. The agent's next request, and the oracle's warming request,
therefore wait for its demotion in flight to be answered
(``demote_order_wait`` in the log).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from test.agent_offload.events import EventLog
from typing import Protocol

MODES = ("resident", "lru", "tool", "engine-tool", "oracle")
# Trace categories by how long their waits last: nearly all read, edit and
# plan calls end within 2 s, while half of web, subagent and human waits last
# 7 s or more.
NEVER_DEMOTE = frozenset({"read", "edit", "plan"})
DEMOTE_NOW = frozenset({"web", "subagent", "human"})


def cache_group(agent: int) -> str:
    """The cache group that owns an agent's cached prefixes."""
    return f"agent-{agent}"


def tool_delay(category: str, tau_s: float) -> float | None:
    """The ``tool`` policy: seconds after a wait of ``category`` starts that
    its agent's cache is demoted, or None if it is not."""
    if category in DEMOTE_NOW:
        return 0.0
    if category in NEVER_DEMOTE:
        return None
    return tau_s


def demote_delay(
    mode: str, category: str, duration_s: float, tau_s: float
) -> float | None:
    """Seconds after a wait starts that the client demotes its agent's cache,
    or None if it does not."""
    if mode in ("resident", "lru", "engine-tool"):
        return None
    if mode == "tool":
        return tool_delay(category, tau_s)
    if mode == "oracle":
        return 0.0 if duration_s >= tau_s else None
    raise ValueError(f"unknown residency mode {mode!r}")


def engine_demote_after(mode: str, category: str | None, tau_s: float) -> float | None:
    """The ``cache_demote_after_s`` of a model request followed by a wait of
    ``category`` (None when the agent's next request follows at once or it
    leaves): set only in the ``engine-tool`` mode."""
    if mode != "engine-tool" or category is None:
        return None
    return tool_delay(category, tau_s)


class CacheHints(Protocol):
    async def demote(self, cache_group_ids: list[str], ended: bool) -> int:
        """Demote the groups' idle cached blocks; the number that changed rank."""


class Residency:
    """The seats and demotion hints of one replay (see the module docstring).

    The agents call ``acquire`` before each model step and ``release`` after
    it, ``away`` when a tool call or wait starts, and ``leave`` when they are
    done. ``close`` waits for the hints in flight and raises the first that
    failed.
    """

    def __init__(
        self,
        engine: CacheHints,
        *,
        mode: str,
        seats: int | None,
        tau_s: float,
        warm_lead_s: float,
        log: EventLog,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown residency mode {mode!r}")
        if mode == "resident" and seats is None:
            raise ValueError("the resident mode needs a number of seats")
        self.engine = engine
        self.mode = mode
        self.tau_s = tau_s
        self.warm_lead_s = warm_lead_s
        self.log = log
        self.seats: asyncio.Semaphore | None = (
            None if seats is None else asyncio.Semaphore(seats)
        )
        # Agents holding a seat.
        self.seated: set[int] = set()
        # Agents in a tool call or wait, with the time it started.
        self.away_since: dict[int, float] = {}
        # Agents away whose cache was demoted.
        self.demoted: set[int] = set()
        self.timers: dict[int, list[asyncio.TimerHandle]] = {}
        # Each agent's demotion sent from here and not yet answered.
        self.demoting: dict[int, asyncio.Task] = {}
        self.tasks: set[asyncio.Task] = set()
        self.failure: BaseException | None = None

    async def acquire(self, agent: int, request_id: int, step: int) -> None:
        """Wait for a seat for the agent's next model step."""
        self._raise_failure()
        self._back(agent)
        await self._demotion_answered(agent)
        if self.seats is None or agent in self.seated:
            return
        t0 = self.log.now()
        await self.seats.acquire()
        self.seated.add(agent)
        if self.log.now() - t0 > 1e-3:
            self.log.add(
                agent=agent,
                request_id=request_id,
                step=step,
                kind="seat_wait",
                t0=t0,
                t1=self.log.now(),
            )

    def demote_after_s(self, category: str | None) -> float | None:
        """The ``cache_demote_after_s`` of a model request that a wait of
        ``category`` follows (see ``engine_demote_after``)."""
        return engine_demote_after(self.mode, category, self.tau_s)

    def release(self, agent: int) -> None:
        """The agent's model step is done."""
        if self.mode != "resident":
            self._give_up_seat(agent)

    def away(
        self,
        agent: int,
        category: str,
        duration_s: float,
        warm: Callable[[], Awaitable[None]],
    ) -> None:
        """The agent starts a tool call or a wait of ``category``; ``warm``
        sends the agent's one-token warming request (oracle only)."""
        self.away_since[agent] = self.log.now()
        delay = demote_delay(self.mode, category, duration_s, self.tau_s)
        if delay is None:
            return
        self._after(agent, delay, lambda: self._start_demotion(agent, category))
        warm_at = duration_s - self.warm_lead_s
        if self.mode == "oracle" and warm_at > delay:
            self._after(agent, warm_at, lambda: self._spawn(self._warm(agent, warm)))

    def leave(self, agent: int) -> None:
        """The agent is done: free its seat and end its cache group."""
        self._back(agent)
        self._give_up_seat(agent)
        self._spawn(self._end(agent))

    async def close(self) -> None:
        for handles in self.timers.values():
            for handle in handles:
                handle.cancel()
        self.timers.clear()
        if self.tasks:
            await asyncio.wait(set(self.tasks))
        self._raise_failure()

    def _back(self, agent: int) -> None:
        for handle in self.timers.pop(agent, []):
            handle.cancel()
        self.away_since.pop(agent, None)
        self.demoted.discard(agent)

    def _give_up_seat(self, agent: int) -> None:
        if agent in self.seated:
            self.seated.discard(agent)
            assert self.seats is not None
            self.seats.release()

    def _after(self, agent: int, delay_s: float, start: Callable[[], object]) -> None:
        """Call ``start`` ``delay_s`` seconds from now unless the agent comes
        back first."""
        if delay_s <= 0:
            start()
            return
        handle = asyncio.get_running_loop().call_later(delay_s, start)
        self.timers.setdefault(agent, []).append(handle)

    def _spawn(self, hint: Awaitable[None]) -> asyncio.Task:
        task = asyncio.ensure_future(hint)
        self.tasks.add(task)
        task.add_done_callback(self._settle)
        return task

    def _start_demotion(self, agent: int, category: str) -> None:
        self.demoting[agent] = self._spawn(self._demote(agent, category))

    async def _demotion_answered(self, agent: int) -> None:
        """Wait until the engine has answered the agent's demotion in flight
        (see the module docstring)."""
        task = self.demoting.pop(agent, None)
        if task is None or task.done():
            return
        t0 = self.log.now()
        await asyncio.wait({task})
        self.log.add(agent=agent, kind="demote_order_wait", t0=t0, t1=self.log.now())
        self._raise_failure()

    def _settle(self, task: asyncio.Task) -> None:
        self.tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            self.failure = self.failure or task.exception()

    def _raise_failure(self) -> None:
        if self.failure is not None:
            raise RuntimeError("a cache hint failed") from self.failure

    async def _demote(self, agent: int, category: str) -> None:
        if agent not in self.away_since:
            return  # the agent came back first
        t0 = self.log.now()
        blocks = await self.engine.demote([cache_group(agent)], False)
        if agent in self.away_since:
            self.demoted.add(agent)
        self.log.add(
            agent=agent,
            kind="demote",
            category=category,
            blocks=blocks,
            t0=t0,
            t1=self.log.now(),
        )

    async def _end(self, agent: int) -> None:
        t0 = self.log.now()
        blocks = await self.engine.demote([cache_group(agent)], True)
        self.log.add(agent=agent, kind="end", blocks=blocks, t0=t0, t1=self.log.now())

    async def _warm(self, agent: int, warm: Callable[[], Awaitable[None]]) -> None:
        if agent not in self.demoted:
            return
        # Agents waiting for a seat go first.
        if self.seats is not None and self.seats.locked():
            return
        if self.seats is not None:
            await self.seats.acquire()
        try:
            await self._demotion_answered(agent)
            t0 = self.log.now()
            await warm()
            self.log.add(agent=agent, kind="warm", t0=t0, t1=self.log.now())
        finally:
            if self.seats is not None:
                self.seats.release()
        self.demoted.discard(agent)
