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

"""A headless TokenSpeed engine driven from one asyncio loop.

``WireDriver`` (``tokenspeed.runtime.entrypoints.wire_driver``) starts the
engine and binds the frontend its ranks dial; its own ``generate`` and
``control`` run one call at a time. The replay needs many agents' requests
and cache hints in flight together, so ``Engine`` drives the same frontend
from one event loop: a dispatcher task reads every output and hands each
request's chunks to the agent waiting for it.

Keep one event loop for an engine's lifetime: the dispatcher's pending read
holds the frontend's output queue, so a read abandoned with its loop would
swallow the next output.
"""

from __future__ import annotations

import asyncio
import re
import time
import urllib.request
from dataclasses import dataclass, field
from test.agent_offload.events import EngineLoad, Generation
from test.agent_offload.metrics import parse_metrics

from tokenspeed.runtime.engine import zmq_wire
from tokenspeed.runtime.engine.io_struct import (
    DemoteCacheGroupsReqInput,
    FlushCacheReqInput,
    MsgpackEncoder,
)
from tokenspeed.runtime.entrypoints.wire_driver import WireDriver, generate_request

_DEMOTED = re.compile(r"demoted (\d+) ")


@dataclass
class _Stream:
    submitted_s: float
    future: asyncio.Future
    keep_chunk_times: bool
    output_ids: list[int] = field(default_factory=list)
    first_token_s: float | None = None
    chunk_times_s: list[float] = field(default_factory=list)
    # Set when the caller stopped the request (``decode_until``), whose abort
    # then ends it normally.
    stopping: bool = False

    def add(self, chunk: dict, now: float) -> None:
        if chunk["output_ids"]:
            self.output_ids.extend(chunk["output_ids"])
            if self.first_token_s is None:
                self.first_token_s = now
            if self.keep_chunk_times:
                self.chunk_times_s.append(now)

    def finish(self, rid: str, chunk: dict, now: float) -> None:
        aborted = chunk["finish_reason"] == "abort" and not self.stopping
        if aborted or self.first_token_s is None:
            self.future.set_exception(
                RuntimeError(f"request {rid} aborted: {chunk['finish_details']}")
            )
            return
        self.future.set_result(
            Generation(
                output_ids=self.output_ids,
                prompt_tokens=chunk["prompt_tokens"],
                cached_tokens=chunk["cached_tokens"],
                completion_tokens=chunk["completion_tokens"],
                submitted_s=self.submitted_s,
                first_token_s=self.first_token_s,
                finished_s=now,
                chunk_times_s=self.chunk_times_s,
            )
        )


class Engine:
    """A started headless engine; use it as an async context manager inside
    the loop that drives it, and ``shutdown`` it after that loop ends."""

    def __init__(self, driver: WireDriver, metrics_url: str | None):
        if driver.num_engines != 1:
            raise ValueError("the replay drives one engine (one attention-DP rank)")
        self.driver = driver
        self.metrics_url = metrics_url
        self._encoder = MsgpackEncoder()
        self._streams: dict[str, _Stream] = {}
        self._dispatcher: asyncio.Task | None = None
        self._failure: BaseException | None = None

    @classmethod
    def start(
        cls,
        server_args: list[str],
        *,
        env: dict[str, str],
        startup_timeout_s: float,
        metrics_port: int | None,
    ) -> Engine:
        """Start the engine with ``server_args`` (``ServerArgs``' command line)
        and ``env`` over this process's environment.

        ``metrics_port`` is the ``--metrics-port`` in ``server_args``, whose
        ``/metrics`` the runs snapshot, or None without ``--enable-metrics``.
        """
        driver = WireDriver(
            server_args,
            num_engines=1,
            routing="round_robin",
            startup_timeout_s=startup_timeout_s,
            env=env,
        )
        metrics_url = (
            None if metrics_port is None else f"http://127.0.0.1:{metrics_port}/metrics"
        )
        return cls(driver, metrics_url)

    def shutdown(self) -> None:
        self.driver.shutdown()

    async def __aenter__(self) -> Engine:
        self._dispatcher = asyncio.create_task(self._dispatch())
        return self

    async def __aexit__(self, *exc_info) -> None:
        assert self._dispatcher is not None
        self._dispatcher.cancel()
        try:
            await self._dispatcher
        except asyncio.CancelledError:
            pass

    def kv_cache_size_tokens(self) -> int:
        """The tokens the engine's Device KV cache holds."""
        return int(self.driver.engines()[0]["kv_cache_size_tokens"])

    def load(self) -> EngineLoad:
        """The engine's latest reported load."""
        running, waiting, active_pages, total_pages = self.driver.frontend.loads()[0]
        return EngineLoad(running, waiting, active_pages, total_pages)

    async def generate(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        cache_group_id: str,
        *,
        keep_chunk_times: bool,
        cache_demote_after_s: float | None,
    ) -> Generation:
        """Prefill ``input_ids`` (reusing its cached prefix) and greedily
        decode exactly ``max_new_tokens`` tokens. An aborted request raises.
        ``cache_demote_after_s`` asks the engine to demote the group's idle
        blocks that long after its last running request ends."""
        _, stream = await self._submit(
            input_ids,
            max_new_tokens,
            cache_group_id,
            keep_chunk_times=keep_chunk_times,
            cache_demote_after_s=cache_demote_after_s,
        )
        return await stream.future

    async def decode_until(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        cache_group_id: str,
        stop: asyncio.Event,
    ) -> Generation:
        """Like ``generate``, keeping every chunk's time, but abort the
        request once ``stop`` is set and return what it decoded by then."""
        rid, stream = await self._submit(
            input_ids,
            max_new_tokens,
            cache_group_id,
            keep_chunk_times=True,
            cache_demote_after_s=None,
        )
        stopped = asyncio.ensure_future(stop.wait())
        try:
            await asyncio.wait(
                {stream.future, stopped}, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            stopped.cancel()
        if not stream.future.done():
            stream.stopping = True
            await self.driver.frontend.abort(rid)
        return await stream.future

    async def _submit(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        cache_group_id: str,
        *,
        keep_chunk_times: bool,
        cache_demote_after_s: float | None,
    ) -> tuple[str, _Stream]:
        if self._failure is not None:
            raise RuntimeError("the output dispatcher failed") from self._failure
        request = generate_request(
            input_ids,
            {"max_new_tokens": max_new_tokens, "temperature": 0.0, "ignore_eos": True},
            cache_group_id=cache_group_id,
            cache_demote_after_s=cache_demote_after_s,
            stream=True,
        )
        stream = _Stream(
            submitted_s=time.perf_counter(),
            future=asyncio.get_running_loop().create_future(),
            keep_chunk_times=keep_chunk_times,
        )
        self._streams[request.rid] = stream
        frames = [bytes(frame) for frame in self._encoder.encode(request)]
        try:
            await self.driver.frontend.generate(frames)
        except BaseException:
            del self._streams[request.rid]
            raise
        return request.rid, stream

    async def demote(self, cache_group_ids: list[str], ended: bool) -> int:
        """Demote the groups' idle cached blocks (``ended`` also stops their
        pending Host stores); the number of blocks whose rank changed."""
        replies = await self._control(
            DemoteCacheGroupsReqInput(cache_group_ids=cache_group_ids, ended=ended)
        )
        changed = 0
        for reply in replies:
            match = _DEMOTED.match(reply.message)
            if not reply.success or match is None:
                raise RuntimeError(f"demotion failed: {reply.message}")
            changed += int(match.group(1))
        return changed

    async def wait_idle(self, idle_timeout_s: float) -> None:
        """Wait until the engine runs and queues no request."""
        deadline = time.monotonic() + idle_timeout_s
        while any(
            running or waiting for running, waiting, *_ in self.driver.frontend.loads()
        ):
            if time.monotonic() > deadline:
                raise TimeoutError("the engine did not go idle")
            await asyncio.sleep(0.5)

    async def flush_cache(self, idle_timeout_s: float) -> None:
        """Wait until the engine is idle, then drop every cached prefix."""
        await self.wait_idle(idle_timeout_s)
        replies = await self._control(FlushCacheReqInput())
        if not all(reply.success for reply in replies):
            raise RuntimeError("the engine refused to flush its cache")

    async def metrics(self) -> dict[str, float]:
        """The engine's Prometheus samples, keyed by name and labels as they
        appear (``name{label="value"}``); empty without metrics."""
        if self.metrics_url is None:
            return {}
        return parse_metrics(await asyncio.to_thread(_fetch, self.metrics_url))

    async def _control(self, operation) -> list:
        replies = await self.driver.frontend.control(
            [zmq_wire.encode_control(operation)], timeout_s=None
        )
        return [zmq_wire.decode_control_output(frames[0]) for frames in replies]

    async def _dispatch(self) -> None:
        try:
            while True:
                deliveries = await self.driver.frontend.next_outputs()
                now = time.perf_counter()
                for rid, chunk in deliveries:
                    stream = self._streams[rid]
                    if isinstance(chunk, Exception):
                        del self._streams[rid]
                        stream.future.set_exception(chunk)
                        continue
                    stream.add(chunk, now)
                    if chunk["finish_reason"] is not None:
                        del self._streams[rid]
                        stream.finish(rid, chunk, now)
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            self._failure = error
            for stream in self._streams.values():
                stream.future.set_exception(error)
            self._streams.clear()
            raise


def _fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read().decode()
