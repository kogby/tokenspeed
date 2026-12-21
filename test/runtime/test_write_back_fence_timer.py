# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""How long stream-ordered write-backs hold back the plan behind them.

A stand-in device module models stream order on a timeline: a stream runs
its work in order, a wait holds it until the event's time, and an event
completes when its stream reaches it. The tests then check what the timer
counts: only the copy time past the forwards and the fence stream's own
work, including a wait behind earlier copies. The CUDA test checks the
same against real streams.
"""

import os
import sys

import pytest
import torch

# ``test/`` (for ``ci_system``).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.cache.transfer.fence_wait import (  # noqa: E402
    WriteBackFenceTimer,
)

register_cuda_ci(est_time=10, suite="runtime-1gpu")

_HOLD_BACK_CYCLES = 200_000_000


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0


class _Stream:
    """Work runs in order from time 0; ``free_at`` is when the last finishes."""

    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.free_at = 0.0

    def run(self, seconds: float) -> None:
        self.free_at += seconds

    def wait_event(self, event: "_Event") -> None:
        self.free_at = max(self.free_at, event.time)


class _Event:
    def __init__(self, clock: _Clock, enable_timing: bool) -> None:
        self.clock = clock
        self.enable_timing = enable_timing
        self.time: float | None = None

    def record(self, stream: _Stream) -> None:
        self.time = stream.free_at

    def query(self) -> bool:
        return self.time <= self.clock.now

    def elapsed_time(self, end: "_Event") -> float:
        # Like CUDA: both events must time and have completed.
        assert self.enable_timing and end.enable_timing
        assert self.query() and end.query()
        return (end.time - self.time) * 1000


class _DeviceModule:
    def __init__(self) -> None:
        self.clock = _Clock()

    def Stream(self) -> _Stream:  # noqa: N802 - the torch device-module API
        return _Stream(self.clock)

    def Event(self, enable_timing: bool = False) -> _Event:  # noqa: N802
        return _Event(self.clock, enable_timing)


def _write_back(device, timer, *, forward_s, queued_s, fence_busy_s, copy_s):
    """One plan's stream-ordered write-back, submitted as the executor does.

    ``forward_s`` is the forwards in flight on the prerequisite stream,
    ``queued_s`` earlier copies on the write stream, ``fence_busy_s`` the
    fence stream's own earlier work; returns when the copy finishes.
    """
    execution, write, fence = device.Stream(), device.Stream(), device.Stream()
    execution.run(forward_s)
    write.run(queued_s)
    fence.run(fence_busy_s)
    sources_written = device.Event()
    sources_written.record(execution)
    write.wait_event(sources_written)
    write.run(copy_s)
    finish = device.Event()
    finish.record(write)
    timer.measure(prerequisite_stream=execution, fence_stream=fence, copy_finish=finish)
    fence.wait_event(finish)
    return finish.time


def test_a_copy_behind_a_running_forward_costs_only_its_own_time():
    device = _DeviceModule()
    timer = WriteBackFenceTimer(device)
    device.clock.now = _write_back(
        device, timer, forward_s=10.0, queued_s=0.0, fence_busy_s=0.0, copy_s=2.0
    )
    assert timer.total_seconds() == pytest.approx(2.0)


def test_a_copy_queued_behind_earlier_copies_costs_the_queueing_too():
    device = _DeviceModule()
    timer = WriteBackFenceTimer(device)
    device.clock.now = _write_back(
        device, timer, forward_s=10.0, queued_s=15.0, fence_busy_s=0.0, copy_s=2.0
    )
    assert timer.total_seconds() == pytest.approx(7.0)


def test_a_fence_stream_busy_past_the_copy_waits_for_nothing():
    device = _DeviceModule()
    timer = WriteBackFenceTimer(device)
    _write_back(
        device, timer, forward_s=10.0, queued_s=0.0, fence_busy_s=20.0, copy_s=2.0
    )
    device.clock.now = 20.0
    assert timer.total_seconds() == 0.0


def test_only_finished_copies_count_and_the_total_accumulates():
    device = _DeviceModule()
    timer = WriteBackFenceTimer(device)
    first_done = _write_back(
        device, timer, forward_s=10.0, queued_s=0.0, fence_busy_s=0.0, copy_s=2.0
    )
    device.clock.now = first_done - 1.0
    assert timer.total_seconds() == 0.0
    device.clock.now = first_done
    assert timer.total_seconds() == pytest.approx(2.0)
    device.clock.now = _write_back(
        device, timer, forward_s=20.0, queued_s=0.0, fence_busy_s=0.0, copy_s=3.0
    )
    assert timer.total_seconds() == pytest.approx(5.0)
    assert timer.total_seconds() == pytest.approx(5.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA streams")
@pytest.mark.parametrize("held", ["prerequisite", "write"])
def test_cuda_streams_count_the_copy_and_its_queueing_but_not_the_forward(held):
    execution, write = torch.cuda.Stream(), torch.cuda.Stream()
    fence = torch.cuda.current_stream()
    source = torch.ones(16 * 2**20, dtype=torch.uint8, device="cuda")
    destination = torch.empty(source.shape, dtype=torch.uint8, pin_memory=True)
    timer = WriteBackFenceTimer(torch.cuda)
    torch.cuda._sleep(1000)  # the sleep kernel's first launch loads it
    torch.cuda.synchronize()

    held_stream = execution if held == "prerequisite" else write
    held_start = torch.cuda.Event(enable_timing=True)
    held_end = torch.cuda.Event(enable_timing=True)
    held_start.record(held_stream)
    with torch.cuda.stream(held_stream):
        torch.cuda._sleep(_HOLD_BACK_CYCLES)
    held_end.record(held_stream)
    write.wait_stream(execution)
    copy_start = torch.cuda.Event(enable_timing=True)
    copy_finish = torch.cuda.Event(enable_timing=True)
    copy_start.record(write)
    with torch.cuda.stream(write):
        destination.copy_(source, non_blocking=True)
    copy_finish.record(write)
    timer.measure(
        prerequisite_stream=execution, fence_stream=fence, copy_finish=copy_finish
    )
    fence.wait_event(copy_finish)
    torch.cuda.synchronize()

    held_s = held_start.elapsed_time(held_end) / 1000
    copy_s = copy_start.elapsed_time(copy_finish) / 1000
    measured = timer.total_seconds()
    if held == "prerequisite":
        # The plan waits for the forward anyway: only the copy counts.
        assert measured == pytest.approx(copy_s, rel=0.25, abs=1e-4)
        assert measured < held_s / 4
    else:
        # The copy waits behind earlier write-stream work: that counts.
        assert measured == pytest.approx(held_s + copy_s, rel=0.1)
