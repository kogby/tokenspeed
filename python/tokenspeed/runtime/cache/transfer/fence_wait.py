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

"""Device time a plan waits on its stream-ordered write-backs."""

import threading
from collections import deque


class WriteBackFenceTimer:
    """Measure how long stream-ordered Host stores hold back the plan behind them.

    A stream-ordered store fences the stream that the plan's page copies,
    zeroing and next forward order behind. That work waits anyway for the
    forwards in flight on the prerequisite stream and for the fence
    stream's own earlier work; the fence costs only the time the copy runs
    past both, including any wait behind earlier copies on the write
    stream. A probe stream measures that span on the device: it waits on
    both, records a gate event, waits on the copy's completion and records
    a done event. The probe stream runs no work and nothing waits on it,
    so the copies and forwards keep their order.

    The submitting thread calls ``measure``; any thread may read
    ``total_seconds``, which queries completed events only and never waits.
    """

    def __init__(self, device_module) -> None:
        """
        Args:
            device_module: The torch device module (``torch.cuda``,
                ``torch.npu``) whose streams the plan's work runs on.
        """
        self._device_module = device_module
        self._probe_stream = device_module.Stream()
        self._pending: deque = deque()
        self._seconds: float = 0.0
        self._lock = threading.Lock()

    def measure(self, *, prerequisite_stream, fence_stream, copy_finish) -> None:
        """Time one fence; call before ``fence_stream`` waits on ``copy_finish``.

        Args:
            prerequisite_stream: The stream the copy itself orders behind,
                where the forwards wrote its source pages.
            fence_stream: The stream that will wait on ``copy_finish``; its
                work enqueued so far is what the plan waits on anyway.
            copy_finish: The event recorded after the stream-ordered copy.
        """
        prerequisite_done = self._device_module.Event()
        prerequisite_done.record(prerequisite_stream)
        fence_ready = self._device_module.Event()
        fence_ready.record(fence_stream)
        gate = self._device_module.Event(enable_timing=True)
        done = self._device_module.Event(enable_timing=True)
        self._probe_stream.wait_event(prerequisite_done)
        self._probe_stream.wait_event(fence_ready)
        gate.record(self._probe_stream)
        self._probe_stream.wait_event(copy_finish)
        done.record(self._probe_stream)
        with self._lock:
            self._pending.append((gate, done))

    def total_seconds(self) -> float:
        """Seconds waited so far, summed over the fences whose copy finished."""
        with self._lock:
            # The probe stream completes its events in submission order.
            while self._pending and self._pending[0][1].query():
                gate, done = self._pending.popleft()
                self._seconds += gate.elapsed_time(done) / 1000
            return self._seconds
