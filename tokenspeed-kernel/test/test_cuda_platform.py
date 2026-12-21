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

from types import SimpleNamespace
from unittest.mock import patch

import tokenspeed_kernel.platform as platform_module
from tokenspeed_kernel.platform import ArchVersion


def test_cuda_detection_reads_the_opt_in_shared_memory_of_a_block():
    # A GB10 (sm_121): a block may use 99 KiB once it opts in, beyond the
    # 48 KiB default; kernels size their tiles from the opt-in limit.
    props = SimpleNamespace(
        major=12,
        minor=1,
        name="NVIDIA GB10",
        total_memory=128 * 1024**3,
        multi_processor_count=48,
        max_threads_per_multi_processor=1536,
        shared_memory_per_block=48 * 1024,
        shared_memory_per_block_optin=101376,
        shared_memory_per_multiprocessor=100 * 1024,
    )
    with (
        patch("torch.cuda.get_device_properties", return_value=props),
        patch("torch.cuda.current_device", return_value=0),
        patch("torch.cuda.device_count", return_value=1),
        patch.object(
            platform_module, "_get_cuda_runtime_features", return_value=frozenset()
        ),
        patch.object(platform_module, "_detect_cuda_interconnect", return_value=None),
        patch.object(
            platform_module, "_detect_cuda_numa_cpu_affinity", return_value=()
        ),
    ):
        platform = platform_module._detect_cuda_platform()
    assert platform.is_nvidia
    assert platform.arch_version == ArchVersion(12, 1)
    assert platform.max_shared_memory_per_sm == 101376
