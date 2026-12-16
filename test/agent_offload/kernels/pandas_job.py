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

"""A pandas data task: build two tables, then join, group and sort them
<passes> times.

    python pandas_job.py <million rows> <passes>
"""

import sys
import time

import numpy as np
import pandas as pd

n = int(float(sys.argv[1]) * 1_000_000)
passes = int(sys.argv[2])
t0 = time.perf_counter()
rng = np.random.default_rng(0)
df = pd.DataFrame(
    {
        "user": rng.integers(0, n // 50, n),
        "item": rng.integers(0, 10_000, n),
        "price": rng.random(n) * 100,
        "qty": rng.integers(1, 10, n),
    }
)
items = pd.DataFrame({"item": np.arange(10_000), "cat": rng.integers(0, 50, 10_000)})
t1 = time.perf_counter()
top = 0.0
for _ in range(passes):
    merged = df.merge(items, on="item")
    merged["rev"] = merged.price * merged.qty
    by_user = merged.groupby("user").agg(rev=("rev", "sum"), n=("qty", "size"))
    merged.groupby("cat").rev.describe()
    top = by_user.sort_values("rev", ascending=False).rev.iloc[0]
t2 = time.perf_counter()
print(
    f"rows={n} passes={passes} top={top:.1f} build={t1 - t0:.2f}s "
    f"pass={(t2 - t1) / max(passes, 1):.2f}s"
)
