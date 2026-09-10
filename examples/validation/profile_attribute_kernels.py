#!/usr/bin/env python
"""Attribute device kernels in an EAGER trace window to the CPU op stack that launched them.

    $PY profile_attribute_kernels.py <trace.pt.trace.json.gz> '<kernel-name regex>'

For every kernel whose name matches, follow its CUPTI correlation id to the `cuda_runtime` launch
event and report the enclosing `cpu_op` chain (outermost > ... > innermost), aggregated by device
time. Kernels with no launch record (graph replays; driver-API launches of symbol-less cubins such as
pik's codegen kernels, which the profiler names literally "Kernel") are reported as such -- for those,
read the device-timeline neighbourhood instead (profile_engine_kernels.py --diff names the families)."""
import bisect
import collections
import gzip
import json
import os
import re
import sys

path, pat = sys.argv[1], sys.argv[2]  # trace path, regex on kernel name
evs = json.load(gzip.open(path, "rt"))["traceEvents"]
launch = {}  # correlation -> (tid, ts)
for e in evs:
    if e.get("ph") == "X" and e.get("cat") == "cuda_runtime":
        c = e.get("args", {}).get("correlation")
        if c is not None:
            launch[c] = (e.get("tid"), float(e["ts"]), e["name"])
ops = collections.defaultdict(list)  # tid -> [(ts, te, name, ext)]
for e in evs:
    if e.get("ph") == "X" and e.get("cat") == "cpu_op":
        ops[e.get("tid")].append((float(e["ts"]), float(e["ts"]) + float(e["dur"]), e["name"]))
for t in ops:
    ops[t].sort()
starts = {t: [o[0] for o in v] for t, v in ops.items()}
rx = re.compile(pat)
agg = collections.Counter()
cnt = collections.Counter()
ex = {}
for e in evs:
    if e.get("ph") != "X" or e.get("cat") not in ("kernel", "gpu_memcpy") or not rx.search(e["name"]):
        continue
    c = e.get("args", {}).get("correlation")
    l = launch.get(c)
    if l is None:
        key = ("<no cpu launch record: graph replay>",)
        agg[key] += e["dur"]
        cnt[key] += 1
        continue
    tid, ts, lname = l
    chain = []
    lst = ops.get(tid, [])
    i = bisect.bisect_right(starts.get(tid, []), ts)
    for j in range(i - 1, max(-1, i - 400), -1):
        s0, e0, n = lst[j]
        if s0 <= ts <= e0:
            chain.append(n)
    chain = chain[::-1]  # outermost first
    key = tuple(chain[:2] + ["..."] + chain[-3:]) if len(chain) > 5 else tuple(chain) or (lname,)
    agg[key] += e["dur"]
    cnt[key] += 1
tot = sum(agg.values())
print(f"{os.path.basename(path)}: kernels matching /{pat}/: {sum(cnt.values())} launches, {tot/1000:.1f} ms device")
for k, us in agg.most_common(14):
    print(f"{us/1000:9.1f} ms {cnt[k]:6d}  {' > '.join(k)[:210]}")
