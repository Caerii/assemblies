"""Time one learning-rate sweep on a code tree and dump its readings.

    python bench_sweep.py ROOT MODE OUT [n k p cap]

MODE serial: run_beta per rate (the old loop); batched: run_betas.
Rates near the (4000, 60) optimum store to the cap without stopping, so both
trees do the same work; OUT gets every rate's (c, cache) for an exact diff.
"""
import json
import os
import sys
import time

root, mode, out = sys.argv[1], sys.argv[2], sys.argv[3]
n, k, p, cap = (int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])) \
    if len(sys.argv) > 4 else (4000, 60, 0.5, 1024)
sys.path.insert(0, root)
os.chdir(root)
import torch                                                         # noqa: E402
from research.experiments import memory_learning_rate as lr          # noqa: E402

betas = [0.0442, 0.0526, 0.0625, 0.0743, 0.0884]
seeds = list(range(142, 162))
profiles = {b: lr.profile(b) for b in betas}
opts = dict(stop_on=("complete_distinct",), p=p, grid_start=2)
# warm the kernel build and the allocator outside the clock
lr.run_beta(n, k, 0.0625, seeds[:3], 4, "cuda", profiles[0.0625], **opts)
torch.cuda.synchronize()
t0 = time.perf_counter()
if mode == "serial":
    res = [lr.run_beta(n, k, b, seeds, cap, "cuda", profiles[b], **opts) for b in betas]
else:
    res = lr.run_betas(n, k, betas, seeds, cap, "cuda", profiles, **opts)
torch.cuda.synchronize()
dt = time.perf_counter() - t0
print(f"{mode} {root}: {dt:.1f} s for {len(betas)} rates x {len(seeds)} brains x {cap} items",
      flush=True)
with open(out, "w") as f:
    json.dump({"seconds": dt, "results": [[c, {str(M): r for M, r in cache.items()}]
                                          for c, cache in res]}, f)
