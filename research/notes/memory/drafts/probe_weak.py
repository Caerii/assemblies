import sys, time
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_learning_rate as lr
seeds = list(range(242, 262))
for beta in (0.0015, 0.0042):
    torch.cuda.synchronize(); t = time.perf_counter()
    (c, cache), = lr.run_betas(4000, 10, [beta], seeds, 16384, "cuda", {beta: lr.profile(beta)},
                               stop_on=("rank1", "complete_distinct"), p=0.5, grid_start=2,
                               give_up=8192, stop_from=32)
    torch.cuda.synchronize()
    M = max(cache); r1 = [round(sum(cache[m]["rank1"]) / 20, 2) for m in sorted(cache)]
    print(f"beta {beta}: stored to {M} in {time.perf_counter() - t:.0f} s; rank-1 by checkpoint {r1}", flush=True)
