import sys, time
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_learning_rate as lr, memory_write_strength as ws
from neural_assemblies.diagnostics import ensemble_from_values
seeds = list(range(242, 262))
for seen_from in (None, 32):
    t = time.perf_counter()
    (c, cache), = lr.run_betas(4000, 20, [0.024], seeds, 131072, "cuda", {0.024: lr.profile(0.024)},
                               stop_on=("rank1", "complete_distinct"), p=0.5, grid_start=2,
                               give_up=8192, stop_from=32, seen_from=seen_from)
    pts = [(M, ensemble_from_values(r["rank1"]).mean) for M, r in cache.items() if M >= 32]
    print(f"seen_from={seen_from}: stored to {max(cache)} in {time.perf_counter()-t:.0f} s; rank-1 window from M>=32 {ws.edges(pts)}", flush=True)
