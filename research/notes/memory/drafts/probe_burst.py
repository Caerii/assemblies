"""Pre-registration probe for the burst write (A25): burst-set sizes and a
coarse capacity sweep at (2000, 60, 0.5), 5 brains on seeds 900..904 (outside
every registered seed set). Disclosed in the registration."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_learning_rate as lr, memory_pattern_efficiency as pe
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905))
RULES = ("deferred", "online_burst")
n, k, p = 2000, 60, 0.5
theta = tl.theta(n, k, p)
for rule in ():
    for f in (0.17, 0.5, 1.5):
        beta = round(theta * f, 5)
        mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=beta, w_max=20.0, norm_init=True,
                             rounds=8, strength=0.5, max_items=256, device="cuda",
                             write_rule=rule)
        sizes, unions = [], []
        for a in range(200):
            ss = [to_i32(_seeding.fnv1a_pair_seed(s, f"s{a}", "A")) for s in seeds]
            mem.store(ss, stim_size=k)
            if rule == "burst":
                sizes.append(mem.last_burst.sum(1).float().mean().item())
        msg = f"{rule} beta={beta} ({f} theta)"
        if sizes:
            msg += f": burst set / k  first {sizes[0]/k:.2f}  item 100 {sizes[100]/k:.2f}  item 199 {sizes[199]/k:.2f}"
        print(msg, flush=True)
grid = [round(theta * 0.1 * 2 ** (j / 4), 5) for j in range(0, 21)]   # 0.1 .. 3.2 theta
for rule in RULES:
    res = lr.run_betas(n, k, grid, seeds, 1024, "cuda", {b: lr.profile(b) for b in grid},
                       stop_on=("complete_distinct",), p=p, grid_start=2, give_up=1024,
                       stop_from=32, write_rule=rule)
    from research.experiments import memory_write_strength as ws
    from neural_assemblies.diagnostics import ensemble_from_values
    for beta, (c, cache) in zip(grid, res):
        w = ws.edges([(M, ensemble_from_values(r["complete_distinct"]).mean) for M, r in cache.items()])
        print(f"{rule} {beta / theta:.3f} theta: capacity {lr.capacity(w)}  window {w}", flush=True)
