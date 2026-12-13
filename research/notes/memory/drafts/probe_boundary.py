"""The attractor/sequence boundary in s / beta (exploratory, 5 brains on
seeds 900..904). For each beta: (a) the unrefracted formation's consecutive
overlaps q_t = |x_t & x_t+1| / k (s = 0), and (b) the during-write consecutive
overlap ("own", rounds 1..T-1, items 16..47) on a fine grid of s / beta.
Prediction: own collapses where s / beta crosses the formation's early q."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905))
T, ITEMS = 8, 48
cells = [(4000, 60, 0.5), (2000, 60, 0.5), (4000, 120, 0.5)]

def ov(a, b):
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean().item()

def write(n, k, p, beta, s):
    mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=beta, w_max=20.0, norm_init=True,
                         rounds=T, strength=s, max_items=ITEMS + 1, device="cuda")
    project, trace = mem.area.project, []
    def rec(*a, **kw):
        kw.setdefault("record", [])
        out = project(*a, **kw); trace.append(list(kw["record"])); return out
    mem.area.project = rec
    for a in range(ITEMS):
        mem.store([to_i32(_seeding.fnv1a_pair_seed(sd, f"s{a}", "A")) for sd in seeds], stim_size=k)
    per_t = [sum(ov(trace[i][t], trace[i][t + 1]) for i in range(16, ITEMS)) / (ITEMS - 16)
             for t in range(T - 1)]
    return per_t

for n, k, p in cells:
    theta = tl.theta(n, k, p)
    for f in (0.5, 1.0, 2.0):
        beta = round(theta * f, 5)
        q = write(n, k, p, beta, 0.0)
        curve = []
        for r in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1):
            own = write(n, k, p, beta, r)
            curve.append(f"{r}:{sum(own)/len(own):.2f}")
        print(f"({n},{k},{p}) {f} theta beta={beta}: s=0 q_t " + " ".join(f"{v:.2f}" for v in q)
              + " | own(s/beta) " + " ".join(curve), flush=True)
