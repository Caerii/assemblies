"""Where is the Hebbian length cliff, and how far does refraction go?
(exploratory, 5 brains, seeds 900..904, beta = theta, one sequence per
brain, one round per element, masked frozen replay from half of element 0)."""
import sys, math
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905)); B = len(seeds)

def ov(a, b):
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)

def horizon(n, k, p, s, L):
    theta = tl.theta(n, k, p)
    mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(theta, 5), w_max=20.0,
                         norm_init=True, rounds=1, strength=s, max_items=4, device="cuda")
    el = [[to_i32(_seeding.fnv1a_pair_seed(sd, f"q0e{e}", "A")) for sd in seeds] for e in range(L)]
    states, _ = mem.store_sequence(el, rounds_per_element=1)
    x = states[0][:, :k // 2]
    alive = torch.ones(B, dtype=torch.bool, device="cuda"); h = torch.zeros(B, device="cuda")
    for j in range(1, L):
        x = mem.recall(x, rounds=1)
        alive &= ov(x, states[j]) >= 0.3
        h += alive.float()
    return (h / (L - 1)).tolist()

mode = sys.argv[1]
if mode == "hebb":
    ladder = [int(round(16 * 2 ** (j / 2))) for j in range(13)]          # 16 .. 1024
    for cell in ((1000, 60, 0.5), (2000, 60, 0.5), (4000, 60, 0.5), (8000, 60, 0.5),
                 (4000, 30, 0.5), (4000, 120, 0.5), (4000, 60, 0.25)):
        out = []
        for L in ladder:
            h = horizon(*cell, 0.0, L)
            out.append(f"{L}:{sum(h)/B:.2f}")
            if sum(h) / B < 0.2: break
        print(f"HEBB {cell} n/k={cell[0]/cell[1]:.0f} d={cell[0]*cell[2]:.0f}: " + " ".join(out), flush=True)
else:
    for cell in ((2000, 60, 0.5), (4000, 60, 0.5)):
        out = []
        for L in (256, 512, 1024, 2048, 4096):
            h = horizon(*cell, 0.5, L)
            out.append(f"{L}:{sum(h)/B:.2f}(min {min(h):.2f})")
            if sum(h) / B < 0.2: break
        print(f"REFR {cell}: " + " ".join(out), flush=True)
