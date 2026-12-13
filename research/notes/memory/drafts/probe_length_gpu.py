"""Sequence-length limit on the hashed substrate (exploratory, 5 brains,
seeds 900..904): ONE chosen sequence of L elements per brain, one round per
element (store_sequence), beta = theta; refraction s = 0 (Hebbian) vs 0.5 beta
(the memory's); replay from half of element 0 by frozen masked rounds for
L + 4 rounds; horizon = consecutive elements matched (own overlap >= 0.3)."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905))
B = len(seeds)

def ov(a, b):
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)

for cell in ((2000, 60, 0.5), (4000, 60, 0.5)):
    n, k, p = cell
    theta = tl.theta(n, k, p)
    for f in (1.0,):
        for s in (0.0, 0.5):
            row = []
            for L in (8, 16, 32, 64, 128, 256):
                mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(theta * f, 5), w_max=20.0,
                                     norm_init=True, rounds=1, strength=s, max_items=4, device="cuda")
                el = [[to_i32(_seeding.fnv1a_pair_seed(sd, f"q0e{e}", "A")) for sd in seeds] for e in range(L)]
                states, _ = mem.store_sequence(el, rounds_per_element=1)
                x = states[0][:, :k // 2]
                alive = torch.ones(B, dtype=torch.bool, device="cuda")
                h = torch.zeros(B, device="cuda")
                for j in range(1, L):
                    x = mem.recall(x, rounds=1)
                    alive &= ov(x, states[j]) >= 0.3
                    h += alive.float()
                row.append(f"L={L}: {h.mean().item():.1f} (min {h.min().item():.0f})")
            print(f"{cell} {f} theta s/beta={s}: " + " | ".join(row), flush=True)
