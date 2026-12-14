"""A refraction that recovers with time constant tau (exploratory, 5 brains,
seeds 900..904, beta = theta, s = 0.5 beta, one chosen sequence per brain, one
round per element, bias *= exp(-1/tau) each writing round). Mean replay
fraction at L = 4 n/k and 8 n/k, and the fresh share at 1.5 n/k."""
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

def run(n, k, p, tau, L):
    decay = None if tau is None else math.exp(-1.0 / tau)
    mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0,
                         norm_init=True, rounds=1, strength=0.5, max_items=4, device="cuda", bias_decay=decay)
    el = [[to_i32(_seeding.fnv1a_pair_seed(sd, f"q0e{e}", "A")) for sd in seeds] for e in range(L)]
    states, _, fresh = mem.store_sequence(el, rounds_per_element=1, return_fresh=True)
    x = states[0][:, :k // 2]; alive = torch.ones(B, dtype=torch.bool, device="cuda"); h = torch.zeros(B, device="cuda")
    for j in range(1, L):
        x = mem.recall(x, rounds=1); alive &= ov(x, states[j]) >= 0.3; h += alive.float()
    return (h / (L - 1)).mean().item(), (h / (L - 1)).min().item(), fresh[min(L - 1, int(1.5 * n / k))].mean().item()

for cell in ((4000, 60, 0.5), (8000, 60, 0.5)):
    n, k, p = cell; tile = n / k
    for tau in (16, 33, 67):
        row = []
        for mult in (16, 32, 64):
            L = int(round(mult * tile))
            m, mn, fr = run(n, k, p, tau, L)
            row.append(f"L={L}: {m:.2f} (min {mn:.2f})")
            if m < 0.2: break
        print(f"LONG {cell} tau={tau}: " + " | ".join(row), flush=True)
