"""Where does the noisy replay's deadline come from? First-miss step at
nu = 0.1 (and 0.07) on one sequence of L = 400, by recovery time and cell."""
import sys, math
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905)); B = len(seeds)
g = torch.Generator(device="cuda").manual_seed(11)
def ov(a, b): return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)
for (n, k, p) in ((4000, 60, 0.5), (8000, 60, 0.5)):
    for tau in (8, 33, None):
        L = 400
        m_ = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0, norm_init=True,
                            rounds=1, strength=0.5, max_items=4, device="cuda",
                            bias_decay=None if tau is None else math.exp(-1 / tau))
        st, _, fresh = m_.store_sequence([[to_i32(_seeding.fnv1a_pair_seed(sd, f"q0e{e}", "A")) for sd in seeds] for e in range(L)], return_fresh=True)
        reuse = next((e for e in range(L) if fresh[e].mean().item() < 0.9), L)
        for nu in (0.07, 0.1):
            firsts = []
            for rep in range(4):
                x = st[0][:, :k // 2]; first = torch.full((B,), L - 1, device="cuda"); alive = torch.ones(B, dtype=torch.bool, device="cuda")
                for j in range(1, L):
                    y = m_.recall(x, rounds=1)
                    m = int(round(nu * k)); y = y.clone(); y[:, :m] = torch.randint(0, n, (B, m), device="cuda", generator=g); x = y
                    miss = alive & (ov(x, st[j]) < 0.3)
                    first = torch.where(miss, torch.full_like(first, j), first); alive &= ~miss
                firsts += first.tolist()
            firsts.sort()
            print(f"({n},{k}) tau={tau} reuse-onset (fresh<0.9) at {reuse} | nu={nu}: first miss median {firsts[len(firsts)//2]:.0f} quartiles {firsts[len(firsts)//4]:.0f}-{firsts[3*len(firsts)//4]:.0f} none {sum(f == L-1 for f in firsts)}/{len(firsts)}", flush=True)
