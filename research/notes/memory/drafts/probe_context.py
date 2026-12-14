"""Context: two sequences sharing a run of m identical elements (exploratory,
5 brains, seeds 900..904, (4000, 60, 0.5), beta = theta, s = 0.5 beta, decay
tau). Per brain: S1 = A0 A1 A2 C0..C(m-1) D0 D1 D2, S2 = B0 B1 B2 C0..C(m-1)
E0 E1 E2, written one after the other (the area inhibited before each).
Reports: overlap of the shared elements' states across the two sequences
(context separation); from half of A0 (resp. B0), replay of the whole
sequence against its OWN states; and at the branch, the overlap with D0
against E0 (resp. E0 against D0)."""
import sys, math
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905)); B = len(seeds)
n, k, p = 4000, 60, 0.5

def ov(a, b):
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)

def els(names):
    return [[to_i32(_seeding.fnv1a_pair_seed(sd, nm, "A")) for sd in seeds] for nm in names]

for tau in (33, 8, None):
    decay = None if tau is None else (0.0 if tau == 0 else math.exp(-1 / tau))
    for gap in (0, 100, 300, 600):
        m = 8
        mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0,
                             norm_init=True, rounds=1, strength=0.5, max_items=4, device="cuda", bias_decay=decay)
        shared = [f"C{i}" for i in range(m)]
        s1 = ["A0", "A1", "A2"] + shared + ["D0", "D1", "D2"]
        s2 = ["B0", "B1", "B2"] + shared + ["E0", "E1", "E2"]
        x1, _ = mem.store_sequence(els(s1))
        if gap:
            mem.store_sequence(els([f"F{i}" for i in range(gap)]))
        x2, _ = mem.store_sequence(els(s2))
        sep = torch.stack([ov(x1[3 + i], x2[3 + i]) for i in range(m)]).mean().item()
        res = []
        for own, other in ((x1, x2), (x2, x1)):
            x = own[0][:, :k // 2]
            branch = None
            for j in range(1, len(own)):
                x = mem.recall(x, rounds=1)
                if j == 3 + m:
                    branch = (ov(x, own[j]).mean().item(), ov(x, other[j]).mean().item())
            res.append(branch)
        print(f"tau={tau} gap={gap} m={m}: shared overlap {sep:.2f} | S1 branch own/other {res[0][0]:.2f}/{res[0][1]:.2f} | S2 branch own/other {res[1][0]:.2f}/{res[1][1]:.2f}", flush=True)
