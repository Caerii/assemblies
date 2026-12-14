"""Sequences of sequences by a shared junction (exploratory, 5 brains,
(4000, 60, 0.5)): S1 = A0..A9 J, S2 = J B0..B9 written separately (G
unrelated elements between). Replay from half of A0: does it pass J and run
on through S2's B elements? Also the junction's code overlap S1 vs S2."""
import sys, math
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905)); B = len(seeds); n, k, p = 4000, 60, 0.5
def ov(a, b): return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)
def els(names): return [[to_i32(_seeding.fnv1a_pair_seed(sd, nm, "A")) for sd in seeds] for nm in names]
for tau in ("0", "33", "inf"):
    for gap in (0, 600):
        decay = None if tau == "inf" else (0.0 if tau == "0" else math.exp(-1 / 33))
        mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0,
                             norm_init=True, rounds=1, strength=0.5, max_items=4, device="cuda", bias_decay=decay)
        x1, _ = mem.store_sequence(els([f"A{i}" for i in range(10)] + ["J"]))
        if gap: mem.store_sequence(els([f"F{i}" for i in range(gap)]))
        x2, _ = mem.store_sequence(els(["J"] + [f"B{i}" for i in range(10)]))
        jover = ov(x1[10], x2[0]).mean().item()
        x = x1[0][:, :k // 2]
        for _ in range(10): x = mem.recall(x, rounds=1)
        at_j1, at_j2 = ov(x, x1[10]).mean().item(), ov(x, x2[0]).mean().item()
        alive = torch.ones(B, dtype=torch.bool, device="cuda"); h = torch.zeros(B, device="cuda")
        for j in range(1, 11):
            x = mem.recall(x, rounds=1); alive &= ov(x, x2[j]) >= 0.3; h += alive.float()
        print(f"tau={tau} gap={gap}: junction code overlap S1/S2 {jover:.2f} | at J: S1's J {at_j1:.2f}, S2's J {at_j2:.2f} | continues into S2 {h.mean().item()/10:.2f}", flush=True)
