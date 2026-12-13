"""Sequence capacity of the deferred write (pre-registration probe, 5 brains
on seeds 900..904, (4000, 60, 0.5), T = 8, s = 0.5 beta). At checkpoints M,
autonomous replay from half of round 0 of 16 items spread over the stored
ones; replay length (steps until the intended round's overlap first falls
below 0.5) and the final step's overlap. Compared with the attractor read
(8-round half-cue recall of the item's last round) of the ROUND write at
0.2 theta on the same brains."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905))
n, k, p, T = 4000, 60, 0.5, 8
theta = tl.theta(n, k, p)
CHECK = (100, 200, 400, 800, 1600, 3200, 6400)
def ov(a, b):
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)
for rule, f in [("deferred", 0.7), ("deferred", 1.0), ("deferred", 1.4), ("deferred", 2.0), ("round", 0.2)]:
    mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(theta * f, 5), w_max=20.0,
                         norm_init=True, rounds=T, strength=0.5, max_items=max(CHECK) + 1,
                         device="cuda", write_rule=rule)
    project, trace = mem.area.project, []
    def rec(*a, **kw):
        kw.setdefault("record", [])
        out = project(*a, **kw)
        trace.append(torch.stack(kw["record"]))      # [T, B, k]
        return out
    mem.area.project = rec
    a, out = 0, []
    for M in CHECK:
        while a < M:
            mem.store([to_i32(_seeding.fnv1a_pair_seed(sd, f"s{a}", "A")) for sd in seeds], stim_size=k)
            a += 1
        mem.area.project = project
        items = [round(i * (M - 1) / 15) for i in range(16)]
        if rule == "round":
            done = sum(ov(mem.recall(trace[i][-1][:, :k // 2]), trace[i][-1]).mean().item()
                       for i in items) / 16
            out.append(f"M={M}: attractor {done:.2f}")
        else:
            lens, last = [], []
            for i in items:
                r = trace[i]
                x = r[0][:, :k // 2]
                alive = torch.ones(len(seeds), dtype=torch.bool, device="cuda")
                length = torch.zeros(len(seeds), device="cuda")
                for j in range(1, T):
                    x = mem.recall(x, rounds=1)
                    o = ov(x, r[j]); alive &= o >= 0.5; length += alive.float()
                lens.append(length.mean().item() / (T - 1)); last.append(o.mean().item())
            out.append(f"M={M}: len {sum(lens)/16:.2f} end {sum(last)/16:.2f}")
        mem.area.project = rec
    print(f"{rule} {f} theta: " + " | ".join(out), flush=True)
