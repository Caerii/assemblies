"""Sequences from adaptation (pre-registration probe, 5 brains on seeds
900..904, (4000, 60, 0.5), 200 items, T rounds). For each arm (write rule x
refraction strength s/beta) store 200 items, then for items 199/150/100/50:
AUTONOMOUS REPLAY from half of round 0 -- frozen masked rounds, each fed the
previous round's winners -- scored against every recorded round of the item.
Reports during-write consecutive overlap ("own"), the replay's overlap with
the intended round j at each step, and the replay length (steps until the
intended round's overlap first falls below 0.5)."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905))
n, k, p, T = 4000, 60, 0.5, int(sys.argv[1]) if len(sys.argv) > 1 else 8
theta = tl.theta(n, k, p)
def ov(a, b):
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)   # [B]
ARMS = [("round", 0.65), ("round", 0.5), ("round", 0.8), ("round", 1.0), ("round", 1.5), ("round", 3.0),
        ("deferred", 0.5), ("deferred", 1.5)]
for f in [float(v) for v in sys.argv[2].split(",")] if len(sys.argv) > 2 else (0.5, 1.0):
    beta = round(theta * f, 5)
    for rule, s in ARMS:
        mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=beta, w_max=20.0, norm_init=True,
                             rounds=T, strength=s, max_items=256, device="cuda", write_rule=rule)
        project, trace = mem.area.project, []
        def rec(*a, **kw):
            kw.setdefault("record", [])
            out = project(*a, **kw)
            trace.append(list(kw["record"]))
            return out
        mem.area.project = rec
        for a in range(200):
            mem.store([to_i32(_seeding.fnv1a_pair_seed(sd, f"s{a}", "A")) for sd in seeds], stim_size=k)
        mem.area.project = project
        own, step_ov, lengths = [], torch.zeros(T - 1), []
        for i in (199, 150, 100, 50):
            r = trace[i]
            own += [ov(r[t], r[t + 1]).mean().item() for t in range(T - 1)]
            x = r[0][:, :k // 2]
            alive = torch.ones(len(seeds), dtype=torch.bool, device="cuda")
            length = torch.zeros(len(seeds), device="cuda")
            for j in range(1, T):
                x = mem.recall(x, rounds=1)
                o = ov(x, r[j])
                step_ov[j - 1] += o.mean().item() / 4
                alive &= o >= 0.5
                length += alive.float()
            lengths.append(length.mean().item())
        print(f"{f} theta {rule:8s} s/beta {s}: own {sum(own)/len(own):.2f}  replay "
              + " ".join(f"{v:.2f}" for v in step_ov.tolist())
              + f"  length {sum(lengths)/len(lengths):.2f}/{T-1}", flush=True)
