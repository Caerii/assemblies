"""Does the deferred write store the item's TRAJECTORY? (2000, 60, 0.5), 5
brains on seeds 900..904, 200 items: one frozen round from half of round t's
winners, scored against round t+1's winners (and against round t's)."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905))
n, k, p = 2000, 60, 0.5
theta = tl.theta(n, k, p)
def ov(a, b):
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean().item()
for rule in ("deferred", "round"):
    for f in (0.5, 1.0, 2.0):
        mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(theta * f, 5), w_max=20.0,
                             norm_init=True, rounds=8, strength=0.5, max_items=256,
                             device="cuda", write_rule=rule)
        project, trace = mem.area.project, []
        def rec(*a, **kw):
            kw.setdefault("record", [])
            out = project(*a, **kw)
            trace.append(list(kw["record"]))
            return out
        mem.area.project = rec
        for a in range(200):
            ss = [to_i32(_seeding.fnv1a_pair_seed(s, f"s{a}", "A")) for s in seeds]
            mem.store(ss, stim_size=k)
        mem.area.project = project
        nxt, same, consec = [], [], []
        for i in (199, 150, 100, 50):
            r = trace[i]
            for t in range(7):
                got = mem.recall(r[t][:, :k // 2], rounds=1)
                nxt.append(ov(got, r[t + 1])); same.append(ov(got, r[t]))
                consec.append(ov(r[t], r[t + 1]))
        m = lambda v: sum(v) / len(v)
        print(f"{rule} {f} theta: one round from r_t -> r_t+1 {m(nxt):.2f}, -> r_t {m(same):.2f}; "
              f"rounds' own overlap r_t:r_t+1 {m(consec):.2f}", flush=True)
