"""The tiling deadline (exploratory, 5 brains, seeds 900..904, (4000, 60, 0.5),
beta = theta, one sequence of L = 200, one round per element). Per element e:
the share of its winners that had NEVER fired before (fresh), and the one-step
transition read (one frozen masked round from half of x_e, overlap with
x_e+1). Arms: refraction 0.5 beta; the same with the bias zeroed every 30
elements; Hebbian (s = 0). Then the chained replay's first break."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
from neural_assemblies.core.torch_engine._hashed import StimulusFiber
seeds = list(range(900, 905)); B = len(seeds)
n, k, p, L = 4000, 60, 0.5, 200
theta = tl.theta(n, k, p)

def ov(a, b):
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)

for name, s, reset in (("refracted", 0.5, None), ("refracted, bias reset every 30", 0.5, 30), ("hebbian", 0.0, None)):
    mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(theta, 5), w_max=20.0, norm_init=True,
                         rounds=1, strength=s, max_items=4, device="cuda")
    area = mem.area
    area.inhibit()
    states, fresh = [], []
    for e in range(L):
        if reset and e and e % reset == 0 and area.bias is not None:
            area.bias.zero_()
        seeds_e = [to_i32(_seeding.fnv1a_pair_seed(sd, f"q0e{e}", "A")) for sd in seeds]
        stim = StimulusFiber(seeds_e, k, n, p, beta=mem.beta, w_max=mem.w_max, norm_init=mem.norm_init,
                             max_rounds=1, device=mem.device)
        ever0 = area.ever.clone()
        w = area.project(1, [mem.fiber, stim], defer_overflow=True)
        fresh.append((~torch.gather(ever0, 1, w)).float().mean(1))
        states.append(w)
    one = [ov(mem.recall(states[e][:, :k // 2], rounds=1), states[e + 1]) for e in range(L - 1)]
    x = states[0][:, :k // 2]; alive = torch.ones(B, dtype=torch.bool, device="cuda"); h = torch.zeros(B, device="cuda")
    for j in range(1, L):
        x = mem.recall(x, rounds=1); alive &= ov(x, states[j]) >= 0.3; h += alive.float()
    def at(v, e): return f"{v[e].mean().item():.2f}"
    marks = (10, 40, 60, 66, 70, 80, 120, 180)
    print(f"{name}: fresh share at e=" + " ".join(f"{e}:{at(fresh, e)}" for e in marks))
    print(f"   one-step read at e=" + " ".join(f"{e}:{at(one, e)}" for e in marks))
    print(f"   chained replay first break per brain: {h.tolist()}", flush=True)
