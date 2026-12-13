"""Is replay DISTINCT, and does it run backward? (exploratory, 5 brains on
seeds 900..904, (4000, 60, 0.5), deferred write, s = 0.5 beta, 1.4 theta.)
After M items: forward replay from half of round 0 of 16 items; at each step
the overlap with the item's own state j against the best overlap with ANY
other stored state (every round of every other item, and the item's other
rounds). Reverse: one frozen round from half of round t, scored against
round t - 1 and round t + 1."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905))
n, k, p, T = 4000, 60, 0.5, 8
B = len(seeds)
theta = tl.theta(n, k, p)
mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(theta * 1.4, 5), w_max=20.0,
                     norm_init=True, rounds=T, strength=0.5, max_items=1100, device="cuda",
                     write_rule="deferred")
project, trace = mem.area.project, []
def rec(*a, **kw):
    kw.setdefault("record", [])
    out = project(*a, **kw)
    trace.append(torch.stack(kw["record"]))
    return out
def onehot(x):          # [B, k] -> [B, n]
    return torch.zeros(x.shape[0], n, device="cuda").scatter_(1, x, 1.0)
a = 0
for M in (200, 600, 1000):
    mem.area.project = rec
    while a < M:
        mem.store([to_i32(_seeding.fnv1a_pair_seed(sd, f"s{a}", "A")) for sd in seeds], stim_size=k)
        a += 1
    mem.area.project = project
    S = torch.stack(trace)                                   # [M, T, B, k]
    states = torch.stack([onehot(S[:, t].reshape(-1, k)).view(M, B, n) for t in range(T)], 1)  # [M,T,B,n]
    states = states.permute(2, 0, 1, 3).reshape(B, M * T, n)  # [B, M*T, n]
    items = [round(i * (M - 1) / 15) for i in range(16)]
    own_v, other_v, wins = [], [], []
    for i in items:
        x = S[i, 0][:, :k // 2]
        for j in range(1, T):
            x = mem.recall(x, rounds=1)
            ov = torch.bmm(states, onehot(x).unsqueeze(2)).squeeze(2) / k     # [B, M*T]
            own = ov[:, i * T + j].clone()
            ov[:, i * T + j] = -1
            other = ov.max(dim=1).values
            own_v.append(own.mean().item()); other_v.append(other.mean().item())
            wins.append((own > other).float().mean().item())
    back, fwd = [], []
    for i in items:
        for t in range(1, T - 1):
            y = mem.recall(S[i, t][:, :k // 2], rounds=1)
            hit = lambda r: (y.unsqueeze(2) == r.unsqueeze(1)).any(2).float().mean().item()
            back.append(hit(S[i, t - 1])); fwd.append(hit(S[i, t + 1]))
    m = lambda v: sum(v) / len(v)
    print(f"M={M}: replay own {m(own_v):.2f}  best other state {m(other_v):.2f}  "
          f"own beats every other state {m(wins):.2f} | one round from t: -> t+1 {m(fwd):.2f}, -> t-1 {m(back):.2f}",
          flush=True)
