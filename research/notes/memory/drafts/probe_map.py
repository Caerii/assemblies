"""The recall map m -> F(m): one frozen masked round from a cue holding a
fraction m of a stored assembly, scored against that assembly. Is the onset a
SADDLE-NODE of this map (a fixed point near 1 that appears, touching the
diagonal, at beta_c)? (2000, 60, 0.5) and (4000, 60, 0.5), 5 brains on seeds
900..904, 300 items, items read every 10th."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905))
MS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
for n, k, p in ((4000, 60, 0.5),):
    theta = tl.theta(n, k, p)
    for f in (0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.20, 0.24, 0.30):
        mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(theta * f, 5), w_max=20.0,
                             norm_init=True, rounds=8, strength=0.5, max_items=320, device="cuda")
        St = []
        for a in range(300):
            ss = [to_i32(_seeding.fnv1a_pair_seed(s, f"s{a}", "A")) for s in seeds]
            St.append(mem.store(ss, stim_size=k))
        St = torch.stack(St)                   # [M, B, k]
        idx = list(range(0, 300, 10))
        g = torch.Generator(device="cuda").manual_seed(7)
        rows = {"rand": [], "item": []}
        for m in MS:
            c = max(1, round(m * k))
            for kind in rows:
                tot = 0.0
                for i in idx:
                    own = St[i][:, :c]
                    if kind == "rand":
                        fill = torch.randint(0, n, (len(seeds), k - c), device="cuda", generator=g)
                    else:
                        fill = St[(i + 137) % 300][:, :k - c]
                    cue = torch.cat([own, fill], dim=1) if k - c else own
                    got = mem.recall(cue, rounds=1)
                    tot += (got.unsqueeze(2) == St[i].unsqueeze(1)).any(2).float().mean().item()
                rows[kind].append(tot / len(idx))
        row = rows["rand"] + [float("nan")] + rows["item"]
        full = [mem.recall(St[i][:, :k // 2]) for i in idx]
        done = sum(((g.unsqueeze(2) == St[i].unsqueeze(1)).any(2).float().mean().item())
                   for g, i in zip(full, idx)) / len(idx)
        print(f"({n},{k},{p}) {f:.2f} theta  F rand | F item: " + " ".join(f"{v:.2f}" for v in row)
              + f"  | 8-round read from 0.5: {done:.2f}", flush=True)
