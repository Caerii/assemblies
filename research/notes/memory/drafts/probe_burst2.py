"""Why does the burst write store nothing? At (2000, 60, 0.5), 5 brains on
seeds 900..904: after 200 items, read half-cues of items 0/50/100/150/199
taken from (a) the item's final-round winners and (b) its burst CORE (the k
neurons that fired most during the item), and score each read against both."""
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
def ov(a, b):   # [B, k] x [B, k] -> mean overlap fraction
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean().item()
for rule in ("deferred", "online_burst"):
    for f in (0.2, 0.5, 1.0):
        beta = round(theta * f, 5)
        mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=beta, w_max=20.0, norm_init=True,
                             rounds=8, strength=0.5, max_items=256, device="cuda", write_rule=rule)
        wins, cores, inside = [], [], []
        for a in range(200):
            ss = [to_i32(_seeding.fnv1a_pair_seed(s, f"s{a}", "A")) for s in seeds]
            w = mem.store(ss, stim_size=k)
            wins.append(w)
            if rule == "burst" and False:
                fired = mem.last_fired
                core = torch.topk(fired.float() + 1e-3 * torch.rand_like(fired.float()), k, dim=1).indices
                cores.append(core)
                inside.append(torch.gather(mem.last_burst, 1, w).float().mean().item())
        msg = f"{rule} {f} theta:"
        for name, items in (("win", wins), ("core", cores)):
            if not items:
                continue
            r_win, r_core = [], []
            for i in (0, 50, 100, 150, 199):
                got = mem.recall(items[i][:, :k // 2])
                r_win.append(ov(got, wins[i]))
                if cores:
                    r_core.append(ov(got, cores[i]))
            msg += f"  cue {name}: vs win {sum(r_win)/5:.2f}"
            if r_core:
                msg += f" vs core {sum(r_core)/5:.2f}"
        if rule != 'round':
            msg += f'  fired>=2 per item {(mem.last_fired >= 2).sum(1).float().mean().item() / k:.2f} k' if hasattr(mem, 'last_fired') else ''
        if inside:
            msg += f"  | final winners inside burst set {sum(inside)/len(inside):.2f}"
        print(msg, flush=True)
