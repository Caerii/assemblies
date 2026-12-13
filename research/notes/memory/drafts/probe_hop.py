"""Dwell-and-hop sequences and FREE replay with adaptation (exploratory, 5
brains on seeds 900..904, (4000, 60, 0.5), online write, T rounds per item).
Encoding: the item's rounds are segmented into STATES (a new state when a
round overlaps the current state's first round below 0.5). Replay: from half
of round 0, R rounds with the weights frozen (nothing written) but the
refraction bias ON and charging, from a zeroed bias; each replay round is
assigned to the encoding state it overlaps most (if >= 0.5). Reports the
encoding's states and dwell, and whether replay visits them in order, with
what dwell. Masked replay (bias off) for comparison."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905))
n, k, p = 4000, 60, 0.5
B = len(seeds)
theta = tl.theta(n, k, p)
T, R, ITEMS = 32, 64, 100

def ov(a, b):
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)

def segment(r):          # r: [T, k] one brain -> list of (start, length)
    states, start = [], 0
    for t in range(1, len(r) + 1):
        if t == len(r) or ov(r[t:t + 1], r[start:start + 1]).item() < 0.5:
            states.append((start, t - start)); start = t
    return states

def assign(x, r, states):  # x [k] -> state index or -1
    best, arg = 0.0, -1
    for si, (st, ln) in enumerate(states):
        o = ov(x.view(1, -1), r[st + ln // 2].view(1, -1)).item()
        if o > best:
            best, arg = o, si
    return arg if best >= 0.5 else -1

for s, f in ((0.5, 1.0), (0.5, 2.0), (0.65, 1.0), (0.65, 2.0)):
    mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(theta * f, 5), w_max=20.0,
                         norm_init=True, rounds=T, strength=s, max_items=ITEMS + 1, device="cuda")
    project, trace = mem.area.project, []
    def rec(*a, **kw):
        kw.setdefault("record", [])
        out = project(*a, **kw)
        trace.append(torch.stack(kw["record"]))
        return out
    mem.area.project = rec
    for a in range(ITEMS):
        mem.store([to_i32(_seeding.fnv1a_pair_seed(sd, f"s{a}", "A")) for sd in seeds], stim_size=k)
    mem.area.project = project
    area = mem.area
    enc_states, enc_dwell, ordered, rep_dwell, visited, masked_ordered = [], [], [], [], [], []
    for i in (99, 75, 50, 25):
        r_all = trace[i]                                   # [T, B, k]
        # free replay with adaptation, every brain at once
        bias0, ever0 = area.bias.clone(), area.ever.clone()
        area.bias.zero_()
        area.winners = r_all[0][:, :k // 2].clone()
        rounds = []
        for _ in range(R):
            area.project(1, [mem.fiber], observe=False, record=rounds, manage_episodes=False,
                         defer_overflow=True)
        area.bias.copy_(bias0); area.ever.copy_(ever0)
        x_masked = r_all[0][:, :k // 2]
        masked = []
        for _ in range(R):
            x_masked = mem.recall(x_masked, rounds=1); masked.append(x_masked)
        for b in range(B):
            r = r_all[:, b]
            st = segment(r)
            enc_states.append(len(st)); enc_dwell += [ln for _, ln in st]
            seq = [assign(rounds[t][b], r, st) for t in range(R)]
            mseq = [assign(masked[t][b], r, st) for t in range(R)]
            def runs(sq):
                out = []
                for v in sq:
                    if out and out[-1][0] == v: out[-1][1] += 1
                    else: out.append([v, 1])
                return out
            rr = [x for x in runs(seq) if x[0] >= 0]
            order = [v for v, _ in rr]
            ok = len(order) >= 2 and order == sorted(order) and len(set(order)) == len(order)
            ordered.append(ok); visited.append(len(set(order)) / len(st))
            rep_dwell += [ln for v, ln in rr[:-1]]          # completed visits only
            mo = [v for v, _ in runs(mseq) if v >= 0]
            masked_ordered.append(len(set(mo)))
    m = lambda v: sum(v) / max(len(v), 1)
    print(f"s/beta {s} {f} theta: encoding states {m(enc_states):.1f} (dwell {m(enc_dwell):.1f} rounds) | "
          f"FREE replay: in order {m(ordered):.2f}, share of states visited {m(visited):.2f}, "
          f"dwell {m(rep_dwell):.1f} | masked replay distinct states visited {m(masked_ordered):.1f}",
          flush=True)
