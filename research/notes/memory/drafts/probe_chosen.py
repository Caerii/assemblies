"""Chosen sequences (exploratory, 5 brains, seeds 900..904). M sequences of
L = 8 elements, each element its own stimulus, written by store_sequence
(rounds_per_element r, refraction s); replay from half of element 0's state
by frozen masked rounds, each round assigned to the element whose recorded
rounds it overlaps most (if >= MATCH). Steps after the cue: elements 1, 2, ...
reached in order before a miss (the strict xfail's measure)."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905))
B, L, MATCH = len(seeds), 8, 0.3
cell = tuple(float(v) if i == 2 else int(v) for i, v in enumerate(sys.argv[1].split(":"))) if len(sys.argv) > 1 else (4000, 60, 0.5)
n, k, p = cell
theta = tl.theta(n, k, p)
ARMS = [("A attractor r8 s0.5", 8, 0.5), ("B brief r1 s0.5", 1, 0.5),
        ("C moving r4 s1.5", 4, 1.5), ("D moving r1 s1.5", 1, 1.5)]

def ov(a, b):
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)

for f in (0.5, 1.0, 2.0):
    for name, r, s in ARMS:
        line = []
        for M in (1, 32, 128):
            mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(theta * f, 5), w_max=20.0,
                                 norm_init=True, rounds=r, strength=s, max_items=M + 1, device="cuda")
            seqs = []
            for m in range(M):
                el = [[to_i32(_seeding.fnv1a_pair_seed(sd, f"q{m}e{e}", "A")) for sd in seeds] for e in range(L)]
                states, rounds = mem.store_sequence(el, rounds_per_element=r)
                seqs.append(rounds.view(L, r, B, k))
            adv, full = [], []
            for m in sorted({0, M // 2, M - 1}):
                rr = seqs[m]
                x = rr[0, -1][:, :k // 2]
                reached = torch.zeros(B, device="cuda")
                alive = torch.ones(B, dtype=torch.bool, device="cuda")
                nxt = torch.ones(B, dtype=torch.long, device="cuda")       # next element expected
                cur = torch.zeros(B, dtype=torch.long, device="cuda")
                for _ in range(L * r + 4):
                    x = mem.recall(x, rounds=1)
                    sc = torch.stack([torch.stack([ov(x, rr[e, t]) for t in range(r)]).max(0).values
                                      for e in range(L)])                    # [L, B]
                    best, arg = sc.max(0)
                    arg = torch.where(best >= MATCH, arg, torch.full_like(arg, -1))
                    step = alive & (arg == nxt)
                    reached += step.float(); cur = torch.where(step, arg, cur)
                    nxt = torch.where(step, nxt + 1, nxt)
                    alive &= (arg == cur) | step                              # dwell on cur, or step on
                    alive &= nxt < L
                adv.append(reached / (L - 1))
            a = torch.stack(adv).mean(0)
            line.append(f"M={M}: {a.mean().item():.2f} (min brain {a.min().item():.2f})")
        print(f"({n},{k},{p}) {f} theta {name}: " + " | ".join(line), flush=True)
