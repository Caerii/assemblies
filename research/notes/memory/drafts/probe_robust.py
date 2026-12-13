"""Robustness (exploratory, 5 brains, (4000, 60, 0.5), beta = theta, tau = 33).
(a) MANY sequences: M chosen sequences of L = 32 per brain, written one after
another; mean replay fraction over up to 16 of them. (b) NOISE on one
sequence of L = 200: per-step activity noise nu (a fraction of each replay
step's winners replaced by random neurons) and cue noise eta (a fraction of
the half cue replaced)."""
import sys, math
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905)); B = len(seeds); n, k, p = 4000, 60, 0.5
g = torch.Generator(device="cuda").manual_seed(11)
def ov(a, b): return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)
def mem():
    return AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0, norm_init=True,
                          rounds=1, strength=0.5, max_items=4, device="cuda", bias_decay=math.exp(-1 / 33))
def corrupt(x, frac):
    if frac <= 0: return x
    m = max(1, int(round(frac * x.shape[1])))
    x = x.clone(); x[:, :m] = torch.randint(0, n, (x.shape[0], m), device="cuda", generator=g); return x
def replay(m_, st, nu=0.0, eta=0.0):
    x = corrupt(st[0][:, :k // 2], eta); alive = torch.ones(B, dtype=torch.bool, device="cuda"); h = torch.zeros(B, device="cuda")
    for j in range(1, st.shape[0]):
        x = corrupt(m_.recall(x, rounds=1), nu); alive &= ov(x, st[j]) >= 0.3; h += alive.float()
    return (h / (st.shape[0] - 1)).mean().item()
for M in (1, 8, 32, 64, 128):
    m_ = mem()
    seqs = [m_.store_sequence([[to_i32(_seeding.fnv1a_pair_seed(sd, f"q{q}e{e}", "A")) for sd in seeds] for e in range(32)])[0] for q in range(M)]
    idx = sorted({round(i * (M - 1) / 15) for i in range(16)}) if M > 1 else [0]
    print(f"MANY M={M} (total {32*M} elements): replay {sum(replay(m_, seqs[i]) for i in idx)/len(idx):.2f}", flush=True)
m_ = mem()
st = m_.store_sequence([[to_i32(_seeding.fnv1a_pair_seed(sd, f"q0e{e}", "A")) for sd in seeds] for e in range(200)])[0]
for nu in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
    print(f"NOISE nu={nu}: replay {replay(m_, st, nu=nu):.2f}", flush=True)
for eta in (0.25, 0.5, 0.75):
    print(f"CUE eta={eta}: replay {replay(m_, st, eta=eta):.2f}", flush=True)
print("--- one-step diagnostics on the L = 200 sequence")
for nu in (0.0, 0.1, 0.3, 0.5):
    vals = []
    for e in (20, 80, 150):
        x = corrupt(st[e], nu)                       # a FULL state with a fraction nu random
        y = m_.recall(x, rounds=1)
        vals.append((ov(y, st[e + 1]).mean().item(), ov(y, st[e]).mean().item()))
    print(f"full state with nu={nu}: next {sum(v[0] for v in vals)/3:.2f}, same {sum(v[1] for v in vals)/3:.2f}")
for keep in (1.0, 0.9, 0.5):
    vals = []
    for e in (20, 80, 150):
        x = st[e][:, :int(k * keep)]
        y = m_.recall(x, rounds=1)
        vals.append(ov(y, st[e + 1]).mean().item())
    print(f"clean subset keep={keep}: next {sum(vals)/3:.2f}")
print("--- chained trace, nu = 0.1")
x = st[0][:, :k // 2]
for j in range(1, 12):
    y = m_.recall(x, rounds=1)
    raw = ov(y, st[j]).mean().item()
    x = corrupt(y, 0.1)
    print(f"step {j}: clean read {raw:.2f}, after noise {ov(x, st[j]).mean().item():.2f}, recall output length {y.shape[1]}, unique {len(set(y[0].tolist()))}")
print("--- first-miss step per brain (199 = none)")
for nu in (0.02, 0.05, 0.1, 0.2):
    firsts = []
    for rep in range(4):
        x = st[0][:, :k // 2]; first = torch.full((B,), 199, device="cuda"); alive = torch.ones(B, dtype=torch.bool, device="cuda")
        for j in range(1, 200):
            x = corrupt(m_.recall(x, rounds=1), nu)
            miss = alive & (ov(x, st[j]) < 0.3)
            first = torch.where(miss, torch.full_like(first, j), first); alive &= ~miss
        firsts += first.tolist()
    firsts.sort()
    print(f"nu={nu}: first miss median {firsts[len(firsts)//2]:.0f}, quartiles {firsts[len(firsts)//4]:.0f}-{firsts[3*len(firsts)//4]:.0f}, none in 199: {sum(f == 199 for f in firsts)}/{len(firsts)}")
