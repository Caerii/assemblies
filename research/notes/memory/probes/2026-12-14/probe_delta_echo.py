"""PROBE (brains 900-902 only; not evidence): is the delta rule's rank-1 an ECHO of the cue?

probe_delta_ceiling.py read rank-1 ~0.8 at M = 64 (n/k)^2 for the delta rule. The half cue's own
15 neurons overlap their item 15/30 against ~k^2/n chance, so any map that keeps its input alive
identifies the item without storing anything. Controls here:

    echo            W = I, untrained  (what pure persistence of the cue reads)
    delta           as before (self-synapses allowed)
    delta_nodiag    the same with the diagonal of the presence graph removed
    willshaw / willshaw_nodiag
and TWO readings of every arm: rank-1 as before, and UNCUED recovery = |recall & uncued half of the
item| / (k/2), chance k (k/2) / n  (what the memory ADDED beyond the cue).

    python probe_delta_echo.py N K LR OUT.json
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))))
import torch
from research.experiments import memory_pattern_efficiency as pe
from research.experiments.memory_lib.seeding import seeds_for
from research.experiments.memory_lib.readout import sample_for
from neural_assemblies.core.torch_engine._memory import AssemblyMemory

n, k, lr, out_path = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
brains, dev = [900, 901, 902], "cuda"
mem = AssemblyMemory(seeds_for(brains), n, k, pe.P, beta=pe.BETA, w_max=pe.W_MAX, norm_init=True,
                     synaptic_scaling=False, rounds=pe.T, strength=pe.STRENGTH, gate=False,
                     max_items=1, device=dev, organ_semantics=None)
pres_bits = mem.fiber.pres.clone(); del mem
ratio2 = (n / k) ** 2
grid = sorted({int(round(ratio2 * f)) for f in (0.3, 1, 3, 10, 32)})
M_max = grid[-1]
pats = pe.ideal_patterns(n, k, M_max, len(brains), False, 777, dev)
eye = torch.eye(n, device=dev)
chance_unc = k * (k // 2) / n / (k // 2)          # expected recovered fraction of the uncued half


def read(W, P, smp):
    idx = torch.as_tensor(smp, device=dev, dtype=torch.int64)
    rec = pe.recall(W, P[idx][:, : k // 2], k)
    mask = torch.zeros(len(smp), n, dtype=torch.bool, device=dev); mask.scatter_(1, rec, True)
    ov = torch.stack([mask[i][P].sum(1) for i in range(len(smp))])
    hit = (ov.argmax(1) == idx).float().mean().item()
    unc = torch.stack([mask[i][P[idx[i]][k // 2:]].float().mean() for i in range(len(smp))]).mean().item()
    return hit, unc


res = {"n": n, "k": k, "lr": lr, "grid": grid, "chance_uncued": chance_unc, "arms": {}}
def put(arm, M, r):
    d = res["arms"].setdefault(arm, {}).setdefault(str(M), {"rank1": [], "uncued": []})
    d["rank1"].append(r[0]); d["uncued"].append(r[1])

for b in range(len(brains)):
    pf = pe.presence_of(pres_bits, b, n).float()
    pfn = pf * (1 - eye)
    Wd, Wn = torch.zeros(n, n, device=dev), torch.zeros(n, n, device=dev)
    t0 = time.time()
    for a in range(M_max):
        idx = pats[a, b]
        target = torch.zeros(n, device=dev); target[idx] = 1.0
        for W, mask in ((Wd, pf), (Wn, pfn)):
            pred = W[idx].sum(0) / k ** 0.5
            W[idx] += (lr / k ** 0.5) * (target - pred).unsqueeze(0) * mask[idx]
        if a + 1 in grid:
            M = a + 1
            P, smp = pats[:M, b], sample_for(M)
            put("echo", M, read(eye, P, smp))
            put("delta", M, read(Wd, P, smp))
            put("delta_nodiag", M, read(Wn, P, smp))
            N = pe.pattern_counts(P, n)
            put("willshaw", M, read(pf * (N > 0).float(), P, smp))
            put("willshaw_nodiag", M, read(pfn * (N > 0).float(), P, smp)); del N
    print(f"brain {brains[b]} {time.time()-t0:.0f}s", flush=True)

print(f"n={n} k={k} lr={lr}  rank-1 | uncued-half recovery (chance {chance_unc:.3f}); mean of {len(brains)} brains")
print("M".rjust(7), *[a.rjust(20) for a in res["arms"]])
for M in grid:
    print(str(M).rjust(7), *[f"{sum(v[str(M)]['rank1'])/3:9.3f} |{sum(v[str(M)]['uncued'])/3:8.3f}" for v in res["arms"].values()])
json.dump(res, open(out_path, "w"), indent=1)
