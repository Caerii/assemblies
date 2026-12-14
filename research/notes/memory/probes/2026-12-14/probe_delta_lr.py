"""PROBE (brains 900-902 only; not evidence): the delta rule's learning rate and passes, read by the
instrument the registration will use: rank-1 by overlap with the UNCUED half only, diagonal removed.

    python probe_delta_lr.py N K OUT.json
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))))
import torch
from research.experiments import memory_pattern_efficiency as pe
from research.experiments.memory_lib.seeding import seeds_for
from research.experiments.memory_lib.readout import sample_for
from neural_assemblies.core.torch_engine._memory import AssemblyMemory

n, k, out_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
brains, dev = [900, 901, 902], "cuda"
mem = AssemblyMemory(seeds_for(brains), n, k, pe.P, beta=pe.BETA, w_max=pe.W_MAX, norm_init=True,
                     synaptic_scaling=False, rounds=pe.T, strength=pe.STRENGTH, gate=False,
                     max_items=1, device=dev, organ_semantics=None)
pres_bits = mem.fiber.pres.clone(); del mem
r2 = (n / k) ** 2
grid = sorted({int(round(r2 * f)) for f in (0.5, 1, 1.5, 2, 3)})
pats = pe.ideal_patterns(n, k, grid[-1], len(brains), False, 4242, dev)
eye = torch.eye(n, device=dev)
LRS, PASSES = (0.1, 0.25, 0.5, 1.0, 1.5), (1, 3)


def read_uncued(W, P, smp):
    """rank-1 by overlap with each item's UNCUED half; and uncued recovery of the item itself"""
    idx = torch.as_tensor(smp, device=dev, dtype=torch.int64)
    rec = pe.recall(W, P[idx][:, : k // 2], k)
    mask = torch.zeros(len(smp), n, dtype=torch.bool, device=dev); mask.scatter_(1, rec, True)
    unc = P[:, k // 2:]                                           # [M, k/2]
    ov = torch.stack([mask[i][unc].sum(1) for i in range(len(smp))])
    hit = (ov.argmax(1) == idx).float().mean().item()
    own = (ov[torch.arange(len(smp), device=dev), idx].float() / (k - k // 2)).mean().item()
    return hit, own


res = {"n": n, "k": k, "grid": grid, "arms": {}}
def put(arm, M, r):
    d = res["arms"].setdefault(arm, {}).setdefault(str(M), {"rank1u": [], "own": []})
    d["rank1u"].append(r[0]); d["own"].append(r[1])

for b in range(len(brains)):
    pfn = pe.presence_of(pres_bits, b, n).float() * (1 - eye)
    t0 = time.time()
    for M in grid:
        P, smp = pats[:M, b], sample_for(M)
        put("echo", M, read_uncued(eye, P, smp))
        N = pe.pattern_counts(P, n); put("willshaw", M, read_uncued(pfn * (N > 0).float(), P, smp)); del N
        for lr in LRS:
            W = torch.zeros(n, n, device=dev)
            for ps in range(max(PASSES)):
                order = torch.arange(M, device=dev) if ps == 0 else torch.randperm(M, device=dev)
                for a in order.tolist():
                    idx = P[a]
                    target = torch.zeros(n, device=dev); target[idx] = 1.0
                    pred = W[idx].sum(0) / k ** 0.5
                    W[idx] += (lr / k ** 0.5) * (target - pred).unsqueeze(0) * pfn[idx]
                if ps + 1 in PASSES:
                    put(f"delta_lr{lr}_x{ps+1}", M, read_uncued(W, P, smp))
    print(f"brain {brains[b]} {time.time()-t0:.0f}s", flush=True)

print(f"n={n} k={k}: rank-1 by UNCUED overlap | own uncued recovery; mean of 3 brains")
print("arm".ljust(20), *[str(M).rjust(17) for M in grid])
for a, v in res["arms"].items():
    print(a.ljust(20), *[f"{sum(v[str(M)]['rank1u'])/3:7.3f} |{sum(v[str(M)]['own'])/3:7.3f}" for M in grid])
json.dump(res, open(out_path, "w"), indent=1)
