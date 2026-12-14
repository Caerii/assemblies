"""PROBE (brains 900-902 only; not evidence): where does the delta rule's ceiling sit, is the
reading real, and what does it cost in bits per synapse?

    delta           one online pass of the delta rule (masked to present synapses), float32 weights
    delta_shuf      CONTROL: the same trained weights with each pre row permuted among rows -> must read ~1/M
    delta_q<b>      the trained weights quantised after the pass to b bits (symmetric uniform, per matrix)
    willshaw        binary clipped OR (1 bit)

    python probe_delta_ceiling.py N K LR OUT.json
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
grid = sorted({int(round(ratio2 * f)) for f in (1, 3, 6, 10, 15, 22, 32, 45, 64)})
M_max = grid[-1]
pats = pe.ideal_patterns(n, k, M_max, len(brains), False, 777, dev)


def quantise(W, bits):
    if bits == 1:
        return torch.sign(W)
    levels = 2 ** (bits - 1) - 1
    scale = W.abs().max().clamp_min(1e-12)
    return torch.round(W / scale * levels) / levels * scale


res = {"n": n, "k": k, "lr": lr, "grid": grid, "arms": {}}
def put(arm, M, hit): res["arms"].setdefault(arm, {}).setdefault(str(M), []).append(hit)

g = torch.Generator(device=dev); g.manual_seed(5)
for b in range(len(brains)):
    pf = pe.presence_of(pres_bits, b, n).float()
    W = torch.zeros(n, n, device=dev)
    t0 = time.time()
    for a in range(M_max):
        idx = pats[a, b]
        pred = W[idx].sum(0) / k ** 0.5
        target = torch.zeros(n, device=dev); target[idx] = 1.0
        W[idx] += (lr / k ** 0.5) * (target - pred).unsqueeze(0) * pf[idx]
        if a + 1 in grid:
            M = a + 1
            P, smp = pats[:M, b], sample_for(M)
            put("delta", M, pe.rank1(W, P, smp, k)[0])
            put("delta_shuf", M, pe.rank1(W[torch.randperm(n, device=dev, generator=g)], P, smp, k)[0])
            for bits in (8, 4, 2, 1):
                put(f"delta_q{bits}", M, pe.rank1(quantise(W, bits), P, smp, k)[0])
            N = pe.pattern_counts(P, n)
            put("willshaw", M, pe.rank1(pf * (N > 0).float(), P, smp, k)[0]); del N
    print(f"brain {brains[b]} {time.time()-t0:.0f}s", flush=True)

print(f"n={n} k={k} lr={lr} n/k={n/k:.1f}  rank-1 mean of {len(brains)} brains (1/M chance)")
print("M".rjust(8), *[a.rjust(11) for a in res["arms"]])
for M in grid:
    print(str(M).rjust(8), *[f"{sum(v[str(M)])/len(v[str(M)]):11.3f}" for v in res["arms"].values()])
json.dump(res, open(out_path, "w"), indent=1)
