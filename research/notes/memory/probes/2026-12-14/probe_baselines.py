"""PROBE (brains 900-902 only; not evidence): three write rules on ONE presence graph, one readout.

Question: on the same circuit (presence matrix, half cue, 8 frozen k-WTA rounds, rank-1 crossing 0.5)
and iid random k-subsets, where does each write rule's ceiling sit?

  willshaw        binary clipped OR on present synapses: W_ij = present_ij * [N_ij > 0]
  willshaw_norm   the same, divided by the post neuron's in-degree (the substrate's norm_init)
  chain           Amendment 9's `random` write: c counts per internal pair through the potentiation
                  table, clip, presence, in-degree division (what the refracted memory's synapses hold)
  delta_<lr>      the delta rule of DeltaNet (Yang et al. 2024, S_t = S_{t-1}(I - b k k^T) + b v k^T) with
                  the key k = x/sqrt(k) and value v = x, one online pass, update masked to present synapses

    python probe_baselines.py N K LR[,LR..] OUT.json
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))))
import torch
from research.experiments import memory_pattern_efficiency as pe
from research.experiments.memory_lib.seeding import seeds_for
from research.experiments.memory_lib.readout import sample_for
from neural_assemblies.core.torch_engine._memory import AssemblyMemory

n, k = int(sys.argv[1]), int(sys.argv[2])
lrs = [float(x) for x in sys.argv[3].split(",")]
out_path = sys.argv[4]
brains = [900, 901, 902]
dev = "cuda"

mem = AssemblyMemory(seeds_for(brains), n, k, pe.P, beta=pe.BETA, w_max=pe.W_MAX, norm_init=True,
                     synaptic_scaling=False, rounds=pe.T, strength=pe.STRENGTH, gate=False,
                     max_items=1, device=dev, organ_semantics=None)
fiber = mem.fiber
tab = pe.chain(dev)
from neural_assemblies.core.numpy_engine import _seeding
from research.experiments.memory_lib.seeding import to_i32
ss = [to_i32(_seeding.fnv1a_pair_seed(s, "s0", "A")) for s in brains]
first = mem.store(ss, stim_size=k).clone()
c = pe.first_item_count(fiber.C, fiber.pres, first, n)
pres_bits, invdj = fiber.pres.clone(), fiber.invdj.clone()
del mem, fiber

ratio = n / k
grid = sorted({int(round(ratio * ratio * f)) for f in (0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0)})
M_max = grid[-1]
pats = pe.ideal_patterns(n, k, M_max, len(brains), False, 12345, dev)      # [M, B, k]

res = {"n": n, "k": k, "c": c, "grid": grid, "arms": {}}
def put(arm, b, M, hit):
    res["arms"].setdefault(arm, {}).setdefault(str(M), []).append(hit)

for b in range(len(brains)):
    present = pe.presence_of(pres_bits, b, n)
    pf = present.float()
    t0 = time.time()
    # delta-rule arms: one online pass, checkpoints along the way
    Ws = {lr: torch.zeros(n, n, device=dev) for lr in lrs}
    for a in range(M_max):
        idx = pats[a, b]
        for lr, W in Ws.items():
            pred = W[idx].sum(0) / k ** 0.5                       # W^T k_hat
            target = torch.zeros(n, device=dev); target[idx] = 1.0
            err = target - pred
            W[idx] += (lr / k ** 0.5) * err.unsqueeze(0) * pf[idx]
        if a + 1 in grid:
            M = a + 1
            P = pats[:M, b]
            for lr, W in Ws.items():
                put(f"delta_{lr}", b, M, pe.rank1(W, P, sample_for(M), k)[0])
            N = pe.pattern_counts(P, n)
            Wb = pf * (N > 0).float()
            put("willshaw", b, M, pe.rank1(Wb, P, sample_for(M), k)[0])
            put("willshaw_norm", b, M, pe.rank1(Wb * invdj[b].view(1, -1), P, sample_for(M), k)[0])
            Wc = pe.weights((N * c).clamp_(max=tab.numel() - 1), present, invdj[b], tab)
            put("chain", b, M, pe.rank1(Wc, P, sample_for(M), k)[0])
            del N, Wb, Wc
    print(f"brain {brains[b]} done in {time.time()-t0:.0f}s", flush=True)
    del Ws, present, pf

print(f"n={n} k={k} n/k={ratio:.1f} c={c}   rank-1 (mean of {len(brains)} brains)")
print("M".rjust(7), *[a.rjust(14) for a in res["arms"]])
for M in grid:
    print(str(M).rjust(7), *[f"{sum(v[str(M)])/len(v[str(M)]):14.3f}" for v in res["arms"].values()])
json.dump(res, open(out_path, "w"), indent=1)
