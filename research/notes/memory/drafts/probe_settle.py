import sys
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_learning_rate as lr, memory_pattern_efficiency as pe
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(282, 287))
for beta in (0.0604, 0.1):
    mem = AssemblyMemory(seeds_for(seeds), 2000, 60, 0.5, beta=beta, w_max=20.0, norm_init=True,
                         rounds=8, strength=0.5, max_items=512, device="cuda")
    St = []
    for a in range(200):
        ss = [to_i32(_seeding.fnv1a_pair_seed(s, f"s{a}", "A")) for s in seeds]
        St.append(mem.store(ss, stim_size=60))
    St = torch.stack(St)
    cues = St[[0, 50, 100, 150, 199]][:, :, :30].permute(1, 0, 2)
    w = cues.reshape(-1, 30)
    B, S = cues.shape[:2]
    brains = torch.arange(B, dtype=torch.int32, device="cuda").repeat_interleave(S)
    hist = []
    for r in range(32):
        raw = torch.zeros(B * S, 2000, device="cuda")
        mem.fiber.contribute(raw, w, brains)
        sel, _ = mem.area.mod.topk_select(raw, 60)
        w = sel.long(); hist.append(torch.sort(w, 1).values)
    fixed = [(hist[r] == hist[r - 1]).all(1).float().mean().item() for r in range(1, 32)]
    cyc2 = [(hist[r] == hist[r - 2]).all(1).float().mean().item() for r in range(2, 32)]
    print(f"beta {beta}: fraction at a fixed point by round: r4 {fixed[2]:.2f} r8 {fixed[6]:.2f} r16 {fixed[14]:.2f} r31 {fixed[29]:.2f}; "
          f"in a 2-cycle: r8 {cyc2[5]:.2f} r16 {cyc2[13]:.2f} r31 {cyc2[28]:.2f}", flush=True)
