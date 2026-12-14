"""Backward and bidirectional recall (exploratory, 5 brains, seeds 900..904,
(4000, 60, 0.5), beta = theta, s = 0.5 beta, tau = 33, one chosen sequence of
L = 200 per brain). Writes: forward only (the round write), or symmetric
(the forward write plus every element's reverse transition x_e -> x_e-1,
written after the sequence). Replays from half of the first state (forward)
and of the last (backward), each MASKED (frozen, no bias) or ADAPTING (the
bias on and charging during replay, from zero: inhibition of return).
Reports the replay fraction in the intended direction."""
import sys, math
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import memory_threshold_law as tl
from research.experiments.seq_capacity_scaling import seeds_for, to_i32
from neural_assemblies.core.numpy_engine import _seeding
from neural_assemblies.core.torch_engine._memory import AssemblyMemory
seeds = list(range(900, 905)); B = len(seeds)
n, k, p, L = 4000, 60, 0.5, 200

def ov(a, b):
    return (a.unsqueeze(2) == b.unsqueeze(1)).any(2).float().mean(1)

def replay(mem, states, order, adapting):
    area = mem.area
    x = states[order[0]][:, :k // 2]
    alive = torch.ones(B, dtype=torch.bool, device="cuda"); h = torch.zeros(B, device="cuda")
    if adapting:
        bias0, ever0 = area.bias.clone(), area.ever.clone()
        area.bias.zero_(); area.winners = x.clone()
        dec, area.bias_decay = area.bias_decay, None
    for idx in order[1:]:
        if adapting:
            rec = []
            area.project(1, [mem.fiber], observe=False, record=rec, manage_episodes=False, defer_overflow=True)
            x = rec[0]
        else:
            x = mem.recall(x, rounds=1)
        alive &= ov(x, states[idx]) >= 0.3; h += alive.float()
    if adapting:
        area.bias.copy_(bias0); area.ever.copy_(ever0); area.bias_decay = dec
    return (h / (len(order) - 1)).mean().item()

for write in ("forward", "symmetric"):
    mem = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0, norm_init=True,
                         rounds=1, strength=0.5, max_items=4, device="cuda", bias_decay=math.exp(-1 / 33))
    el = [[to_i32(_seeding.fnv1a_pair_seed(sd, f"q0e{e}", "A")) for sd in seeds] for e in range(L)]
    states, _ = mem.store_sequence(el)
    if write == "symmetric":
        for e in range(1, L):
            mem.fiber.observe(states[e], states[e - 1])
    fwd, bwd = list(range(L)), list(range(L - 1, -1, -1))
    out = {f"{d} {m}": replay(mem, states, order, m == "adapting")
           for d, order in (("forward", fwd), ("backward", bwd)) for m in ("masked", "adapting")}
    print(f"{write} write: " + " | ".join(f"{key} {v:.2f}" for key, v in out.items()), flush=True)

# a partner area R on the SAME connectome (same seeds) that holds only the
# reverse transitions x_e -> x_e-1, learned from a trace of the previous state
F = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0, norm_init=True,
                   rounds=1, strength=0.5, max_items=4, device="cuda", bias_decay=math.exp(-1 / 33))
el = [[to_i32(_seeding.fnv1a_pair_seed(sd, f"q0e{e}", "A")) for sd in seeds] for e in range(L)]
states, _ = F.store_sequence(el)
R = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0, norm_init=True,
                   rounds=1, strength=0.5, max_items=4, device="cuda")
for e in range(1, L):
    R.fiber.observe(states[e], states[e - 1])
fwd, bwd = list(range(L)), list(range(L - 1, -1, -1))
print(f"two areas: F forward masked {replay(F, states, fwd, False):.2f} | R backward masked {replay(R, states, bwd, False):.2f} | "
      f"F backward masked {replay(F, states, bwd, False):.2f} | R forward masked {replay(R, states, fwd, False):.2f}", flush=True)

# (1) the partner area, initialised by one unwritten round before its links
from neural_assemblies.core.torch_engine._hashed import StimulusFiber
R2 = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0, norm_init=True,
                    rounds=1, strength=0.5, max_items=4, device="cuda")
stim = StimulusFiber(el[0], k, n, p, beta=R2.beta, w_max=R2.w_max, norm_init=True, max_rounds=1, device="cuda")
R2.area.inhibit(); R2.area.project(1, [R2.fiber, stim], observe=False, defer_overflow=True)
for e in range(1, L):
    R2.fiber.observe(states[e], states[e - 1])
print(f"two areas (initialised): R backward masked {replay(R2, states, bwd, False):.2f}", flush=True)

# (2)-(3) long-range inhibition during recall only
def lri_replay(mem, order, period, strength=100.0):
    mem.area.set_lri(period, strength)
    out = replay(mem, states, order, False)
    mem.area.set_lri(0, 0.0)
    return out
S = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0, norm_init=True,
                   rounds=1, strength=0.5, max_items=4, device="cuda", bias_decay=math.exp(-1 / 33))
s_states, _ = S.store_sequence(el)
assert torch.equal(s_states, states)
for e in range(1, L):
    S.fiber.observe(states[e], states[e - 1])
for period in (2, 3, 8):
    print(f"LRI period {period}: symmetric forward {lri_replay(S, fwd, period):.2f} backward {lri_replay(S, bwd, period):.2f} | "
          f"forward-only F forward {lri_replay(F, fwd, period):.2f} backward {lri_replay(F, bwd, period):.2f}", flush=True)
