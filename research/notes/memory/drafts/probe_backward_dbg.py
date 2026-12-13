import sys, math
sys.path.insert(0, "C:/Github/assemblies")
import torch
exec(open("research/notes/memory/drafts/probe_backward.py").read().split("for write in")[0])
F = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0, norm_init=True,
                   rounds=1, strength=0.5, max_items=4, device="cuda", bias_decay=math.exp(-1 / 33))
el = [[to_i32(_seeding.fnv1a_pair_seed(sd, f"q0e{e}", "A")) for sd in seeds] for e in range(L)]
states, _ = F.store_sequence(el)
C0 = F.fiber.C.clone()
for e in range(1, L):
    F.fiber.observe(states[e], states[e - 1])
print("counts added by reverse observe:", int((F.fiber.C.int() - C0.int()).sum()))
b = 0
x = torch.zeros(n, device="cuda").index_fill_(0, states[10][b], 1.0)
y = torch.zeros(n, device="cuda").index_fill_(0, states[9][b], 1.0)
z = torch.zeros(n, device="cuda").index_fill_(0, states[11][b], 1.0)
C = F.fiber.C[b].float()
print("C shape", tuple(C.shape), "C[x10 rows -> x11 cols] sum", float(x @ C @ z), "C[x10 -> x9]", float(x @ C @ y),
      "C[x11 -> x10]", float(z @ C @ x), "C[x9 -> x10]", float(y @ C @ x))
for e in (10, 50, 150):
    f1 = ov(F.recall(states[e][:, :k // 2], rounds=1), states[e + 1]).mean().item()
    b1 = ov(F.recall(states[e][:, :k // 2], rounds=1), states[e - 1]).mean().item()
    print(f"one step from x_{e}: -> x_{e+1} {f1:.2f}, -> x_{e-1} {b1:.2f}")
R = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0, norm_init=True,
                   rounds=1, strength=0.5, max_items=4, device="cuda")
for e in range(1, L):
    R.fiber.observe(states[e], states[e - 1])
print("R counts total", int(R.fiber.C.int().sum()), "F pres equal R pres:", bool(torch.equal(F.fiber.pres, R.fiber.pres)) if hasattr(F.fiber, "pres") else "n/a")
CR = R.fiber.C[0].float()
print("R C[x10 -> x9]", float(x @ CR @ y), "R C[x10 -> x11]", float(x @ CR @ z))
for e in (10, 50, 150):
    b1 = ov(R.recall(states[e][:, :k // 2], rounds=1), states[e - 1]).mean().item()
    print(f"R one step from x_{e}: -> x_{e-1} {b1:.2f}")
print("F weight table", getattr(F.fiber, "table", None) is not None, "R norm attrs:", [a for a in vars(R.fiber) if "norm" in a.lower() or "scale" in a.lower()])
def chain(mem, order):
    x = states[order[0]][:, :k // 2]; alive = torch.ones(B, dtype=torch.bool, device="cuda"); h = torch.zeros(B, device="cuda")
    for idx in order[1:]:
        x = mem.recall(x, rounds=1); alive &= ov(x, states[idx]) >= 0.3; h += alive.float()
    return (h / (len(order) - 1)).mean().item()
bwd = list(range(L - 1, -1, -1))
for reps in (2, 3):
    R2 = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0, norm_init=True,
                        rounds=1, strength=0.5, max_items=4, device="cuda")
    for _ in range(reps):
        for e in range(1, L):
            R2.fiber.observe(states[e], states[e - 1])
    one = sum(ov(R2.recall(states[e][:, :k // 2], rounds=1), states[e - 1]).mean().item() for e in (10, 50, 150)) / 3
    print(f"R with {reps} counts per reverse pair: one-step back {one:.2f}, chained backward replay {chain(R2, bwd):.2f}", flush=True)
fwd = list(range(L))
def chain_lri(mem, order, period):
    mem.area.set_lri(period, 100.0)
    out = chain(mem, order)
    mem.area.set_lri(0, 0.0)
    return out
for extra_fwd, rev in ((1, 2), (2, 3)):
    S = AssemblyMemory(seeds_for(seeds), n, k, p, beta=round(tl.theta(n, k, p), 5), w_max=20.0, norm_init=True,
                       rounds=1, strength=0.5, max_items=4, device="cuda", bias_decay=math.exp(-1 / 33))
    st, _ = S.store_sequence(el)
    for _ in range(extra_fwd):
        for e in range(1, L):
            S.fiber.observe(states[e - 1], states[e])
    for _ in range(rev):
        for e in range(1, L):
            S.fiber.observe(states[e], states[e - 1])
    row = [f"no LRI fwd {chain(S, fwd):.2f} bwd {chain(S, bwd):.2f}"]
    for period in (2, 4):
        row.append(f"LRI {period}: fwd {chain_lri(S, fwd, period):.2f} bwd {chain_lri(S, bwd, period):.2f}")
    print(f"one area, forward +{extra_fwd} / reverse {rev} counts: " + " | ".join(row), flush=True)
def chain_lri_cue(mem, order, period):
    mem.area.set_lri(period, 100.0)
    mem.area._push_lri(states[order[0]])          # the cue counts as having fired
    out = chain(mem, order)
    mem.area.set_lri(0, 0.0)
    return out
row = []
for period in (2, 4):
    row.append(f"LRI {period} (cue recorded): fwd {chain_lri_cue(S, fwd, period):.2f} bwd {chain_lri_cue(S, bwd, period):.2f}")
print("one area, forward +2 / reverse 3: " + " | ".join(row), flush=True)
mid = list(range(100, -1, -1)); midf = list(range(100, L))
print(f"from the MIDDLE (x_100), LRI 4 cue recorded: backward to x_0 {chain_lri_cue(S, mid, 4):.2f} | forward to the end {chain_lri_cue(S, midf, 4):.2f}", flush=True)
def chain_dir(mem, order, period, came_from):
    mem.area.set_lri(period, 100.0)
    mem.area._push_lri(states[came_from])     # where it "came from": vetoed
    mem.area._push_lri(states[order[0]])      # the cue
    out = chain(mem, order)
    mem.area.set_lri(0, 0.0)
    return out
print(f"from the MIDDLE, LRI 4, primed with the neighbour it came from: backward (came from x_101) {chain_dir(S, mid, 4, 101):.2f} | "
      f"forward (came from x_99) {chain_dir(S, midf, 4, 99):.2f}", flush=True)
