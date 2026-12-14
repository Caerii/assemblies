"""Sequence-length limit, exploratory (numpy, materialized, seeds 42..44):
sequence_memorize(rounds_per_step=1, phase_b_ratio=1.0, reps=1) at beta =
theta, then ordered_recall from the first stimulus. For L in a ladder:
steps after the cue (consecutive matches >= 0.3), and the own-element overlap
at steps 1, L/4, L/2, 3L/4, L-1 when reached."""
import sys, math, copy, time
sys.path.insert(0, "C:/Github/assemblies")
from neural_assemblies.assembly_calculus.assembly import overlap
from neural_assemblies.assembly_calculus.ops import ordered_recall, sequence_memorize
from neural_assemblies.core.brain import Brain

def run(n, k, p, L, seed, inhibition, period=3):
    theta = math.sqrt((1 - p) * math.log(n) / (p * k))
    brain = Brain(p=p, seed=seed, engine="numpy_sparse", w_max=20.0,
                  sampled_recurrence_policy="acknowledged")
    brain.add_area("SEQ", n, k, round(theta, 4))
    brain.materialize_area("SEQ")
    names = [f"s{i}" for i in range(L)]
    for nm in names:
        brain.add_stimulus(nm, k)
    stored = list(sequence_memorize(brain, names, "SEQ", rounds_per_step=1, repetitions=1, phase_b_ratio=1.0))
    brain.set_lri("SEQ", refractory_period=period, inhibition_strength=inhibition)
    rec = list(ordered_recall(brain, "SEQ", names[0], max_steps=L + 4, known_assemblies=stored))
    steps = 0
    for i in range(1, min(len(rec), L)):
        if overlap(rec[i], stored[i]) >= 0.3: steps += 1
        else: break
    marks = [1, L // 4, L // 2, 3 * L // 4, L - 1]
    ovs = [round(overlap(rec[i], stored[i]), 2) if i < len(rec) else None for i in marks]
    return steps, ovs

cell = tuple(float(v) if i == 2 else int(v) for i, v in enumerate(sys.argv[1].split(":")))
for L in (8, 16, 32, 64, 128):
    for inh in (100.0, 0.0):
        t = time.time()
        res = [run(*cell, L, s, inh) for s in (42, 43, 44)]
        print(f"{cell} L={L} inhibition={inh:g}: steps {[r[0] for r in res]} of {L-1}; own overlap at 1,L/4,L/2,3L/4,L-1: {[r[1] for r in res][0]} ({time.time()-t:.0f}s)", flush=True)
