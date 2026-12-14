"""The calculus's own sequence operation on the numpy engine (exploratory):
sequence_memorize + ordered_recall, steps after the cue (the strict xfail's
measure), for the xfail's construction (8 rounds per element, phase B 0.5,
3 repetitions) against one stimulus-plus-recurrence round per element
(rounds_per_step=1, phase_b_ratio=1.0, 1 repetition), at the xfail's cell
and at an in-regime cell, across beta."""
import sys
sys.path.insert(0, "C:/Github/assemblies")
from neural_assemblies.assembly_calculus.assembly import overlap
from neural_assemblies.assembly_calculus.ops import ordered_recall, sequence_memorize
from neural_assemblies.core.brain import Brain
from research.experiments import memory_threshold_law as tl

LENGTH, W_MAX, MATCH, SEEDS = 8, 20.0, 0.3, (42, 43, 44)

def steps(stored, recalled):
    got = 0
    for i in range(1, min(len(recalled), len(stored))):
        if overlap(recalled[i], stored[i]) >= MATCH:
            got += 1
        else:
            break
    return got

def run(n, k, p, beta, seed, rounds, ratio, reps):
    brain = Brain(p=p, seed=seed, engine="numpy_sparse", w_max=W_MAX,
                  sampled_recurrence_policy="acknowledged")
    brain.add_area("SEQ", n, k, beta)
    brain.materialize_area("SEQ")
    names = [f"s{i}" for i in range(LENGTH)]
    for name in names:
        brain.add_stimulus(name, k)
    stored = sequence_memorize(brain, names, "SEQ", rounds_per_step=rounds,
                               repetitions=reps, phase_b_ratio=ratio)
    brain.set_lri("SEQ", refractory_period=3, inhibition_strength=100.0)
    recalled = ordered_recall(brain, "SEQ", names[0], max_steps=LENGTH + 4,
                              known_assemblies=list(stored))
    return steps(list(stored), list(recalled))

for n, k, p in ((4000, 50, 0.05), (2000, 60, 0.5)):
    theta = tl.theta(n, k, p)
    for f in (0.1 / theta, 0.5, 1.0, 2.0):
        beta = round(theta * f, 4)
        for label, rounds, ratio, reps in (("xfail 8r/0.5/x3", 8, 0.5, 3), ("one round/element", 1, 1.0, 1)):
            got = [run(n, k, p, beta, s, rounds, ratio, reps) for s in SEEDS]
            print(f"({n},{k},{p}) kp={k*p:g} beta={beta} ({f:.2f} theta) {label}: steps after cue {got} of {LENGTH-1}", flush=True)
