"""Replay Amendment 4's p = 0.025 run on this checkout's code (the concurrent
lexicon runner) and compare to the committed record exactly."""
import json
import sys
import time

sys.path.insert(0, "C:/Github/assemblies")
from research.experiments import word_capacity_synapses_run as ws   # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "word-capacity-synapses-p0025-20261001"
PATH = f"C:/Github/assemblies/research/results/runs/aligner.word-capacity-synapses/{tag}/results.json"
recorded = json.load(open(PATH))
run = recorded["run"]
record = {k: run[k] for k in ("parameters", "seeds", "mode", "execution_semantics",
                              "protocol", "protocol_version", "engine")}
t0 = time.perf_counter()
observed = json.loads(json.dumps(ws.measure(record)))
dt = time.perf_counter() - t0
same = observed["sweep"] == recorded["observations"]["sweep"]
print(f"replayed {tag} in {dt:.1f} s; identical: {same}")
if not same:
    for beta, entry in observed["sweep"].items():
        if entry != recorded["observations"]["sweep"].get(beta):
            print("  DIFFERS at beta", beta)
