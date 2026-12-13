"""Replay Amendment 17's whole measurement on this checkout's code and
compare the observations to the committed record, exactly.

    python replay_a17.py [CELLS...]   (default: all ten; a cell is n/k/p)
"""
import json
import sys
import time

sys.path.insert(0, "C:/Github/assemblies")
import torch                                                         # noqa: E402
from research.experiments import memory_threshold_law as tl          # noqa: E402

PATH = ("C:/Github/assemblies/research/results/runs/memory.threshold-law/"
        "threshold-law-20261001/results.json")
recorded = json.load(open(PATH))
run = recorded["run"]
want = sys.argv[1:]
params = dict(run["parameters"])
if want:
    params["cells"] = [c for c in params["cells"]
                       if f"{c['n']}/{c['k']}/{c['p']:g}" in want]
record = {"parameters": params, "seeds": run["seeds"], "mode": run["mode"],
          "execution_semantics": run["execution_semantics"]}
torch.cuda.synchronize()
t0 = time.perf_counter()
observed = tl.experiment(record)
torch.cuda.synchronize()
dt = time.perf_counter() - t0
# the record went through JSON: compare through JSON too
observed = json.loads(json.dumps(observed))
cells = observed["cells"]
same = {key: cells[key] == recorded["observations"]["cells"][key] for key in cells}
print(f"replayed {len(cells)} cells in {dt:.1f} s; identical: {all(same.values())}")
for key, ok in same.items():
    if not ok:
        print("  DIFFERS:", key)
