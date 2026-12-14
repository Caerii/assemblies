"""PROBE (brains 900-902 only; not evidence): does the registered grid bracket every arm's ceiling at the
registered cells? Runs the study's own `measure_cell` on the probe brains.

    python probe_grid_check.py N K OUT.json
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))))
from research.experiments import memory_baselines as mb

n, k = int(sys.argv[1]), int(sys.argv[2])
spec = mb.plan([(n, k, 0.5)])[0]
arms = mb.measure_cell(spec, [900, 901, 902], "cuda")
levels, c = arms.pop("_levels"), arms.pop("_c")
json.dump({"spec": spec, "levels": levels, "c": c, "arms": arms}, open(sys.argv[3], "w"), indent=1)
formula = 0.6931 * (n / k) ** 2
print(f"({n}, {k}) formula {formula:.0f}  grid {spec['grid']}  c={c} levels {levels}")
print("arm".ljust(15), "ceilings (3 brains)".ljust(26), "censored", " curve at grid (mean)")
for a, v in arms.items():
    curve = " ".join(f"{sum(x)/3:.2f}" for x in v["curve"].values())
    print(a.ljust(15), " ".join(f"{m:7.0f}" for m in v["mstar"]).ljust(26), [f or "-" for f in v["censored"]], curve)
