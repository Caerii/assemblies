import sys
sys.path.insert(0, "C:/Github/assemblies")
from research.experiments import memory_hierarchy as mh
seeds = list(range(900, 905))
for spec in mh.plan(mh.CELLS):
    for link in (0, 1, 2, 3):
        S, C, CS, chunks, orders, states = mh.build(spec, link, seeds, "cuda")
        res = [mh.recall_plan(S, C, CS, chunks, o, st, spec["k"]) for o, st in zip(orders, states)]
        m = lambda v: sum(v) / len(v)
        print(f"(S {spec['n_s']}, C {spec['n_c']}) link {link}: whole " + " ".join(f"{m(r[0]):.2f}" for r in res)
              + " | starts " + " ".join(f"{m(r[1]):.2f}" for r in res) + " | chain " + " ".join(f"{m(r[2]):.2f}" for r in res), flush=True)
