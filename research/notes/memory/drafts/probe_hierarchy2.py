"""Stress: how many chunks and plans before the hierarchy breaks? (5 brains)"""
import sys
sys.path.insert(0, "C:/Github/assemblies")
from research.experiments import memory_hierarchy as mh
seeds = list(range(900, 905))
spec = mh.plan(mh.CELLS)[0]          # S 4000, C 2000
for chunks, nplans, plen in ((32, 32, 8), (64, 96, 8), (128, 256, 8), (128, 512, 8)):
    mh.CHUNKS, mh.PLANS, mh.PLAN_LEN = chunks, nplans, plen
    for link in (1, 2):
        S, C, CS, ch, orders, states = mh.build(spec, link, seeds, "cuda")
        idx = list(range(0, nplans, max(1, nplans // 16)))
        res = [mh.recall_plan(S, C, CS, ch, orders[i], states[i], spec["k"]) for i in idx]
        m = lambda v: sum(v) / len(v)
        whole = m([m(r[0]) for r in res]); starts = m([m(r[1]) for r in res]); chain = m([m(r[2]) for r in res])
        print(f"chunks {chunks} x {spec['chunk_len']}, plans {nplans} x {plen}, link {link}: whole {whole:.2f} starts {starts:.2f} chain {chain:.2f}", flush=True)
