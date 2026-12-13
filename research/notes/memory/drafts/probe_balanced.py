import sys
sys.path.insert(0, "C:/Github/assemblies")
from research.experiments import memory_bidirectional as mb
seeds = list(range(900, 905))
for spec in mb.plan(mb.CELLS, design="balanced"):
    for f, r in spec["arms"]:
        reads = mb.run_case(spec, r, seeds, "cuda", forward=f)
        print(f"({spec['n']}, {spec['k']}) +{f}/{r}: " + ", ".join(f"{k} {sum(v)/len(v):.2f}" for k, v in reads.items()), flush=True)
