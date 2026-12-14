"""Real peak device bytes of one 20-brain chunk at V = 16 .. 1024 (cell A and C),
against word_capacity._bytes_per_brain's estimate."""
import sys
from dataclasses import replace
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import word_capacity as wc
from research.experiments import word_capacity_synapses_run as ws
from neural_assemblies import describe_hashed_aligner

base = ws.base_protocol(0.1)
sem = describe_hashed_aligner(p=base.connection_probability, beta=base.plasticity,
                              rounds_word=base.rounds_per_pair, norm_init=True, scaling=True,
                              w_max=None, stim_beta=0.0, stim_gain=None, store="present")
prof = None
seeds = list(range(200, 220))
for name in ("A", "C"):
    n = base.cell(name).n
    for V in (256, 1024):
        proto = replace(base, vocabulary_sizes=(16, V))
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        wc._run_chunk(name, [(V, s) for s in seeds], proto.feature_area, proto, prof)
        peak = torch.cuda.max_memory_allocated() - start
        est = 20 * wc._bytes_per_brain(V, n, proto.feature_area[0], protocol=proto)
        print(f"{name} n={n} V={V}: peak {peak / 2**30:.2f} GiB, estimate {est / 2**30:.2f} GiB, "
              f"ratio {peak / est:.2f}", flush=True)
