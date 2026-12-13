"""Do two V=1024 lexicon chunks overlap on two streams? Time 1 chunk alone,
then 2 concurrently (no memory pressure)."""
import sys, time
from dataclasses import replace
sys.path.insert(0, "C:/Github/assemblies")
import torch
from research.experiments import word_capacity as wc
from research.experiments import word_capacity_synapses_run as ws
from neural_assemblies import describe_hashed_aligner

proto = replace(ws.base_protocol(0.025), vocabulary_sizes=(16, 1024))
sem = describe_hashed_aligner(p=proto.connection_probability, beta=proto.plasticity,
                              rounds_word=proto.rounds_per_pair, norm_init=True, scaling=True,
                              w_max=None, stim_beta=0.0, stim_gain=None, store="present")
prof = sem.profiles["default"].to_dict() if hasattr(sem, "profiles") else None
seeds = list(range(200, 220))
for label, betas in (("one chunk", [0.1]), ("two chunks", [0.1, 0.2])):
    jobs = {(b, "A"): ("A", seeds, replace(proto, plasticity=b), prof) for b in betas}
    torch.cuda.synchronize(); t = time.perf_counter()
    wc.run_cells_concurrent(jobs)
    torch.cuda.synchronize()
    print(f"{label}: {time.perf_counter() - t:.1f} s", flush=True)
