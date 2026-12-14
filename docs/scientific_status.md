# Scientific Status

This page is the claim-strength map for the repository.

The rule is simple: package docs may say what the package implements and tests.
Research docs may say what an experiment measured. Literature claims belong to
the papers that prove or argue them.

## Package Claims

These statements are supported by code and tests under `neural_assemblies/`.

| Area | What the package can defend |
|------|-----------------------------|
| Core operations | Projection, reciprocal projection, association, merge, pattern completion, and separation are implemented and exercised by package tests. |
| Sequences and inhibition | Sequence memorization, Long-Range Inhibition, and refracted dynamics are implemented and test-covered. `ordered_recall` exists in the API, but it advances zero steps and is suspended as a result; the refracted arc is the sequence mechanism that works ([reading map](../research/notes/README.md)). |
| Automata helpers | FSM and PFA utilities exist, now backed by typed transitions and validation. They support finite-state experiments; they are not a full Turing-machine proof. |
| Engines | CPU engines are package-tested. Optional GPU paths have parity or smoke tests where the environment supports them. |
| Language modules | NEMO and emergent-parser tests cover narrow behaviors such as word-category separation and word-order structure in controlled settings. Role binding is not a defended claim: on the test parser the role readout's gap does not move when core-to-role learning is set to zero (0.978 against 0.983, [TODO.md](../TODO.md)). |

Useful test files include `test_assembly_calculus.py`, `test_brain.py`,
`test_engine_parity.py`, `test_sequences.py`, `test_lri.py`, `test_fsm.py`,
`test_pfa.py`, `test_nemo_patterns_core.py`, and `test_emergent_parser.py`.

## Qualified Claims

These statements may be true in particular runs or environments, but they need
parameters, hardware, or result links.

- GPU speedups depend on hardware, CUDA stack, problem size, and engine path.
- `engine="auto"` is a heuristic based on `n_hint` and available backends.
- Biological plausibility means local learning, sparse competition, and
  assembly-style computation. It does not mean a full biological brain model.
- Language-learning results should name the exact task, corpus, curriculum, or
  synthetic setting being measured.

## Measured At Width

Each of these was registered before its data, run on at least twenty
brains per cell on the hashed GPU substrate, and adopted into
`neural_assemblies/theory.py`. Cite the register ID.

| Register ID | Claim | Key numbers | Where |
|-------------|-------|-------------|-------|
| `REFRACTION-ANTI-MERGING` | A recurrent k-WTA area refracted at half beta, read with its bias masked, is an associative memory; refraction prevents items from merging while they are written. | ~0.40 (n/k)² stored assemblies in regime; 25× the Hebbian control; strength 0.3 to 0.6 beta one plateau; convergence-gated writes +24 to 34% | [PREREG_refraction_memory.md](../research/notes/memory/PREREG_refraction_memory.md) |
| `SEQ-TEMPORAL-CARRY` | A transducer whose state is its previous arc, with predicted arc neurons winning, carries agreement across distractors it has not seen in that combination, by local rules. | +0.149 MRR over a bigram at two distractors (72% of the oracle gap), +0.106 at three (60%); fresh seeds replicate; order-10 sequences exact inside the clip window | [PREREG_temporal_memory.md](../research/notes/sequence/PREREG_temporal_memory.md) |
| `SEQ-EXACT-RECOVERY` | The refracted-arc transition machine is exact on the explicit substrate; its rare soft transitions are ties between a block's least-connected neuron and the best-connected outsider, and training just below the weight clip removes them. | 40 of 40 brains error-free over 2000 steps; 0 soft pairs in 84,000 across 500 organs at 20 presentations; arc strength fixed at beta | [PREREG_s5_cliff_anatomy.md](../research/notes/sequence/PREREG_s5_cliff_anatomy.md) |

A caveat applies to sequence results measured before the port: the numpy
engine's sampler produced a false horizon and every derailment in them.
Re-run such a claim materialized, or on the hashed substrate, before using
it ([DESIGN_sequence_port.md](../research/notes/sequence/DESIGN_sequence_port.md)).

The full register, rendered from `theory.py`, is [register.md](register.md).
The reading map for the notes is
[../research/notes/README.md](../research/notes/README.md).

## Research Claims

These belong in `research/` until they are narrowed and defended:

- robust CIFAR-scale category formation
- broad language-acquisition claims
- the N400, P600, and ERP triple-dissociation readings: the February 2026
  claim file carries a status note listing the controls they failed
  ([N400_GLOBAL_ENERGY.md](../research/claims/N400_GLOBAL_ENERGY.md))
- cross-linguistic role assignment: the read-out was repaired in July 2026,
  and the earlier result files have not been re-run
  ([claim_audit.md](claim_audit.md))
- embodied multimodal grounding
- world-model style action conditioning
- neuromorphic or large-scale accelerator claims

The research inventory lives in:

- [../research/claims/index.json](../research/claims/index.json)
- [../research/core_questions/index.json](../research/core_questions/index.json)
- [../research/experiments/](../research/experiments/)
- [../research/results/](../research/results/)

## Literature Claims

The assembly calculus, language-organ model, and sequence-computation results
come from papers. Cite those papers directly when making theoretical claims.

The full field bibliography and per-paper implementation status live in
[literature.md](literature.md) and
[../research/literature/index.json](../research/literature/index.json).

In particular, do not present this package as the proof of Turing completeness.
The package implements related sequence, inhibition, FSM, PFA, and simulation
utilities. The theoretical result belongs to the relevant sequence-computation
literature.

## Practical Rule

Before adding a strong sentence to the docs, ask what backs it:

- code behavior: link to tests or API docs
- measured result: link to experiment, result, or claim index entry
- theory: cite the paper
- future direction: mark it as research work
