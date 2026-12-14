"""Scopes a Brain can be read or run in: frozen (no learning), probe (state restored after),
read_only (seeded, nothing written), temporary_plasticity.

A mixin of Brain (brain.py), which owns the state these methods read."""

import contextlib
import os
from copy import deepcopy
from numbers import Integral

import numpy as np

from ._brain_state import BrainState


class BrainScopes(BrainState):
    """Context managers that bound what a block may change (mixed into Brain)."""

    @contextlib.contextmanager
    def frozen(self):
        """Temporarily disable plasticity, restoring the prior state on exit.

        Reading a stored assembly, probing, or measuring must not TRAIN the
        thing being measured -- doing so silently made ``score_corpus`` learn
        its own eval corpus and ``pattern_complete`` strengthen the assembly it
        was reporting on. The save/set/restore for this was hand-rolled ~60
        times across the codebase, and a single missing ``finally`` leaves
        plasticity off for the rest of the session, corrupting all later
        training. Prefer::

            with brain.frozen():
                ...read-only projections...

        The ``finally`` here guarantees restoration even if the body raises.
        """
        saved = self.disable_plasticity
        self.disable_plasticity = True
        try:
            yield self
        finally:
            self.disable_plasticity = saved

    @contextlib.contextmanager
    def probe(self):
        """The context a READ should run in. Prefer this over ``frozen()``.

        There are two read contexts and the difference is not cosmetic.
        ``frozen()`` stops weights changing; it does NOT stop the area growing,
        and growth is the channel by which a measurement changes the measured.
        A single ERP probe was measured adding 750 synapses to a self fiber,
        every one of value 1.0 -- materialization arriving while plasticity was
        off. Running the fast suite with ``NEURAL_ASSEMBLIES_STRICT_PROBES=1``
        raised 214 times across the ERP path, the parser, next_token,
        checkpoint/fork and TACL, so this is not a corner case.

        WHY THIS IS A SWITCH AND NOT A SUBSTITUTION. Suppressing recruitment
        changes what a probe can select from, so the numbers MOVE -- on one
        protocol stored/probe overlap went 0.038 -> 0.180, because an area that
        cannot recruit must answer from the neurons it already has. That is the
        semantics a readout wants, but adopting it is a RE-MEASUREMENT, not a
        rename, and each call site needs its before/after recorded.

        MEASURED, then adopted. On the ERP calibration contrast over 10 seeds
        (research/experiments/task100_erp_probe_isolation.py), paired on the
        same trained parser, RE-RUN once training became reproducible (#80) and
        `fork` stopped cloning a mutated parser (#103)::

            p600 AUC         0.972 +/- 0.063  ->  0.917 +/- 0.057
            p600 median gap  0.002 +/- 0.001  ->  0.003 +/- 0.000   CHANGED
            p600 Cohen's d   1.910 +/- 0.534  ->  1.876 +/- 0.446   no change

        Isolation costs nothing and slightly WIDENS the raw separation. An
        earlier reading of this table reported a "~15% P600 attenuation"
        (d 2.192 -> 1.853, delta -0.338 +/- 0.327); that is RETRACTED -- on a
        deterministic substrate the same delta is -0.034 +/- 0.581. It was
        parser variation, not probe contamination.

        WHAT THE DIFFERENCE ACTUALLY IS. A three-arm run
        (research/experiments/erp_growth_neutrality.py) splits this context's
        two interventions apart: suppressing RECRUITMENT accounts for all of
        it, and restoring winners for none -- the no-recruit and read_only arms
        are bit-identical on every metric and all 10 seeds. So the winner
        snapshot is host hygiene with no effect on the measurement, and the
        numbers above are a recruitment effect. Whether that effect is a defect
        is a separate question (the AC has no growth at all; see
        research/experiments/erp_full_substrate.py).

        Isolation is also ~3x faster on that suite, because a probe that does
        not grow the brain has less to do.

        ``NEURAL_ASSEMBLIES_ISOLATED_PROBES=0`` restores the old ``frozen()``
        behaviour for A/B work. The flag is read per call, not cached at import,
        so a comparison can flip it inside one process and get PAIRED trials.

        NOT FOR PROTOCOL, and this is the load-bearing distinction. Blocks that
        ADVANCE a parse or build structure while plasticity happens to be off
        are not reads. ``binding.materialize_fiber`` is the clearest case: it
        exists to ALLOCATE COLUMNS, which happens as a side effect of the target
        recruiting, so under isolation it would become a silent no-op that still
        returns True.
        """
        legacy = os.environ.get(
            "NEURAL_ASSEMBLIES_ISOLATED_PROBES", "1").strip() in ("0", "false")
        with (self.frozen() if legacy else self.read_only()):
            yield self

    @contextlib.contextmanager
    def read_only(self, *, seed: int | None = None):
        """Specification: docs/reviews/whole-codebase/SEMANTIC_CARDS.md#contract-read-only

        Probe without retaining activity, recruitment, learning, or RNG draws.
        Optional seed contract: neural_assemblies/ir/VERIFICATION.md#contract-seeded-observation
        A supplied seed temporarily installs one child stream per distinct backend
        generator. Original generator objects and states are restored on exit.

        Winners move inside the block. On exit, including exceptions, each
        area restores its declared activity state (including firing counts,
        refractory history and saved winners). Latest drive measurements remain
        available. Plasticity is disabled separately by ``frozen()``.

        Sampled areas must already have at least k materialized neurons: probing
        an empty population raises before projection. Initialize/train it first,
        or materialize its connectome. A sampled probe selects only from its
        recruited population; that is not full-connectome selection.
        """
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0):
            raise ValueError('observation seed must be a nonnegative integer or None')
        engines = self._all_engines()
        snapshots = [area.snapshot_activity() for area in self.areas.values()]
        for engine in engines:
            snapshots.extend(engine.snapshot_activity())
        distinct_rngs = {id(engine._rng): engine._rng for engine in engines if hasattr(engine, '_rng')}
        generators = [(rng, deepcopy(rng.bit_generator.state)) for rng in distinct_rngs.values()]
        streams = np.random.SeedSequence(int(seed)).spawn(len(generators)) if seed is not None else []
        flags = [(engine, engine._no_recruitment) for engine in engines
                 if hasattr(engine, "_no_recruitment")]
        try:
            for engine, _ in flags:
                engine._no_recruitment = True
            if seed is not None:
                for (rng, _), stream in zip(generators, streams, strict=True):
                    rng.bit_generator.state = type(rng.bit_generator)(stream).state
            with self.frozen():
                yield self
        finally:
            for snapshot in snapshots:
                snapshot.restore()
            for rng, state in generators:
                rng.bit_generator.state = state
            for engine, flag in flags:
                engine._no_recruitment = flag

    @contextlib.contextmanager
    def temporary_plasticity(self, from_area: str, to_area: str,
                             new_beta: float):
        """Temporarily change one directed fiber rate and always restore it.

        Specification: neural_assemblies/ir/VERIFICATION.md#contract-plasticity-rate
        """
        original = self.plasticity_rate(from_area, to_area)
        self.update_plasticity(from_area, to_area, new_beta)
        try:
            yield
        finally:
            self.update_plasticity(from_area, to_area, original)
