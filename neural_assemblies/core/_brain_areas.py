"""An area's state and controls: what it holds (population counts, the pre-k-WTA observation),
fixing its assembly, refraction (LRI, refracted bias, masked readout), its competition policy
and input noise, clearing or resetting it, materializing it, normalizing its weights.

A mixin of Brain (brain.py), which owns the state these methods read."""

from typing import List, Optional

import numpy as np

from .registration import validate_input_noise
from ._homeostasis import (
    check_area_homeostasis,
    validate_lri_parameters,
    validate_refraction_strength,
)
from .activity import PopulationCounts, PreKwtaObservation
from ._brain_state import BrainState


class BrainAreas(BrainState):
    """Per-area state and controls (mixed into Brain)."""

    def population_counts(self, area_name: str) -> PopulationCounts:
        """Return active, lifetime and materialized sizes without `.w`.

        Specification: neural_assemblies/ir/VERIFICATION.md#contract-population-counts
        """
        try:
            area = self.areas[area_name]
        except KeyError:
            raise KeyError(f"unknown area {area_name!r}") from None
        owner = self._engine_for(area)
        materialized = owner.materialized_count(area_name)
        return PopulationCounts(
            active=area.active_count,
            ever_fired=int(owner.get_num_ever_fired(area_name)),
            materialized=(None if materialized is None else int(materialized)),
        )

    def pre_kwta_observation(
        self, area_name: str
    ) -> PreKwtaObservation | None:
        """Return the last pre-selection total and its actual candidate count.

        Specification: neural_assemblies/ir/VERIFICATION.md#contract-pre-kwta-observation
        """
        if area_name not in self.areas:
            raise KeyError(f"unknown area {area_name!r}")
        has_total = area_name in self.last_pre_kwta_totals
        has_count = area_name in self.last_pre_kwta_counts
        if not has_total and not has_count:
            return None
        if has_total != has_count:
            raise RuntimeError(
                f"incomplete pre-k-WTA observation for {area_name!r}: "
                f"total={has_total}, candidate_count={has_count}"
            )
        return PreKwtaObservation(
            total=self.last_pre_kwta_totals[area_name],
            candidate_count=self.last_pre_kwta_counts[area_name],
        )

    def clear_refractory(self, area_name: str) -> None:
        """Clear LRI refractory history for an area.

        Resets the refractory buffer so the next projection applies no
        suppression penalty.  Call between memorization and recall phases,
        or between independent trials.
        """
        self._engine_for(self.areas[area_name]).clear_refractory(area_name)

    def reset_area_connections(self, area_name: str) -> None:
        """Forget learned area-to-area weights through the owning engine.

        Specification: neural_assemblies/ir/VERIFICATION.md#contract-reset-area-connections

        Areas may be owned by different engines in one Brain: explicit areas
        use the dense owner while sparse areas use the primary owner. A caller
        must not reach through ``_engine`` and accidentally reset the wrong
        storage object.
        """
        try:
            area = self.areas[area_name]
        except KeyError:
            raise KeyError(f"unknown area {area_name!r}") from None
        self._engine_for(area).reset_area_connections(area_name)

    def reset_area_population_cursor(
        self, area_name: str, *, preserve_mapping: bool = False,
        reset_count: bool = True,
    ) -> None:
        """Reset backend population cursor state through the area's owner.

        Specification: docs/reviews/whole-codebase/SEMANTIC_CARDS.md#contract-context-bridge-reset

        ``preserve_mapping=True`` retains stable neuron identities. Set
        ``reset_count=False`` when clearing activity while retaining the
        current materialized population (for example, a bridge observation).
        The default also clears the compact-to-neuron mapping and pool cursor,
        which deliberately invalidates old Assembly snapshots.
        """
        try:
            area = self.areas[area_name]
        except KeyError:
            raise KeyError(f"unknown area {area_name!r}") from None
        if type(preserve_mapping) is not bool or type(reset_count) is not bool:
            raise TypeError("preserve_mapping and reset_count must be boolean")
        if not preserve_mapping and not reset_count:
            raise ValueError(
                "reset_count=False requires preserve_mapping=True; clearing "
                "identity mappings while retaining the population is inconsistent"
            )
        owner = self._engine_for(area)
        if reset_count:
            area.w = 0
        if not preserve_mapping:
            area.compact_to_neuron_id = []
            if area.neuron_id_pool is not None:
                area.neuron_id_pool_ptr = 0
        state = getattr(owner, "_areas", {}).get(area_name)
        if state is None:
            return
        if reset_count:
            state.w = 0
        else:
            # Backend-owned areas can recruit through the engine without
            # updating the facade descriptor.  A topology-preserving reset
            # must still expose the actual population through the public API.
            area.w = int(state.w)
        if not preserve_mapping:
            state.compact_to_neuron_id = []
            if getattr(state, "neuron_id_pool", None) is not None:
                state.neuron_id_pool_ptr = 0

    def is_fixed(self, area_name: str) -> bool:
        """Return the executing owner's fixed-assembly state."""
        try:
            area = self.areas[area_name]
        except KeyError:
            raise KeyError(f"unknown area {area_name!r}") from None
        return bool(self._engine_for(area).is_fixed(area_name))

    def fix_assembly(self, area_name: str) -> None:
        """Fix an area's assembly in both its descriptor and owning engine."""
        try:
            area = self.areas[area_name]
        except KeyError:
            raise KeyError(f"unknown area {area_name!r}") from None
        area.fix_assembly()
        self._engine_for(area).fix_assembly(area_name)

    def unfix_assembly(self, area_name: str) -> None:
        """Release an area's fixed assembly through its owning engine."""
        try:
            area = self.areas[area_name]
        except KeyError:
            raise KeyError(f"unknown area {area_name!r}") from None
        area.unfix_assembly()
        self._engine_for(area).unfix_assembly(area_name)

    def set_lri(self, area_name: str, refractory_period: int,
                inhibition_strength: float) -> None:
        """Update LRI parameters for an area at runtime.

        Enables or disables Long-Range Inhibition after area creation.
        Typical workflow: add area without LRI, memorize sequences,
        then enable LRI for recall.
        """
        refractory_period, inhibition_strength = validate_lri_parameters(
            refractory_period, inhibition_strength)
        area = self.areas[area_name]
        self._engine_for(area).set_lri(area_name, refractory_period, inhibition_strength)
        area.refractory_period = refractory_period
        area.inhibition_strength = inhibition_strength

    def set_refracted(self, area_name: str, enabled: bool,
                      strength: float = 0.0) -> None:
        """Enable or disable refracted mode for an area at runtime.

        Refracted mode accumulates a permanent bias: each time a neuron
        fires, its bias grows, making it progressively harder to fire
        again.  Distinct from LRI (sliding-window penalty).
        """
        if type(enabled) is not bool:
            raise TypeError("refracted enabled flag must be a bool")
        strength = validate_refraction_strength(strength)
        area = self.areas[area_name]
        engine = self._engine_for(area)
        check_area_homeostasis(area_name, refracted=enabled,
                               synaptic_scaling=getattr(engine, "synaptic_scaling", False))
        engine.set_refracted(area_name, enabled, strength)
        area.refracted = enabled
        area.refracted_strength = strength

    def clear_refracted_bias(self, area_name: str) -> None:
        """Reset accumulated refracted bias to zero for an area."""
        self._engine_for(self.areas[area_name]).clear_refracted_bias(area_name)

    def set_masked_readout(self, area_name: str, enabled: bool = True) -> None:
        """Read a refracted area with its bias MASKED.

        A refracted memory is read through the veto or not at all: with the
        bias subtracted a half-cue recall reads chance, with it masked the
        stored assembly returns ([[REFRACTION-ANTI-MERGING]]). The flag is
        honoured only on reads -- projections with plasticity off, as under
        ``probe()`` or ``frozen()``; a write always sees and charges the
        bias, because the bias is what keeps items apart while they are
        written. This is the mode switch the memory needs; nothing in the
        substrate flips it on its own.
        """
        if area_name not in self.areas:
            raise KeyError(f"unknown area {area_name!r}")
        if type(enabled) is not bool:
            raise TypeError("masked readout enabled flag must be a bool")
        owner = self._engine_for(self.areas[area_name])
        st = getattr(owner, "_areas", {}).get(area_name)
        if st is None:
            raise NotImplementedError(
                f"{type(owner).__name__} does not expose masked readout state"
            )
        st.masked_readout = enabled

    def materialize_area(self, area_name: str, storage: str = "csr") -> int:
        """Bring all ``n`` neurons into existence AND resync the descriptor.

        WHY THIS EXISTS RATHER THAN `brain._engine.materialize_area(...)`.
        The engine updates its OWN area state; the `Area` descriptor's `w` is a
        plain attribute that nothing syncs, so after materialising directly on
        the engine `brain.areas[x].w` keeps whatever the last projection left
        there. Measured at n=3000: `area.w` read **42** while the candidate
        vector was **3000**.

        That is not cosmetic. `erp/adapters.py` normalises pre-k-WTA energy by
        `area.w`, so on a fully materialised area it divided a sum over 3000
        candidates by 42 -- inflating the number ~70x in precisely the arm that
        is supposed to be ground truth (#104,
        research/notes/language/erp_scale_is_an_implementation_detail.md).

        Returns the number of neurons newly materialised.
        """
        area = self.areas[area_name]
        engine = self._engine_for(area)
        added = int(engine.materialize_area(area_name, storage=storage) or 0)
        count = engine.materialized_count(area_name)
        if count is not None:
            # `materialized_count` is the SANCTIONED accessor (#69) and says
            # what it returns; `w` does not, which is how they drifted apart.
            area.w = int(count)
        return added

    def clear_activity(self, area_names: List[str]) -> None:
        """Wipe the winners of these areas. NOT the AC's inhibition.

        Clears winners so the next projection step sees no active neurons from
        those areas. Connectome weights are preserved, so re-stimulation
        recovers the original assembly -- and the area is fully live again
        immediately, which is the difference from ``inhibit_area``.

        Typical usage: call before switching patterns in a recurrent loop to
        clear residual activity from the previous pattern.

        Exposed as ``inhibit_areas`` too, which is what ~20 modules call it.
        That name is misleading -- nothing is inhibited, an assembly is erased
        -- and it collided with the calculus's own term for a different
        mechanism, so the descriptive name is the primary one now.
        """
        for name in area_names:
            area = self.areas[name]
            area.winners = np.array([], dtype=np.uint32)
            engine = self._engine_for(area)
            engine.set_winners(name, np.array([], dtype=np.uint32))
            # Also sync to main engine for cross-engine visibility
            if engine is not self._engine:
                self._engine.set_winners(name, np.array([], dtype=np.uint32))

    #: Historical name for ``clear_activity``. Kept because ~20 modules use it
    #: and a mass rename is a separate, reviewable change; see the block
    #: comment above for why it is no longer the primary name.
    inhibit_areas = clear_activity

    def normalize_weights(self, target: str, source: Optional[str] = None) -> None:
        """Column-normalize weights into *target* so each neuron sums to 1.0.

        If *source* is given, only that connection is normalized.
        Otherwise all connections into *target* are normalized.
        """
        self._engine_for(self.areas[target]).normalize_weights(target, source)

    def set_competition_policy(self, area_name: str, policy) -> None:
        """Set the executing owner's policy, then publish the accepted setting.

        Specification: neural_assemblies/ir/VERIFICATION.md#contract-runtime-policy
        """
        area = self.areas[area_name]
        self._validate_competition_policy(area.n, policy)
        self._engine_for(area).set_competition_policy(area_name, policy)
        area.winner_policy = policy

    @staticmethod
    def _validate_competition_policy(population: int, policy) -> None:
        """Validate a policy before either Brain or backend state changes."""
        from ..compute.winner_policies import validate_competition_policy
        validate_competition_policy(population, policy)

    def set_input_noise(self, area_name: str, std: float) -> None:
        """Set Gaussian pre-selection noise on the executing owner.

        Specification: neural_assemblies/ir/VERIFICATION.md#contract-input-noise
        """
        area = self.areas[area_name]
        std = validate_input_noise(std)
        self._engine_for(area).set_input_noise(area_name, std)
        area.input_noise_std = std
