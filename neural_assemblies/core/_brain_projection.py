"""Projection on a Brain: one round over the areas a call names (project), its inputs, the
mutual inhibition between targets, the results written back; several rounds (project_rounds);
activation from outside (activate, activate_with_image).

A mixin of Brain (brain.py), which owns the state these methods read."""

import contextlib
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from .backend import get_xp, to_cpu
from .registration import validate_round_count
from .index_spaces import NeuronIds
from .index_spaces import validated_indices
from ._brain_state import BrainState


class BrainProjection(BrainState):
    """Projection rounds and external activation (mixed into Brain)."""

    def project(
        self,
        areas_by_stim: Optional[Dict[str, List[str]]] = None,
        dst_areas_by_src_area: Optional[Dict[str, List[str]]] = None,
        external_inputs: Optional[Dict[str, np.ndarray]] = None,
        projections: Optional[Dict[str, List[str]]] = None,
        external_drive: Optional[Dict[str, np.ndarray]] = None,
        verbose: int = 0,
    ):
        """
        Execute Assembly Calculus Projection operations.

        Supports two calling conventions:

        1. Legacy API (matches root brain.py / simulations.py):
           brain.project({"stim": ["AreaA"]}, {"AreaA": ["AreaB"]})

        2. Direct-injection API:
           brain.project(external_inputs={"AreaA": winners}, projections={"AreaA": ["AreaB"]})
           Sets area winners explicitly, then projects area-to-area.

        Args:
            areas_by_stim: Maps stimulus names to target area names.
            dst_areas_by_src_area: Maps source area names to target area names.
            external_inputs: Directly injects winner arrays into areas before projecting.
            projections: Maps source area names to target area names (used with external_inputs).
            external_drive: Per-target additive input bias for explicit areas (length n).
            verbose: 0=silent, 1=basic, 2=detailed.
        """
        if type(verbose) is not int or verbose not in (0, 1, 2):
            raise ValueError("verbose must be one of 0, 1, or 2")
        drive = external_drive or {}
        if areas_by_stim is not None or dst_areas_by_src_area is not None:
            self._project_impl(areas_by_stim or {}, dst_areas_by_src_area or {}, verbose, drive)
        elif external_inputs is not None or projections is not None or external_drive is not None:
            # Validate the complete injection and route before changing any winner state.
            self._projection_inputs({}, projections or {})
            injections = self._validated_winner_inputs(external_inputs or {})
            for area_name, winners in injections.items():
                area = self.areas[area_name]
                area.winners = winners
                self._engine_for(area).set_winners(area_name, winners)
            self._project_impl({}, projections or {}, verbose, drive)
        else:
            raise ValueError("Must provide either legacy API parameters or new API parameters")

    def _validated_winner_inputs(self, inputs):
        """Specification: neural_assemblies/ir/VERIFICATION.md#contract-winner-inputs

        Validate every raw buffer before casting or synchronizing any area.
        """
        validated = {}
        for name, winners in inputs.items():
            if name not in self.areas:
                raise IndexError(f"Unknown winner input area {name!r}")
            mapping = self._engine_for(self.areas[name]).get_neuron_id_mapping(name)
            if isinstance(winners, NeuronIds) and mapping:
                raise TypeError(
                    f"{name} winner input requires compact indices; stable neuron "
                    "IDs must be converted through the owning engine"
                )
            validated[name] = validated_indices(to_cpu(winners), upper=self.areas[name].n,
                                                label=f"{name} winners", unique=True)
        return validated

    def _projection_inputs(self, areas_by_stim, dst_areas_by_src_area):
        """Validate names and resolve incoming edges without mutating state."""
        stim_in = defaultdict(list)
        area_in = defaultdict(list)

        for stim, areas in areas_by_stim.items():
            if stim not in self.stimuli:
                raise IndexError(f"Not in brain.stimuli: {stim}")
            for area_name in areas:
                if area_name not in self.areas:
                    raise IndexError(f"Not in brain.areas: {area_name}")
                stim_in[area_name].append(stim)

        for from_area_name, to_area_names in dst_areas_by_src_area.items():
            if from_area_name not in self.areas:
                raise IndexError(f"Not in brain.areas: {from_area_name}")
            for to_area_name in to_area_names:
                if to_area_name not in self.areas:
                    raise IndexError(f"Not in brain.areas: {to_area_name}")
                area_in[to_area_name].append(from_area_name)

        return stim_in, area_in

    def _project_impl(self, areas_by_stim, dst_areas_by_src_area, verbose=0,
                      external_drive=None):
        """Specification: neural_assemblies/ir/VERIFICATION.md#contract-fiber-learning"""
        with contextlib.ExitStack() as stack:
            if not self.disable_plasticity and any(not value for value in self.plasticity_mask.values()):
                stim_in, area_in = self._projection_inputs(areas_by_stim, dst_areas_by_src_area)
                if self._inhibition is not None and self._inhibition.any_closed():
                    stim_in, area_in = self._apply_inhibition(stim_in, area_in)
                by_engine = defaultdict(set)
                for incoming in (stim_in, area_in):
                    for target, sources in incoming.items():
                        engine = self._engine_for(self.areas[target])
                        for source in sources:
                            if not self.fiber_plasticity_enabled(source, target):
                                by_engine[engine].add((source, target))
                for engine, fibers in by_engine.items():
                    stack.enter_context(engine.suppress_fiber_learning(fibers))
            return self._project_unscoped(areas_by_stim, dst_areas_by_src_area, verbose, external_drive)

    def _project_unscoped(self, areas_by_stim, dst_areas_by_src_area, verbose=0,
                          external_drive=None):
        """
        Specification: neural_assemblies/ir/VERIFICATION.md#contract-explicit-inputs

        Core projection implementation. Builds input mappings from stimuli and areas, then delegates to the
        compute engine for all projection, winner selection, and plasticity.

        The phases, in the order they must run (each is a method below):
        resolve the inputs; validate the targets; sync the descriptors into the engines; project the
        batchable targets in one launch and the rest one at a time; record what was observed; apply
        mutual inhibition.
        """
        if verbose:
            self._report_projection_request(areas_by_stim, dst_areas_by_src_area, verbose)
        external_drive = external_drive or {}
        stim_in, area_in = self._projection_inputs(
            areas_by_stim, dst_areas_by_src_area)

        # AC AREA/FIBER INHIBITION. The calculus has exactly two control
        # primitives and this is where they act: an inhibited area neither
        # fires nor is fired into, and a closed fiber carries nothing. Skipped
        # entirely unless something is actually inhibited, so the default Brain
        # pays nothing and behaves exactly as before.
        if self._inhibition is not None and self._inhibition.any_closed():
            stim_in, area_in = self._apply_inhibition(stim_in, area_in)

        # ORDER IS LOAD-BEARING, so this must not be a set. It drives the batch
        # config order below and the sequential projection loop, and projecting
        # an area materializes neurons -- so the order determines how the seeded
        # RNG stream is consumed. `stim_in.keys() | area_in.keys()` is a set of
        # str, whose iteration order changes with PYTHONHASHSEED from process to
        # process; identical seeds gave different results across runs while
        # being perfectly stable within one run. dict.fromkeys dedupes while
        # keeping the deterministic insertion order of the two dicts.
        to_update_area_names = dict.fromkeys(
            list(stim_in.keys()) + list(area_in.keys()) + list(external_drive)
        )
        if external_drive:
            self._check_external_drive(external_drive)

        # Preflight every target before any projection in a batched probe.
        for name in to_update_area_names:
            self._engine_for(self.areas[name]).validate_probe_target(name)

        self._sync_source_winners(area_in, to_update_area_names)
        self._sync_fixed_assemblies(to_update_area_names)

        # Track activation scores for mutual inhibition
        activation_scores = {}
        pre_kwta = {}
        pre_kwta_n = {}
        record_activation = getattr(self, 'record_activation', False)

        # Batched path: process multiple targets in one kernel launch
        # (only for non-explicit areas on the main engine)
        non_explicit = [n for n in to_update_area_names
                        if not self.areas[n].explicit and n not in external_drive]
        batched = non_explicit if len(non_explicit) > 1 else []
        if batched:
            self._project_batched(batched, stim_in, area_in, record_activation,
                                  activation_scores, pre_kwta, pre_kwta_n)

        # Sequential path: one target at a time
        # List comprehension, not a set difference: preserves the deterministic
        # order established above (a set difference would re-randomize it).
        _batched = set(batched)
        remaining = [n for n in to_update_area_names if n not in _batched]
        for area_name in remaining:
            self._project_one(area_name, stim_in, area_in, external_drive, record_activation,
                              activation_scores, pre_kwta, pre_kwta_n)

        # Total synaptic drive each target received, kept for the caller. This
        # is the quantity area-level competition is decided on, so exposing it
        # lets callers score a competition the same way the brain does.
        self.last_activation_scores = dict(activation_scores)
        if record_activation:
            self.last_pre_kwta_totals = dict(pre_kwta)
            self.last_pre_kwta_counts = dict(pre_kwta_n)

        # Post-projection: apply mutual inhibition (area-level WTA)
        if self._mutual_inhibition_groups:
            self._apply_mutual_inhibition(activation_scores)

    @staticmethod
    def _report_projection_request(areas_by_stim, dst_areas_by_src_area, verbose):
        """The verbose=1/2 trace of what is about to be projected."""
        print(
            f"project: stimuli={list(areas_by_stim)} "
            f"areas={list(dst_areas_by_src_area)}",
            flush=True,
        )
        if verbose == 2:
            targets = set()
            for destinations in areas_by_stim.values():
                targets.update(destinations)
            for destinations in dst_areas_by_src_area.values():
                targets.update(destinations)
            print(f"project: targets={sorted(targets)}", flush=True)

    def _check_external_drive(self, external_drive):
        """Every external-drive target must exist, be open, and live on a dense explicit engine."""
        from .numpy_engine import NumpyExplicitEngine
        for name in external_drive:
            if name not in self.areas:
                raise ValueError(f"Unknown external drive target {name!r}")
            if self._inhibition is not None and not self._inhibition.area_open(name):
                raise ValueError(f"External drive target {name!r} is inhibited")
            if not isinstance(self._engine_for(self.areas[name]), NumpyExplicitEngine):
                raise ValueError("External drive requires a dense explicit engine")

    def _sync_source_winners(self, area_in, to_update_area_names):
        """Sync source and held-target caps from public descriptors to engines.

        A held target must use the requested cap, not a stale backend cap.
        Source synchronization is needed for two reasons:
        1. External code may set area.winners directly (pattern completion)
        2. Cross-engine projections: an explicit area's winners must be
           visible to the sparse engine when used as a source."""
        sync_areas = dict.fromkeys(
            [src for sources in area_in.values() for src in sources]
            + [name for name in to_update_area_names if self.areas[name].fixed_assembly]
        )
        source_winners = self._validated_winner_inputs(
            {name: self.areas[name].winners for name in sync_areas})
        for area_name, winners_arr in source_winners.items():
            area = self.areas[area_name]
            # Empty activity is a state update too; otherwise a cleared public
            # source silently reuses its previous backend winners.
            self._engine.set_winners(area_name, winners_arr)
            eng_st = self._engine._areas.get(area_name)
            if eng_st is not None:
                eng_st.explicit_source = area.explicit
            if self._explicit_engine is not None and area.explicit:
                self._explicit_engine.set_winners(area_name, winners_arr)

    def _sync_fixed_assemblies(self, to_update_area_names):
        """Sync fixed_assembly state from Area descriptors to engine."""
        for area_name in to_update_area_names:
            area = self.areas[area_name]
            engine = self._engine_for(area)
            if area.fixed_assembly and not engine.is_fixed(area_name):
                engine.fix_assembly(area_name)
            elif not area.fixed_assembly and engine.is_fixed(area_name):
                engine.unfix_assembly(area_name)

    @staticmethod
    def _note_observation(area_name, result, record_activation, activation_scores, pre_kwta, pre_kwta_n):
        """Record a result's total drive, and (when asked) its pre-k-WTA observation.

        Only a result that OBSERVED something is recorded. A result that
        never summed its inputs (a fixed target, no inputs) carries
        ProjectionResult's defaults, and writing those down manufactured
        a total of 0.0 over ZERO candidates -- a malformed observation
        where the contract says there is none (pre_kwta_observation ->
        None)."""
        activation_scores[area_name] = result.total_activation
        if record_activation and result.pre_kwta_count:
            pre_kwta[area_name] = float(result.pre_kwta_total or 0.0)
            pre_kwta_n[area_name] = int(result.pre_kwta_count)

    def _project_batched(self, names, stim_in, area_in, record_activation,
                         activation_scores, pre_kwta, pre_kwta_n):
        """Project several main-engine targets in one launch."""
        configs = [(name, stim_in[name], area_in[name]) for name in names]
        batch_results = self._engine.project_into_batch(
            configs, plasticity_enabled=not self.disable_plasticity,
            record_activation=record_activation)
        for area_name, result in batch_results.items():
            self._apply_result(area_name, result, stim_in, area_in)
            self._note_observation(area_name, result, record_activation,
                                   activation_scores, pre_kwta, pre_kwta_n)

    def _project_one(self, area_name, stim_in, area_in, external_drive, record_activation,
                     activation_scores, pre_kwta, pre_kwta_n):
        """Project one target on the engine that owns it."""
        engine = self._engine_for(self.areas[area_name])
        eng_area_names = getattr(engine, "_areas", {})
        from_area_list = [
            a for a in area_in[area_name] if a in eng_area_names
        ]
        cross_sparse = [
            a for a in area_in[area_name]
            if a not in eng_area_names and not self.areas[a].explicit
        ]
        external_drive_vec = external_drive.get(area_name)
        if external_drive_vec is None and cross_sparse and self.areas[area_name].explicit:
            external_drive_vec = self._sparse_sources_drive_to_explicit(
                area_name, cross_sparse,
            )
        drive_kwargs = ({"external_drive": external_drive_vec}
                        if external_drive_vec is not None else {})
        result = engine.project_into(
            area_name,
            from_stimuli=stim_in[area_name],
            from_areas=from_area_list,
            plasticity_enabled=not self.disable_plasticity,
            record_activation=record_activation,
            **drive_kwargs,
        )
        self._apply_result(area_name, result, stim_in, area_in,
                           had_external_drive=external_drive_vec is not None)
        self._note_observation(area_name, result, record_activation,
                               activation_scores, pre_kwta, pre_kwta_n)

    def _apply_mutual_inhibition(self, activation_scores):
        """Suppress non-winning areas in mutual inhibition groups.

        For each group, the area with the highest total_activation
        retains its winners; all others are silenced.
        """
        for group in self._mutual_inhibition_groups:
            active = [(name, activation_scores.get(name, 0.0))
                      for name in group if name in activation_scores]
            if len(active) <= 1:
                continue
            # Area with highest total synaptic drive wins
            winner_name = max(active, key=lambda x: x[1])[0]
            for name, _ in active:
                if name != winner_name:
                    area = self.areas[name]
                    area.winners = np.array([], dtype=np.uint32)
                    area.w = 0
                    engine = self._engine_for(area)
                    engine.set_winners(name, np.array([], dtype=np.uint32))
                    if engine is not self._engine:
                        self._engine.set_winners(
                            name, np.array([], dtype=np.uint32))

    def _apply_result(self, area_name, result, stim_in, area_in, *, had_external_drive=False):
        """Apply a ProjectionResult back to the Area descriptor and save history."""
        area = self.areas[area_name]
        area._new_winners = result.winners
        area._new_w = result.num_ever_fired
        area.num_first_winners = result.num_first_winners
        had_inputs = bool(stim_in[area_name] or area_in[area_name] or had_external_drive)

        if self.save_winners and had_inputs:
            # The result was produced by the target's executing owner.  Read
            # its compact->neuron mapping from that same owner; consulting the
            # primary engine can silently save the wrong identity when a Brain
            # mixes sparse and explicit areas.
            mapping = self._engine_for(area).get_neuron_id_mapping(area_name)
            if mapping:
                saved = np.array([mapping[idx] if idx < len(mapping) else np.uint32(idx)
                                  for idx in result.winners], dtype=np.uint32)
            else:
                saved = result.winners.copy()
            area.saved_winners.append(saved)

        if self.save_size:
            area.saved_w.append(result.num_ever_fired)

        area.winners = result.winners
        area.w = result.num_ever_fired
        # Keep the recruitment reading alive across a later `winners`
        # assignment, which clobbers `w`. See Area.get_num_ever_fired.
        area._num_ever_fired = int(result.num_ever_fired)

        # Sync explicit-area tracking fields
        if area.explicit:
            area.ever_fired[result.winners] = True
            area.num_ever_fired = result.num_ever_fired

    def project_rounds(self, target, areas_by_stim, dst_areas_by_src_area, rounds):
        """Specification: docs/reviews/whole-codebase/SEMANTIC_CARDS.md#contract-projection-rounds

        Repeat the resolved inputs to one target through ordinary projection.

        All supplied names must exist. Other destinations are excluded; no
        effective inputs and nonpositive/noninteger rounds are errors before
        execution. Every round obeys inhibition, clamp/plasticity state,
        read-only preflight, activation recording and per-round history rules.

        Legacy schedule policy: non-explicit targets drop their self-edge unless
        recurrent_projection and (norm_init or full synaptic_scaling) are set.
        Explicit targets retain supplied self-edges. To specify recurrence
        independently of this compatibility policy, use ordinary project calls
        or assembly_calculus.ops.project's explicit recurrent argument.
        """
        rounds = validate_round_count(rounds)
        if target not in self.areas:
            raise IndexError(f"Not in brain.areas: {target}")
        stim_in, area_in = self._projection_inputs(
            areas_by_stim, dst_areas_by_src_area)
        # Preserve legacy caller schedules; this gate is not a scientific
        # assertion that normalization makes recurrence safe. See the card.
        allow_self = self.areas[target].explicit or (
            self.recurrent_projection and (self.norm_init or self._synaptic_scaling is True))
        stimuli = {s: [target] for s in stim_in[target]}
        sources = {s: [target] for s in area_in[target] if allow_self or s != target}
        if not stimuli and not sources:
            raise ValueError(f"no inputs remain for target {target!r} after schedule selection")
        for _ in range(rounds):
            self.project(stimuli, sources)

    def project_legacy(self, areas_by_stim, dst_areas_by_src_area, verbose=0):
        """Alias for backward compatibility."""
        self._project_impl(areas_by_stim, dst_areas_by_src_area, verbose)

    def activate(self, area_name: str, index: int):
        """
        Activates a specific assembly in an area.

        Args:
            area_name (str): Name of the area to activate.
            index (int): Index of the assembly to activate.

        Notes:
            This function is a shortcut for activating a specific assembly in an area.
            It is equivalent to calling `area.fix_assembly()` after setting the winners to the desired assembly.
        """
        xp = get_xp()
        area = self.areas[area_name]
        k = area.k
        assembly_start = k * index
        area.winners = xp.arange(assembly_start, assembly_start + k, dtype=xp.uint32)
        area.fix_assembly()

    def activate_with_image(self, area_name: str, image: np.ndarray):
        """
        Activates neurons in the given area using raw image data.
        
        Uses the extracted image activation engine for sophisticated image processing
        including normalization, cropping, padding, and top-k selection.
        
        Args:
            area_name (str): The name of the brain area to activate.
            image (np.ndarray): The raw image data (flattened or 2D).
        """
        area = self.areas[area_name]
        
        # Use extracted image activation engine
        image_flat = self.image_activation_engine.preprocess_image(image, area.n)
        winners, _ = self.image_activation_engine.normalize_and_select_topk(image_flat, area.k)
        
        # Set the winners in the area
        area.winners = winners
        area.w = len(area.winners)
