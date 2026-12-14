"""Fibers between areas: their connectomes (initialised, reciprocal, reinforced), their seeds,
their connectivity, and their plasticity (per fiber, per rate, enabled or not).

A mixin of Brain (brain.py), which owns the state these methods read."""

from typing import Dict, List, Tuple

import numpy as np

from .backend import get_xp, to_cpu
from .registration import validate_plasticity_rate
from .index_spaces import validated_indices
from .area import Area
from .stimulus import Stimulus
from .connectome import Connectome
from ._brain_state import BrainState


class BrainFibers(BrainState):
    """Connectomes, connectivity and plasticity of fibers (mixed into Brain)."""

    def set_fiber_plasticity(self, src: str, dst: str, enabled: bool) -> None:
        """Enable or disable Hebbian updates on one directed fiber (E6).

        Validation completes before the mask is changed. Sources may be areas
        or registered stimuli; destinations must be areas. This keeps a typo
        from creating an inert mask entry that looks like a real protocol
        control.
        """
        self._validate_fiber_endpoints(src, dst)
        if type(enabled) is not bool:
            raise TypeError("enabled must be a bool")
        self.plasticity_mask[(src, dst)] = enabled

    def _validate_fiber_endpoints(self, src: str, dst: str) -> None:
        """Validate names shared by all directed-fiber controls."""
        if src not in self.areas and src not in self.stimuli:
            raise KeyError(f"unknown plasticity source {src!r}")
        if dst not in self.areas:
            raise KeyError(f"unknown plasticity target {dst!r}")

    def fiber_plasticity_enabled(self, src: str, dst: str) -> bool:
        """Whether Hebbian plasticity is allowed on *src* → *dst*."""
        self._validate_fiber_endpoints(src, dst)
        if self.disable_plasticity:
            return False
        return self.plasticity_mask.get((src, dst), True)

    def init_reciprocal_connectome(
        self,
        forward_src: str,
        forward_dst: str,
        *,
        init: str = "transpose_forward",
    ) -> None:
        """Initialize backward connectome from an existing forward fiber (E4).

        ``init='transpose_forward'`` copies ``forward_src→forward_dst`` weights
        transposed into ``forward_dst→forward_src`` with column normalization.
        """
        if init != "transpose_forward":
            raise ValueError(f"unsupported reciprocal init: {init!r}")
        if forward_src not in self.connectomes:
            raise KeyError(forward_src)
        if forward_dst not in self.connectomes[forward_src]:
            raise KeyError(f"{forward_src}→{forward_dst}")
        w_fwd = self.connectomes[forward_src][forward_dst].weights
        w_back = np.asarray(w_fwd.T, dtype=np.float32).copy()
        col_sums = np.maximum(w_back.sum(axis=0, keepdims=True), 1e-12)
        w_back /= col_sums
        if forward_dst not in self.connectomes:
            self.connectomes[forward_dst] = {}
        if forward_src not in self.connectomes[forward_dst]:
            raise KeyError(f"{forward_dst}→{forward_src}")
        self.connectomes[forward_dst][forward_src].weights = w_back
        if self._explicit_engine is not None:
            econn = self._explicit_engine._area_conns.get(forward_dst, {}).get(forward_src)
            if econn is not None:
                econn.weights = w_back
        self._sync_engine_connectomes()

    def reinforce_connectome(
        self,
        src_area: str,
        dst_area: str,
        post_neurons: np.ndarray,
        *,
        beta: float | None = None,
    ) -> None:
        """Specification: neural_assemblies/ir/VERIFICATION.md#contract-supervised-reinforcement

        Supervised dense-fiber update, with stable post IDs and explicit zero seeding.
        Only selected synapses are mutated, including clipping.
        """
        if src_area not in self.areas or dst_area not in self.areas:
            raise KeyError(f"unknown area in reinforce_connectome: {src_area!r} -> {dst_area!r}")
        src, dst = self.areas[src_area], self.areas[dst_area]
        pre = self._source_neuron_ids(src_area)
        post = validated_indices(to_cpu(post_neurons), upper=dst.n,
                                 label=f"{dst_area} post neuron IDs", unique=True)
        b = beta if beta is not None else dst.beta_by_area.get(src_area, dst.beta)
        if not np.isfinite(b) or b < 0:
            raise ValueError("Supervised beta must be finite and nonnegative")
        if self.w_max is not None and (not np.isfinite(self.w_max) or self.w_max <= 0):
            raise ValueError("Weight clip must be finite and positive or None")
        conn = self.connectomes.get(src_area, {}).get(dst_area)
        if not isinstance(conn, Connectome) or conn.sparse or not isinstance(conn.weights, np.ndarray):
            raise NotImplementedError("Supervised reinforcement requires a dense NumPy fiber")
        w = conn.weights
        if w.shape != (src.n, dst.n) or w.dtype.kind != "f":
            raise ValueError("Supervised fiber must have full-population floating-point axes")
        engine = self._engine_for(dst)
        if (not self.fiber_plasticity_enabled(src_area, dst_area)
                or not engine.fiber_learning_allowed(src_area, dst_area)
                or not getattr(engine, "_plasticity_enabled_global", True)
                or b == 0 or not pre.size or not post.size):
            return
        ix = np.ix_(pre, post)
        block = w[ix]
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError("Selected weights must be finite and nonnegative")
        # Supervision can create an edge; ordinary Hebbian projection cannot.
        block[block == 0] = 1.0
        with np.errstate(over="ignore", invalid="ignore"):
            block *= (1 + b)
        if self.w_max is not None:
            np.clip(block, 0, self.w_max, out=block)
        if not np.isfinite(block).all():
            raise ValueError("Supervised update is not representable in the fiber dtype")
        w[ix] = block
        if self._explicit_engine is not None:
            econn = self._explicit_engine._area_conns.get(src_area, {}).get(dst_area)
            if econn is not None:
                econn.weights = w

    def _initialize_connectomes_for_area(self, area: Area):
        """
        Initializes connectomes related to a new area.

        Args:
            area (Area): The new area.
        """
        xp = get_xp()
        # Initialize connectomes from stimuli to this area
        for stim_name, stim in self.stimuli.items():
            if area.explicit:
                # For explicit areas, create actual connectome matrices
                connectome = Connectome(stim.size, area.n, self.p, sparse=False,
                                        rng=self._conn_rng,
                                        pair_seed=self._fiber_seed(stim_name, area.name))
            else:
                # For sparse areas, start with empty 1D vector of length area.w (0)
                connectome = Connectome(stim.size, area.n, self.p, sparse=True, rng=self._conn_rng)
                connectome.weights = xp.empty(0, dtype=xp.float32)
            self.connectomes_by_stimulus[stim_name][area.name] = connectome
            area.beta_by_stimulus[stim_name] = area.beta

        # Initialize self-connection for the area
        if area.explicit:
            self_connectome = Connectome(area.n, area.n, self.p, sparse=False,
                                         rng=self._conn_rng,
                                         pair_seed=self._fiber_seed(area.name, area.name))
        else:
            self_connectome = Connectome(area.n, area.n, self.p, sparse=True, rng=self._conn_rng)
            # For sparse, represent area-to-area as 2D with 0 columns
            self_connectome.weights = xp.empty((area.n, 0), dtype=xp.float32)
        self.connectomes[area.name][area.name] = self_connectome

        # Initialize connectomes from existing areas to this area
        for other_area_name, other_area in self.areas.items():
            if other_area_name != area.name:
                if area.explicit or other_area.explicit:
                    # Create actual connectome matrices if either area is explicit
                    connectome = Connectome(
                        other_area.n, area.n, self.p, sparse=False,
                        rng=self._conn_rng,
                        pair_seed=self._fiber_seed(other_area_name, area.name))
                    connectome_rev = Connectome(
                        area.n, other_area.n, self.p, sparse=False,
                        rng=self._conn_rng,
                        pair_seed=self._fiber_seed(area.name, other_area_name))
                else:
                    # Both areas are sparse, represent compactly with 0x0 matrices initially
                    connectome = Connectome(other_area.n, area.n, self.p, sparse=True, rng=self._conn_rng)
                    connectome.weights = xp.empty((0, 0), dtype=xp.float32)
                    connectome_rev = Connectome(area.n, other_area.n, self.p, sparse=True, rng=self._conn_rng)
                    connectome_rev.weights = xp.empty((0, 0), dtype=xp.float32)
                
                self.connectomes[other_area_name][area.name] = connectome
                self.connectomes[area.name][other_area_name] = connectome_rev
                self.connectomes[area.name][other_area_name] = connectome_rev
                # Set beta values
                area.beta_by_area[other_area_name] = area.beta
                other_area.beta_by_area[area.name] = area.beta

    def _fiber_seed(self, source: str, target: str) -> int:
        """Content-addressed identity for one fiber's initial wiring.

        Dense connectomes used to draw from a STREAM, so a fiber's wiring
        depended on how many draws preceded it -- i.e. on the order areas and
        stimuli were created. Two Brains with the SAME seed and the same two
        areas, built in opposite order, agreed on X->X wiring at 0.905, which
        is exactly chance for p=0.05. Door 5 of
        [[content-addressed-synapse-init]].

        Keying on (global seed, source name, target name) makes the wiring a
        function of WHICH fiber it is, so construction order cannot reach it.
        Same primitive `numpy_exact` is built on.
        """
        from .numpy_engine._seeding import fnv1a_pair_seed
        return fnv1a_pair_seed(self._seed, source, target)

    def _initialize_connectomes_for_stimulus(self, stimulus: Stimulus):
        """
        Initializes connectomes related to a new stimulus.

        Args:
            stimulus (Stimulus): The new stimulus.
        """
        xp = get_xp()
        # Initialize connectomes from stimulus to all areas
        for area_name, area in self.areas.items():
            if area.explicit:
                connectome = Connectome(stimulus.size, area.n, self.p, sparse=False,
                                        rng=self._conn_rng,
                                        pair_seed=self._fiber_seed(stimulus.name, area_name))
            else:
                connectome = Connectome(stimulus.size, area.n, self.p, sparse=True, rng=self._conn_rng)
                connectome.weights = xp.empty(0, dtype=xp.float32)
            self.connectomes_by_stimulus[stimulus.name][area_name] = connectome
            area.beta_by_stimulus[stimulus.name] = area.beta

    def update_plasticity(self, from_area: str, to_area: str, new_beta: float):
        """Update one area's directed incoming-fiber plasticity rate.

        Specification: neural_assemblies/ir/VERIFICATION.md#contract-plasticity-rate

        Args:
            from_area (str): Name of the area that the synapses come from.
            to_area (str): Name of the area that the synapses project to.
            new_beta (float): The new synaptic plasticity parameter.
        """
        if from_area not in self.areas:
            raise KeyError(f"unknown plasticity source area {from_area!r}")
        if to_area not in self.areas:
            raise KeyError(f"unknown plasticity target area {to_area!r}")
        new_beta = validate_plasticity_rate(new_beta)
        # Validation above is deliberately complete before either authority is
        # touched. The descriptor supports the legacy dense computation path;
        # every current engine reads its own beta store.
        self.areas[to_area].beta_by_area[from_area] = new_beta
        self._engine.set_beta(to_area, from_area, new_beta)
        if (self._explicit_engine is not None and self.areas[to_area].explicit
                and self._explicit_engine is not self._engine_for(self.areas[to_area])):
            self._explicit_engine.set_beta(to_area, from_area, new_beta)

    def plasticity_rate(self, from_area: str, to_area: str) -> float:
        """Return the current directed beta for one area-to-area fiber.

        Specification: neural_assemblies/ir/VERIFICATION.md#contract-plasticity-rate

        The value is resolved from the target area's directed fiber table and
        falls back to the target area's default beta for fibers that have not
        been overridden. Keeping this lookup beside :meth:`update_plasticity`
        prevents schedules from snapshotting the ambiguous area-wide ``beta``
        when a distinct directed fiber rate is already configured.
        """
        if from_area not in self.areas:
            raise KeyError(f"unknown plasticity source area {from_area!r}")
        if to_area not in self.areas:
            raise KeyError(f"unknown plasticity target area {to_area!r}")
        target = self.areas[to_area]
        return float(target.beta_by_area.get(from_area, target.beta))

    def add_connectivity(self, source: str, target: str, p: float) -> None:
        """Set one fiber's connection probability, overriding the global `p`.

        The counterpart of `update_plasticity`, which does the same for beta.
        Mitropolsky & Papadimitriou (2025) need both: four of their fibers
        carry "increased parameters beta AND p", and that asymmetry is what
        makes the noun/verb split emerge without a label.

        Only `numpy_exact` implements it. The others RAISE rather than ignore
        -- this method was `pass` in every engine while the interface
        advertised it, so a caller that set a per-fiber density silently got
        the global one. Requesting the value already in force is not a change
        and stays a no-op everywhere.

        Connectivity is structural: it decides which synapses exist, so it must
        be set before the fiber carries any traffic.
        """
        self._engine.add_connectivity(source, target, p)
        # Gated on the TARGET being explicit, exactly as `update_plasticity`
        # gates `set_beta`. The first version forwarded unconditionally and
        # raised on any explicit-source -> sparse-target fiber -- e.g. the
        # paper's PHON -> LEX1 -- because the explicit engine refuses per-fiber
        # p and does not own that fiber anyway. The main engine does.
        if (self._explicit_engine is not None
                and target in self.areas and self.areas[target].explicit
                and self._explicit_engine is not self._engine_for(self.areas[target])):
            self._explicit_engine.add_connectivity(source, target, p)

    def update_plasticities(
        self,
        area_update_map: Dict[str, List[Tuple[str, float]]] | None = None,
        stim_update_map: Dict[str, List[Tuple[str, float]]] | None = None,
    ):
        """
        Updates the synaptic plasticity parameter between multiple areas and stimuli.

        Args:
            area_update_map (Dict[str, List[Tuple[str, float]]]):
                A dictionary where the keys are the names of areas that the synapses project to.
                The values are lists of tuples, where each tuple contains the name of an area that the synapses come from
                and the new synaptic plasticity parameter.
            stim_update_map (Dict[str, List[Tuple[str, float]]]):
                A dictionary where the keys are the names of areas.
                The values are lists of tuples, where each tuple contains the name of a stimulus and the new synaptic plasticity parameter.
        """
        area_update_map = area_update_map or {}
        stim_update_map = stim_update_map or {}
        # Resolve the whole request before applying its first update. A bad late
        # entry must not leave an apparently successful partial schedule.
        area_updates = []
        for to_area, update_rules in area_update_map.items():
            for from_area, new_beta in update_rules:
                if from_area not in self.areas:
                    raise KeyError(f"unknown plasticity source area {from_area!r}")
                if to_area not in self.areas:
                    raise KeyError(f"unknown plasticity target area {to_area!r}")
                area_updates.append((from_area, to_area, validate_plasticity_rate(new_beta)))
        stim_updates = []
        for area_name, update_rules in stim_update_map.items():
            if area_name not in self.areas:
                raise KeyError(f"unknown plasticity target area {area_name!r}")
            for stim_name, new_beta in update_rules:
                if stim_name not in self.stimuli:
                    raise KeyError(f"unknown plasticity source stimulus {stim_name!r}")
                stim_updates.append((stim_name, area_name, validate_plasticity_rate(new_beta)))
        for from_area, to_area, new_beta in area_updates:
            self.update_plasticity(from_area, to_area, new_beta)
        for stim_name, area_name, new_beta in stim_updates:
                area = self.areas[area_name]
                area.beta_by_stimulus[stim_name] = new_beta
                # Stimulus fibers belong to the target area's owner.  The
                # primary engine is not authoritative for an explicit target.
                self._engine_for(area).set_beta(area_name, stim_name, new_beta)
                if (self._explicit_engine is not None and area.explicit
                        and self._explicit_engine is not self._engine_for(area)):
                    self._explicit_engine.set_beta(area_name, stim_name, new_beta)
