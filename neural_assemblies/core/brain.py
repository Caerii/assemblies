# brain.py
"""
Neural Assembly Brain Simulation

This module implements the core Brain class for simulating neural assemblies
based on the Assembly Calculus framework introduced by Papadimitriou et al.
in "Brain Computation by Assemblies of Neurons" (PNAS, 2020).

The Brain class orchestrates the fundamental operations of the Assembly Calculus:
- Projection: Creating new assemblies in downstream areas
- Association: Increasing overlap between assemblies
- Merge: Combining assemblies to form new representations

Biological Context:
- Implements the NEMO model (Mitropolsky et al., 2023) for biological realism
- Models Hebbian plasticity: "neurons that fire together, wire together"
- Simulates sparse neural activity patterns found in biological brains
- Supports both explicit (full simulation) and sparse (statistical) modes
- ``Brain.projection_fidelity``: ``exact`` (microscopic) vs ``compiled`` / ``fuzzy``
  (top-k on frozen pregrown connectomes — topology quantization for scale)

Mathematical Foundation:
- Assembly Calculus operations preserve overlap properties
- Winner-take-all selection implements sparse coding principles
- Synaptic plasticity follows Hebbian learning rules
- Statistical approximations enable scalable simulations
"""

import contextlib
from copy import deepcopy
from numbers import Integral
import os
import numpy as np
from typing import Any, Dict, List, Optional, Tuple, cast
from collections import defaultdict

from .backend import get_xp, to_cpu, detect_best_engine
from .engine import (
    ComputeEngine,
    create_engine,
    engine_type,
    validate_deterministic_allocation,
    validate_engine_boolean_option,
)
from .registration import validate_round_count, validate_input_noise, validate_plasticity_rate, validate_area_registration, validate_stimulus_registration
from .index_spaces import NeuronIds
from ._homeostasis import (
    HomeostasisConfig,
    ScalingSpec,
    check_area_homeostasis,
    validate_homeostasis_capabilities,
    validate_lri_parameters,
    validate_refraction_strength,
)
from .index_spaces import CompactIdx, to_neuron_ids, validated_indices
from .semantics import ModelSemantics, SampledRecurrencePolicy
from .activity import PopulationCounts, PreKwtaObservation
from .feedforward_inhibition import (
    FeedforwardInhibitionConfig,
    validate_feedforward_inhibition_capability,
)
from .projection_fidelity import validate_projection_fidelity_capability
from .inhibition import InhibitionState

from .area import Area
from .stimulus import Stimulus
from .connectome import Connectome, dense_connectome_or_new, is_dense_connectome

# ImageActivationEngine is used by activate_with_image()
try:
    from ..compute.image_activation import ImageActivationEngine
except ImportError:
    from compute.image_activation import ImageActivationEngine

try:
    from ..constants.default_params import DEFAULT_P, DEFAULT_BETA, DEFAULT_W_MAX
except ImportError:
    # Fallback for when running as script
    from constants.default_params import DEFAULT_P, DEFAULT_BETA, DEFAULT_W_MAX
from ._brain_projection import BrainProjection
from ._brain_scopes import BrainScopes
from ._brain_areas import BrainAreas
from ._brain_inhibition import BrainInhibition
from ._brain_fibers import BrainFibers
from ._brain_mixed import BrainMixedEngines


class Brain(BrainProjection, BrainScopes, BrainAreas, BrainInhibition, BrainFibers, BrainMixedEngines):
    """
    Neural Assembly Brain Orchestrator
    
    Manages the simulation of neural assemblies across multiple brain areas,
    implementing the Assembly Calculus framework for neural computation.
    
    This class serves as the central coordinator for:
    - Neural area management and connectivity
    - Assembly projection operations (Assembly Calculus)
    - Synaptic plasticity and learning
    - Stimulus processing and integration
    
    Biological Principles:
    - Sparse neural coding: Only k neurons fire per area per timestep
    - Hebbian plasticity: Synaptic weights strengthen with co-activation
    - Hierarchical processing: Information flows through area hierarchies
    - Statistical efficiency: Sparse simulation for large-scale networks
    
    Assembly Calculus Operations:
    - Projection: A → B (assembly A projects to create assembly B)
    - Association: A + B → A' + B' (assemblies A and B become more similar)
    - Merge: A + B → C (assemblies A and B combine to form assembly C)
    
    References:
    - Papadimitriou, C. H., et al. "Brain Computation by Assemblies of Neurons." 
      Proceedings of the National Academy of Sciences 117.25 (2020): 14464-14472.
    - Mitropolsky, D., et al. "The Architecture of a Biologically Plausible 
      Language Organ." 2023.
    """

    def __init__(
        self,
        p: float = DEFAULT_P,
        save_size: bool = True,
        save_winners: bool = False,
        seed: int = 0,
        w_max: float = DEFAULT_W_MAX,
        engine="auto",
        deterministic: bool = False,
        gpu_sampling: bool | None = None,
        dense_drive: bool | None = None,
        n_hint: int = 0,
        projection_fidelity: str = "exact",
        inhibitory_prob: float = 0.0,
        inhibitory_weight: float = -0.2,
        synaptic_scaling: ScalingSpec = False,
        synaptic_scaling_deferred: bool = False,
        recurrent_projection: bool = False,
        norm_init: bool | None = None,
        sampled_recurrence_policy: str = "warn",
        model_semantics=None,
    ):
        """
        Initialize a neural assembly brain simulation.

        Args:
            p (float): Connection probability between neurons (0 < p < 1).
                      Typical values: 0.01-0.1 for large networks.
            seed (int): Random seed for reproducible simulations.
            engine: ComputeEngine instance, engine name string, or ``"auto"``
                   (default) to select the best available backend.
                   Examples: ``"numpy_sparse"``, ``"cuda_implicit"``, or a
                   pre-constructed ComputeEngine instance. With an instance,
                   p, seed and w_max must explicitly match its values (including
                   when Brain defaults are used). Conflicts raise before adoption;
                   normalization and scaling settings must match too. Use
                   HomeostasisConfig.as_kwargs() to share those settings.
                   See ir/VERIFICATION.md#contract-engine-identity.
            deterministic (bool): If True, request exact-fit allocation and the
                   engine's deterministic sampling path. This is an execution
                   policy, not a promise of cross-backend or cross-version bit
                   identity. Unsupported engines reject it. If False (default),
                   capable engines may use amortised growth and faster sampling.
            gpu_sampling (bool | None): Torch-only choice of GPU versus CPU
                   candidate sampling. ``None`` uses the backend default and
                   other engines reject an explicit value.
            dense_drive (bool | None): Torch-only choice to score every neuron
                   candidate instead of sampled order statistics. ``None`` uses
                   the backend default and other engines reject an explicit value.
            n_hint (int): Expected neuron count per area.  When
                   ``engine="auto"``, this guides engine selection: n >= 1M
                   with GPU available selects ``torch_sparse`` (CSR, GPU),
                   otherwise ``numpy_sparse`` (CPU).
            projection_fidelity (str): Legacy selection mode: "exact" or
                   "compiled" / "fuzzy". "exact" does not select a fixed
                   connectome; see core.projection_fidelity for backend behavior.
            norm_init (bool | None): Request per-fiber initialization
                   normalization. ``None`` selects the Brain default: enabled
                   when the chosen engine supports it and disabled otherwise.
                   Implementations differ between sampled and fixed-connectome
                   engines. Pin it in protocols; no scientific equivalence or
                   recurrence-safety claim follows from enabling it.
            recurrent_projection (bool): Legacy project_rounds schedule flag,
                   False by default. Non-explicit targets keep a supplied
                   self-edge only when this and either norm_init or full
                   synaptic_scaling are enabled. Explicit targets keep it.
                   Ordinary project calls use their supplied edge maps directly.
                   ops.project selects recurrence with its own argument.
            sampled_recurrence_policy (str): What to do when recurrence targets
                   an incompletely materialized sampled NumPy area: ``warn``
                   once (default), ``acknowledged`` for deliberate comparison,
                   or ``forbid`` before the engine draws randomness or mutates.
            model_semantics (ModelSemantics | mapping | None): Optional required
                   semantics. Brain compares the complete normalized object to
                   the selected engine and rejects any mismatch before area or
                   stimulus registration. The engine remains an explicit choice.
        """
        sampled_policy = SampledRecurrencePolicy.normalize(
            sampled_recurrence_policy
        )
        requested_semantics = (
            None
            if model_semantics is None
            else ModelSemantics.normalize(model_semantics)
        )
        if isinstance(engine, str) and engine == "auto":
            engine = detect_best_engine(n_hint)
        if not isinstance(engine, (str, ComputeEngine)):
            raise TypeError(
                "engine must be a string name or ComputeEngine instance, "
                f"got {type(engine)}"
            )
        owner_type = engine_type(engine) if isinstance(engine, str) else type(engine)
        deterministic = validate_deterministic_allocation(owner_type, deterministic)
        if gpu_sampling is None:
            gpu_sampling = (
                bool(getattr(engine, "_gpu_sampling", True))
                if isinstance(engine, ComputeEngine)
                and owner_type.supports_gpu_sampling
                else (True if owner_type.supports_gpu_sampling else None)
            )
        else:
            gpu_sampling = validate_engine_boolean_option(
                owner_type, "gpu_sampling", gpu_sampling,
                "supports_gpu_sampling",
            )
        if dense_drive is None:
            dense_drive = (
                bool(getattr(engine, "dense_drive", False))
                if isinstance(engine, ComputeEngine)
                else False
            )
        else:
            dense_drive = validate_engine_boolean_option(
                owner_type, "dense_drive", dense_drive,
                "supports_dense_drive",
            )
        projection_fidelity = validate_projection_fidelity_capability(
            owner_type, projection_fidelity
        )
        supports_norm_init = bool(owner_type.supports_norm_init)
        if norm_init is None:
            norm_init = (
                supports_norm_init
                if isinstance(engine, str)
                else HomeostasisConfig.from_engine(engine).norm_init
            )
        homeostasis = HomeostasisConfig(
            norm_init, synaptic_scaling, synaptic_scaling_deferred
        )
        synaptic_scaling = homeostasis.synaptic_scaling
        validate_homeostasis_capabilities(owner_type, homeostasis)
        feedforward_inhibition = FeedforwardInhibitionConfig(
            inhibitory_prob, inhibitory_weight
        )
        validate_feedforward_inhibition_capability(
            owner_type, feedforward_inhibition
        )
        if isinstance(engine, ComputeEngine):
            engine.validate_brain_identity(
                p=p,
                seed=seed,
                w_max=w_max,
                homeostasis=homeostasis,
                feedforward_inhibition=feedforward_inhibition,
                projection_fidelity=projection_fidelity,
                deterministic=deterministic,
                gpu_sampling=gpu_sampling,
                dense_drive=dense_drive,
            )
        self.p = p
        self.w_max = w_max
        self.save_size = save_size
        self.save_winners = save_winners
        self.deterministic = deterministic
        self.gpu_sampling = gpu_sampling
        self.dense_drive = dense_drive
        self.areas: Dict[str, Area] = {}
        self.stimuli: Dict[str, Stimulus] = {}
        self.connectomes_by_stimulus: Dict[str, Dict[str, Connectome]] = {}
        self.connectomes: Dict[str, Dict[str, Connectome]] = {}
        self.rng = np.random.default_rng(seed)
        self._conn_rng_gen = np.random.default_rng(seed + 0x9E3779B9)
        self.disable_plasticity = False
        # Per-fiber plasticity override: (src, dst) -> enabled.  Missing keys default True.
        self.plasticity_mask: dict[tuple[str, str], bool] = {}

        # Compute engine — required, defaults to auto-detected best backend
        if isinstance(engine, str):
            engine_kwargs: Dict[str, Any] = dict(
                p=p, seed=seed, w_max=w_max, deterministic=deterministic,
            )
            # Admission above proves the selected engine implements this pair.
            if feedforward_inhibition.enabled:
                engine_kwargs.update(feedforward_inhibition.as_kwargs())
            # Forward the VALUE: True means every target area (legacy);
            # a collection of area names scopes scaling to those targets
            # only (see NumpySparseEngine._normalize_area_columns).
            if synaptic_scaling:
                engine_kwargs["synaptic_scaling"] = synaptic_scaling
                if synaptic_scaling_deferred:
                    engine_kwargs["synaptic_scaling_deferred"] = True
            # FORWARDED ONLY WHEN TRUE, so `numpy_explicit` -- whose
            # constructor does not accept it -- is unaffected. The invariant
            # that makes this safe: OMISSION MEANS FALSE, so every engine that
            # accepts `norm_init` MUST default it to False. An engine that
            # defaults to True silently upgrades `Brain(norm_init=False)` to
            # the production substrate, which is invisible in every log and
            # wrong in exactly the runs that pinned it off on purpose (paper
            # parity). Pinned by `test_engine_norm_init_contract`.
            if norm_init:
                engine_kwargs["norm_init"] = True
            if gpu_sampling is not None:
                engine_kwargs["gpu_sampling"] = gpu_sampling
            if dense_drive:
                engine_kwargs["dense_drive"] = True
            self._engine: ComputeEngine = create_engine(engine, **engine_kwargs)
        else:
            self._engine = engine

        # Record the effective backend policy. Deterministic Torch execution
        # disables GPU sampling even when its request default was true.
        self.gpu_sampling = (
            bool(self._engine._gpu_sampling)
            if self._engine.supports_gpu_sampling
            else None
        )
        self.dense_drive = (
            bool(self._engine.dense_drive)
            if self._engine.supports_dense_drive
            else False
        )

        actual_semantics = self._engine.describe_model_semantics()
        if requested_semantics is not None:
            mismatch = requested_semantics.mismatch(actual_semantics)
            if mismatch:
                details = ", ".join(
                    f"{name}: requested {requested!r}, engine implements {actual!r}"
                    for name, (requested, actual) in mismatch.items()
                )
                raise ValueError(f"model_semantics mismatch: {details}")
        self._model_semantics = actual_semantics

        if self._engine.supports_sampled_recurrence_policy:
            if isinstance(engine, ComputeEngine):
                actual_policy = getattr(
                    self._engine,
                    "sampled_recurrence_policy",
                    SampledRecurrencePolicy.WARN,
                )
                if actual_policy is not sampled_policy:
                    raise ValueError(
                        "Brain sampled_recurrence_policy conflicts with supplied "
                        "engine; pass matching policies"
                    )
            self._engine._configure_sampled_recurrence_policy(sampled_policy)
        self._sampled_recurrence_policy = sampled_policy
        self.feedforward_inhibition = feedforward_inhibition

        self._engine.set_projection_fidelity(projection_fidelity)

        # Secondary engine for explicit areas (lazily created)
        self._explicit_engine: Optional[ComputeEngine] = None
        self._seed = seed

        # Inter-area inhibition groups for winner-take-all
        self._mutual_inhibition_groups: List[List[str]] = []
        #: AC area/fiber inhibition. None until something is actually
        #: inhibited, so a Brain that never gates pays nothing for it.
        self._inhibition: Optional[InhibitionState] = None
        # One-time incoming-weight normalization (reference `norm_init`).
        # Legacy schedule inputs; see project_rounds's source-linked contract.
        self.norm_init: bool = norm_init
        self._synaptic_scaling: ScalingSpec = synaptic_scaling
        self._synaptic_scaling_deferred: bool = synaptic_scaling_deferred
        # Select target self-recurrence in the legacy project_rounds schedule.
        self.recurrent_projection: bool = recurrent_projection
        # Total synaptic drive per target from the most recent projection,
        # summed over the SELECTED winners.
        self.last_activation_scores: Dict[str, float] = {}
        # Opt-in: also record global pre-k-WTA energy (sum of all_inputs over
        # every neuron, before winner selection). Off by default because it
        # copies a length-n vector per projection.
        self.record_activation: bool = False
        self.last_pre_kwta_totals: Dict[str, float] = {}
        #: Candidates each total was summed over. A SUM WITHOUT ITS
        #: COUNT is not a measurement: every consumer wanting a
        #: per-candidate figure had to guess a divisor, and both of
        #: them guessed `area.w` -- the MATERIALISED count, which is
        #: not the candidate set. That guess sets the whole scale of
        #: the P600 (#104).
        self.last_pre_kwta_counts: Dict[str, int] = {}

        # Used by activate_with_image()
        self.image_activation_engine = ImageActivationEngine()

    @property
    def sampled_recurrence_policy(self) -> SampledRecurrencePolicy:
        """Immutable admission policy selected when this Brain was constructed."""
        return getattr(
            self,
            "_sampled_recurrence_policy",
            SampledRecurrencePolicy.WARN,
        )

    @property
    def model_semantics(self) -> ModelSemantics:
        """Immutable, executable description of the primary engine path."""
        return cast(ModelSemantics, getattr(
            self,
            "_model_semantics",
            self._engine.describe_model_semantics(),
        ))

    @property
    def engine_name(self) -> str:
        """Return the active compute engine name."""
        return self._engine.name

    @property
    def engine(self) -> ComputeEngine:
        """Return the active backend through the public composition boundary.

        Callers that need a backend capability should use this property rather
        than reaching into the private ``_engine`` implementation slot.  The
        backend remains the owner of compute state; this accessor exposes that
        ownership without making the storage layout part of the API.
        """
        return self._engine

    @property
    def explicit_engine(self) -> Optional[ComputeEngine]:
        """Return the optional backend owning explicit areas.

        The engine is created lazily when the first explicit area is added.
        ``None`` therefore means that no explicit area has been registered,
        rather than that explicit execution is unavailable.
        """
        return self._explicit_engine

    @property
    def projection_fidelity(self) -> str:
        """Global projection fidelity: ``exact`` or ``compiled`` (fuzzy)."""
        return self._engine.get_projection_fidelity()

    @projection_fidelity.setter
    def projection_fidelity(self, value: str) -> None:
        value = validate_projection_fidelity_capability(type(self._engine), value)
        self._engine.set_projection_fidelity(value)

    @property
    def area_by_name(self) -> Dict[str, Area]:
        """Backward-compatible alias for self.areas."""
        return self.areas

    @property
    def _conn_rng(self):
        """Dedicated seeded stream for connectome wiring draws.

        Kept SEPARATE from ``self.rng`` on purpose. ``self.rng`` is also consumed
        by ``area.neuron_id_pool`` permutations, so drawing wiring from it shifts
        every subsequent permutation and silently changes which neurons each area
        recruits -- measured at 22 otherwise-passing tests broken by exactly that.

        Resolved LAZILY so brains unpickled from an older ``.cache/`` parser
        backbone (which predate this attribute) still load: those pickles have no
        ``_conn_rng_gen``, and raising here surfaced as 11 setup ERRORs in
        TestWordOrderTypology rather than as anything to do with wiring.
        """
        gen = self.__dict__.get("_conn_rng_gen")
        if gen is None:
            gen = np.random.default_rng(getattr(self, "_seed", 0) + 0x9E3779B9)
            self.__dict__["_conn_rng_gen"] = gen
        return gen

    def add_area(self, area_name: str, n: int, k: int, beta: float = DEFAULT_BETA,
                 explicit: bool = False, refractory_period: int = 0,
                 inhibition_strength: float = 0.0,
                 refracted: bool = False, refracted_strength: float = 0.0,
                 winner_policy=None, input_noise_std: float = 0.0,
                 slot_count: int = 0):
        """
        Add a neural area to the brain simulation.

        Args:
            area_name (str): Unique identifier for the brain area.
            n (int): Total number of neurons in the area (population size).
            k (int): Assembly size - number of neurons that fire per timestep.
            beta (float): Synaptic plasticity parameter (0 < beta < 1).
            explicit (bool): Whether to use explicit (full) or sparse simulation.
            refractory_period (int): Number of steps of LRI suppression
                (0 = disabled).  When > 0, recently-fired neurons receive
                a penalty during winner selection so that sequences can
                advance instead of oscillating.
            inhibition_strength (float): Magnitude of the LRI penalty.
            refracted (bool): Whether refracted mode is enabled.  When
                True, a cumulative bias grows each time a neuron fires,
                making repeated firing progressively harder.
            refracted_strength (float): Magnitude of per-firing bias
                increment in refracted mode.
        """
        n, k = validate_area_registration(area_name, n, k, existing=self.areas, reserved=self.stimuli)
        beta = validate_plasticity_rate(beta)
        input_noise_std = validate_input_noise(input_noise_std)
        refracted_strength = validate_refraction_strength(refracted_strength)
        self._validate_competition_policy(n, winner_policy)
        if input_noise_std and (explicit or not self._engine.supports_input_noise):
            owner_name = "NumpyExplicitEngine" if explicit else type(self._engine).__name__
            raise NotImplementedError(f"{owner_name} does not implement input_noise_std")
        # Specification: neural_assemblies/ir/VERIFICATION.md#contract-refraction-registration
        if refracted:
            owner_type = type(self._engine)
            if explicit:
                # Determine capability without creating/registering the auxiliary engine.
                from .numpy_engine import NumpyExplicitEngine
                owner_type = NumpyExplicitEngine
            if not owner_type.supports_refraction:
                raise NotImplementedError(f"{owner_type.__name__} does not implement refraction")
            check_area_homeostasis(area_name, refracted=True,
                                   synaptic_scaling=getattr(self._engine, "synaptic_scaling", False))
        if slot_count and not explicit and not self._engine.supports_slots:
            raise NotImplementedError(f"{type(self._engine).__name__} does not implement slots")
        area = Area(area_name, n, k, beta, explicit,
                    refractory_period=refractory_period,
                    inhibition_strength=inhibition_strength,
                    refracted=refracted,
                    refracted_strength=refracted_strength,
                    winner_policy=winner_policy,
                    input_noise_std=input_noise_std,
                    slot_count=slot_count)
        self.areas[area_name] = area
        # Initialize neuron id pool for sparse areas (permute 0..n-1)
        if not explicit:
            area.neuron_id_pool = self.rng.permutation(np.arange(n, dtype=np.uint32))
            area.neuron_id_pool_ptr = 0
        self.connectomes[area_name] = {}
        # Initialize connectomes for the new area
        self._initialize_connectomes_for_area(area)
        # ALWAYS register with the main engine so cross-engine source
        # lookups work (e.g., explicit area as source for a sparse target).
        self._engine.add_area(area_name, n, k, beta,
                              refractory_period=refractory_period,
                              inhibition_strength=inhibition_strength,
                              winner_policy=winner_policy,
                              input_noise_std=input_noise_std,
                              **({"slot_count": area.slot_count} if not explicit and area.slot_count else {}))
        if refracted:
            self._engine.set_refracted(area_name, True, refracted_strength)
        # For explicit areas, ALSO register with a dedicated explicit engine
        # that handles full n×n weight matrices and plasticity correctly.
        if explicit:
            explicit_eng = self._engine_for(area)  # lazily creates it
            if explicit_eng is not self._engine:
                self._register_explicit_area(explicit_eng, area)
        # Share engine's connectome objects so b.connectomes[x][y] is the
        # actual object the engine reads/writes during projection.
        self._sync_engine_connectomes()

    def add_stimulus(self, stimulus_name: str, size: int):
        """
        Adds a stimulus to the brain.

        Args:
            stimulus_name (str): Name of the stimulus.
            size (int): Number of firing neurons in the stimulus.
        """
        size = validate_stimulus_registration(stimulus_name, size,
                                             existing=self.stimuli, reserved=self.areas)
        stimulus = Stimulus(stimulus_name, size)
        self.stimuli[stimulus_name] = stimulus
        self.connectomes_by_stimulus[stimulus_name] = {}
        # Initialize connectomes for the new stimulus
        self._initialize_connectomes_for_stimulus(stimulus)
        self._engine.add_stimulus(stimulus_name, size)
        # Also register in explicit engine if it exists
        if self._explicit_engine is not None:
            self._explicit_engine.add_stimulus(stimulus_name, size)
        self._sync_engine_connectomes()

    def add_explicit_area(self, area_name: str, n: int, k: int, beta: float = DEFAULT_BETA,
                          custom_inner_p=None, custom_out_p=None, custom_in_p=None):
        """Add an explicitly-simulated brain area.

        Convenience wrapper around ``add_area(explicit=True)`` using this
        brain's connection probability. Non-None ``custom_*_p`` overrides
        are unsupported and rejected before registering or allocating an area.

        Specification: neural_assemblies/ir/VERIFICATION.md#contract-explicit-probability
        """
        overrides = {"custom_inner_p": custom_inner_p, "custom_out_p": custom_out_p,
                     "custom_in_p": custom_in_p}
        requested = [name for name, value in overrides.items() if value is not None]
        if requested:
            raise NotImplementedError(
                "add_explicit_area does not implement probability overrides: "
                + ", ".join(requested)
                + ". Omit them only if the brain-wide p is the intended model.")
        self.add_area(area_name, n, k, beta, explicit=True)

    @staticmethod
    def _register_explicit_area(engine, area):
        """Specification: neural_assemblies/ir/VERIFICATION.md#contract-explicit-registration"""
        engine.add_area(area.name, area.n, area.k, area.beta,
                        refractory_period=area.refractory_period,
                        inhibition_strength=area.inhibition_strength,
                        slot_count=area.slot_count, winner_policy=area.winner_policy,
                        input_noise_std=area.input_noise_std)

    def _engine_for(self, area: Area) -> ComputeEngine:
        """Return the correct engine for an area.

        Explicit areas use a dedicated NumpyExplicitEngine.
        Sparse areas use the main engine.
        """
        if area.explicit:
            # The primary dense engine already owns this contract. A second
            # identical engine hides the real arithmetic owner and duplicates
            # every area and stimulus registration.
            if self._engine.name == "numpy_explicit":
                return self._engine
            if self._explicit_engine is None:
                self._explicit_engine = create_engine(
                    "numpy_explicit", p=self.p, seed=self._seed, w_max=self.w_max,
                )
                # Register existing stimuli so stim→area connectomes exist
                for stim_name, stim in self.stimuli.items():
                    self._explicit_engine.add_stimulus(stim_name, stim.size)
                # Register existing explicit areas (in case areas are added
                # before the first explicit area triggers engine creation)
                for existing_name, existing_area in self.areas.items():
                    if existing_area.explicit and existing_name != area.name:
                        self._register_explicit_area(self._explicit_engine, existing_area)
            return self._explicit_engine
        return self._engine

    def engine_for(self, area_name: str) -> ComputeEngine:
        """Return the compute owner for a named area.

        Areas marked ``explicit`` may be owned by the dedicated NumPy explicit
        backend while sparse areas remain on the primary engine.  This public
        resolver keeps that mixed-engine rule in one place for composition
        code; callers do not need to depend on the private ``Area``-based
        resolver or the backend storage layout.
        """
        if not isinstance(area_name, str) or not area_name:
            raise ValueError("area_name must be a nonempty string")
        try:
            area = self.areas[area_name]
        except KeyError as exc:
            raise KeyError(f"unknown area: {area_name!r}") from exc
        return self._engine_for(area)

    def _all_engines(self):
        """Every compute engine backing this brain, primary first."""
        seen, out = set(), []
        for engine in (getattr(self, "_engine", None),
                       getattr(self, "_explicit_engine", None)):
            if engine is not None and id(engine) not in seen:
                seen.add(id(engine))
                out.append(engine)
        return out

    def clone(self) -> "Brain":
        """Specification: docs/reviews/whole-codebase/SEMANTIC_CARDS.md#contract-brain-clone

        Copy the state graph, preserving internal aliases without reconstructing
        configuration from defaults. Specialized copies must meet this contract.
        """
        import copy

        return copy.deepcopy(self)

    # Comprehensive usage example
    @staticmethod
    def example_assembly_calculus_demo():
        """
        Demonstrate Assembly Calculus operations with a complete example.
        
        This example shows how to use the Brain class to implement the
        fundamental operations of the Assembly Calculus framework.
        
        Assembly Calculus Operations Demonstrated:
        1. Projection: Visual → Semantic (A → B)
        2. Association: Semantic + Motor (A + B → A' + B')
        3. Merge: Semantic + Motor → Action (A + B → C)
        
        Biological Context:
        - Visual area processes sensory input
        - Semantic area represents concepts
        - Motor area controls actions
        - Integration areas combine information
        
        Returns:
            Brain: Configured brain instance ready for Assembly Calculus operations
        """
        # Initialize brain with sparse connectivity
        brain = Brain(p=0.05, seed=42)
        
        # Add brain areas representing different functional regions
        brain.add_area("visual", n=1000, k=100, beta=0.1, explicit=True)
        brain.add_area("semantic", n=800, k=80, beta=0.1, explicit=True)
        brain.add_area("motor", n=600, k=60, beta=0.1, explicit=True)
        brain.add_area("integration", n=500, k=50, beta=0.1, explicit=True)
        
        # Add external stimuli
        brain.add_stimulus("image", size=200)
        brain.add_stimulus("sound", size=150)
        
        # Example 1: Projection (Visual → Semantic)
        # External image activates visual area
        visual_assembly = brain.rng.choice(1000, 100, replace=False)
        external_inputs = {"visual": visual_assembly}
        projections = {"visual": ["semantic"]}
        brain.project(external_inputs, projections)
        
        # Example 2: Association (Semantic + Motor)
        # Both areas activate simultaneously to strengthen association
        semantic_assembly = brain.areas["semantic"].winners
        motor_assembly = brain.rng.choice(600, 60, replace=False)
        external_inputs = {"semantic": semantic_assembly, "motor": motor_assembly}
        projections = {"semantic": ["motor"], "motor": ["semantic"]}
        brain.project(external_inputs, projections)
        
        # Example 3: Merge (Semantic + Motor → Integration)
        # Both areas project to integration area to form combined representation
        external_inputs = {"semantic": semantic_assembly, "motor": motor_assembly}
        projections = {"semantic": ["integration"], "motor": ["integration"]}
        brain.project(external_inputs, projections)
        
        return brain
