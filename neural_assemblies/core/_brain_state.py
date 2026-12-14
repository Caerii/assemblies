"""The state Brain's mixins share, declared once.

Brain (brain.py) owns this state: its constructor assigns every attribute below, in this order,
and the mixins (_brain_projection, _brain_scopes, _brain_areas, _brain_inhibition, _brain_fibers,
_brain_mixed) read and write it through ``self``. Before this class existed that coupling was
implicit -- a reader of a mixin had to search Brain.__init__ to learn what ``self.areas`` or
``self._explicit_engine`` was -- and a type checker saw an attribute no class declared.

This class holds annotations only. It has no methods, no assignments and no ``__init__``, so it
costs nothing at runtime; the annotations are the contract. Every mixin derives from it, and so
does Brain through them, so adding state means adding a line here and the assignment in
``Brain.__init__``. ``test_brain_state_contract`` checks that the two agree.

The attributes, by who reads them:

    registries     areas, stimuli, connectomes, connectomes_by_stimulus
    engine         _engine, _explicit_engine, _model_semantics, _sampled_recurrence_policy
    plasticity     disable_plasticity, plasticity_mask, norm_init, recurrent_projection,
                   feedforward_inhibition, _synaptic_scaling, _synaptic_scaling_deferred
    randomness     rng, _conn_rng_gen, _seed, deterministic
    observation    last_activation_scores, record_activation, last_pre_kwta_totals,
                   last_pre_kwta_counts, save_size, save_winners
    inhibition     _inhibition, _mutual_inhibition_groups
    parameters     p, w_max, gpu_sampling, dense_drive, image_activation_engine
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:
    import numpy as np

    from ..compute.image_activation import ImageActivationEngine
    from ._homeostasis import ScalingSpec
    from .area import Area
    from .connectome import Connectome
    from .engine import ComputeEngine
    from .feedforward_inhibition import FeedforwardInhibitionConfig
    from .inhibition import InhibitionState
    from .semantics import ModelSemantics, SampledRecurrencePolicy
    from .stimulus import Stimulus


class BrainState:
    """Annotations for the attributes Brain.__init__ assigns (see the module docstring)."""

    # parameters
    p: float
    w_max: float
    save_size: bool
    save_winners: bool
    deterministic: bool
    gpu_sampling: Optional[bool]
    dense_drive: bool

    # registries
    areas: Dict[str, Area]
    stimuli: Dict[str, Stimulus]
    connectomes_by_stimulus: Dict[str, Dict[str, Connectome]]
    connectomes: Dict[str, Dict[str, Connectome]]

    # randomness
    rng: np.random.Generator
    _conn_rng_gen: np.random.Generator
    _seed: int

    # plasticity
    disable_plasticity: bool
    #: per-fiber override, (src, dst) -> enabled; a missing key means enabled
    plasticity_mask: Dict[tuple[str, str], bool]
    norm_init: bool
    _synaptic_scaling: ScalingSpec
    _synaptic_scaling_deferred: bool
    recurrent_projection: bool
    feedforward_inhibition: FeedforwardInhibitionConfig

    # engine
    _engine: ComputeEngine
    _explicit_engine: Optional[ComputeEngine]
    _model_semantics: ModelSemantics
    _sampled_recurrence_policy: SampledRecurrencePolicy

    # inhibition
    _mutual_inhibition_groups: List[List[str]]
    #: None until something is actually inhibited, so a Brain that never gates pays nothing for it
    _inhibition: Optional[InhibitionState]

    # observation of the most recent projection
    last_activation_scores: Dict[str, float]
    record_activation: bool
    last_pre_kwta_totals: Dict[str, float]
    last_pre_kwta_counts: Dict[str, int]

    # activate_with_image()
    image_activation_engine: ImageActivationEngine
