"""Admission of a Brain's constructor request: what is asked, checked against what the engine can do.

``Brain.__init__`` used to do this inline, in one 276-line body that mixed four things: normalising
what the caller wrote, checking it against the engine's capabilities, building (or adopting) the
engine, and assigning state. The first two are a function of the arguments alone, so they live
here as `admit_brain_request`; it returns one frozen `AdmittedRequest` holding every value the rest
of construction reads, already normalised, and touches no Brain.

The ORDER of the checks is part of the contract and is unchanged: a request that is wrong in two
ways raises the error the old constructor raised, which tests pin (test_constructor_option_admission,
test_engine_identity_contract and others). Do not reorder without reading them.

`create_engine` is deliberately not called here. ``Brain.__init__`` calls it from brain.py, because
test_exact_engine_ladder patches ``brain.create_engine`` to observe the arguments the constructor
passes; a call from this module would escape the patch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from ._homeostasis import (
    HomeostasisConfig,
    ScalingSpec,
    validate_homeostasis_capabilities,
)
from .backend import detect_best_engine
from .engine import (
    ComputeEngine,
    engine_type,
    validate_deterministic_allocation,
    validate_engine_boolean_option,
)
from .feedforward_inhibition import (
    FeedforwardInhibitionConfig,
    validate_feedforward_inhibition_capability,
)
from .projection_fidelity import validate_projection_fidelity_capability
from .semantics import ModelSemantics, SampledRecurrencePolicy


@dataclass(frozen=True)
class AdmittedRequest:
    """Every value construction reads after admission, normalised. See `admit_brain_request`."""

    #: an engine NAME (a string; ``"auto"`` already resolved) or a ComputeEngine instance
    engine: Any
    owner_type: type
    deterministic: bool
    gpu_sampling: Optional[bool]
    dense_drive: bool
    projection_fidelity: str
    norm_init: bool
    #: the scaling spec HomeostasisConfig normalised
    synaptic_scaling: ScalingSpec
    #: as the caller passed it; the engine kwargs and Brain's own record both use this value
    synaptic_scaling_deferred: bool
    feedforward_inhibition: FeedforwardInhibitionConfig
    sampled_policy: SampledRecurrencePolicy
    requested_semantics: Optional[ModelSemantics]

    @property
    def engine_is_name(self) -> bool:
        return isinstance(self.engine, str)


def admit_brain_request(
    *,
    p: float,
    seed: int,
    w_max: float,
    engine,
    deterministic: bool,
    gpu_sampling: Optional[bool],
    dense_drive: Optional[bool],
    n_hint: int,
    projection_fidelity: str,
    inhibitory_prob: float,
    inhibitory_weight: float,
    synaptic_scaling: ScalingSpec,
    synaptic_scaling_deferred: bool,
    norm_init: Optional[bool],
    sampled_recurrence_policy: str,
    model_semantics,
) -> AdmittedRequest:
    """Normalise a Brain constructor request and check it against the engine; raise or return it."""
    sampled_policy = SampledRecurrencePolicy.normalize(sampled_recurrence_policy)
    requested_semantics = (
        None if model_semantics is None else ModelSemantics.normalize(model_semantics)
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
    return AdmittedRequest(
        engine=engine, owner_type=owner_type, deterministic=deterministic,
        gpu_sampling=gpu_sampling, dense_drive=dense_drive,
        projection_fidelity=projection_fidelity, norm_init=norm_init,
        synaptic_scaling=synaptic_scaling,
        synaptic_scaling_deferred=synaptic_scaling_deferred,
        feedforward_inhibition=feedforward_inhibition,
        sampled_policy=sampled_policy, requested_semantics=requested_semantics,
    )


def engine_kwargs(request: AdmittedRequest, *, p: float, seed: int, w_max: float) -> Dict[str, Any]:
    """The keyword arguments for creating the engine a NAME selects."""
    engine_kwargs: Dict[str, Any] = dict(
        p=p, seed=seed, w_max=w_max, deterministic=request.deterministic,
    )
    # Admission above proves the selected engine implements this pair.
    if request.feedforward_inhibition.enabled:
        engine_kwargs.update(request.feedforward_inhibition.as_kwargs())
    # Forward the VALUE: True means every target area (legacy);
    # a collection of area names scopes scaling to those targets
    # only (see NumpySparseEngine._normalize_area_columns).
    if request.synaptic_scaling:
        engine_kwargs["synaptic_scaling"] = request.synaptic_scaling
        if request.synaptic_scaling_deferred:
            engine_kwargs["synaptic_scaling_deferred"] = True
    # FORWARDED ONLY WHEN TRUE, so `numpy_explicit` -- whose
    # constructor does not accept it -- is unaffected. The invariant
    # that makes this safe: OMISSION MEANS FALSE, so every engine that
    # accepts `norm_init` MUST default it to False. An engine that
    # defaults to True silently upgrades `Brain(norm_init=False)` to
    # the production substrate, which is invisible in every log and
    # wrong in exactly the runs that pinned it off on purpose (paper
    # parity). Pinned by `test_engine_norm_init_contract`.
    if request.norm_init:
        engine_kwargs["norm_init"] = True
    if request.gpu_sampling is not None:
        engine_kwargs["gpu_sampling"] = request.gpu_sampling
    if request.dense_drive:
        engine_kwargs["dense_drive"] = True
    return engine_kwargs


def check_semantics_match(requested: Optional[ModelSemantics], actual: ModelSemantics) -> None:
    """Raise if the semantics the caller required differ from what the engine implements."""
    if requested is not None:
        mismatch = requested.mismatch(actual)
        if mismatch:
            details = ", ".join(
                f"{name}: requested {requested!r}, engine implements {actual!r}"
                for name, (requested, actual) in mismatch.items()
            )
            raise ValueError(f"model_semantics mismatch: {details}")


def configure_sampled_policy(
    engine: ComputeEngine, *, supplied: bool, policy: SampledRecurrencePolicy
) -> None:
    """Apply the sampled-recurrence policy to the engine, or refuse a conflict with a supplied one."""
    if engine.supports_sampled_recurrence_policy:
        if supplied:
            actual_policy = getattr(
                engine,
                "sampled_recurrence_policy",
                SampledRecurrencePolicy.WARN,
            )
            if actual_policy is not policy:
                raise ValueError(
                    "Brain sampled_recurrence_policy conflicts with supplied "
                    "engine; pass matching policies"
                )
        engine._configure_sampled_recurrence_policy(policy)
