"""Across-seed summaries for the multimodal studies, on the library's own ensemble.

Every study here reduces per-seed rows to a summary. They used to do it with a bare mean, min and
max ("the seed-level range is descriptive"), which cannot support a comparison and is exactly the
pattern neural_assemblies/tests/test_methodology_ratchet.py exists to stop. `across_seeds` keeps
those three keys, so no reader of a summary breaks, and adds what a comparison needs: the number
of seeds and the 95% Student-t half-width from `diagnostics.ensemble_from_values`, which refuses
fewer than three. Below three there is no interval, and `ci` is None rather than a number that
looks like one.

A mean over ITEMS or ROLES inside one seed is a different thing and stays a plain mean: it is that
seed's value, which is what this function then takes the ensemble of.
"""
from __future__ import annotations

from typing import Sequence

from neural_assemblies.diagnostics import ensemble_from_values


def across_seeds(values: Sequence[float], label: str = "arm") -> dict:
    """{"mean", "min", "max", "n", "ci"} for one value per seed (ci None below 3)."""
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError(f"across_seeds({label!r}): no values")
    if len(vals) < 3:
        return {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals),
                "n": len(vals), "ci": None}
    ens = ensemble_from_values(vals, label)
    return {"mean": ens.mean, "min": min(vals), "max": max(vals), "n": len(vals), "ci": ens.ci}
