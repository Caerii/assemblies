"""Brain's shared state is declared (core/_brain_state.py), and the declaration is the truth.

Brain's algorithm lives in mixins beside brain.py; they read and write state that Brain.__init__
assigns. `BrainState` declares that state once. Two things keep the declaration honest:

1. A freshly built Brain has exactly the declared instance attributes: nothing declared is
   missing, nothing is assigned that is not declared.
2. Every `self.<name>` that brain.py or a mixin uses is declared state, or a method, property or
   class attribute of Brain. A mixin that starts relying on an attribute nobody declares fails
   here, with the name and the file, instead of on a code path nobody exercised.
"""
from __future__ import annotations

import ast
import pathlib

from neural_assemblies.core._brain_state import BrainState
from neural_assemblies.core.brain import Brain

CORE = pathlib.Path(__file__).resolve().parents[1] / "core"
FILES = ["brain.py", "_brain_projection.py", "_brain_scopes.py", "_brain_areas.py",
         "_brain_inhibition.py", "_brain_fibers.py", "_brain_mixed.py"]
DECLARED = set(BrainState.__annotations__)


def test_a_fresh_brain_has_exactly_the_declared_attributes():
    assigned = set(vars(Brain(engine="numpy_sparse", seed=1)))
    assert assigned == DECLARED, (
        f"assigned but not declared: {sorted(assigned - DECLARED)}; "
        f"declared but not assigned: {sorted(DECLARED - assigned)}")


def test_every_self_attribute_a_mixin_uses_is_declared_or_defined():
    defined = set(dir(Brain)) | DECLARED
    undeclared = {}
    for name in FILES:
        tree = ast.parse((CORE / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == "self" and node.attr not in defined):
                undeclared.setdefault(node.attr, set()).add(name)
    assert not undeclared, (
        "self attributes used but neither declared in BrainState nor defined on Brain: "
        + "; ".join(f"{a} ({', '.join(sorted(f))})" for a, f in sorted(undeclared.items())))
