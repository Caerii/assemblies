"""Inhibition in the assembly calculus: areas and fibers switched off for a round, and mutual
inhibition between areas that compete.

A mixin of Brain (brain.py), which owns the state these methods read."""

from collections import defaultdict
from typing import List

from ._brain_state import BrainState


class BrainInhibition(BrainState):
    """Area and fiber inhibition, mutual inhibition (mixed into Brain)."""

    # ---- AC inhibition: areas and fibers, persistent, gating ---------------
    #
    # THREE THINGS IN THIS CLASS ARE CALLED INHIBITION AND THEY ARE DIFFERENT.
    # Keeping them apart is the whole point of this block:
    #
    #   inhibit_area / inhibit_fiber   the CALCULUS. Persistent gating: an
    #       (this section)             inhibited area neither fires nor is
    #                                  fired into; a closed fiber carries
    #                                  nothing. Two primitives, and the AC has
    #                                  no others for control.
    #
    #   clear_activity                 NOT the calculus. A one-shot wipe of an
    #   (alias: inhibit_areas)         area's winners. The area is fully live
    #                                  again on the very next projection. Named
    #                                  "inhibit_areas" historically, which is
    #                                  [[same-name-two-meanings]] across 20
    #                                  files, so the honest name is primary now.
    #
    #   add_mutual_inhibition          NOT the calculus either. Post-hoc
    #                                  winner-take-all BETWEEN areas, applied
    #                                  after projecting. Measured dormant
    #                                  (#24): 1373 project() calls, zero
    #                                  co-targeting a group.

    @property
    def inhibition(self):
        """The AC inhibition state, created fully OPEN on first use.

        Lazily built and extended, so areas added later are registered
        automatically -- and open, because a new area is not gated until
        somebody gates it.
        """
        from .inhibition import InhibitionState

        if self._inhibition is None:
            self._inhibition = InhibitionState.all_open(list(self.areas))
        else:
            self._inhibition.ensure_areas(list(self.areas), open_new=True)
        return self._inhibition

    def inhibit_area(self, area_name: str, index: int = 0) -> None:
        """Prevent *area_name* from firing or being fired into, until released.

        The AC's area inhibition. Unlike ``clear_activity`` this PERSISTS: the
        area is skipped by every projection until ``disinhibit_area`` releases
        it. Its winners are left alone, which is what makes the parser's
        "hold this role while the next word settles" work.

        ``index`` gives independent rules independent channels on the same
        area; it reopens only when every holder has released it.
        """
        self.inhibition.inhibit_area(area_name, index)

    def disinhibit_area(self, area_name: str, index: int = 0) -> None:
        """Release this holder's claim on *area_name*."""
        self.inhibition.disinhibit_area(area_name, index)

    def inhibit_fiber(self, a1: str, a2: str, index: int = 0) -> None:
        """Close the fiber between *a1* and *a2*. SYMMETRIC, as in the reference."""
        self.inhibition.inhibit_fiber(a1, a2, index)

    def disinhibit_fiber(self, a1: str, a2: str, index: int = 0) -> None:
        """Release this holder's claim on the *a1* <-> *a2* fiber."""
        self.inhibition.disinhibit_fiber(a1, a2, index)

    def _apply_inhibition(self, stim_in, area_in):
        """Drop everything the gating state closes. Returns filtered maps.

        Three rules, all from Algorithm 2's ``project*``: a stimulus cannot
        drive an inhibited area; an inhibited area is not a target; and an edge
        needs BOTH endpoints open and its fiber open.
        """
        state = self._inhibition
        if state is None:
            return defaultdict(list), defaultdict(list)
        stim_out = defaultdict(list)
        for target, stims in stim_in.items():
            if state.area_open(target):
                stim_out[target] = list(stims)

        area_out = defaultdict(list)
        for target, sources in area_in.items():
            if not state.area_open(target):
                continue
            kept = [s for s in sources
                    if state.area_open(s) and state.fiber_open(s, target)]
            if kept:
                area_out[target] = kept
        return stim_out, area_out

    def add_mutual_inhibition(self, area_names: List[str]) -> None:
        """Post-hoc winner-take-all between areas. NOT the AC's inhibition.

        When areas in this group receive simultaneous input via
        ``project()``, only the area with the highest total synaptic
        drive retains its winners; all others are silenced (winners
        cleared to empty).

        THIS IS NOT WHAT THE PAPERS MEAN BY INHIBITION, and the difference is
        architectural rather than terminological. This runs AFTER projecting
        and compares total drive across areas; the calculus inhibits BEFORE, by
        gating which projections happen at all (``inhibit_area`` /
        ``inhibit_fiber``). Gating needs no cross-area comparison, which
        matters because that comparison is measurably unreliable here -- a 7x
        pre-k-WTA separation collapses to a ~7% margin.

        Measured DORMANT (#24): across a full parser run, 1373 ``project()``
        calls, ZERO of which co-target a group, so this has never fired. Prefer
        the gating primitives.

        Persistent: applies to all future projections until
        ``remove_mutual_inhibition`` is called.
        """
        self._mutual_inhibition_groups.append(list(area_names))

    def remove_mutual_inhibition(self, area_names: List[str]) -> None:
        """Remove a previously-added mutual inhibition group."""
        target = set(area_names)
        self._mutual_inhibition_groups = [
            g for g in self._mutual_inhibition_groups
            if set(g) != target
        ]
