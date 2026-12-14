
## Amendment 24 (2026-10-03, before running): is the recall onset a phase transition? Finite-size scaling and critical slowing down

Registered before any run of this amendment. Amendment 18 put recall's onset
at 0.16 to 0.18 theta at ten cells, with capacity jumping from nothing to its
maximum within one step of a twelve-per-octave grid, and the measured phase
diagram (assembly_statmech.tex, Propositions on the write-load plane) shows it
as the boundary of the recall region at every cell. A sharp jump is not yet a
transition. Two signatures separate a phase transition from a threshold that
only looks sharp at the sizes measured:

* **The pseudo-critical point sharpens with size.** Each brain has its own
  onset -- the weakest rate at which its own distinct completion exceeds one
  half at some load of at least 32 items. At a transition the spread of these
  onsets across brains shrinks as n grows and their mean converges.
* **Critical slowing down.** The read-out's relaxation time grows on
  approach to the onset from above. A probe before registering (5 brains,
  (2000, 60, 0.5), 200 items, 32 frozen rounds) showed the read-out ends in a
  2-cycle as often as at a fixed point: at beta = 0.1, 52% at a fixed point
  and 92% at period <= 2 by round 31; at the onset rate (0.0604), 4% and 32%
  -- most read-outs there reach no short orbit at all. Settling is therefore
  defined as the first round whose winner set equals the one TWO rounds
  before (a fixed point or a 2-cycle), and the share that never settles
  within 32 rounds is reported.

**Seen before registering:** Amendment 18's record and the phase diagram;
the settling probe above; a smoke run (VOID: 3 brains, cap 32, two rates
each at (2000, 60, 0.5) and (16000, 60, 0.5), 0.17-0.18 theta), whose
read-outs, scored by the earlier fixed-point definition, never settled
within 32 rounds -- the reason for the period-2 definition.

### Protocol

`research/experiments/memory_criticality.py` (`python -m research.runner
criticality`), seeds 282 to 301 (new brains), one run from a worktree pinned
at the commit registering this amendment. The refracted AssemblyMemory
(0.5 beta, T = 8, w_max 20, arm B, ungated) at four cells of fixed fan-in
k p = 30, p = 0.5, k = 60: n = 2000, 4000, 8000, 16000. Each is swept over
theta x 0.14 x 2^(j/24) to 0.22 theta (24 rates to the octave, 16 rates).
Distinct completion and capacity as in Amendments 13 to 21; checkpoints from
M = 2, no stop before M = 32; cap 3 C_pred + 256 with C_pred = 0.0135 d^1.51
(Amendment 21); a rate that never completes stores to max(8192, 2 C_pred).
At every checkpoint every sampled cue is also read for 32 frozen rounds,
separately from the registered 8-round read, for its settling round (the
first round equal to the one two before; 33 if none) and whether it settles.

A brain's onset is read from the record's per-seed values; the grid resolves
onsets to about 0.005 theta (one step near 0.17 theta), so spreads at that
floor are not distinguished. A rate's settling time is the mean settling round
over the checkpoints inside its distinct-completion window.

    python -m research.runner criticality \
        --registration research/notes/memory/PREREG_refraction_memory.md \
        --tag criticality-20261003 --seeds 282 ... 301

### Bars

    CV  THE INSTRUMENT. The best capacity at (4000, 60, 0.5) lies within 15%
        of Amendment 18's 1597. Failure voids F1 to F3.
    F1  THE ONSET SHARPENS. The across-brain standard deviation of the onset
        (in units of theta) does not rise by more than 10% from one n to the
        next, and at n = 16000 it is at most 0.6 of its value at n = 2000.
    F2  THE ONSET CONVERGES. The mean onset lies in [0.13, 0.21] theta at
        every n, and its value at n = 16000 lies within 10% of its value at
        n = 8000.
    F3  THE READ-OUT SLOWS AT THE ONSET. At every n, the settling time at
        the onset rate (the weakest rate whose capacity reaches 32 items) is
        at least 1.5 times the settling time half an octave above it.

Reported, not judged: each rate's share of read-outs that never settle,
by n.

### Interpretation, stated now

* F1 to F3 pass: the recall onset behaves as a phase transition -- a
  pseudo-critical point that sharpens and converges with size, and a
  relaxation time that grows on approach; 0.17 theta is a critical
  coupling, not a fitted threshold, and the next step is its exponents.
* F1 and F2 pass, F3 fails: a sharpening threshold without slowing -- a
  first-order-like jump rather than a continuous transition.
* F1 fails: the onset's spread does not shrink with size at this fan-in;
  the jump is a threshold of the finite system.
* A failed bar is recorded as failed and not moved after the data.

The run is UNJUDGED until CV and F1 to F3 are evaluated and recorded below.
