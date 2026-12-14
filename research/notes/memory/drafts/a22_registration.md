
## Amendment 22 (2026-10-03, before running): recognition and recall, each at its own best write

Registered before any run of this amendment. Amendment 20 compared
recognition (rank-1: the recall lies nearer the cued item than any other
stored item) with recall (distinct completion) at the RECALL-optimal write.
Read after its bars, its record showed recognition's own best write at the
bottom of its grid (0.026 to 0.045), where int8 counts stopped the grid, and
there recognition held at least 32768 items (the cap) at k p <= 10 against
about 1300 for recall, falling to 2511 at k p = 80. int16 counts (a38c1977)
now let the write go as weak as needed. A probe before registering (20
brains, (4000, 10, 0.5)): at beta = 0.0015 and 0.0042 rank-1 starts at
0.50 to 0.53 with two items stored -- chance for two -- and decays as chance
does; recognition does not form at so weak a write, so its optimum, if
interior, lies between ~0.004 and the 0.026 to 0.045 above.

A rank-1 reading of a few items is chance: with M items stored a random
recall is rank-1 with probability 1/M, which is the 0.5 bar at M = 2. The
stop rule's guard (no stop decision before M = 32) and the cap-scale
capacities measured here keep that floor far below every bar.

**Seen before registering:** the records and readings above; a smoke run
(VOID: 3 brains, cap 32, two rates each at (4000, 10, 0.5) and (4000, 160,
0.5)): rank-1 reached the cap of 32 at 0.21 theta in both cells and was 0 at
the weak rates (0.026 and 0.053 theta); distinct completion reached 32 at
(4000, 160, 0.5), 0.21 theta, and 0 elsewhere.

### Protocol

`research/experiments/memory_recognition.py` (`python -m research.runner
recognition`), seeds 242 to 261 (new brains), one run from a worktree pinned
at the commit registering this amendment. The refracted AssemblyMemory
(0.5 beta, T = 8, w_max 20, arm B, ungated, the capacity study's stimuli),
int16 counts wherever a rate's clip binds past count 127, at seven cells:

    the k sweep:  n = 4000, p = 0.5, k = 10, 20, 40, 80, 160 (k p 5 to 80;
                  the in-degree d = 2000 throughout)
    the n sweep:  k = 40, p = 0.5, n = 2000, 8000 (d = 1000, 4000)

each swept over beta = 0.0015 x 2^(j/2) up to 0.30 theta, theta = sqrt((1 -
p) ln n / (p k)) (12 to 16 rates). A store runs until both rank-1 and
distinct completion have been above 0.5 and then at or below it twice, to a
cap of 131072 items (32768 at k >= 80); a rate on which neither rises stops
at 8192; checkpoints from M = 2; no stop before M = 32. Each metric's
capacity is its best over the cell's grid, each at its own rate; the RATIO
is recognition's capacity over recall's.

    python -m research.runner recognition \
        --registration research/notes/memory/PREREG_refraction_memory.md \
        --tag recognition-20261003 --seeds 242 ... 261

### Bars

    QV  THE INSTRUMENT. Recall's best capacity at (4000, 40, 0.5) lies
        within 15% of Amendment 19's 1473. Failure voids Q1 to Q3.
    Q1  RECOGNITION OUTRUNS RECALL. At every cell the ratio is at least 2.
    Q2  THE GAP WIDENS AS FAN-IN FALLS. Over the five k-sweep cells the
        Spearman correlation of the ratio with k p is at most -0.9, and the
        ratio at k = 10 is at least 5 times the ratio at k = 160.
    Q3  RECOGNITION WANTS A WEAKER WRITE. At every cell recognition's best
        rate is at most half of recall's.

Reported, not judged: whether recognition's optimum is interior or at the
grid's floor; recognition's capacity against d over the n sweep; censoring
at the cap (a lower bound, marked).

### Interpretation, stated now

* Q1 to Q3 pass: the same refracted area is two memories, and which one it
  is depends on how hard it is written: a weak write makes it a recognition
  memory of far greater capacity than the recall memory a stronger write
  makes it, and the less fan-in it has, the more it is the former.
* Q1 and Q3 pass, Q2 fails: recognition outruns recall at its own weaker
  write, but by a margin that does not depend on fan-in.
* Q1 fails: at their own optima the two capacities are close; Amendment 20's
  gap was the cost of reading recognition at recall's write.
* A failed bar is recorded as failed and not moved after the data.

The run is UNJUDGED until QV and Q1 to Q3 are evaluated and recorded below.
