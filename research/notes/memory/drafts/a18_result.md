
### Amendment 18 result (2026-10-02)

One run from a worktree pinned at b72d1b02 (this registration, 9fa58851,
plus two engine changes that replay committed studies exactly: launches
sized against the card's free memory, and in-place compaction when a sweep
drops its finished rates), the registered seeds 162 to 181, 9 minutes:
[record](../../results/runs/memory.onset/onset-20261002-r3/results.json),
[log](../../results/logs/onset-regimes-20261002-r3.log).
**Disclosed:** two earlier attempts on the same seeds were stopped. The
first (tag `onset-20261002`, from 9fa58851) paged GPU memory to system RAM
and was stopped after two cells
([log](../../results/logs/onset-20261002-aborted.log)); the second
(`onset-20261002-r2`, from feb649de) ran out of memory when dropping
finished rates at (8000, 120, 0.5)
([log](../../results/logs/onset-regimes-20261002-r2-failed.log)). Their
reservations are kept. Every line the earlier attempts printed is
reproduced exactly by this run.

theta = sqrt((1 - p) ln n / (p k)); the onset is the weakest rate of the
twelve-to-the-octave grid that completes at least 32 distinct items; its
lower edge is the load at which that rate's completion window opens:

    cell (n, k, p)      k p  onset/theta  lower edge  best   best/theta  best/onset
    (2000, 60, 0.5)     30   0.170        295         507    0.180       1.060
    (4000, 60, 0.5)     30   0.170        714         1597   0.180       1.059
    (4000, 80, 0.5)     40   0.170        614         1435   0.180       1.060
    (4000, 160, 0.5)    80   0.170        158         1083   0.180       1.060
    (8000, 120, 0.5)    60   0.170        1098        4243   0.202       1.190
    (8000, 240, 0.25)   60   0.180        17          1160   0.214       1.189
    (4000, 10, 0.5)     5    0.180        961         1561   0.191       1.060
    (4000, 20, 0.5)     10   0.180        633         1554   0.180       1.000
    (8000, 100, 0.05)   5    0.160        none        199    0.285       1.782
    (8000, 200, 0.05)   10   0.160        3           185    0.254       1.587

    OV  THE INSTRUMENT                                                PASS
        best at (4000, 60, 0.5): 1597 against Amendment 17's 1589.
    O1  A UNIVERSAL ONSET                                             PASS
        every onset found, 0.160 to 0.180 theta; mean 0.171, coefficient
        of variation 0.041 (bar: [0.13, 0.21], CV <= 0.10).
    O2  THE DENSE ONSET IS LOAD-ASSISTED                              PASS
        at the six p = 0.5 cells the onset window opens at 158 to 1098
        stored items (bar: >= 64).
    O3  THE SPARSE ONSET IS IMMEDIATE                                 FAIL
        (8000, 100, 0.05) completes from the first checkpoint; (8000, 200,
        0.05)'s window opens at 3 items -- immediate in effect, but not
        "no lower edge" as registered.
    O4  THE DENSE OPTIMUM IS THE ONSET                                FAIL
        best/onset 1.000 to 1.060 at five of the six p = 0.5 cells (the
        best within one fine step of the onset); 1.190 at (8000, 120, 0.5),
        where the best is exactly three steps (2^(1/4)) above the onset and
        the grid's four-decimal rates make the ratio 1.1897 against the
        bar's 1.1892.
    O5  THE SPARSE OPTIMUM LIES ABOVE THE ONSET                       PASS
        best/onset 1.78 and 1.59 at the two p = 0.05 cells (bar: >= 1.4).

**Reading.** The weakest write under which the refracted memory completes
its items is a fixed fraction of the convergence threshold, 0.16 to 0.18
theta, at all ten cells: dense and sparse, above and below the floor, k p
from 5 to 80. The convergence threshold the assembly-calculus theorems
derive for projection is where completion begins -- the theorems' constant
sets the memory's operating point, everywhere this repository has measured
it.

What differs between regimes is not the onset but what happens above it,
and how the onset opens. In a dense area (p = 0.5) completion at the onset
needs LOAD: the first several hundred items stored at that rate do not
complete, later ones do (lower edges 158 to 1098; 295 and 714 at n = 2000
and 4000 with k p = 30, 1098 at n = 8000), and the best capacity sits within one fine step of the onset at five
of six cells. As p falls the load assistance vanishes -- 17 items at
p = 0.25, 0 to 3 at p = 0.05 -- and the best write moves up, 1.6 to 1.8
times the onset in the sparse cells. Amendment 17's T2 failure (the
sparse cells' optimum at 0.27 to 0.30 theta) is this: a universal onset,
with capacity that keeps rising above it in sparse areas. Amendments 13 to
17's "0.20 theta" was the dense onset seen through a coarse grid: 0.17,
one quarter-octave step below.

Two bars fail on their letter, not their substance, and are recorded as
failed: a 3-item lower edge where "none" was registered (O3), and a
rounding of 0.0005 at a best exactly 2^(1/4) above its onset (O4).
