
### Amendment 21 result (2026-10-02)

One run from a worktree pinned at b6e9ca41, the registered seeds 202 to
221:
[record](../../results/runs/memory.degree-law/degree-law-20261002/results.json),
[log](../../results/logs/degree-law-20261002.log). Best distinct-completion
capacity over each cell's grid against the prediction 0.0135 d^1.51:

    cell (n, k, p)      d      n/k   best    predicted  ratio
    (2500, 25, 0.4)     1000   100   417     457        0.911
    (5000, 100, 0.2)    1000   50    439     457        0.960
    (3000, 15, 0.5)     1500   200   971     844        1.150
    (6000, 60, 0.25)    1500   100   811     844        0.961
    (12000, 240, 0.125) 1500   50    944     844        1.119
    (6000, 30, 0.5)     3000   200   2871    2403       1.195
    (12000, 240, 0.25)  3000   50    2739    2403       1.140
    (12000, 60, 0.5)    6000   200   8605    6845       1.257
    (4000, 60, 0.5)     2000   67    1608    (instrument: 1597)

    DV  THE INSTRUMENT                                                PASS
        1608 against Amendment 18's 1597.
    D1  THE PREDICTION                                                FAIL
        seven of eight new cells within 25% (0.91 to 1.20); the cell at
        d = 6000, beyond every in-degree measured before, reads 1.257.
    D2  THE IN-DEGREE ALONE                                           PASS
        d = 1000: 417, 439 (n/k 100, 50); d = 1500: 971, 811, 944 (n/k 200,
        100, 50); d = 3000: 2871, 2739 (n/k 200, 50) -- each within 20% of
        its group's mean (largest deviation 11%).
    D3  THE EXPONENT                                                  FAIL
        slope of log C on log d over the eight new cells: 1.669 (bar:
        1.35 to 1.65).

**Reading.** The central claim holds: at equal in-degree the capacity is
the same whatever the assembly size and however n and p combine to give d
-- with n/k varying fourfold at d = 1500, the three cells agree within 11%,
where (n/k)^2 would differ sixteenfold. What a refracted area written at its
best rate can store is set by how many synapses each neuron receives from
it. The registered law's numbers are slightly off: capacity grows a little
faster than d^1.51 (1.67 over the new cells), so the fixed prediction
undershoots by 26% at d = 6000, just outside its band. The in-degree law is
adopted in form, not in its fitted constants.

**Seen in the record, not registered.** Refitted on every cell measured
with d >= 1000 (55 cells from Amendments 13 to 21): C = 0.0099 d^1.554,
residual x1.15.
