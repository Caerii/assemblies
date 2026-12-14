
### Amendment 23 result (2026-10-03)

One run from a worktree pinned at 2e9ee09a, seeds 262 to 281:
[record](../../results/runs/memory.recognition/recognition-20261003-a23/results.json),
[log](../../results/logs/recognition-20261003-a23.log). Each capacity at its
own best rate over the cell's grid (none censored at the cap):

    cell (n, k, p)     k p  recognition (rate, /theta)   recall (rate, /theta)   ratio
    (4000, 10, 0.5)    5    81290 (0.034, 0.037)         1350 (0.192, 0.211)     60.2
    (4000, 20, 0.5)    10   109640 (0.017, 0.026)        1292 (0.136, 0.211)     84.8
    (4000, 40, 0.5)    20   51316 (0.012, 0.026)         1339 (0.096, 0.211)     38.3
    (4000, 80, 0.5)    40   27917 (0.006, 0.019)         1299 (0.068, 0.211)     21.5
    (4000, 160, 0.5)   80   12521 (0.003, 0.013)         837 (0.048, 0.211)      15.0
    (2000, 40, 0.5)    20   39578 (0.004, 0.010)         458 (0.096, 0.220)      86.3
    (8000, 40, 0.5)    20   83381 (0.024, 0.051)         4133 (0.096, 0.203)     20.2

    QV  THE INSTRUMENT                                                PASS
        recall at (4000, 40, 0.5): 1339 against Amendment 19's 1473 (-9%).
    Q1  RECOGNITION OUTRUNS RECALL                                    PASS
        ratio 15.0 to 86.3 at every cell (bar: >= 2).
    Q2  THE GAP WIDENS AS FAN-IN FALLS                                FAIL
        Spearman of the ratio with k p over the k sweep: -0.90 (bar: <=
        -0.9, met); ratio at k = 10 over k = 160: 60.2 / 15.0 = 4.0 (bar:
        >= 5, missed) -- the ratio peaks at k = 20 (84.8), not k = 10.
    Q3  RECOGNITION WANTS A WEAKER WRITE                              PASS
        recognition's best rate is 1/40 to 1/6 of recall's at every cell.

**Reading.** At their own best writes the refracted area holds 15 to 86
times as many items for recognition as for recall, and recognition's best
write is six to forty times weaker -- below the int8 range the earlier
studies could reach. The same circuit is two memories, chosen by how hard
it is written. Below recognition's onset nothing is recognised (rank-1 at
chance); at its onset recognition jumps to its maximum and then declines
as the write strengthens -- the same cliff-then-decline that recall shows at
its own onset (Amendment 18), at a write several times weaker. The gap
widens as fan-in falls overall (Spearman -0.90) but not monotonically at the
sparse end, so Q2 fails.

**Seen in the record, not registered.** At the constant in-degree of the k
sweep (d = 2000) the two memories follow different laws. Recall stays put
(1292 to 1350 over k = 10 to 80), as Amendment 21's in-degree law says.
Recognition halves with each doubling of k from k = 20 (109640, 51316,
27917, 12521): it scales with n/k, the area's sparsity, not with d. And its
best write falls as 1/k (0.034, 0.017, 0.012, 0.006, 0.003 for k = 10 to
160): k beta, the total plasticity an item spends, is roughly constant
(0.3 to 0.5) at recognition's optimum, where recall's optimum is a fixed
fraction of the convergence threshold.
