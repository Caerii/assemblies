
### Amendment 6 result (2026-10-02)

Three runs from a worktree pinned at 0d2c58ad, the registered seeds 222 to
241:
[p = 0.025](../../results/runs/aligner.word-capacity-regime/word-capacity-regime-p0025-20261002/results.json),
[p = 0.05](../../results/runs/aligner.word-capacity-regime/word-capacity-regime-p005-20261002/results.json),
[p = 0.1](../../results/runs/aligner.word-capacity-regime/word-capacity-regime-p01-20261002/results.json),
[log](../../results/logs/word-capacity-regime-20261002.log). Best
vocabulary V* (its plasticity) and the runner-up, by n_LEX p:

    cell, p        n p   best (rate)      second (rate)
    A, 0.025       25    117.7 (0.8)      114.3 (0.4)
    F, 0.025       35    158.8 (0.8)      156.6 (0.4)
    B, 0.025       50    193.8 (0.4)      172.0 (0.8)
    A, 0.05        50    109.5 (0.8)      95.8 (0.4)
    G, 0.025       70    232.4 (0.2)      225.8 (0.4)
    F, 0.05        70    133.6 (0.4)      131.7 (0.8)
    C, 0.025       100   298.7 (0.2)      296.7 (0.05)
    B, 0.05        100   185.7 (0.05)     162.1 (0.4)
    A, 0.1         100   83.8 (0.1)       71.7 (0.4)
    G, 0.05        140   314.5 (0.05)     266.8 (0.1)
    F, 0.1         140   152.1 (0.05)     143.7 (0.1)
    C, 0.05        200   498.0 (0.05)     330.7 (0.1)
    B, 0.1         200   310.6 (0.05)     227.1 (0.1)
    G, 0.1         280   536.1 (0.05)     490.9 (0.025)
    C, 0.1         400   791.5 (0.025)    711.5 (0.05)

    EV  THE INSTRUMENT                                                PASS
        at p = 0.05, beta = 0.1: B 161.4 against 154.2 (+5%), C 330.7
        against 333.9 (-1%).
    E1  THE BOUNDARY                                                  PASS
        best plasticity 0.4 to 0.8 at every n p <= 50; 0.025 to 0.05 at
        every n p >= 200.
    E2  n_LEX p, NOT n OR p                                           FAIL
        within a factor of two at n p = 50 (0.4, 0.8), 70 (0.2, 0.4), 140
        (0.05, 0.05) and 200 (0.05, 0.05); at n p = 100 the best rates are
        0.2, 0.05 and 0.1 (a factor of four).

**Reading.** The lexicon has two plasticity regimes and the boundary
between them is set by n_LEX p, the number of lexical neurons each feature
neuron samples: below ~70 it learns best with the strongest write and
more connections do not buy vocabulary; from ~140 it learns best with a
weak write, and vocabulary grows with p (B 194 -> 186 -> 311, C 299 -> 498
-> 792 as p doubles; a cell's best V* rises across the boundary and then
grows). E2 fails exactly at the boundary, n p = 100, and the record shows
why: there the two optima coexist -- cell C at p = 0.025 has a strong-write
peak (298.7 at 0.2) and a weak-write peak (296.7 at 0.05) within 1% of each
other, and which one wins at n p = 100 depends on the cell. The regime
change is a switch between two optima, not one optimum sliding.
