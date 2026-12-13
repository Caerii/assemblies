
### Amendments 19 and 20 result (2026-10-02)

One run from the worktree pinned at b72d1b02, the registered seeds 182 to
201, 10 minutes:
[record](../../results/runs/memory.regimes/regimes-20261002-r3/results.json),
[log](../../results/logs/onset-regimes-20261002-r3.log) (after Amendment
18's lines). **Disclosed:** an attempt from feb649de (`regimes-20261002-r2`)
was stopped during its first cell when Amendment 18's run beside it failed;
its reservation is kept. Each cell's capacity is its best distinct-completion
capacity over its grid; rank-1 at 32768 is the cap (a lower bound, marked *);
R is rank-1 over distinct capacity, both at the cell's recall-optimal rate:

    cell (n, k, p)      k p  floor  distinct (rate)    rank-1 at own best    R
    (4000, 10, 0.5)     5    below  1314 (0.180)       32768* (0.036)        2.97
    (4000, 14, 0.5)     7    below  1148 (0.152)       32768* (0.031)        4.19
    (4000, 20, 0.5)     10   below  1513 (0.128)       32768* (0.031)        3.22
    (4000, 28, 0.5)     14   below  1383 (0.108)       29175 (0.031)         3.51
    (4000, 40, 0.5)     20   below  1473 (0.090)       19880 (0.031)         2.87
    (4000, 56, 0.5)     28   above  1392 (0.076)       14732 (0.026)         2.60
    (4000, 80, 0.5)     40   above  1468 (0.057)       9959 (0.026)          2.46
    (4000, 112, 0.5)    56   above  1239 (0.054)       5182 (0.031)          1.97
    (4000, 160, 0.5)    80   above  1059 (0.040)       2511 (0.026)          1.67
    (2000, 20, 0.5)     10   below  508 (0.122)        14368 (0.029)         3.61
    (8000, 20, 0.5)     10   below  3222 (0.149)       32768* (0.045)        3.12
    (10000, 100, 0.01)  1    below  0                  114 (0.342)           --
    (10000, 200, 0.01)  2    below  3 (0.336)          179 (0.203)           44.9
    (10000, 400, 0.01)  4    below  52 (0.423)         207 (0.144)           1.08
    (10000, 800, 0.01)  8    below  40 (0.237)         137 (0.102)           1.43

    XV  THE INSTRUMENT                                                PASS
        1473 against 1452 at (4000, 40, 0.5); 1468 against 1312 at
        (4000, 80, 0.5) (+12%).
    X1  FLAT BELOW THE FLOOR                                          FAIL
        1314, 1148, 1513, 1383, 1473 at k = 10 to 40 (mean 1366): k = 14
        lies 16% below the mean (bar: 15%).
    X2  LINEAR IN n BELOW THE FLOOR                                   FAIL
        508, 1513, 3222 at n = 2000, 4000, 8000: x2.98 and x2.13 per
        doubling (bar: 1.6 to 2.5); n-exponents 1.58 and 1.09.
    X3  FALLING WITH k ABOVE THE FLOOR                                FAIL
        1392, 1468, 1239, 1059 at k = 56, 80, 112, 160: not strictly
        decreasing (k = 56 to 80 rises), though k = 160 is 0.76 of k = 56.
    R1  THE GAP GROWS AS FAN-IN FALLS                                 PASS
        Spearman of R with k p over the nine k-sweep cells: -0.883 (bar:
        <= -0.7); R 2.9 to 4.2 below the floor, 1.7 to 2.6 above it.
    R2  RECALL NEEDS FAN-IN, RECOGNITION DOES NOT                     PASS
        PNAS family: rank-1 114, 179, 207, 137 items at k p = 1, 2, 4, 8;
        distinct completion 0 at k p = 1 and 40 at k p = 8.
    R3  THE DIVERGENCE IS LARGE                                       FAIL
        R(k = 10) / R(k = 160) = 2.97 / 1.67 = 1.78 (bar: >= 3).

**Reading (Amendment 19).** Capacity does not change law at the floor as
registered. What the k sweep shows instead is that at fixed n and p, a
memory written at its own best rate stores nearly the same number of items
whatever its assembly size: 1059 to 1513 over a sixteen-fold range of k
(k p 5 to 80), falling only at the largest assemblies, where the synapse-
count form n^2 p / (k ln(n/k)) would fall about thirty-fold and (n/k)^2
256-fold. Below the floor, capacity grows faster than linearly in n
(exponent 1.6, then 1.1). Amendment 17's three-point flatness was the low
end of this near-flat line, not a regime of its own.

**Reading (Amendment 20).** Recognition and recall dissociate, and the
dissociation deepens as fan-in falls (R1), though by less than registered
at the recall-optimal write (R3: 1.8-fold, not 3). In the PNAS family recall
appears only from k p = 4, while recognition holds 114 to 207 items from
k p = 1 (R2): the parameters the published simulations use are a
recognition memory.

**Seen in the record, not registered.** Read each at its OWN best write,
the two capacities part far more than R shows: recognition's best write is
much weaker (0.03 to 0.05 against recall's 0.04 to 0.18), and there it
holds at least 32768 items (the cap) at k p <= 10, 29175 at k p = 14, and
falls to 2511 at k p = 80 -- at least 25 times recall's capacity below the
floor against 2.4 times at k p = 80. A weakly connected memory written
weakly is a vast recognition memory and a modest recall memory; the same
memory written for recall gives up most of its recognition. Registering
the two capacities each at its own optimum, with a cap high enough not to
censor recognition, is what this points to.
