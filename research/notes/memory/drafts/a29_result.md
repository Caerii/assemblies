
### Amendment 29 result (2026-10-07)

One run from a worktree pinned at 9b55949a, seeds 382 to 401:
[record](../../results/runs/memory.recovery/recovery-20261007/results.json),
[log](../../results/logs/memory-recovery-20261007.log). Length limits
(elements) by recovery time tau (writing rounds):

    tau           0     1     2     4     8     16    32    64    128   256   512   inf
    (2000,60)     43    69    107   153   305   553   673   616   473   558   589   529
    (4000,60)     208   233   305   431   747   1219  1738  2309  1685  1184  560   506
    (8000,60)     861   1132  1218  1579  1871  3444  4872  6890  6838  3825  576   264
    (4000,30)     591   621   751   861   1218  1722  2422  2462  2325  1380  331   302

    B1  RECOVERY BEATS BOTH ENDS                                       FAIL
        best / max(Hebbian, cumulative): 1.27 at (2000, 60); 4.6, 8.0 and
        4.2 at the other three (bar >= 2 at every cell).
    B2  THE OPTIMUM IS INTERIOR                                        PASS
        best tau 32 at (2000, 60), 64 at the other three.
    B3  THE UPPER EDGE SCALES WITH n/k                                 FAIL
        edge 15 n/k at (2000, 60) (the limit never falls below half its
        best); 3.8, 1.9 and 1.9 n/k at the other three (band [0.5, 4]).
    B4  THE LIMIT AT THE BEST tau GROWS AS (n/k)^2                     FAIL
        best / (n/k)^2 = 0.61, 0.52, 0.39, 0.14 (spread 4.4, bar 1.5).

**Reading.** A refraction that recovers lengthens the sequence one area can
recall by itself severalfold over both ends, with the best recovery time
interior at every cell: an 8000-neuron area replays a single chosen sequence
of about 6900 elements whole from half of its first, where the unrefracted
area holds 861 and the never-recovering bias 264. The limit rises from the
Hebbian end as recovery slows, peaks at tau = 32 to 64 writing rounds, and
falls back toward the tiling deadline once recovery is slower than a few
n/k. The densest code (n/k = 33) is the exception the bars record: its
never-recovering bias already survives its wraps (Amendment 28), so recovery
there buys only 1.27 times, and its limit plateaus instead of falling (B1,
B3 fail there and only there).

B4 fails because the best limit does not follow (n/k)^2. Post hoc, it follows
the in-degree d = n p: the two cells with d = 2000 hold 2309 and 2462 (n/k 67
and 133), the two with n/k = 133 hold 2462 and 6890 (d 2000 and 4000).
Against Amendment 21's in-degree law for the attractor memory,
0.0135 d^1.51, the best limits are 1.47, 1.77, 1.86 and 1.89 times it: at its
best recovery time the area holds sequences on the attractor memory's
synapse budget, at about one and a half to two times its constant. A
registration on new cells would make that a claim. The best tau does not
scale with n/k (32 to 64 over a fourfold range of n/k); the upper edge
(256 at the three sparse cells) does not either, beyond the bars' band.
