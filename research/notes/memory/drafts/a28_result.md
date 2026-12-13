
### Amendment 28 result (2026-10-06)

One run from a worktree pinned at 2d86e0d6, seeds 362 to 381:
[record](../../results/runs/memory.tiling/tiling-20261006/results.json),
[log](../../results/logs/memory-tiling-20261006.log). L = 4 n/k elements:

    cell (n, k, p)     n/k    fresh share at 0.9 / 1.0 / 1.1 n/k   refracted breaks (brains)              refracted   reset
    (2000, 60, 0.5)    33.3   0.95 / 0.48 / 0.03                   none in 132 steps (20 of 20 complete)  1.00        1.00
    (4000, 60, 0.5)    66.7   0.98 / 0.57 / 0.00                   65-68 (5), 132-134 (3), 199-203 (3)    0.70        1.00
    (8000, 60, 0.5)    133.3  0.99 / 0.48 / 0.00                   128-142 (19), 264 (1)                  0.26        1.00
    (4000, 30, 0.5)    133.3  0.99 / 0.47 / 0.00                   125-138 (11), 261-267 (8), 398 (1)     0.37        1.00

(last two columns: mean replay fraction, first-break step over L - 1)

    D1  THE SEQUENCE TILES THE AREA                                    PASS
        fresh share >= 0.95 up to 0.9 n/k and <= 0.10 from 1.1 to 1.5 n/k
        at every cell.
    D2  REPLAY BREAKS ON THE DEADLINE                                  PASS
        49 of 51 breaking brains within max(0.05 n/k, 2) steps of a
        multiple of n/k (96%; bar 80%).
    D3  A RECOVERING BIAS REMOVES THE DEADLINE                         PASS
        reset arm 1.00 at every cell -- every brain replays all 4 n/k
        elements, 532 at the sparse cells -- against 0.26 and 0.37
        refracted at n/k = 133.

**Reading.** A refracted area writes a single sequence onto neurons that
have never fired until none are left: the sequence tiles the area exactly,
element n/k is half fresh, and from there on every new state reuses
neurons. Replay breaks at the wraps -- at one, two or three times n/k, within
two steps -- and almost never elsewhere. The deadline is set by the code's
sparsity alone: the same 133 at (8000, 60) and (4000, 30), whose in-degrees
differ twofold. A bias that recovers -- zeroed every n/(2k) elements --
removes the deadline at every cell; the refracted area then replays
sequences of 532 elements whole, where refraction alone breaks at 130.
The never-decaying bias of the reference RefractedArea is the limit of its
sequence memory, and a finite adaptation time constant lifts it. The
densest code (n/k = 33) survives its wraps on every brain.

This resolves Amendment 27's L4 failure: the refracted limit fell with n at
fixed k because the deadline n/k grows more slowly than the Hebbian
limit's p (n/k)^2, and at n/k = 133 the first wrap comes before the
Hebbian cliff.
