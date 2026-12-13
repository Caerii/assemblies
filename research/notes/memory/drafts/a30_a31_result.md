
### Amendment 30 result (2026-10-07)

One run from a worktree pinned at 6fc3c85a, seeds 402 to 421:
[record](../../results/runs/memory.context/context-20261007/results.json),
[log](../../results/logs/memory-context-20261007.log). Shared-state overlap
across the two sequences, and brains (of 20) with both branches right:

    case (tau / m / G)    (4000, 60, 0.5)    (8000, 60, 0.5)
    0 / 16 / 0            0.865, 0           0.826, 0
    33 / 1, 4, 16 / 0     <= 0.016, 20       <= 0.004, 20
    inf / 1, 4, 16 / 0    0.000, 20          0.000, 20
    33 / 1 / 600          0.109, 20          0.094, 20
    33 / 4 / 600          0.224, 20          0.205, 20
    33 / 16 / 600         0.668, 0           0.701, 0
    inf / 16 / 600        0.462, 12          0.134, 20

    C1  REFRACTION CODES THE SHARED ELEMENTS APART                     PASS
        overlap <= 0.016 and 20 of 20 brains right, every m, both
        refractions, both cells.
    C2  WITHOUT REFRACTION THE CONTEXT IS LOST                         PASS
        m = 16: overlap 0.865 and 0.826, 0 of 20 right.
    C3  THE SEPARATION IS LARGELY RECENCY                              FAIL
        overlap 0.094 and 0.109 at m = 1 (bar >= 0.15 at every m); 0.21 to
        0.22 at m = 4, 0.67 to 0.70 at m = 16.

**Reading.** Written back to back, a repeated run of elements gets a new code
in the second sequence -- overlap at most 0.016 across m = 1 to 16 -- and every
brain ends each sequence on its own continuation; without refraction the
codes converge (0.83 to 0.87 at m = 16) and no brain does. After 600
unrelated elements, with a refraction that recovers over 33 rounds, the
separation is partly gone, and how much depends on the length of the shared
run: one shared element stays nearly apart (0.09 to 0.11, below C3's bar,
all brains right), four overlap about 0.2 (all right), sixteen converge
(0.67 to 0.70, none right). Context after recovery is carried by the
previous state, which holds for a few shared elements and is lost over
sixteen. The never-recovering bias keeps more separation over the gap
(0.13 at (8000, 60), 0.46 at (4000, 60), where 600 elements tile the area
several times). C3 is recorded as failed.

### Amendment 31 result (2026-10-07)

One run from a worktree pinned at 6fc3c85a, seeds 422 to 441:
[record](../../results/runs/memory.bidirectional/bidirectional-20261007/results.json),
[log](../../results/logs/memory-bidirectional-20261007.log). Mean replay
fractions:

    r    read               (4000, 60, 0.5)   (8000, 60, 0.5)
    0    forward_masked     1.00              1.00
         backward_lri       0.00              0.00
    1    backward_lri       0.01              0.00
    2    forward_masked     0.01              0.01
         forward_lri        0.08              0.25
         backward_lri       1.00              1.00
         middle_backward    1.00              1.00
         middle_forward     0.10              0.29
    3    forward_lri        0.02              0.08
         backward_lri       1.00              1.00
         middle_forward     0.03              0.14

    R1  THE FORWARD WRITE IS FORWARD ONLY                              PASS
    R2  ONE REVERSE COUNT IS TOO WEAK                                  PASS
        backward 0.01 and 0.00 at r = 1.
    R3  WITH TWO COUNTS AND LRI, BOTH WAYS FROM ANYWHERE                FAIL
        backward and middle-backward 1.00 at r = 2, 3; forward and middle-
        forward 0.02 to 0.29.
    R4  WITHOUT LRI THE TWO-WAY CHAIN HAS NO DIRECTION                 PASS
        forward_masked 0.01.

**Reading.** Reverse links written twice or three times give backward recall
from the end and from the middle on every brain (1.00), with LRI vetoing the
state just left. But the forward direction then fails, with LRI and without:
the forward links carry about one write (1.35 counts on average, Amendment
31's probe) against the reverse links' two or three, and the replay follows
the stronger set. The probe that motivated R3 had written EXTRA forward
counts as well (forward +1 or +2 against reverse 2 or 3) and replayed both
ways; the registered design strengthened the reverse links alone, which the
probe had not tested at L = 200 (the smoke's L = 24 passed). The reading the
data support: LRI steers a two-way chain only when both directions are
written comparably strongly; it cannot make a weaker direction win against a
stronger one. R3 is recorded as failed and not moved.
