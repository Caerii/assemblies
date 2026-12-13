
### Amendment 22 result (2026-10-03): VOID, the stop rule cut recognition short

The run (from d2f6d75e, seeds 242 to 261) was stopped after two of seven
cells, its log kept
([log](../../results/logs/recognition-20261003-void.log); the reservation
`recognition-20261003` holds no record). The instrument was defective. A
store stops once a stop metric has been above 0.5 and then at or below it at
two checkpoints from M = 32; but with M items stored, rank-1 is right with
probability 1/M by chance -- the 0.5 bar at M = 2 -- and with twenty brains
the mean reached 0.53 at M = 2 on some rates. That chance reading armed the
stop, the next readings fell below 0.5 as chance does, and the store ended
at M = 32, before a recognition window that opens only after thousands of
items. The log shows it: at (4000, 20, 0.5) rank-1 read 109253 at beta 0.017
and 2 at 0.024, 0.034 and 0.048, then 13515 at 0.068. A probe on the same
brains confirmed the cause: at (4000, 20, 0.5), beta 0.024, the store under
the registered rule ended at 32 items with no window; with no reading before
M = 32 allowed to arm the stop, it ran to 98304 items and found recognition
between 5081 and 60113 stored items. Distinct completion is not affected (it
needs 0.8 recovery, which chance does not give). Nothing of Amendment 22 is
judged.

The same stop rule ran Amendment 20's stores; its registered R bars read
rank-1 at the recall-optimal write, whose windows open from the first items,
and stand, but its post hoc readings of recognition at its own best write
may be underestimates where a chance reading stopped a store early.

## Amendment 23 (2026-10-03, before running): recognition and recall, each at its own best write, with a stop rule chance cannot arm

Registered before any run of this amendment. Amendment 22's question,
protocol and bars (QV, Q1, Q2, Q3), unchanged but for the instrument, on new
brains (seeds 262 to 281): `memory_recognition.py` protocol version 2.

* No reading before M = 32 arms the stop (`seen_from` = 32), where chance
  rank-1 is at most 1/32.
* Recognition's load window is read from the checkpoints at M >= 32; a
  rank-1 reading at fewer items is chance-level and is not a capacity.

**Seen before registering:** Amendment 22's two VOID cells and the probe
above (at (4000, 10, 0.5) recognition read 81366 items at beta 0.034 and
chance-level below 0.024; at (4000, 20, 0.5), with the corrected rule, a
window from 5081 to 60113 items at beta 0.024).

    python -m research.runner recognition \
        --registration research/notes/memory/PREREG_refraction_memory.md \
        --tag recognition-20261003-a23 --seeds 262 ... 281

The run is UNJUDGED until QV and Q1 to Q3 are evaluated and recorded below.
