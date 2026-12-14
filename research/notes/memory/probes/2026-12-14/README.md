# Exploratory probes, 2026-12-14: Willshaw and the delta rule on the refracted memory's circuit

Every probe here is EXPLORATORY: not registered, run on brains 900 to 902 (the probe range), and reported
only to explain why a registration is designed as it is, never to support a claim. Outputs are in
[logs/](logs/) as JSON (one file per run; the scripts print the tables below).

Question: the memory's capacity is read against Willshaw's `ln 2 (n/k)^2` in Amendment 9, but only as a
formula. What do a *measured* Willshaw write and the delta rule of DeltaNet (Yang et al. 2024,
`S_t = S_{t-1}(I - b k k^T) + b v k^T`, key `x/sqrt(k)`, value `x`) store on the SAME presence graph,
read by the SAME half cue and eight frozen k-WTA rounds, on iid random k-subsets?

| Probe | What it did | What it showed |
|---|---|---|
| `probe_baselines.py` | Willshaw (binary, with and without in-degree division), Amendment 9's `random` write (chain table, c counts), and one online delta pass at lr 0.25/0.5/1.0, rank-1 crossing, at (1000,30), (2000,60), (4000,60) | Willshaw's rank-1 falls through 0.5 between 0.45 and 0.8 of `(n/k)^2` (grid-limited; three cells); the chain write is non-monotone at low M (the known load window) and falls between 0.6 and 0.8 `(n/k)^2`; the delta rule read 1.000 at 3 to 5 times `(n/k)^2` at every lr |
| `probe_delta_ceiling.py` | the delta rule out to 64 `(n/k)^2`, a shuffled-rows control, post-hoc quantisation to 8/4/2/1 bits | delta rank-1 stayed 0.77 to 0.99 out to 71,111 items at n = 1000 (64 `(n/k)^2`; implausible for the weights' information, which the next probe explains); the shuffled-rows control read 0, 1 bit read 0 |
| `probe_delta_echo.py` | an UNTRAINED identity `W = I`, the delta rule with the diagonal of the presence graph removed, and a second reading: recovery of the UNCUED half of the item (chance k(k/2)/n/(k/2) = 0.030) | **rank-1 of the untrained identity is 1.000 at every M** (uncued recovery 0.013 to 0.021, i.e. chance). Delta with self-synapses learns the diagonal, so its rank-1 is the cue echoing back. Without the diagonal: uncued recovery 0.925 / 0.298 / 0.047 at M = 0.3 / 1 / 3 `(n/k)^2`, against Willshaw 0.811 / 0.032 / 0.036 |
| `probe_delta_lr.py` | delta learning rate 0.1/0.25/0.5/1.0/1.5, 1 and 3 passes, diagonal removed, uncued reading, at (1000,30) | lr 0.5 best at both pass counts (1 pass 0.646 / 0.279 at 0.5 / 1.0 `(n/k)^2`; 3 passes 0.990 / 0.309); every other lr read worse, so lr = 0.5 and passes 1 and 3 are fixed in advance |
| `probe_grid_check.py` | the study module's own `measure_cell` on (3000,60) and (4000,100) | (3000,60): Willshaw about 1531 vs formula 1733, refracted about 713 (0.47 of Willshaw); (4000,100): Willshaw about 1450 (1.31x formula), refracted about 525 (0.36x), delta arms still 0.88 to 0.98 at the last checkpoint, so the grids were extended (4x and 12x `(n/k)^2`) and the formula bar made a factor-2 band |

What this means for the registration (Amendment 56):

1. **Rank-1 with the cue still in the readout cannot separate storage from echo**: any map that keeps its
   input alive identifies the item from the 15 cue neurons alone (15 of 30 against about 1 expected by
   chance). The Amendment 9 write arms were not fooled in these probes (their rank-1 falls to 0 at high M); I did
   not test why, and a rule with free-scale weights is. The registered reading is therefore **rank-1 by overlap with the
   UNCUED half only** (the cue's own neurons do not count), with the untrained identity as a measured floor
   arm that must read chance.
2. Self-synapses are removed from the presence graph for every arm that is compared (the diagonal is the
   cheapest way to echo), and the diagonal-allowed delta rule is kept as a labelled control.
3. Weight precision is the other axis: float32 delta weights, A9's 4-bit counts and Willshaw's 1 bit hold
   very different numbers of bits per synapse; every ceiling is reported per bit stored.

Disclosed to the registration under "Seen before registering": every number in the table above.
