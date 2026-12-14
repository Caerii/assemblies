"""What do a measured Willshaw write and the delta rule store on the refracted memory's circuit?

Registered in PREREG_refraction_memory.md, Amendment 56.

Amendment 9 reads the memory's capacity against Willshaw's ln 2 (n/k)^2 as a FORMULA. This study
measures the baselines on the SAME circuit: the same presence graph (without self-synapses), the same
half cue, the same eight frozen k-WTA rounds, one reading. Only the write rule differs.

    willshaw      binary clipped OR on present synapses: W_ij = present_ij [N_ij > 0]       (1 bit)
    chain         Amendment 9's `random` write: c counts per internal pair through the
                  potentiation table, clip, presence, in-degree division              (counts)
    delta1        the delta rule of DeltaNet (Yang et al., NeurIPS 2024,
                  S_t = S_{t-1}(I - b k k^T) + b v k^T) with key x / sqrt(k), value x, masked to
                  present synapses, b = 0.5 (fixed on probe brains), ONE online pass     (float32)
    delta3        the same, three passes over the first M items, shuffled after the first (float32)
    delta1_q4     delta1's weights quantised to 4 bits after the pass                    (4 bits)
    echo          the untrained identity: the instrument's FLOOR
    refracted     the refracted AssemblyMemory itself, read from its own count matrix, on its own
                  assemblies
    willshaw_real, delta1_real   the same two rules on the refracted memory's own assemblies

THE READING. Rank-1 on a half cue cannot separate storage from echo: the untrained identity reads 1.000
at every M (probes/2026-12-14). So an item is identified by its overlap with the UNCUED half of each
stored item only (the cue's own neurons do not count), and ties share the credit, so a map that returns
only its cue reads chance. The capacity M* is where the curve crosses 0.5, interpolated linearly in
log M between the checkpoints, taken at the first fall below 0.5 after the curve has first reached it (a
weak write reads low at small M); never reaching 0.5, or never falling below it again, it is censored at
the edge and counted.

    python -m research.runner baselines --registration PATH --tag NAME [--smoke]

Completion leaves every bar UNJUDGED; `evaluate(observations)` applies Amendment 56's bars.
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from neural_assemblies import describe_assembly_memory                  # noqa: E402
from neural_assemblies.core.numpy_engine import _seeding                # noqa: E402
from research.experiments import memory_lib as lib                      # noqa: E402
from research.experiments import memory_pattern_efficiency as pe        # noqa: E402
from research.experiments.memory_lib import bars as B                   # noqa: E402
from research.experiments.memory_lib.readout import HALF_BAR, ROUNDS, sample_for   # noqa: E402
from research.experiments.memory_lib.seeding import seeds_for, to_i32   # noqa: E402
from research.runner import experiment_parser, run_experiment           # noqa: E402

#: new cells (n, k, p): n/k = 50 and 40; Amendment 9 used p = 0.5 at other (n, k)
CELLS = ((3000, 60, 0.5), (4000, 100, 0.5))
SMOKE_CELL = (1000, 30, 0.5)
SEEDS = tuple(range(1200, 1220))
#: checkpoints in multiples of (n/k)^2. The probes on brains 900-902 put the refracted and Willshaw
#: ceilings inside 0.02 to 2.4 and the delta rule's past 2.4 at (4000, 100) (still 0.88 there), so each
#: cell's grid reaches as far as it needs (REACH)
FACTORS = (0.02, 0.04, 0.07, 0.1, 0.15, 0.22, 0.33, 0.5, 0.75, 1.1, 1.6, 2.4, 4.0, 6.0, 9.0, 12.0)
REACH = {(3000, 60): 4.0, (4000, 100): 12.0}
SMOKE_FACTORS = (0.1, 0.33, 1.1)
LR = 0.5
PASSES = 3
QUANT_BITS = 4
#: bars
ECHO_MAX = 0.05            # B1: the floor arm's rank-1 at every checkpoint
BRACKETED = 0.9            # B2: fraction of brains whose ceiling is not censored, per arm
FORMULA_BAND = 1.0         # B3: log2(measured Willshaw ceiling / (ln 2 (n/k)^2)) within +-1 (a factor of 2)
DELTA_OVER_WILLSHAW = 1.2  # B4: delta1 ceiling / Willshaw ceiling is above
REFRACTED_UNDER_DELTA3 = 1.0   # B6: refracted ceiling / delta3 ceiling is below
ARMS_RANDOM = ("echo", "willshaw", "chain", "delta1", "delta3", "delta1_q4")
ARMS_REAL = ("refracted", "willshaw_real", "delta1_real")
ARMS = ARMS_RANDOM + ARMS_REAL
#: the floor arm never reads above 0.5, so it has no ceiling to bracket
BRACKETED_ARMS = tuple(a for a in ARMS if a != "echo")
FLOAT_BITS = 32


def grid(n, k, factors=FACTORS):
    r2 = (n / k) ** 2
    reach = REACH.get((n, k), max(factors))
    return sorted({max(2, int(round(r2 * f))) for f in factors if f <= reach})


def plan(cells, *, smoke=False):
    factors = SMOKE_FACTORS if smoke else FACTORS
    return [{"n": n, "k": k, "p": p, "grid": grid(n, k, factors), "lr": LR, "passes": PASSES}
            for n, k, p in cells]


# ------------------------------------------------------------------ the reading
def crossing(points, level=HALF_BAR):
    """(M*, censored) of a curve [(M, value)]: the first fall below `level` AFTER the curve has first
    reached it, interpolated linearly in log M. After, because a weak write reads low at small M (its
    load window) and must not be taken for a ceiling there; the FIRST fall, because one lucky read in a
    gentle tail must not move it. Never reaching `level`: censored "low" at the first checkpoint;
    never falling below it again: censored "high" at the last."""
    points = sorted(points)
    reached = next((i for i, (_, v) in enumerate(points) if v >= level), None)
    if reached is None:
        return float(points[0][0]), "low"
    fall = next((j for j in range(reached + 1, len(points)) if points[j][1] < level), None)
    if fall is None:
        return float(points[-1][0]), "high"
    (m0, v0), (m1, v1) = points[fall - 1], points[fall]
    s = (v0 - level) / (v0 - v1)
    return float(math.exp(math.log(m0) + s * (math.log(m1) - math.log(m0)))), None


def read_uncued(W, patterns, sample, k, torch):
    """Rank-1 by overlap with each stored item's UNCUED half; ties share the credit.

    W [n, n]; patterns [M, k] (first k//2 columns are the cue); sample the items read."""
    n = W.shape[0]
    idx = torch.as_tensor(sample, device=W.device, dtype=torch.int64)
    rec = pe.recall(W, patterns[idx][:, : k // 2], k)
    mask = torch.zeros(len(sample), n, dtype=torch.bool, device=W.device)
    mask.scatter_(1, rec, True)
    uncued = patterns[:, k // 2:]
    ov = torch.stack([mask[i][uncued].sum(1) for i in range(len(sample))])      # [S, M]
    top = ov.max(1, keepdim=True).values
    tied = (ov == top)
    own = tied[torch.arange(len(sample), device=W.device), idx].float()
    return float((own / tied.sum(1)).mean())


def quantise(W, bits):
    levels = 2 ** (bits - 1) - 1
    scale = W.abs().max().clamp_min(1e-12)
    return (W / scale * levels).round() / levels * scale


def delta_step(W, items, pf, lr, k, torch):
    """One delta-rule update per item (key = the item / sqrt(k), value = the item), masked to `pf`"""
    n = W.shape[0]
    for idx in items:
        target = torch.zeros(n, device=W.device)
        target[idx] = 1.0
        pred = W[idx].sum(0) / k ** 0.5
        W[idx] += (lr / k ** 0.5) * (target - pred).unsqueeze(0) * pf[idx]


def delta_pass_many(patterns, checkpoints, pf, lr, k, passes, torch, g):
    """yield (M, W) with W trained by `passes` passes over the first M items (shuffled after the first)"""
    for M in checkpoints:
        W = torch.zeros_like(pf)
        P = patterns[:M]
        for ps in range(passes):
            order = P if ps == 0 else P[torch.randperm(M, device=pf.device, generator=g)]
            delta_step(W, order, pf, lr, k, torch)
        yield M, W


# ------------------------------------------------------------------ measurement
def _curves_for(arm_values):
    """per-brain ceilings from {arm: {M: [value per brain]}}"""
    out = {}
    for arm, by_m in arm_values.items():
        n_brains = len(next(iter(by_m.values())))
        stars, flags = [], []
        for b in range(n_brains):
            star, flag = crossing([(M, v[b]) for M, v in by_m.items()])
            stars.append(star)
            flags.append(flag)
        out[arm] = {"mstar": stars, "censored": flags,
                    "curve": {str(M): [float(x) for x in v] for M, v in by_m.items()},
                    "max_rank1": [max(v[b] for v in by_m.values()) for b in range(n_brains)]}
    return out


def measure_cell(spec, seeds, device):
    import torch
    from neural_assemblies.core.torch_engine._memory import AssemblyMemory

    n, k = spec["n"], spec["k"]
    checkpoints = spec["grid"]
    M_max = checkpoints[-1]
    brains = len(seeds)
    eye = torch.eye(n, device=device)
    tab = pe.chain(device)
    values = {a: {M: [None] * brains for M in checkpoints} for a in ARMS}

    # --- the refracted memory itself, and its own assemblies
    mem = AssemblyMemory(seeds_for(seeds), n, k, pe.P, beta=pe.BETA, w_max=pe.W_MAX, norm_init=True,
                         synaptic_scaling=False, rounds=ROUNDS, strength=pe.STRENGTH, gate=False,
                         max_items=M_max, device=device, organ_semantics=None)
    fiber = mem.fiber
    stored, c = [], None
    for a in range(M_max):
        ss = [to_i32(_seeding.fnv1a_pair_seed(seed, f"s{a}", "A")) for seed in seeds]
        stored.append(mem.store(ss, stim_size=k).clone())
        M = a + 1
        if M == 1:
            c = pe.first_item_count(fiber.C, fiber.pres, stored[0], n)
        if M in checkpoints:
            St = torch.stack(stored)                                     # [M, B, k]
            for b in range(brains):
                pf = pe.presence_of(fiber.pres, b, n).float() * (1 - eye)
                W = pe.weights(fiber.C[b], pf.bool(), fiber.invdj[b], tab)
                values["refracted"][M][b] = read_uncued(W, St[:, b], sample_for(M), k, torch)
            del St
    St = torch.stack(stored)
    pres_bits, invdj = fiber.pres.clone(), fiber.invdj.clone()
    del mem, fiber, stored
    torch.cuda.empty_cache()

    # --- the other rules, brain by brain
    random_patterns = pe.ideal_patterns(n, k, M_max, brains, False, 56, device)   # [M, B, k]
    g = torch.Generator(device=device)
    g.manual_seed(5656)
    levels = {}
    for b in range(brains):
        pf = pe.presence_of(pres_bits, b, n).float() * (1 - eye)
        present = pf.bool()
        for family, P_all, arms in (("random", random_patterns[:, b], ("echo", "willshaw", "chain")),
                                    ("real", St[:, b], ("willshaw_real",))):
            for M in checkpoints:
                P = P_all[:M]
                sm = sample_for(M)
                N = pe.pattern_counts(P, n)
                if family == "random":
                    values["echo"][M][b] = read_uncued(eye, P, sm, k, torch)
                    values["willshaw"][M][b] = read_uncued(pf * (N > 0).float(), P, sm, k, torch)
                    counts = (N * c).clamp_(max=tab.numel() - 1)
                    W = pe.weights(counts, present, invdj[b], tab)
                    values["chain"][M][b] = read_uncued(W, P, sm, k, torch)
                    levels["chain"] = max(levels.get("chain", 0), int(torch.unique(counts[present]).numel()))
                else:
                    values["willshaw_real"][M][b] = read_uncued(pf * (N > 0).float(), P, sm, k, torch)
                del N
        # delta, one online pass with checkpoints, on random and on the memory's own assemblies
        for family, P_all, name in (("random", random_patterns[:, b], "delta1"),
                                    ("real", St[:, b], "delta1_real")):
            W = torch.zeros(n, n, device=device)
            done = 0
            for M in checkpoints:
                delta_step(W, P_all[done:M], pf, LR, k, torch)
                done = M
                values[name][M][b] = read_uncued(W, P_all[:M], sample_for(M), k, torch)
                if family == "random":
                    values["delta1_q4"][M][b] = read_uncued(quantise(W, QUANT_BITS), P_all[:M],
                                                            sample_for(M), k, torch)
        for M, W in delta_pass_many(random_patterns[:, b], checkpoints, pf, LR, k, PASSES, torch, g):
            values["delta3"][M][b] = read_uncued(W, random_patterns[:M, b], sample_for(M), k, torch)
        del pf, present, W
    torch.cuda.empty_cache()
    out = _curves_for(values)
    out["_levels"] = {"willshaw": 2, "chain": levels.get("chain"), "delta1": 2 ** FLOAT_BITS,
                      "delta3": 2 ** FLOAT_BITS, "delta1_q4": 2 ** QUANT_BITS,
                      "refracted": levels.get("chain")}
    out["_c"] = c
    return out


def derive(cell):
    """per-brain ceilings, log2 ratios and the bars' readings from one cell's arm curves"""
    n, k = cell["n"], cell["k"]
    formula = math.log(2) * (n / k) ** 2
    star = {a: cell["arms"][a]["mstar"] for a in ARMS}
    uncensored = {a: sum(f is None for f in cell["arms"][a]["censored"]) / len(star[a]) for a in ARMS}
    log2 = lambda a, b: [math.log2(x / y) for x, y in zip(star[a], star[b])]      # noqa: E731
    return {
        "echo_max": cell["arms"]["echo"]["max_rank1"],
        "uncensored": uncensored,
        "willshaw_over_formula": [math.log2(x / formula) for x in star["willshaw"]],
        "delta1_over_willshaw": log2("delta1", "willshaw"),
        "delta3_over_delta1": log2("delta3", "delta1"),
        "refracted_over_delta3": log2("refracted", "delta3"),
        "refracted_over_willshaw": log2("refracted", "willshaw"),
        "refracted_over_willshaw_real": log2("refracted", "willshaw_real"),
        "delta1_q4_over_delta1": log2("delta1_q4", "delta1"),
        "delta1_real_over_refracted": log2("delta1_real", "refracted"),
        "formula": formula,
    }


def experiment(record):
    parameters = record["parameters"]
    out = {}
    for spec in parameters["cells"]:
        n, k, p = spec["n"], spec["k"], spec["p"]
        arms = measure_cell(spec, record["seeds"], parameters["device"])
        cell = {"n": n, "k": k, "p": p, "grid": spec["grid"], "levels": arms.pop("_levels"),
                "c": arms.pop("_c"), "arms": arms}
        cell["derived"] = derive(cell)
        out[f"{n}/{k}/{p:g}"] = cell
        d = cell["derived"]
        mean = lambda v: sum(v) / len(v)                                    # noqa: E731
        print(f"({n}, {k}, {p}) formula ln2 (n/k)^2 = {d['formula']:.0f}; mean ceilings: " + ", ".join(
            f"{a} {mean(arms[a]['mstar']):.0f}" for a in ARMS), flush=True)
        print("  echo max rank-1 " f"{max(d['echo_max']):.3f}; uncensored " + ", ".join(
            f"{a} {v:.2f}" for a, v in d["uncensored"].items()), flush=True)
    return {"cells": out, "verdict": "VOID" if record["mode"] == "smoke" else "UNJUDGED"}


# ------------------------------------------------------------------ the registration
def _bars():
    d = lambda path: f"derived/{path}"                                          # noqa: E731
    return (
        B.Bar("B1", "FLOOR", f"The untrained identity's rank-1 stays at or below {ECHO_MAX} at every "
              "checkpoint (the mean over brains, judged by its 95% upper bound).",
              (B.Check(B.brains(d("echo_max")), "<=", ECHO_MAX),)),
        B.Bar("B2", "BRACKETED", f"For every arm but the floor the ceiling is found inside the grid (neither censored low nor "
              f"high) in at least {BRACKETED:.0%} of brains.",
              tuple(B.Check(B.scalar(d(f"uncensored/{a}")), ">=", BRACKETED) for a in BRACKETED_ARMS)),
        B.Bar("B3", "FORMULA", "The measured Willshaw ceiling is within a factor of 2 of ln 2 (n/k)^2: the log2 "
              f"of the ratio has a 95% lower bound at or above -{FORMULA_BAND:g} and a 95% upper bound at or "
              f"below {FORMULA_BAND:g}.",
              (B.Check(B.brains(d("willshaw_over_formula")), ">=", -FORMULA_BAND),
               B.Check(B.brains(d("willshaw_over_formula")), "<=", FORMULA_BAND))),
        B.Bar("B4", "DELTA", f"One online pass of the delta rule stores at least {DELTA_OVER_WILLSHAW}x what the "
              f"Willshaw write stores: the log2 ratio has a 95% lower bound at or above "
              f"{math.log2(DELTA_OVER_WILLSHAW):.4f}.",
              (B.Check(B.brains(d("delta1_over_willshaw")), ">=", math.log2(DELTA_OVER_WILLSHAW)),)),
        B.Bar("B5", "PASSES", "Three passes store no less than one: the log2 ratio of the delta rule's "
              "ceilings has a 95% lower bound at or above 0.", (B.Check(B.brains(d("delta3_over_delta1")), ">=", 0.0),)),
        B.Bar("B6", "REFRACTED", "The refracted memory stores less than three passes of the delta rule: the "
              "log2 ratio of ceilings has a 95% upper bound at or below 0.",
              (B.Check(B.brains(d("refracted_over_delta3")), "<=", math.log2(REFRACTED_UNDER_DELTA3)),)),
    )


def registration(amendment=56):
    cells = tuple(lib.Cell.of(n, k, p) for n, k, p in CELLS)
    return lib.Registration(
        amendment=amendment,
        title="Willshaw and the delta rule, measured on the refracted memory's circuit",
        preamble=(
            "Amendment 9 reads the memory's capacity against Willshaw's ln 2 (n/k)^2 as a formula and finds the "
            "refracted write storing 0.47 to 0.56 of the random write's. Neither a measured Willshaw write nor "
            "an error-correcting rule was ever put on the same circuit. Here three write rules and the refracted "
            "memory itself are read by one instrument, so that 'how much does the refracted memory store' has "
            "comparators and not only a formula. The rules: a binary clipped-OR Willshaw write; Amendment 9's "
            "chain-table write; and the delta rule of DeltaNet (Yang et al., NeurIPS 2024), "
            "S_t = S_{t-1}(I - b k k^T) + b v k^T with key and value the item, masked to present synapses."),
        seen=(
            "Brains 900 to 902 (`probes/2026-12-14/`): rank-1 on a half cue reads 1.000 for the UNTRAINED identity "
            "at every M, because it returns the cue and the cue's own neurons overlap their item; a delta rule "
            "with self-synapses learns the diagonal and reads 0.77 to 0.99 out to 64 (n/k)^2 items. So this "
            "registration reads rank-1 by overlap with the UNCUED half only, shares ties, removes self-synapses "
            "from every arm, and keeps the identity as a floor arm. At (1000, 30), read that way: the identity "
            "0.000 everywhere; Willshaw 0.021 at M = 0.5 (n/k)^2; the delta rule at b = 0.5, one pass, 0.646 / "
            "0.279 at 0.5 / 1.0 (n/k)^2, three passes 0.990 / 0.309; b = 0.1, 0.25, 1.0, 1.5 were each worse at "
            "one or both, so b = 0.5 is fixed. This module's own `measure_cell` on brains 900 to 902 at the two "
            "registered cells (`probe_grid_check.py`), mean ceilings over the three brains. (3000, 60) "
            "[ln 2 (n/k)^2 = 1733]: identity floor (reads 0.00 throughout), Willshaw 1531, chain 223, delta one "
            "pass 3973, three passes 4310, delta at 4 bits 3682, refracted 713, Willshaw on its own assemblies "
            "2059, delta on them 1156. (4000, 100) [1109]: Willshaw 1450, chain 625, refracted 525, Willshaw on "
            "its own assemblies 1690, delta on them 821, and the three delta arms still at 0.88 to 0.98 at the "
            "last checkpoint of the grid then used (3840 = 2.4 (n/k)^2), so their ceilings were not found. "
            "What those readings changed here: the grid reaches 4 (n/k)^2 at (3000, 60) and 12 at (4000, 100); "
            "B3 is a band of a factor of 2 around the formula, not a ceiling at it, since Willshaw read 0.88 of "
            "the formula at one cell and 1.31 at the other; the ceiling is the first fall below 0.5 after the "
            "curve first reaches it, because the last-above rule moved with one lucky read in a gentle tail. "
            "The refracted / Willshaw ratio read 0.47 and 0.36 there (Amendment 9: 0.47 to 0.56 of the random "
            "write). No run has touched the cells below, and the refracted arm is re-measured here, not "
            "borrowed from Amendments 8 or 9."),
        protocol=(
            "Per cell and brain: the refracted memory stores to the end of the cell's grid (4 (n/k)^2 items at "
            "(3000, 60), 12 at (4000, 100); Amendment 9's store, organ profile and stimuli) and is read from "
            "its count matrix at the grid's checkpoints, geometric from 0.02 (n/k)^2; the same circuit's "
            "presence graph, with self-synapses removed, is read through "
            "Willshaw, chain, delta (1 and 3 passes, b = 0.5, key x / sqrt(k)), delta quantised to 4 bits, and "
            "the identity, on iid random k-subsets; Willshaw and one delta pass are also read on the "
            "refracted memory's own assemblies. Every arm uses the same cue (the first k/2 of the item), eight "
            "frozen k-WTA rounds, and the same 32 sampled items per checkpoint, with tied overlaps sharing "
            "the credit. The ceiling is the first fall below 0.5 (linear in log M) of each brain's own curve "
            "after it first reaches 0.5; a brain whose curve never reaches 0.5, or never falls below it "
            "again, is censored at that edge and counted."),
        module="memory_baselines",
        runner_key="baselines",
        tag="baselines-20261214",
        cells=cells,
        seeds=SEEDS,
        bars=_bars(),
        reported=(
            "per arm and cell the ceiling and its interval; each ceiling over (n/k)^2; the ratios refracted / "
            "Willshaw (on iid patterns and on its own assemblies), delta (4 bits) / delta (32 bits), and delta on "
            "the memory's own assemblies / refracted; the number of distinct weight levels per arm, and each "
            "ceiling per synapse-bit stored."),
        risk=(
            "B3 can fail if the formula is not even the right order for this circuit (it is 0.88x at one probe "
            "cell and 1.31x at the other, so it is a loose band by design); B4 can fail if Willshaw, which is binary, is not far below an analogue rule; "
            "B6 can fail if the refracted memory's ceiling is not below an analogue rule's. The bits per "
            "synapse differ by orders of magnitude (1, about 4, and 32): the bars compare ceilings, the "
            "reported lines compare them per bit."),
        interpretation=(
            "If B1 fails, the instrument still lets a cue echo pass for storage and nothing below is read.",
            "If B4 and B6 hold, the refracted memory sits between the Willshaw write and an analogue "
            "error-correcting rule on this circuit, and its ceiling is a statement about a few-bit, one-pass, "
            "local rule, not about the circuit.",
            "If B6 fails, the refracted write competes with an analogue rule at a few bits and the Amendment 9 "
            "reading as 'half of random' understates it.",
        ),
    )


def evaluate(observations, how="bound"):
    """Amendment 56's bars on a finished record: {bar id: {"pass", "cells"}}"""
    return B.evaluate(_bars(), observations["cells"], how)


def main(argv=None):
    ap = experiment_parser(__doc__ or "Baselines", engines=("hashed_assembly_memory",), default_seeds=SEEDS)
    ap.add_argument("--registration", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if not args.smoke and list(args.seeds) != list(SEEDS):
        ap.error("Amendment 56 is registered on seeds 1200..1219")
    specs = plan((SMOKE_CELL,) if args.smoke else CELLS, smoke=args.smoke)
    profiles = {"refracted": describe_assembly_memory(w_max=pe.W_MAX, beta=pe.BETA, strength=pe.STRENGTH,
                                                      gate=False, norm_init=True, synaptic_scaling=False)}
    path = run_experiment(
        script=__file__, protocol="memory.baselines", protocol_version="1",
        registration=args.registration, engine=args.engine, seeds=args.seeds, tag=args.tag,
        smoke=args.smoke, measure=experiment, organ_semantics=profiles,
        parameters={"cells": specs, "p": pe.P, "beta": pe.BETA, "w_max": pe.W_MAX, "rounds": ROUNDS,
                    "strength": pe.STRENGTH, "half_bar": HALF_BAR, "lr": LR, "passes": PASSES,
                    "quant_bits": QUANT_BITS, "device": args.device},
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
