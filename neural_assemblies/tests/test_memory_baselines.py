"""Amendment 56's instrument and bars (research/experiments/memory_baselines.py), on synthetic data.

The reading: rank-1 by overlap with the UNCUED half, ties sharing the credit, so a map that only returns
its cue reads chance (the probe found the untrained identity reading 1.000 on the cue-assisted reading).
The rules: one delta step is the exact delta rule. The bars: the probe's pattern passes; each bar fails
when its own reading is moved past its threshold with the rest left alone."""
import math

import pytest

from research.experiments import memory_baselines as mb

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.requires_torch


def _patterns(M, n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(M, n, generator=g).topk(k, dim=1).indices


def test_an_echo_reads_chance_not_one():
    n, k, M = 400, 20, 50
    P = _patterns(M, n, k)
    hit = mb.read_uncued(torch.eye(n), P, list(range(M)), k, torch)
    assert hit <= 2.0 / M, hit                       # ties share the credit: about 1/M, never 1


def test_a_stored_item_is_found_by_its_uncued_half():
    """W = the item's own co-activity (Willshaw) retrieves it from the cue alone"""
    n, k = 200, 20
    P = _patterns(3, n, k)
    W = torch.zeros(n, n)
    for item in P:
        W[item.view(-1, 1), item.view(1, -1)] = 1.0
    W.fill_diagonal_(0)
    assert mb.read_uncued(W, P, [0, 1, 2], k, torch) == 1.0


def test_one_delta_step_is_the_delta_rule():
    n, k, lr = 60, 6, 0.5
    item = torch.arange(k)
    pf = torch.ones(n, n)
    W = torch.zeros(n, n)
    mb.delta_step(W, [item], pf, lr, k, torch)
    key = torch.zeros(n)
    key[item] = 1.0 / k ** 0.5
    target = torch.zeros(n)
    target[item] = 1.0
    expected = lr * torch.outer(key, target)             # S = lr v k^T from S = 0 (here stored as [pre, post])
    assert torch.allclose(W, expected, atol=1e-6)
    # a second step on the same item moves the output toward the value by (1 - lr)
    before = (W[item].sum(0) / k ** 0.5)
    mb.delta_step(W, [item], pf, lr, k, torch)
    after = (W[item].sum(0) / k ** 0.5)
    assert torch.allclose(target - after, (1 - lr) * (target - before), atol=1e-6)


def test_the_delta_update_is_masked_to_present_synapses():
    n, k = 40, 4
    pf = torch.zeros(n, n)
    pf[0, 1] = 1.0
    W = torch.zeros(n, n)
    mb.delta_step(W, [torch.tensor([0, 1, 2, 3])], pf, 0.5, k, torch)
    assert (W != 0).sum() == 1 and W[0, 1] != 0


def test_quantising_to_four_bits_keeps_fifteen_levels_at_most():
    W = torch.randn(30, 30)
    assert torch.unique(mb.quantise(W, 4)).numel() <= 15


def test_the_crossing_interpolates_in_log_m_and_flags_the_edges():
    star, flag = mb.crossing([(100, 1.0), (400, 0.0)])
    assert flag is None and math.isclose(star, 200.0, rel_tol=1e-9)           # halfway in log M
    assert mb.crossing([(100, 0.2), (400, 0.0)]) == (100.0, "low")             # never at or above 0.5
    assert mb.crossing([(100, 1.0), (400, 0.9)]) == (400.0, "high")            # still above at the end


def test_a_weak_write_that_reads_low_at_small_m_is_not_censored_there():
    """the load window: low, then high, then falling; the ceiling is the fall, not the dip"""
    star, flag = mb.crossing([(50, 0.2), (100, 0.9), (200, 0.8), (400, 0.1)])
    assert flag is None and 200.0 < star < 400.0


def test_one_lucky_read_in_a_gentle_tail_does_not_move_the_ceiling():
    """the FIRST fall after the curve reaches 0.5, not the last point at or above it"""
    star, flag = mb.crossing([(100, 0.9), (200, 0.7), (400, 0.4), (800, 0.52), (1600, 0.3)])
    assert flag is None and 200.0 < star < 400.0


def test_the_grids_reach_where_the_probes_found_the_ceilings():
    assert max(mb.grid(3000, 60)) == 10000 and max(mb.grid(4000, 100)) == 19200
    assert mb.grid(3000, 60)[0] <= 100 and mb.grid(4000, 100)[0] <= 64
    assert len(set(mb.grid(3000, 60))) == len(mb.grid(3000, 60))


def _cell(n=3000, k=60, scale=None):
    """a cell shaped like the probe's pattern: Willshaw near the formula, delta well above it, refracted below it"""
    scale = scale or {}
    formula = math.log(2) * (n / k) ** 2
    # the probe's pattern at (3000, 60), as multiples of the formula: Willshaw 0.88, chain 0.13, one delta
    # pass 2.3, three passes 2.5, 4-bit delta 2.1, refracted 0.41, Willshaw / delta on its own assemblies 1.2 / 0.67
    mstar = {"echo": formula * 0.01, "willshaw": formula * 0.88, "chain": formula * 0.13,
             "delta1": formula * 2.3, "delta3": formula * 2.5, "delta1_q4": formula * 2.1,
             "refracted": formula * 0.41, "willshaw_real": formula * 1.2, "delta1_real": formula * 0.67}
    mstar.update({a: v for a, v in scale.items()})
    brains = 20
    jitter = [1.0 + 0.02 * ((i % 5) - 2) for i in range(brains)]
    arms = {a: {"mstar": [m * j for j in jitter], "censored": [None] * brains,
                "max_rank1": [0.0 + 0.001 * (i % 3) for i in range(brains)]}
            for a, m in mstar.items()}
    cell = {"n": n, "k": k, "p": 0.5, "arms": arms}
    cell["derived"] = mb.derive(cell)
    return cell


def _obs(**changes):
    cells = {f"{n}/{k}/0.5": _cell(n, k) for n, k in ((3000, 60), (4000, 100))}
    for key, fn in changes.items():
        for cell in cells.values():
            fn(cell)
    return {"cells": cells}


def _verdicts(obs):
    return {b: r["pass"] for b, r in mb.evaluate(obs).items()}


def test_the_probe_pattern_passes():
    assert all(_verdicts(_obs()).values()), _verdicts(_obs())


def test_an_echoing_instrument_fails_b1():
    def echo(cell):
        cell["derived"]["echo_max"] = [0.9] * 20
    assert not _verdicts(_obs(echo=echo))["B1"]


def test_censored_ceilings_fail_b2():
    def censor(cell):
        cell["derived"]["uncensored"]["delta3"] = 0.5
    assert not _verdicts(_obs(c=censor))["B2"]


def test_a_willshaw_far_from_the_formula_fails_b3_in_either_direction():
    def above(cell):
        cell["derived"]["willshaw_over_formula"] = [1.6] * 20
    def below(cell):
        cell["derived"]["willshaw_over_formula"] = [-1.6] * 20
    assert not _verdicts(_obs(a=above))["B3"]
    assert not _verdicts(_obs(b=below))["B3"]


def test_willshaw_beating_the_formula_by_a_third_is_inside_the_band():
    """the probe read 1.31x at (4000, 100): a band of a factor of 2, not a ceiling at the formula"""
    def beat(cell):
        cell["derived"]["willshaw_over_formula"] = [math.log2(1.31)] * 20
    assert _verdicts(_obs(a=beat))["B3"]


def test_a_delta_rule_not_beyond_willshaw_fails_b4():
    def same(cell):
        cell["derived"]["delta1_over_willshaw"] = [0.05] * 20
    assert not _verdicts(_obs(s=same))["B4"]


def test_more_passes_that_store_less_fail_b5():
    def worse(cell):
        cell["derived"]["delta3_over_delta1"] = [-0.5] * 20
    assert not _verdicts(_obs(w=worse))["B5"]


def test_a_refracted_memory_above_the_delta_rule_fails_b6():
    def above(cell):
        cell["derived"]["refracted_over_delta3"] = [0.5] * 20
    assert not _verdicts(_obs(r=above))["B6"]


def test_the_cells_and_brains_are_new():
    """by the ledger: new cells and new brains, outside the probe range, against every earlier registration"""
    from research.experiments import memory_lib as lib
    entry = next(e for e in lib.entries() if e.module == "memory_baselines")
    assert lib.check_new(entry.cells, entry.seeds, entry.reference_seeds, entry.amendment) == []
    assert mb.registration().problems() == []


def test_the_registration_text_states_every_bar_and_the_floor():
    text = mb.registration().registration_text("2026-12-14")
    for bar in ("B1", "B2", "B3", "B4", "B5", "B6"):
        assert f"    {bar}  " in text
    assert "UNCUED" in text and "identity" in text
