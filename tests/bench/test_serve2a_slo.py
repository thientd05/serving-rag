"""Tests of the SLO logic of bench/serve2a.py (SLO of 2026-10-23, reports/slo_sources.md):
TTFT q-quantile, per-token deadlines with carried slack and reset after a miss (Etalon §4.1), probe verdict,
bootstrap pass probability, search result.
  python3 -m pytest bench/test_serve2a_slo.py -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve2a as s  # noqa: E402

D = 0.15  # decode deadline (s)


def test_fluidity_on_time_and_too_few_tokens():
    assert s.fluidity([1.0, 1.1, 1.2, 1.3], D) == 1.0
    assert s.fluidity([1.0], D) is None
    assert s.fluidity([], D) is None


def test_fluidity_slack_is_carried():
    # tokens 1-2 early (0.05 s each) bank slack, token 3 arrives 0.4 s after token 0: due at 3 * 0.15 = 0.45 -> on time
    assert s.fluidity([0.0, 0.05, 0.10, 0.40], D) == 1.0


def test_decode_deadline_ramp():
    # user 2026-10-31: 150 ms up to 2 s, linear to 200 ms at 10 s, capped after
    for t, dt in [(0.5, 0.150), (2.0, 0.150), (4.0, 0.1625), (6.0, 0.175), (8.0, 0.1875), (10.0, 0.200), (12.0, 0.200)]:
        assert abs(s.decode_deadline(t, D) - dt) < 1e-9


def test_fluidity_slack_before_2s_none_after():
    # arrive 0, first token 0.5 s, 0.25 s stall: 1.5 s of slack until 2 s keeps it on time
    t = [0.5, 0.75, 0.763, 0.776, 0.789, 0.802]
    assert s.fluidity(t, D) == 4 / 5            # without arrival: anchored at the first token, the stall misses
    assert s.fluidity(t, D, 0.0) == 1.0
    # first token at 6 s: no slack, dt = 175 ms; 0.17 s gap on time, then a 0.25 s stall misses
    assert s.fluidity([6.0, 6.17, 6.42, 6.43], D, 0.0) == 2 / 3
    # same gaps with first token at 1.0 s: 1 s of slack until 2 s covers them
    assert s.fluidity([1.0, 1.17, 1.42, 1.43], D, 0.0) == 1.0


def test_fluidity_stall_counts_once_then_resets():
    # token 1 on time, token 2 stalls (due 0.30, arrives 1.0), later tokens are timed from the stall
    t = [0.0, 0.15, 1.0, 1.15, 1.30]
    assert s.fluidity(t, D) == 3 / 4
    # without the reset every later token would also miss (due 0.45, 0.60): the reset keeps them on time
    # token 3 is late against the new anchor (due 1.15, arrives 1.2) and becomes the anchor; token 4 (due 1.35) is on time
    t2 = [0.0, 0.15, 1.0, 1.2, 1.3]
    assert s.fluidity(t2, D) == 2 / 4


def test_violates_new_and_old_slo():
    new = [2.0, D, 0.9]
    assert s.violates({"ttft_s": 2.5, "fluidity": 1.0}, new) and s.violates({"ttft_s": 2.5, "fluidity": 1.0}, new, "ttft")
    assert not s.violates({"ttft_s": 2.5, "fluidity": 1.0}, new, "decode")
    assert s.violates({"ttft_s": 1.0, "fluidity": 0.8}, new, "decode")
    assert not s.violates({"ttft_s": 1.0, "fluidity": None}, new)    # 1-token output: no decode tokens to judge
    old = [2.0, 0.2]
    assert s.violates({"ttft_s": 1.0, "tpot_s": 0.3}, old) and not s.violates({"ttft_s": 1.0, "tpot_s": 0.1}, old)


def rows(ttfts, fls):
    return [{"ttft_s": t, "fluidity": f} for t, f in zip(ttfts, fls)]


def test_probe_pass_quantiles():
    slo = [2.0, D, 0.9]
    ok, det = s.probe_pass(rows([1.0] * 100, [1.0] * 100), slo, 0.99, 100)
    assert ok and det["fluidity_bad"] == 0
    # allowed misses per criterion = int((1 - q) * n): 1 of 100
    ok, _ = s.probe_pass(rows([1.0] * 99 + [5.0], [1.0] * 100), slo, 0.99, 100)
    assert ok
    ok, _ = s.probe_pass(rows([1.0] * 98 + [5.0] * 2, [1.0] * 100), slo, 0.99, 100)
    assert not ok
    ok, _ = s.probe_pass(rows([1.0] * 200, [1.0] * 198 + [0.5] * 2), slo, 0.99, 200)
    assert ok       # 2 of 200 under fluidity 0.9 = 1 %
    ok, _ = s.probe_pass(rows([1.0] * 200, [1.0] * 197 + [0.5] * 3), slo, 0.99, 200)
    assert not ok
    ok, _ = s.probe_pass(rows([1.0] * 50, [1.0] * 50), slo, 0.99, 100)
    assert not ok   # incomplete probe


def test_pass_prob_and_search_result():
    slo = [2.0, D, 0.9]
    assert s.pass_prob(rows([0.5] * 300, [1.0] * 300), slo, 0.99) == 1.0
    assert s.pass_prob(rows([5.0] * 300, [1.0] * 300), slo, 0.99) == 0.0
    near = rows([1.0] * 297 + [3.0] * 3, [1.0] * 300)   # 1 % slow: right at the edge -> verdict noisy
    assert 0.1 < s.pass_prob(near, slo, 0.99) < 0.9
    pr = {0: {"rate": 0.5, "pass": True}, 1: {"rate": 1.0, "pass": False, "uncertain": True},
          2: {"rate": 0.75, "pass": True}}
    r = s.search_result(pr)
    assert r["max_pass_rate"] == 0.75 and r["min_fail_rate"] == 1.0 and r["uncertain_rates"] == [1.0]


def _run_grid(truth, j0, chal=None, max_probes=8):
    """Drive grid_plan against a configuration that passes every index <= truth."""
    probes = {}
    while (j := s.grid_plan(probes, j0, chal, max_probes)) is not None:
        assert j not in probes
        probes[j] = {"pass": j <= truth}
    return probes, s.grid_result(probes)


def test_grid_search_brackets_the_knee():
    for truth in (3, 16, 20, 30, 40):   # 47 needs 9 probes from 16: the cap stops it
        probes, res = _run_grid(truth, 16)
        assert (res["lo"], res["hi"]) == (truth, truth + 1), (truth, sorted(probes))
    assert s.grid_rate(0) == 0.125 and s.grid_rate(24) == 1.0 and s.grid_rate(32) == 2.0


def test_grid_challenge_tie_worse_better():
    # incumbent passed 20, failed 21
    probes, res = _run_grid(20, 16, (20, 21))   # tie: fails 21 -> stop after 1 probe (incumbent stays)
    assert sorted(probes) == [21] and res["lo"] is None and res["hi"] == 21
    probes, res = _run_grid(18, 16, (20, 21))   # worse: also 1 probe
    assert sorted(probes) == [21]
    probes, res = _run_grid(25, 16, (20, 21))   # better: passes 21 -> searched up to its own knee
    assert (res["lo"], res["hi"]) == (25, 26)
    # galloping: a 1-step win costs 2 probes (21 pass, 22 fail), a 2-step win 4 (21, 22 pass, 24 fail, 23 fail)
    probes, res = _run_grid(21, 16, (20, 21))
    assert sorted(probes) == [21, 22] and (res["lo"], res["hi"]) == (21, 22)
    probes, res = _run_grid(22, 16, (20, 21))
    assert sorted(probes) == [21, 22, 23, 24] and (res["lo"], res["hi"]) == (22, 23)


def test_grid_noise_pass_above_fail_does_not_loop():
    probes = {16: {"pass": False}, 8: {"pass": True}, 12: {"pass": False}, 10: {"pass": True}, 11: {"pass": True}}
    assert s.grid_plan(probes, 16) is None
    assert s.grid_result(probes)["lo"] == 11 and s.grid_result(probes)["hi"] == 12
    # a pass above the smallest fail (noise) with no pass below: probe 8 lower, then stop
    probes = {16: {"pass": False}, 20: {"pass": True}}
    assert s.grid_plan(probes, 16) == 8
