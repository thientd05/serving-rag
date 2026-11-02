"""Tests of bench/tune.py against a fake serve2a whose knee is a known function of the configuration.
  python3 -m pytest bench/test_tune.py -q
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve2a as s  # noqa: E402
import tune  # noqa: E402


def knee(cfg):
    """Fake truth: grid index of the last passing rate."""
    e = cfg["engine"]
    k = 20
    k += {512: 3, 768: 4, 1024: 2}.get(e.get("max_num_batched_tokens"), 0)
    k += {32: 2, 64: 1}.get(e.get("max_num_seqs"), 0)
    k += 1 if cfg["apc"] == "off" else 0       # one-step gain: must win
    return k


def SURV(cfg):
    """Fake requests completed before a failing probe ends: 45, more with gpu_memory_utilization 0.98."""
    return 45 + (13 if cfg["engine"].get("gpu_memory_utilization") == 0.98 else 0) + \
        (1 if cfg["engine"].get("long_prefill_token_threshold") == 1024 else 0)


def fake_runner(calls):
    def runner(cmd):
        calls.append(cmd)
        arg = lambda f: cmd[cmd.index(f) + 1] if f in cmd else None  # noqa: E731
        eng = json.loads(arg("--engine") or "{}")
        if eng.get("moe_backend") == "humming":
            return 1                                              # unsupported backend: crashes
        cfg = {"engine": eng, "env": json.loads(arg("--env") or "{}"), "apc": arg("--apc")}
        chal = tuple(int(x) for x in arg("--challenge").split(",")) if arg("--challenge") else None
        probes = {}
        while (j := s.grid_plan(probes, int(arg("--grid")), chal, int(arg("--max-probes")))) is not None:
            probes[j] = {"pass": j <= knee(cfg)}
        Path(arg("--result-file")).parent.mkdir(parents=True, exist_ok=True)
        rows = {str(j): {"pass": p["pass"], "n": 300 if p["pass"] else SURV(cfg)} for j, p in probes.items()}
        Path(arg("--result-file")).write_text(json.dumps({"tag": "t", **s.grid_result(probes), "probe_rows": rows}))
        return 0
    return runner


def test_tune_converges_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "ROOT", tmp_path)
    a = NS(exp="t", slo="10,0.15,0.9", per=300, j0=16, max_probes=8, passes=3)
    calls = []
    final = tune.tune(a, fake_runner(calls))
    assert final["cfg"]["engine"]["max_num_batched_tokens"] == 768
    assert final["cfg"]["engine"]["max_num_seqs"] == 32 and final["cfg"]["apc"] == "off"
    assert (final["lo"], final["hi"]) == (27, 28) and final["converged"]
    log = json.loads((tmp_path / "results/t/tune_log.json").read_text())
    assert any(r.get("error") == 1 for r in log)                     # humming crashed twice, recorded, lost
    assert sum(1 for c in calls if "\"humming\"" in " ".join(c)) == 2   # 2 attempts, then cached as an error
    # resume: every search is cached, nothing runs again
    def boom(cmd):
        raise AssertionError("ran " + " ".join(cmd))
    assert tune.tune(a, boom) == final


def test_ties_keep_the_incumbent(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "ROOT", tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "knee", lambda cfg: 20)
    a = NS(exp="t", slo="10,0.15,0.9", per=300, j0=16, max_probes=8, passes=3)
    final = tune.tune(a, fake_runner([]))
    assert final["cfg"] == tune.START and final["sweeps"] == 1 and (final["lo"], final["hi"]) == (20, 21)


def test_refine_bisects_continuous_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "ROOT", tmp_path)
    a = NS(exp="t", slo="10,0.15,0.9", per=300, j0=16, max_probes=8, passes=3)
    tune.tune(a, fake_runner([]))                         # converges at 768 / 32 / apc off, knee 27
    # fake truth with a finer optimum: 640 tokens is one step better than 768
    monkeypatch.setattr(sys.modules[__name__], "knee",
                        lambda cfg: 27 + (1 if cfg["engine"].get("max_num_batched_tokens") == 640 else 0)
                        - (1 if cfg["engine"].get("max_num_seqs", 32) != 32 else 0))
    fin = tune.refine(a, fake_runner([]))
    assert fin["cfg"]["engine"]["max_num_batched_tokens"] == 640 and (fin["lo"], fin["hi"]) == (28, 29)
    assert tune.midpoints(768, (512, 768, 1024), 16) == [640, 896]
    assert tune.midpoints(512, (512, 768), 16) == [384, 640]     # below the domain: halve


def test_combo_then_refine(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "ROOT", tmp_path)
    a = NS(exp="t", slo="10,0.15,0.9", per=300, j0=16, max_probes=8, passes=3)
    tune.tune(a, fake_runner([]))                         # converges at 768 / 32 / apc off, knee 27
    # fake truth: the two values only win together
    monkeypatch.setattr(sys.modules[__name__], "knee", lambda cfg: 27 + (
        1 if cfg["engine"].get("gpu_memory_utilization") == 0.98 and cfg["engine"].get("block_size") == 64 else 0))
    out = tune.combo(a, fake_runner([]), {"gpu_memory_utilization": 0.98, "block_size": 64})
    assert out["adopted"] and out["why"] == "win" and (out["lo"], out["hi"]) == (28, 29)
    fin = tune.refine(a, fake_runner([]))                 # starts from the combination
    assert fin["cfg"]["engine"]["gpu_memory_utilization"] == 0.98 and fin["lo"] == 28


def test_tie_rule_keeps_longer_survivor(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "ROOT", tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "knee", lambda cfg: 12)   # nothing ever crosses a grid step
    a = NS(exp="t", slo="10,0.15,0.9", per=300, j0=16, max_probes=8, passes=3)
    fin = tune.tune(a, fake_runner([]))
    assert fin["cfg"] == tune.START and (fin["lo"], fin["hi"]) == (12, 13)
    out = tune.combo(a, fake_runner([]), {"gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1024})
    assert out["adopted"] and out["why"] == "tie-break 45->59" and (out["lo"], out["hi"]) == (12, 13)
    ref = tune.refine(a, fake_runner([]))                 # refines from the combination, same knee
    assert ref["cfg"]["engine"]["gpu_memory_utilization"] == 0.98 and ref["inc"]["surv"] == 59
    log = json.loads((tmp_path / "results/t/refine_log.json").read_text())
    assert log and not any(r["adopted"] for r in log)     # refined values survive 59 too: equal is not more



def test_auto_ties_from_sweep_log(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "ROOT", tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "knee", lambda cfg: 12)   # no real win: one sweep only
    a = NS(exp="t", slo="10,0.15,0.9", per=300, j0=16, max_probes=8, passes=3)
    fin = tune.tune(a, fake_runner([]))
    assert fin["sweeps"] == 1 and fin["converged"]
    log = json.loads((tmp_path / "results/t/tune_log.json").read_text())
    over = tune.tie_overrides(log, fin["cfg"], fin["hi"])
    # SURV: long_prefill_token_threshold 1024 -> 46, everything else 45 = the incumbent (gmu is never tried here: the
    # fake searches report no preemption)
    assert over == {"long_prefill_token_threshold": 1024}
