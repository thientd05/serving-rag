"""End-to-end test of bench/serve2a.py main() with --ds ragpulse --grid on a fake engine (no GPU, no vLLM): lazy trace
prompts, forced output lengths with DELTA outputs, grid search, result file, resume.
  python3 -m pytest bench/test_serve2a_ragpulse.py -q
"""
import contextlib
import enum
import json
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve2a as s  # noqa: E402

SEEN = []   # (prompt length, SamplingParams) of every request added
RESETS = []  # len(SEEN) at each prefix-cache reset


class Kind(enum.Enum):
    CUMULATIVE = 0
    DELTA = 1


class SP:
    def __init__(self, temperature=0, max_tokens=16, ignore_eos=False, output_kind=Kind.CUMULATIVE):
        self.max_tokens, self.ignore_eos, self.output_kind = max_tokens, ignore_eos, output_kind


class FakeEngine:
    """One token per 2 ms step for every running request, DELTA outputs, at most 4 tokens (keeps the test fast)."""
    def __init__(self):
        self.run = {}

    def add_request(self, rid, prompt, sp):
        SEEN.append((len(prompt["prompt_token_ids"]), sp))
        assert sp.output_kind == Kind.DELTA and sp.ignore_eos
        self.run[rid] = [0, min(sp.max_tokens, 4)]

    def has_unfinished_requests(self):
        return bool(self.run)

    def reset_prefix_cache(self):
        RESETS.append(len(SEEN))
        return True

    def abort_request(self, rids):
        for r in rids:
            self.run.pop(r, None)

    def step(self):
        time.sleep(0.002)
        outs = []
        for r, st in list(self.run.items()):
            st[0] += 1
            outs.append(NS(request_id=r, finished=st[0] >= st[1], num_cached_tokens=0,
                           outputs=[NS(token_ids=[7], text="t")]))
            if st[0] >= st[1]:
                del self.run[r]
        return outs


def test_ragpulse_grid_end_to_end(tmp_path, monkeypatch):
    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = SP
    vsp = types.ModuleType("vllm.sampling_params")
    vsp.RequestOutputKind = Kind
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", vsp)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    built = {}

    def make_llm(**kw):
        built.update(kw)
        return NS(get_tokenizer=lambda: None, llm_engine=FakeEngine())

    monkeypatch.setattr(s, "make_llm", make_llm)
    monkeypatch.setattr(s, "sanity", lambda llm, tok: {"sanity_f1": 1.0})
    monkeypatch.setattr(s, "gpu_log", lambda name: contextlib.nullcontext("gpu.csv"))
    monkeypatch.setattr(s, "Ledger", lambda exp, meta=None: s.__dict__["_Ledger"](exp, meta, tmp_path))
    monkeypatch.setattr(s, "_Ledger", __import__("common").Ledger, raising=False)
    res = tmp_path / "res.json"
    argv = ["serve2a.py", "--system", "full", "--ds", "ragpulse", "--exp", "t", "--slo", "10,0.15,0.9", "--per", "4",
            "--grid", "32", "--min-duration", "0", "--result-file", str(res), "--engine", '{"max_num_seqs": 8}',
            "--env", '{"VLLM_MARLIN_USE_ATOMIC_ADD": "1"}']
    monkeypatch.setattr(sys, "argv", argv)
    s.main()
    out = json.loads(res.read_text())
    assert built["max_model_len"] == 32768 and built["max_num_seqs"] == 8
    assert "-eVLLM_MARLIN_USE_ATOMIC_ADD1" in out["tag"] and "-max_num_seqs8" in out["tag"]
    assert (out["lo"], out["hi"]) == (48, None) and out["probes"] == 3        # 32, 40, 48 all pass on the fake
    # every probe serves the same first `per` rows of the stratified order (nested prefixes), cache reset before each
    import ragpulse
    rows = ragpulse.ordered()[:4]
    want = [(r["input_length"], r["output_length"]) for _ in (32, 40, 48) for r in rows]
    assert [(n, sp.max_tokens) for n, sp in SEEN] == want and RESETS == [0, 4, 8]
    led = s.Ledger("t")
    reqs = sorted((r for r in led.rows() if "-g32-" in r.get("_key", "")), key=lambda r: r["idx"])
    assert len(reqs) == 4 and all(r["out_tokens"] == min(r_["output_length"], 4) for r, r_ in zip(reqs, rows))
    assert s.grid_n(24, 300, 600) == 600 and s.grid_n(16, 300, 600) == 300   # 1 req/s x 600 s; 0.5 req/s -> floor
    # resume: the search is done, nothing is served again, the result file is rewritten
    SEEN.clear()
    res.unlink()
    s.main()
    assert not SEEN and json.loads(res.read_text())["lo"] == 48
