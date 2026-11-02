"""Tests of the two serving loops of bench/serve2a.py (serve_step for LLMEngine, serve_async for AsyncLLM) against fake
engines that emit one token per 10 ms step: arrival times, token times, finished rows, and the early stop.
  python3 -m pytest bench/test_serve2a_harness.py -q
"""
import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve2a as s  # noqa: E402

STEP = 0.01   # s per engine step
N_OUT = 3     # tokens per request


def out(rid, n):
    return NS(request_id=rid, finished=n >= N_OUT, outputs=[NS(token_ids=list(range(n)), text="x" * n)])


class FakeStepEngine:
    """LLMEngine stand-in: every step() emits one more token for each running request."""
    def __init__(self):
        self.run, self.aborted = {}, []

    def add_request(self, rid, prompt, sp):
        self.run[rid] = 0

    def has_unfinished_requests(self):
        return bool(self.run)

    def abort_request(self, rids):
        self.aborted += rids
        for r in rids:
            self.run.pop(r, None)

    def step(self):
        time.sleep(STEP)
        outs = []
        for r in list(self.run):
            self.run[r] += 1
            outs.append(out(r, self.run[r]))
            if self.run[r] >= N_OUT:
                del self.run[r]
        return outs


class FakeAsyncEngine:
    """AsyncLLM stand-in: generate() yields one more token per STEP; cancellation counts as an abort."""
    def __init__(self):
        self.aborted = []

    async def generate(self, prompt, sp, rid):
        try:
            for n in range(1, N_OUT + 1):
                await asyncio.sleep(STEP)
                yield out(rid, n)
        except (asyncio.CancelledError, GeneratorExit):
            self.aborted.append(rid)
            raise


def collector(limit=None):
    rows, state = [], {"bad": 0}

    def on_output(p, o, t):
        if p["first"] is None:
            p["first"] = t
        p["tok_t"] += [t] * (len(o.outputs[0].token_ids) - len(p["tok_t"]))
        if not o.finished:
            return False
        rows.append({"i": p["i"], "first": p["first"], "tok_t": list(p["tok_t"])})
        state["bad"] += 1
        return True

    def over():
        return limit is not None and state["bad"] > limit
    return rows, on_output, over


def run(harness, idx, arrive, limit=None):
    rows, on_output, over = collector(limit)
    prompts = {i: [1, 2] for i in idx}
    t0 = time.time()
    if harness == "step":
        eng = FakeStepEngine()
        aborted = s.serve_step(eng, idx, arrive, t0, prompts, lambda i: None, on_output, over)
    else:
        eng = FakeAsyncEngine()
        aborted = asyncio.run(s.serve_async(eng, idx, arrive, t0, prompts, lambda i: None, on_output, over))
    return rows, aborted, eng


def check_complete(harness):
    idx = [10, 11, 12]
    arrive = {10: 0.0, 11: 0.05, 12: 0.10}
    rows, aborted, _ = run(harness, idx, arrive)
    assert not aborted and sorted(r["i"] for r in rows) == idx
    for r in rows:
        assert len(r["tok_t"]) == N_OUT
        assert r["first"] >= arrive[r["i"]] - 1e-3          # never served before its arrival
        assert r["first"] - arrive[r["i"]] < 0.05           # ... and started promptly (idle engine)
        assert r["tok_t"] == sorted(r["tok_t"])


def test_step_serves_all_on_time():
    check_complete("step")


def test_async_serves_all_on_time():
    check_complete("async")


def check_early_stop(harness):
    # "over" after the first finished request: later arrivals never start, running ones are aborted
    idx = [0, 1, 2, 3]
    arrive = {0: 0.0, 1: 0.005, 2: 0.5, 3: 0.6}
    t = time.time()
    rows, aborted, eng = run(harness, idx, arrive, limit=0)
    assert aborted
    assert time.time() - t < 0.4                         # did not wait for the arrivals at 0.5 / 0.6 s
    done = {r["i"] for r in rows}
    assert 2 not in done and 3 not in done
    assert len(done) + len(set(eng.aborted)) == 2         # requests 0 and 1: finished or aborted


def test_step_early_stop():
    check_early_stop("step")


def test_async_early_stop():
    check_early_stop("async")


def test_async_already_over_starts_nothing():
    rows, aborted, eng = run("async", [0, 1], {0: 0.0, 1: 0.0}, limit=-1)
    assert aborted and rows == [] and eng.aborted == []


def test_sched_hook_and_dump(tmp_path):
    """sched_hook records one row per schedule() call and counts preemptions; sched_dump writes them relative to t_start."""
    import json

    class FakeSched:
        def __init__(self):
            self.running, self.waiting, self.usage = ["a", "b"], ["c"], 0.25

        def schedule(self, throttle=False):
            return NS(num_scheduled_tokens={"a": 1, "b": 512}, total_num_scheduled_tokens=513)

        def _preempt_request(self, req, ts):
            self.running.remove(req)

        def get_request_counts(self):
            return len(self.running), len(self.waiting)

        def get_kv_cache_usage(self):
            return self.usage

    sch = FakeSched()
    eng = NS(engine_core=NS(engine_core=NS(scheduler=sch)))
    s.SCHED.update(preempt=0, steps=[])
    s.sched_hook(eng)
    t0 = time.time()
    sch.schedule(False)
    sch._preempt_request("a", 0.0)
    sch.schedule(False)
    s.sched_dump(tmp_path / "x.json", t0, 0.5)
    d = json.loads((tmp_path / "x.json").read_text())
    assert d["cols"] == s.SCHED_COLS and d["rate"] == 0.5 and len(d["steps"]) == 2
    r0, r1 = d["steps"]
    assert r0[1:] == [513, 1, 2, 2, 1, 0.25, 0] and r1[1:] == [513, 1, 2, 1, 1, 0.25, 1]
    assert 0 <= r0[0] <= r1[0] < 5 and s.SCHED["steps"] == []
