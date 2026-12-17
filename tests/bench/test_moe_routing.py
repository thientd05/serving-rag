"""Tests of bench/profiling/moe_routing.py without a GPU: the safetensors header parser sums the bytes of each expert, and
summarize() counts distinct experts per pure decode step and turns them into minimum weight bytes.
  .venv/bin/python -m pytest tests/bench/test_moe_routing.py -q
"""
import json
import struct

import torch

from bench.profiling import moe_routing as mr


def write_safetensors(path, tensors):
    """Header-only safetensors file (the parser reads only the header): {name: nbytes}."""
    hdr, off = {"__metadata__": {"format": "pt"}}, 0
    for name, nb in tensors.items():
        hdr[name] = {"dtype": "U8", "shape": [nb], "data_offsets": [off, off + nb]}
        off += nb
    raw = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * off)


def test_expert_bytes(tmp_path):
    t1, t2 = {}, {}
    for L in range(2):
        for E in range(3):
            # split one expert's tensors over two files, as sharded checkpoints do
            t1[f"model.layers.{L}.mlp.experts.{E}.gate_proj.weight_packed"] = 100 + E
            t2[f"model.layers.{L}.mlp.experts.{E}.down_proj.weight_scale"] = 10
        t1[f"model.layers.{L}.mlp.gate.weight"] = 999                     # router: not an expert
        t1[f"model.layers.{L}.self_attn.q_proj.weight"] = 999
    write_safetensors(tmp_path / "a.safetensors", t1)
    write_safetensors(tmp_path / "b.safetensors", t2)
    assert mr.expert_bytes(tmp_path) == {0: [110, 111, 112], 1: [110, 111, 112]}


def test_summarize():
    eb = {0: [10, 10, 10, 10], 1: [20, 20, 20, 20]}
    big = {"n": 300, "layers": {0: 4, 1: 4}}                                   # prefill chunk: count only
    s1 = {"n": 2, "layers": {0: torch.tensor([[0, 1], [1, 2]]), 1: torch.tensor([[3, 3], [3, 3]])}}
    s2 = {"n": 2, "layers": {0: torch.tensor([[0, 1], [2, 3]]), 1: torch.tensor([[0, 1], [0, 1]])}}
    tail = {"n": 1, "layers": {0: torch.tensor([[0, 1]]), 1: torch.tensor([[0, 1]])}}   # batch draining: not counted
    out = mr.summarize([big, s1, s2, tail], eb, batch=2, E=4, k=2)
    assert out["decode_steps"] == 2 and out["small_steps_n"] == [2, 2, 1]
    assert out["distinct_per_step_layer"] == [[3, 1], [4, 2]]
    assert out["distinct_per_layer_mean"] == [3.5, 1.5]
    assert out["distinct_mean"] == 10 / 4
    # bytes per step: 3*10 + 1*20 = 50 and 4*10 + 2*20 = 80
    assert out["min_weight_bytes_per_step"]["mean"] == 65
    assert out["distinct_uniform_reference"] == 4 * (1 - (1 - 2 / 4) ** 2)
    assert json.dumps(out)


def test_summarize_no_decode_step():
    out = mr.summarize([{"n": 300, "layers": {0: 4}}], {0: [10]}, batch=16)
    assert out["decode_steps"] == 0 and out["min_weight_bytes_per_step"] is None
