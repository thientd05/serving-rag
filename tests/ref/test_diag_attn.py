"""src/ref/diag_attn.py on a tiny random Qwen3 (QK-norm) and Qwen2 (no QK-norm): sanity of the attention metrics."""
import pytest
import torch

from ref.cacheblend import RefQwen3Moe
from ref.diag_attn import run_one


@pytest.fixture(autouse=True, scope="module")
def _float64_default():
    """float64 for this module only (a module-level set_default_dtype leaked into the other test files)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


class CharTok:
    def encode(self, s, add_special_tokens=False):
        return [ord(c) % 128 for c in s]


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_diag_attn_metrics(arch):
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    kw = dict(vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
              intermediate_size=96, rope_theta=1e6, initializer_range=0.15, tie_word_embeddings=False,
              attn_implementation="eager")
    m = (Qwen2ForCausalLM(Qwen2Config(**kw)) if arch == "qwen2" else Qwen3ForCausalLM(Qwen3Config(head_dim=8, **kw)))
    ref = RefQwen3Moe(m.eval())
    row = {"chunks": ["the cat sat on", " a mat near the door,", " then it slept", " where is the cat?"],
           "answers": [" on a mat"]}
    out = run_one(ref, CharTok(), row, think=False, seed=0, rs=(0.0, 1.0), noise=(("K", 0.0), ("V", 0.3)))
    assert ref.on_attn is None
    L = len(ref.layers)
    assert len(out["full"]) == L and all(0 < s["ctx"] <= 1 and 0 < s["top15"] <= 1 for s in out["full"])
    # r = 1 recomputes everything: attention and output identical to full prefill
    assert len(out["blend_r1.0"]["dattn"]) == L and max(out["blend_r1.0"]["dattn"]) == 0
    assert abs(out["blend_r1.0"]["kl"]) < 1e-9
    # full reuse deviates after the check layer (layers 0..1 recompute every token)
    assert out["blend_r0.0"]["dattn"][:2] == [0, 0] and max(out["blend_r0.0"]["dattn"][2:]) > 0
    # zero noise on the full KV = no deviation; real noise deviates
    assert max(out["noiseK0.0"]["dattn"]) == 0 and abs(out["noiseK0.0"]["kl"]) < 1e-6
    assert out["noiseV0.3"]["kl"] > 1e-6
    # V noise cannot change the attention probabilities of the first noisy layer (2); later layers see changed hidden
    assert out["noiseV0.3"]["dattn"][:3] == [0, 0, 0] and out["noiseV0.3"]["dattn"][3] > 0


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_diag_sink_variants(arch):
    """src/ref/diag_sink.py: old KV behind a prefix keeps chunk 0 exact; r = 1 matches full whatever the prefix."""
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
    from ref.cacheblend import build_old_kv
    from ref.diag_sink import old_kv, run_one as sink_run
    torch.manual_seed(0)
    kw = dict(vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
              intermediate_size=96, rope_theta=1e6, initializer_range=0.15, tie_word_embeddings=False,
              attn_implementation="eager")
    m = (Qwen2ForCausalLM(Qwen2Config(**kw)) if arch == "qwen2" else Qwen3ForCausalLM(Qwen3Config(head_dim=8, **kw)))
    ref = RefQwen3Moe(m.eval())
    chunks = [[1, 2, 3], [10, 11, 12, 13], [20, 21, 22]]
    assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
               for a, b in zip(old_kv(ref, chunks, ()), build_old_kv(ref, chunks)))
    _, full = ref.prefill([t for c in chunks for t in c])
    wp = old_kv(ref, chunks, [1])
    # chunk 0 exact up to the fp32 softmax in attend (prompts of different length): ~3e-7
    assert all(torch.allclose(w[0][:3], f[0][:3], atol=1e-5) and torch.allclose(w[1][:3], f[1][:3], atol=1e-5)
               for w, f in zip(wp, full))
    row = {"chunks": ["the cat sat on", " a mat near the door,", " then it slept", " where is the cat?"],
           "answers": [" on a mat"]}
    out = sink_run(ref, CharTok(), row, think=False, rs=(0.0, 1.0))
    assert out["n_chunks"] == 2 and len(out["cs_full"]) == len(ref.layers)
    for how in ("std", "bos", "instr"):
        assert abs(out[f"{how}_r1.0"]["kl"]) < 1e-9 and out[f"{how}_r1.0"]["cs"] == out["cs_full"]
    assert out["std_r0.0"]["kl"] != out["bos_r0.0"]["kl"]


@pytest.mark.parametrize("arch", ["qwen2", "qwen3"])
def test_diag_mask_variants(arch):
    """src/ref/diag_mask.py: r = 1 matches full under both masks; at r < 1 the two masks differ."""
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM
    from ref.diag_mask import run_one as mask_run
    torch.manual_seed(0)
    kw = dict(vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
              intermediate_size=96, rope_theta=1e6, initializer_range=0.15, tie_word_embeddings=False,
              attn_implementation="eager")
    m = (Qwen2ForCausalLM(Qwen2Config(**kw)) if arch == "qwen2" else Qwen3ForCausalLM(Qwen3Config(head_dim=8, **kw)))
    ref = RefQwen3Moe(m.eval())
    row = {"chunks": ["the cat sat on", " a mat near the door,", " then it slept", " where is the cat?"],
           "answers": [" on a mat"]}
    v = (("std", 1.0, "bottom_right"), ("std", 1.0, "exact"), ("std", 0.5, "bottom_right"), ("std", 0.5, "exact"),
         ("instr", 0.5, "exact"))
    out = mask_run(ref, CharTok(), row, think=False, variants=v)
    assert abs(out["std_r1.0_br"]["kl"]) < 1e-9 and abs(out["std_r1.0_exact"]["kl"]) < 1e-9
    assert out["std_r0.5_br"]["kl"] != out["std_r0.5_exact"]["kl"] and "instr_r0.5_exact" in out
