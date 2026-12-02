# cbe: CacheBlend as a vLLM KV connector

An implementation of [CacheBlend](https://arxiv.org/abs/2405.16444) (non-prefix KV reuse for RAG) plugged into
vLLM 0.31 through its KV-connector interface. Each retrieved chunk's KV is computed once, stored, and reused in later
prompts at any position; only the r % of tokens with the largest KV deviation at a check layer are recomputed.

| Module | Role |
|---|---|
| `segments.py` | split the prompt at a separator; each context segment is a chunk keyed by its tokens (the query is never cached) |
| `connector.py` | vLLM KV connector: lookup and pin of stored chunks (scheduler side), blend before the forward (worker side), store after |
| `store.py` | chunk KV in a pinned CPU pool (whole-chunk LRU) plus a disk tier written in the background and read layer by layer |
| `blend.py` | selective recompute (CacheBlend §4) for a batch, layer loader on a side stream, RoPE position fix, paged write |
| `rope.py` | re-rotate a stored key from its old to its new position |
| `model.py` | vLLM's Qwen3(-MoE) layers as ops for the blend, and the model hook |
| `tq.py`, `vops.py` | TurboQuant-compressed KV support and small vector ops |

```python
import cbe; cbe.install()
llm = LLM(model, kv_transfer_config=cbe.kv_config(sep=tok.encode("# #", add_special_tokens=False),
                                                  r=0.16, cpu_gb=16, disk_gb=200, disk_dir="/root/cbe_kv"))
```

**Finding.** On Qwen3-30B-A3B, r = 0.16 is 1.6× faster to first token but loses 0.04–0.07 F1 on MuSiQue / 2WikiMQA.
The same harness keeps quality on Mistral-7B, the paper's model. `../ref/` holds a plain-PyTorch reference
implementation (the correctness oracle) and the attention diagnostics used to compare the two model families.
