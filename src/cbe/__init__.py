"""cbe: a CacheBlend engine (non-prefix KV reuse, arXiv 2405.16444) plugged into vLLM 0.31 as a KV connector.

What it does, in the order a request meets it (details in each module's docstring):
  segments.py   split the prompt at the separator; each context segment is a chunk keyed by its own tokens; the
                query (last segment) is never cached.
  connector.py  vLLM KV connector: lookup + pin of stored chunks (scheduler), blend before the forward (worker),
                store of the new chunks after the forward.
  store.py      chunk KV in a pinned CPU pool, one exact-size range per chunk (whole-chunk LRU), + a disk tier written in
                the background and read layer by layer with kernel readahead.
  blend.py      HKVD selective recompute (CacheBlend §4) of a batch of requests, and the layer loader (copies one layer
                ahead on a side stream, RoPE position fix, zeroed gaps, paged write).
  rope.py       position fix of a stored key: one rotation by (new - old) position.
  model.py      the vLLM Qwen3(-MoE) layers as ops for the blend, flash attention, the model hook.

Use (in-process vLLM, VLLM_ENABLE_V1_MULTIPROCESSING=0):

    import cbe; cbe.install()
    llm = LLM(model, kv_transfer_config=cbe.kv_config(sep=tok.encode("# #", add_special_tokens=False),
                                                      r=0.16, cpu_gb=16, disk_gb=200, disk_dir="/root/cbe_kv"))
    ... cbe.pop_stats(cbe.STATS, request_id)   # per-request numbers (bench/serving/serve2a.py fields)
"""


def install():
    from cbe.model import install_model_hook
    install_model_hook()


def kv_config(**opts):
    from vllm.config import KVTransferConfig
    return KVTransferConfig(kv_connector="CBEConnector", kv_connector_module_path="cbe.connector",
                            kv_role="kv_both", kv_connector_extra_config=dict(opts))


def __getattr__(name):  # STATS, LOOKUP, STORED, pop_stats, store() without importing vLLM at package import
    if name in ("STATS", "LOOKUP", "STORED", "pop_stats", "SHARED", "sync_stores"):
        from cbe import connector
        return getattr(connector, name)
    raise AttributeError(name)
