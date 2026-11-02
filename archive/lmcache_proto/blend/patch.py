"""Make LMCache v0.5.6 in-process CacheBlend run on Qwen3-MoE with the Qwen3 tokenizer (branch (a), reports/g0.md).

Import before building the vLLM engine, in the process that hosts the model
(VLLM_ENABLE_V1_MULTIPROCESSING=0):   import blend.patch; blend.patch.apply()

1. Model: `infer_model_from_vllm` raises NotImplementedError for anything but Llama/Qwen2/Qwen3 dense
   [LMC lmcache/v1/compute/models/utils.py:16-33]. Qwen3-MoE layers expose the same attention attributes and
   q_norm/k_norm as Qwen3 dense (reports/g0.md, items 1-2), so it maps to LMCQwen3Model.
2. Separator: SegmentTokenDatabase drops the first separator token assuming a BOS
   [LMC lmcache/v1/token_database.py:466]. Qwen3 adds no BOS: " # # " encodes to [671, 671, 220] and [1:]
   leaves [671, 220], so every segment keeps a stray " #" and its hash no longer matches the chunk stored on
   its own (checked with the Qwen3 tokenizer, 2026-10-15). Use the full encoding when no BOS is prepended.
3. Registration: the blender looks the model up in VLLMModelTracker [LMC lmcache/v1/compute/blend/utils.py:39],
   but nothing in LMCache v0.5.6 or vLLM v0.31.0 calls VLLMModelTracker.register_model (grep, 2026-10-15), so
   connector init fails with "vllm model for vllm-instance not found" (results of p1b, 2026-10-15). Register the
   model right after the worker loads it (vllm/v1/worker/gpu_worker.py:538-545), before the connector is built.
4. KV layout: vLLM 0.31 stores each layer as 4-D [NB, BS, NH, 2*HS] with K = [..., :HS], V = [..., HS:]
   (vllm/v1/kv_cache_layout.py:15-28, vllm/v1/attention/backends/flash_attn.py:1302); LMCache detects it as
   NL_X_NB_BS_NH_CS, but its layerwise kernel single_layer_kv_transfer, the path blending uses, only handles
   5-D formats with a separate K/V axis (LMC csrc/cuda/mem_kernels.cu:1101-1145) and fails with
   "IndexError: Dimension out of range" (logs/p1b.log, 2026-10-15). kv_transfer_cs() does that copy in PyTorch
   (gather/scatter by slot). It is a compatibility shim, slower than a fused kernel: P3 times it separately.
5. Forward context: the blender runs the cached tokens through layer.mlp inside start_load_kv, i.e. inside the
   forward context of the *scheduled* batch. vLLM 0.31's MoE router slices get_forward_context().is_padding to its
   own token count (vllm/model_executor/layers/fused_moe/router/fused_topk_router.py:21-22), which is sized for the
   scheduled batch, so topk fails with "is_padding size mismatch, expected: 3127" (logs/p1b.log, 2026-10-15).
   No token of the blended prefix is padding, so is_padding is cleared while the blender runs.
6. Query segment: LMCache caches every segment, including the last one (the query). When the query text repeats
   (MultiNews has one fixed instruction, no per-case question) the whole prompt hits, vLLM has no token left to
   compute, and the output is garbage with TTFT ~0.03 s (36/51 MultiNews rows, results/quality, 2026-10-15).
   CacheBlend always recomputes the query (CB appends it to the selected set, xformers.py:212-213), so the
   scheduler-side lookup (LMCacheLookupClient, which decides how many tokens are loaded) ignores the last segment
   of a prompt with >= 2 segments. Worker-side retrieve/store are unchanged: retrieve is called on the cached
   prefix only, so dropping its last segment there drops a real chunk (first attempt did that: "size of tensor a
   (3127) must match ... (2613)", logs/p2diag.log). A stored query segment is harmless once lookup ignores it.
7. Diagnostic variants of the check-layer selection (env, default = LMCache behaviour, LMC blender.py:89-114):
   BLEND_GAPS=force  separator tokens between segments (gaps: no cached KV, zero-filled, gpu_connectors.py:915-917)
                     are always recomputed, like CB always recomputes its suffix; they count inside the r budget.
   BLEND_DEV=v       deviation on V (original repo, CB xformers.py:210) instead of post-RoPE K (LMCache).
   BLEND_MASK=exact  attention of the selected (sparse) queries with the exact causal mask (key j visible to the
                     query at original position p iff j <= p), via SDPA, instead of flash_attn_varlen(causal=True)
                     whose mask is bottom-right aligned when n_q < n_k (LMC compute/attention/flash_attn.py:80-101;
                     metadata only shortens the query side, compute/attention/metadata.py:31-36). Hypothesis H5.
                     Diagnostic only: materializes an n_q x n_k mask, slower than FlashAttention.
10. Blend skipped when vLLM already computed every token LMCache would load (mask all False), instead of the
   assertion in LMC token_database.py:538 that kills the engine under load (Fig. 14 warm-up, 2026-10-16).
9. BLEND_ROPE_GPU=1 (variant, default off = LMCache behaviour): FusedRope keeps the RoPE cos/sin table on the CPU
   (LMC compute/positional_encoding.py:62) and calls .to(k.device) on every rotation, i.e. every layer of every
   request (:72). For Qwen3-2507 the table is 262144 positions x 128 x bf16 = 64 MiB, so each blended request
   copies 48 x 64 MiB = 3.2 GB host-to-device (nsys: 48 H2D copies of 67.1 MB per blend, results/nsys/*56083610*).
   The variant moves the table to the GPU once.
11. BLEND_ENGINE=<spec> (phase 2, default off = LMCache's blender): LMCache only loads the reused KV (its layerwise
   retriever, with RoPE fix and zeroed gaps) into vLLM's paged memory, then blend/engine.py recomputes the chosen
   context tokens on that paged KV (methods: hkvd, grad, epic, prophet, full; see its docstring). ProphetKV needs the
   query tokens, which start_load_kv does not pass to the blender (it passes tokens[:lmcache_cached_tokens],
   LMC integration/vllm/vllm_v1_adapter.py:820-839), so start_load_kv is wrapped to keep each loading request's
   token_ids. Per-request engine stats go to blend.patch.ENGINE_STATS (in-process run). With APE (T, S) or gen=1 the
   engine also generates the greedy answer itself (BLEND_MAX_NEW, BLEND_STOP_IDS set by bench/quality.py); vLLM's own
   output for that request is then only kept for reference.
12. BLEND_2A=1 (phase 2a): blend/fix2a.py replaces LMCache's lookup / load / store / blend path (A14, A5, A16-A20,
   A10b, A22, B6, B1/B2, B13s; B12 forced on); BLEND_2A_OFF switches parts back to LMCache. See its docstring.
8. BLEND_DEBUG_KV=<path>: at layers 0 and 1, log per-request relative error between the loaded old K (after
   LMCache's RoPE fix) and freshly computed K at the same positions. At layer 0 K depends only on the token and
   its position, so for correctly position-fixed reused chunks the error must be bf16 rounding only.
"""
import collections
import time

import torch

_applied = False
_blend_skips = 0
ENGINE_STATS = []                    # one dict per engine blend (item 11)
_engine = {"spec": None, "text": "", "on": True}  # current engine spec (set_engine); "on" False = load only
                                                  # (bench/quality.py turns it off while storing chunks)


def set_engine(text):
    from blend import engine as E
    _engine.update(spec=E.parse_spec(text), text=text)
_pending_tokens = collections.deque()  # full prompt token_ids of requests start_load_kv is about to blend


def kv_transfer_cs(lmc_buf, kv_layer, slot_mapping, to_paged, token_major=False):
    """Copy between an LMCache buffer [2, T, NH*HS] ([T, 2, NH*HS] if token_major) and one vLLM layer
    [NB, BS, NH, 2*HS] at the given slots (slot = block * BS + offset; negative slots are padding)."""
    bs, nh, cs = kv_layer.shape[1], kv_layer.shape[2], kv_layer.shape[3]
    hs = cs // 2
    valid = slot_mapping >= 0
    slots = slot_mapping[valid].long()
    blk, off = slots // bs, slots % bs
    k_buf = lmc_buf[:, 0] if token_major else lmc_buf[0]
    v_buf = lmc_buf[:, 1] if token_major else lmc_buf[1]
    if to_paged:
        k = k_buf[valid].reshape(-1, nh, hs)
        v = v_buf[valid].reshape(-1, nh, hs)
        kv_layer[blk, off] = torch.cat([k, v], dim=-1).to(kv_layer.dtype)
    else:
        x = kv_layer[blk, off]  # [T', NH, 2*HS]
        k_buf[valid] = x[..., :hs].reshape(len(slots), nh * hs).to(k_buf.dtype)
        v_buf[valid] = x[..., hs:].reshape(len(slots), nh * hs).to(v_buf.dtype)


def apply():
    global _applied
    if _applied:
        return
    import lmcache.v1.compute.blend.blender as blender_mod
    import lmcache.v1.token_database as tdb
    from lmcache.v1.compute.models.qwen3 import LMCQwen3Model

    orig_infer = blender_mod.infer_model_from_vllm

    def infer_model_from_vllm(vllm_model, blender, enable_sparse=False):
        if type(vllm_model).__name__ == "Qwen3MoeForCausalLM":
            return LMCQwen3Model(vllm_model, blender, enable_sparse)
        if type(vllm_model).__name__ == "MistralForCausalLM":  # control run: subclasses the Llama classes
            from lmcache.v1.compute.models.llama import LMCLlamaModel  # (vllm/model_executor/models/mistral.py:77-236)
            return LMCLlamaModel(vllm_model, blender, enable_sparse)
        return orig_infer(vllm_model, blender, enable_sparse)

    blender_mod.infer_model_from_vllm = infer_model_from_vllm

    orig_init = tdb.SegmentTokenDatabase.__init__

    def seg_init(self, config, metadata):
        orig_init(self, config, metadata)
        full = self.tokenizer.encode(config.blend_special_str)
        probe = self.tokenizer.encode("a")
        adds_bos = len(probe) > 1 or (self.tokenizer.bos_token_id is not None and probe[:1] == [self.tokenizer.bos_token_id])
        if not adds_bos:
            import torch
            self.sep_tokens = torch.tensor(full, device="cpu")
            self.sep_len = len(full)

    tdb.SegmentTokenDatabase.__init__ = seg_init

    orig_process = tdb.SegmentTokenDatabase.process_tokens

    def process_tokens(self, tokens=None, *args, **kwargs):
        out = list(orig_process(self, tokens, *args, **kwargs))
        if getattr(self, "drop_query_segment", False) and tokens is not None and len(out) >= 2:
            out = out[:-1]
        yield from out

    tdb.SegmentTokenDatabase.process_tokens = process_tokens

    import lmcache.v1.lookup_client.lmcache_async_lookup_client as alc
    import lmcache.v1.lookup_client.lmcache_lookup_client as slc
    for cls in (slc.LMCacheLookupClient, alc.LMCacheAsyncLookupClient):
        orig_client_init = cls.__init__

        def client_init(self, *args, _orig=orig_client_init, **kwargs):
            _orig(self, *args, **kwargs)
            db = getattr(self, "token_database", None)
            if isinstance(db, tdb.SegmentTokenDatabase):
                db.drop_query_segment = True

        cls.__init__ = client_init

    from vllm.v1.worker import gpu_worker
    orig_load = gpu_worker.Worker.load_model

    def load_model(self, *args, **kwargs):
        out = orig_load(self, *args, **kwargs)
        drop_model_page_cache(self.model_config.model)
        from lmcache.integration.vllm.utils import ENGINE_NAME
        from lmcache.v1.compute.models.utils import VLLMModelTracker
        VLLMModelTracker.register_model(ENGINE_NAME, self.model_runner.get_model())
        return out

    gpu_worker.Worker.load_model = load_model

    import lmcache.v1.gpu_connector.gpu_connectors as gc
    import lmcache.lmcache_native as lmcache_native
    if hasattr(type(gc.device_ops), "ensure_native"):
        gc.device_ops.ensure_native()  # native ops bind lazily; bind now so they cannot overwrite the wrapper later
    orig_xfer = gc.device_ops.single_layer_kv_transfer
    cs_fmt = lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS

    def single_layer_kv_transfer(lmc_buf, kv_layer, slot_mapping, direction, engine_kv_format, token_major=False):
        if engine_kv_format == cs_fmt:
            return kv_transfer_cs(lmc_buf, kv_layer, slot_mapping,
                                  direction == lmcache_native.TransferDirection.H2D, token_major)
        return orig_xfer(lmc_buf, kv_layer, slot_mapping, direction, engine_kv_format, token_major)

    gc.device_ops.single_layer_kv_transfer = single_layer_kv_transfer

    import os
    from vllm.forward_context import get_forward_context, is_forward_context_available
    orig_blend = blender_mod.LMCBlender.blend

    def blend(self, *args, **kwargs):
        # Item 10: under load (Fig. 14 warm-up, 1000 queued requests, vLLM KV pool 92% full) a request can reach
        # start_load_kv with vllm_cached_tokens >= lmcache_cached_tokens: the token mask is then all False and
        # SegmentTokenDatabase.process_tokens asserts (LMC token_database.py:538, seen 2026-10-16 on 56133769).
        # vLLM already holds every token LMCache would load, so there is nothing to blend: skip and count.
        tokens = args[0] if args else kwargs.get("tokens")
        mask = args[1] if len(args) > 1 else kwargs.get("mask")
        if tokens is not None and (len(tokens) == 0 or (
                mask is not None and mask.numel() - int(mask.long().sum()) >= len(tokens))):
            global _blend_skips
            _blend_skips += 1
            print(f"[blend.patch] skip blend #{_blend_skips}: {len(tokens)} LMCache tokens already computed by vLLM",
                  flush=True)
            return None
        ctx = get_forward_context() if is_forward_context_available() else None
        saved = ctx.is_padding if ctx is not None else None
        if ctx is not None:
            ctx.is_padding = None
        try:
            if _engine["spec"] is not None:
                return engine_blend(self, tokens, mask, **kwargs)
            return orig_blend(self, *args, **kwargs)
        finally:
            if ctx is not None:
                ctx.is_padding = saved

    if os.environ.get("BLEND_ENGINE"):
        from blend import engine as E
        set_engine(os.environ["BLEND_ENGINE"].split(";")[0])

        def engine_blend(self, tokens, mask, **kw):
            assert kw.get("vllm_cached_tokens", 0) == 0, "engine path assumes no vLLM prefix hit (prefix caching off)"
            t0 = time.perf_counter()
            dev = kw["slot_mapping"].device
            ctx_ids = (torch.as_tensor(tokens) if not torch.is_tensor(tokens) else tokens).to(dev).long()
            full = None
            while _pending_tokens:  # requests that start_load_kv blends, in order; match on the prefix
                cand = _pending_tokens.popleft()
                if len(cand) > len(ctx_ids) and torch.equal(torch.as_tensor(cand[:len(ctx_ids)], device=dev), ctx_ids):
                    full = cand
                    break
            retriever = self.cache_engine.retrieve_layer(ctx_ids, mask, **kw)
            for _ in range(self.num_layers + 2):
                next(retriever)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            kvc = self.gpu_connector.kvcaches
            assert kvc[0].dim() == 4, f"engine expects vLLM 0.31 4-D layers, got {tuple(kvc[0].shape)}"
            store = E.PagedKV(kvc, kw["slot_mapping"])
            gaps = self.gpu_connector.current_gap_positions
            q = None if full is None else torch.as_tensor(full[len(ctx_ids):], device=dev).long()
            st = {}
            if q is None or not len(q) or not _engine["on"]:  # chunk-store prompts: load only
                st["skipped_no_query"] = True
            else:
                ops = E.VllmQwen3Ops(self.layerwise_model.vllm_model)
                sel = E.run(ops, store, ctx_ids, _engine['spec'], gaps=gaps, query_ids=q, stats=st)
                if _engine['spec'].generates:  # APE needs the query and the answer tokens through its own attention
                    tg = time.perf_counter()
                    st["gen_ids"] = E.generate(ops, store, len(ctx_ids), q, _engine['spec'], sel,
                                               int(os.environ.get("BLEND_MAX_NEW", "32")),
                                               {int(x) for x in os.environ.get("BLEND_STOP_IDS", "").split(",") if x},
                                               st["first"], gaps=gaps)
                    st["gen_s"] = time.perf_counter() - tg
            torch.cuda.synchronize()
            st.update(spec=_engine["text"], load_s=t1 - t0, engine_s=time.perf_counter() - t1,
                      n_query=0 if q is None else len(q))
            ENGINE_STATS.append(st)
            return None

        import lmcache.integration.vllm.vllm_v1_adapter as ada
        orig_start = ada.LMCacheConnectorV1Impl.start_load_kv

        def start_load_kv(self, forward_context, **kwargs):
            meta = self._parent._get_connector_metadata()
            _pending_tokens.clear()
            for r in getattr(meta, "requests", []):
                if r.load_spec is not None and r.load_spec.can_load:
                    _pending_tokens.append(list(r.token_ids))
            return orig_start(self, forward_context, **kwargs)

        ada.LMCacheConnectorV1Impl.start_load_kv = start_load_kv

    blender_mod.LMCBlender.blend = blend

    import os
    gaps_mode, dev_mode = os.environ.get("BLEND_GAPS", "lmcache"), os.environ.get("BLEND_DEV", "k")
    if gaps_mode != "lmcache" or dev_mode != "k":
        blender_mod.LMCBlender.process_qkv = make_process_qkv(gaps_mode, dev_mode)
    if os.environ.get("BLEND_MASK", "bottom_right") == "exact":
        patch_exact_mask()
    if os.environ.get("BLEND_ROPE_GPU") == "1" or os.environ.get("BLEND_2A") == "1":  # 2a: B12 fix always on
        import lmcache.v1.compute.positional_encoding as pe
        orig_rope_init = pe.FusedRope.__init__

        def rope_init(self, rope, is_neox_style):
            orig_rope_init(self, rope, is_neox_style)
            self.cos_sin_cache = self.cos_sin_cache.to("cuda")

        pe.FusedRope.__init__ = rope_init
    if os.environ.get("BLEND_DEBUG_KV"):
        patch_debug_kv(os.environ["BLEND_DEBUG_KV"])
    if os.environ.get("BLEND_2A") == "1":  # item 12: phase 2a fixes, blend/fix2a.py
        from blend import fix2a
        fix2a.install()
    _applied = True


def drop_model_page_cache(model_dir):
    """Give back the page cache of the checkpoint files once the weights are on the GPU. It is charged to the
    container's cgroup (vast 56438516: memory.max 31.9 GiB) and, with the 24 GB pinned LMCache store allocated right
    after, the blend process was OOM-killed twice after a container restart (cgroup oom_kill, 2026-10-18)."""
    import glob
    import os
    for f in glob.glob(os.path.join(str(model_dir), "*.safetensors")):
        fd = os.open(f, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def patch_debug_kv(path):
    import json
    import lmcache.v1.compute.blend.blender as blender_mod
    orig = blender_mod.LMCBlender.process_qkv

    import os
    layers = None if os.environ.get("BLEND_DEBUG_LAYERS") == "all" else (0, 1)

    def process_qkv(self, q, k, v, residual, layer_id, attn_output, attn_metadata):
        # with r=1.0 every token is recomputed at every layer, so q/k/v here are the full-context values
        old_k, old_v = self.gpu_connector.get_kv(layer_id)
        if (layers is None or layer_id in layers) and q.shape[0] == old_k.shape[0]:
            pos = torch.arange(q.shape[0], device=q.device, dtype=torch.int64)
            rot = self.layerwise_model.vllm_model.model.layers[layer_id].self_attn.rotary_emb
            _, k_fresh = rot(pos, q.clone(), k.clone())
            num = (k_fresh.float() - old_k.float()).norm(dim=-1)
            rel = (num / k_fresh.float().norm(dim=-1).clamp_min(1e-6)).cpu()
            vrel = ((v.float() - old_v.float()).norm(dim=-1) / v.float().norm(dim=-1).clamp_min(1e-6)).cpu()
            gaps = self.gpu_connector.current_gap_positions
            gaps = gaps.cpu().tolist() if gaps is not None else []
            with open(path, "a") as f:
                f.write(json.dumps({"layer": layer_id, "n": len(rel), "k_rel": [round(x, 4) for x in rel.tolist()],
                                    "v_rel": [round(x, 4) for x in vrel.tolist()], "gaps": gaps}) + "\n")
        return orig(self, q, k, v, residual, layer_id, attn_output, attn_metadata)

    blender_mod.LMCBlender.process_qkv = process_qkv


def patch_exact_mask():
    import torch.nn.functional as F
    import lmcache.v1.compute.attention.flash_attn as fa
    from lmcache.integration.vllm.utils import ENGINE_NAME
    from lmcache.v1.compute.blend.utils import LMCBlenderBuilder
    orig = fa.LMCFlashAttnBackend.forward_contiguous

    def forward_contiguous(self, query, key, value, output, attn_metadata, **kwargs):
        n, N = query.shape[0], key.shape[0]
        if n == N:
            return orig(self, query, key, value, output, attn_metadata, **kwargs)
        pos = LMCBlenderBuilder.get(ENGINE_NAME).metadata.positions  # original positions of the selected tokens
        mask = torch.arange(N, device=query.device)[None, :] <= pos[:, None]
        out = F.scaled_dot_product_attention(query.transpose(0, 1)[None], key.transpose(0, 1)[None],
                                             value.transpose(0, 1)[None], attn_mask=mask[None, None],
                                             scale=self.vllm_attn_impl.scale, enable_gqa=True)
        output.copy_(out[0].transpose(0, 1))
        return output

    fa.LMCFlashAttnBackend.forward_contiguous = forward_contiguous


def make_process_qkv(gaps_mode, dev_mode):
    """LMCBlender.process_qkv (LMC lmcache/v1/compute/blend/blender.py:60-121) with the item-7 variants."""

    def process_qkv(self, q, k, v, residual, layer_id, attn_output, attn_metadata):
        old_k, old_v = self.gpu_connector.get_kv(layer_id)
        if attn_output is None:
            attn_output = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        if self.metadata.positions is None:
            self.metadata.positions = torch.arange(q.shape[0], device=q.device, dtype=torch.int64)
        attn_layer = self.layerwise_model.vllm_model.model.layers[layer_id].self_attn
        q, k = attn_layer.rotary_emb(self.metadata.positions, q, k)
        if layer_id in self.common_metadata.check_layers:
            new, old = (v, old_v) if dev_mode == "v" else (k, old_k)
            diff = torch.sum((new.to(torch.float32) - old.to(torch.float32)) ** 2, dim=[1])
            total_len = diff.shape[0]
            topk_num = max(int(total_len * self.common_metadata.recomp_ratios[0]), 1)
            gaps = self.gpu_connector.current_gap_positions
            if gaps_mode == "force" and gaps is not None and gaps.numel():
                diff[gaps] = float("inf")
            top = torch.sort(torch.topk(diff, k=topk_num).indices).values
            k, v, q, residual = k[top], v[top], q[top], residual[top]
            self.metadata.imp_indices = top
            self.metadata.positions = self.metadata.positions[top]
            attn_output = attn_output[:topk_num]
            attn_metadata.update_from_top_indices(top)
        if self.metadata.imp_indices is not None:
            old_k[self.metadata.imp_indices] = k
            old_v[self.metadata.imp_indices] = v
            return q, old_k, old_v, residual, attn_output, attn_metadata
        return q, k, v, residual, attn_output, attn_metadata

    return process_qkv


def separator_ids(tokenizer, blend_special_str):
    """Token ids to put between chunks in a prompt; must equal SegmentTokenDatabase.sep_tokens after apply()."""
    return tokenizer.encode(blend_special_str, add_special_tokens=False)
