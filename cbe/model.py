"""The vLLM model as layer ops for the blend, flash attention, and the hook that hands the loaded model to the engine.

Ops follow vllm/model_executor/models/qwen3_moe.py (Qwen3MoeAttention.forward, Qwen3MoeDecoderLayer.forward), with
vLLM's fused residual RMSNorm: state = (hidden, residual).
"""
import os

import torch

MODEL = {}  # "model": the vLLM nn.Module of this process (in-process engine, VLLM_ENABLE_V1_MULTIPROCESSING=0)


def install_model_hook():
    """Wrap Worker.load_model: keep the model for the connector, and drop the safetensors from the page cache (on a
    31.9 GiB container the cached 15.5 GB of weights plus a 24 GB pinned store hit the cgroup limit: OOM, 2026-10-18)."""
    from vllm.v1.worker import gpu_worker
    if getattr(gpu_worker.Worker.load_model, "_cbe", False):
        return
    orig = gpu_worker.Worker.load_model

    def load_model(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        MODEL["model"] = self.model_runner.get_model()
        drop_page_cache(self.model_config.model)
        return out

    load_model._cbe = True
    gpu_worker.Worker.load_model = load_model


def drop_page_cache(model_dir):
    if not os.path.isdir(str(model_dir)):
        return
    for f in os.listdir(model_dir):
        if f.endswith(".safetensors"):
            fd = os.open(os.path.join(model_dir, f), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)


class Qwen3Ops:
    def __init__(self, model):
        self.model = model
        self.layers = model.model.layers
        a = self.layers[0].self_attn
        self.nh, self.nkv, self.hd = a.num_heads, a.num_kv_heads, a.head_dim
        self.rotary = a.rotary_emb
        assert self.rotary.is_neox_style, "cbe.rope assumes neox RoPE (Qwen3)"

    def embed(self, ids):
        m = self.model
        h = m.embed_input_ids(ids) if hasattr(m, "embed_input_ids") else m.model.embed_tokens(ids)
        return (h, None)

    def qkv(self, i, state, pos):
        L = self.layers[i]
        a = L.self_attn
        h, res = state
        if res is None:
            res = h
            x = L.input_layernorm(h)
        else:
            x, res = L.input_layernorm(h, res)
        qkv, _ = a.qkv_proj(x)
        q, k, v = qkv.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        n = q.shape[0]
        q = a.q_norm(q.view(n, self.nh, self.hd)).view(n, -1)
        k = a.k_norm(k.view(n, self.nkv, self.hd)).view(n, -1)
        q, k = a.rotary_emb(pos, q, k)
        return q.view(n, self.nh, self.hd), k.view(n, self.nkv, self.hd), v.view(n, self.nkv, self.hd), res

    def post(self, i, res, attn):
        L = self.layers[i]
        o, _ = L.self_attn.o_proj(attn.reshape(attn.shape[0], -1))
        h, res = L.post_attention_layernorm(o, res)
        return (L.mlp(h), res)


def flash_attn(ops):
    """Causal varlen flash attention with each layer's own vLLM settings (scale, window, softcap, FA version,
    descales), as vLLM's FlashAttention backend passes them (vllm/v1/attention/backends/flash_attn.py). causal=True
    aligns the mask bottom-right when there are fewer queries than keys, as the original CacheBlend code
    (LowerTriangularFromBottomRightMask, CB xformers.py)."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    attn_layers = [L.self_attn.attn for L in ops.layers]

    def attn(q, k, v, cu_q, cu_k, mq, mk, l):
        a = attn_layers[l]
        im = a.impl
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        if hasattr(im, "tq_config"):   # TurboQuant layer: its own prefill call (turboquant_attn.py:372-407)
            return flash_attn_varlen_func(**tq_attn_kwargs(im, q, k, v, cu_q, cu_k, mq, mk))
        out = torch.empty_like(q)
        ds = (cu_q.shape[0] - 1, k.shape[1])
        flash_attn_varlen_func(q=q, k=k, v=v, out=out, cu_seqlens_q=cu_q, max_seqlen_q=mq, cu_seqlens_k=cu_k,
                               max_seqlen_k=mk, softmax_scale=im.scale, causal=True, alibi_slopes=im.alibi_slopes,
                               window_size=im.sliding_window, block_table=None, softcap=im.logits_soft_cap,
                               scheduler_metadata=None, fa_version=im.vllm_flash_attn_version,
                               q_descale=a._q_scale.expand(ds), k_descale=a._k_scale.expand(ds),
                               v_descale=a._v_scale.expand(ds))
        return out

    return attn


def tq_attn_kwargs(im, q, k, v, cu_q, cu_k, mq, mk):
    """Arguments TurboQuantAttentionImpl._flash_attn_varlen passes (its impl has no FlashAttention fields such as
    alibi_slopes or vllm_flash_attn_version); vllm/v1/attention/backends/fa_utils.py:22-28 imports the same
    vllm.vllm_flash_attn.flash_attn_varlen_func on CUDA."""
    kw = dict(q=q, k=k, v=v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=mq, max_seqlen_k=mk,
              softmax_scale=im.scale, causal=True)
    if im.fa_version is not None:
        kw["fa_version"] = im.fa_version
    return kw


def sdpa_attn(scale):
    """CPU / test reference of attn(): per sequence, query row j of n_q sees keys <= j + n_k - n_q (bottom-right)."""
    import torch.nn.functional as F

    def attn(q, k, v, cu_q, cu_k, mq, mk, l):
        outs = []
        cq, ck = cu_q.tolist(), cu_k.tolist()
        for i in range(len(cq) - 1):
            qq, kk, vv = q[cq[i]:cq[i + 1]], k[ck[i]:ck[i + 1]], v[ck[i]:ck[i + 1]]
            nq, nk = qq.shape[0], kk.shape[0]
            rep = qq.shape[1] // kk.shape[1]
            kk, vv = kk.repeat_interleave(rep, 1), vv.repeat_interleave(rep, 1)
            m = torch.arange(nk)[None, :] <= (torch.arange(nq)[:, None] + nk - nq)
            o = F.scaled_dot_product_attention(qq.transpose(0, 1).float(), kk.transpose(0, 1).float(),
                                               vv.transpose(0, 1).float(), attn_mask=m, scale=scale)
            outs.append(o.transpose(0, 1).to(q.dtype))
        return torch.cat(outs)

    return attn
