"""RoPE position fix of a reused chunk (CacheBlend §3), PyTorch reference of the vLLM op path (src/cbe/vops.py rope).

The store keeps keys BEFORE RoPE, as the original CacheBlend code does (llama.py:177-183 of YaoJiayi/CacheBlend):
the store path rotates a fresh key back from its position (inverse), the loader rotates it to its position in the new
prompt. Neox layout (Qwen3, vLLM RotaryEmbedding is_neox_style): pairs are (x[i], x[i + rot/2]); vLLM's
cos_sin_cache[pos] = cat(cos(pos * theta), sin(pos * theta)) (vllm/model_executor/layers/rotary_embedding/base.py);
the inverse rotation uses sin(-a) = -sin a. rope_ computes in float32 and casts once; vLLM's kernel works in the
tensor dtype (one bf16 ulp apart, tests/cbe/test_cbe.py). rotate_by (one rotation by new - old position) was the first
loader; kept as a reference for the tests.
"""
import torch


def rotate_by(k, delta, cos_sin_cache, rot_dim=None):
    """In place: k [T, H, hd] (post-RoPE keys), delta [T] long on k's device (new - old position per row)."""
    rot = rot_dim or k.shape[-1]
    d = delta.abs()
    cs = cos_sin_cache.index_select(0, d).float()            # [T, rot]
    cos, sin = cs[:, : rot // 2], cs[:, rot // 2: rot] * delta.sign().unsqueeze(-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)             # broadcast over heads
    x = k[..., :rot].float()
    x1, x2 = x[..., : rot // 2], x[..., rot // 2:]
    k[..., :rot] = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(k.dtype)
    return k


def rope_(x, pos, cos_sin_cache, rot_dim=None, inverse=False):
    """In place: x [T, H, hd] rotated (neox) at positions pos [T] (long, x's device); inverse rotates back."""
    rot = rot_dim or x.shape[-1]
    cs = cos_sin_cache.index_select(0, pos).float()
    cos, sin = cs[:, : rot // 2].unsqueeze(1), cs[:, rot // 2: rot].unsqueeze(1)
    if inverse:
        sin = -sin
    a = x[..., :rot].float()
    a1, a2 = a[..., : rot // 2], a[..., rot // 2:]
    x[..., :rot] = torch.cat([a1 * cos - a2 * sin, a2 * cos + a1 * sin], dim=-1).to(x.dtype)
    return x


def cos_sin_table(rot_dim, max_pos, base, dtype=torch.float32, device=None):
    """vLLM's default RotaryEmbedding cache (tests and the CPU reference)."""
    inv = 1.0 / (base ** (torch.arange(0, rot_dim, 2, dtype=torch.float32, device=device) / rot_dim))
    f = torch.outer(torch.arange(max_pos, dtype=torch.float32, device=device), inv)
    return torch.cat([f.cos(), f.sin()], dim=-1).to(dtype)


def apply_rope(x, pos, cos_sin_cache, rot_dim=None):
    """Plain neox RoPE at absolute positions (tests): x [T, H, hd], pos [T]."""
    rot = rot_dim or x.shape[-1]
    cs = cos_sin_cache.index_select(0, pos).float()
    cos, sin = cs[:, : rot // 2].unsqueeze(1), cs[:, rot // 2: rot].unsqueeze(1)
    y = x.clone()
    a = x[..., :rot].float()
    a1, a2 = a[..., : rot // 2], a[..., rot // 2:]
    y[..., :rot] = torch.cat([a1 * cos - a2 * sin, a2 * cos + a1 * sin], dim=-1).to(x.dtype)
    return y
