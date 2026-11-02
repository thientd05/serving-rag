"""CPU test of the KV layout shim (blend/patch.py kv_transfer_cs): .venv/bin/python -m pytest -q blend/test_patch.py"""
import torch

from blend.patch import kv_transfer_cs


def test_roundtrip_and_layout():
    torch.manual_seed(0)
    nb, bs, nh, hs, T = 7, 16, 4, 8, 37
    kv = torch.zeros(nb, bs, nh, 2 * hs)
    slots = torch.randperm(nb * bs)[:T]
    slots[5] = -1  # padding slot must be skipped
    buf = torch.randn(2, T, nh * hs)
    kv_transfer_cs(buf, kv, slots, to_paged=True)
    # vLLM's own view: (B, N, H, 2D) split at D -> K, V (flash_attn.py:1302, here already in (B, N, H, C) order)
    k_cache, v_cache = kv.split(hs, dim=-1)
    for t in range(T):
        s = slots[t].item()
        if s < 0:
            continue
        torch.testing.assert_close(k_cache[s // bs, s % bs].reshape(-1), buf[0, t])
        torch.testing.assert_close(v_cache[s // bs, s % bs].reshape(-1), buf[1, t])
    out = torch.zeros_like(buf)
    kv_transfer_cs(out, kv, slots, to_paged=False)
    keep = slots >= 0
    torch.testing.assert_close(out[:, keep], buf[:, keep])
    assert torch.all(out[:, ~keep] == 0)


def test_token_major():
    nb, bs, nh, hs, T = 3, 16, 2, 4, 10
    kv = torch.randn(nb, bs, nh, 2 * hs)
    slots = torch.arange(T) * 3
    a, b = torch.zeros(2, T, nh * hs), torch.zeros(T, 2, nh * hs)
    kv_transfer_cs(a, kv, slots, to_paged=False)
    kv_transfer_cs(b, kv, slots, to_paged=False, token_major=True)
    torch.testing.assert_close(a.transpose(0, 1), b)
