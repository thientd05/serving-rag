"""cbe + TurboQuant KV (src/cbe/tq.py) against vLLM 0.31's own TurboQuant backend, on the laptop GPU.

  LD_LIBRARY_PATH=$PWD/.venv-vllm/lib/python3.12/site-packages/nvidia/cu13/lib .venv-vllm/bin/python -m pytest -q tests/cbe/test_tq.py

Reference = TurboQuantAttentionImpl itself (v1/attention/backends/turboquant_attn.py): its do_kv_cache_update for the
bytes a slot must hold, its _continuation_prefill (SDPA branch, the laptop has no flash-attn kernels for sm_75) for what
attention must see. The impl is built without __init__ (needs a vLLM config); only the fields its store / dequant use
are set, from the same TurboQuantConfig.
"""
import math
import sys
from types import SimpleNamespace

import pytest
import torch

try:
    import vllm.v1.attention.backends.turboquant_attn as TA
    from vllm.model_executor.layers.quantization.turboquant.config import TurboQuantConfig
except Exception as e:  # noqa: BLE001
    pytest.skip(f"vLLM TurboQuant backend not importable: {e}", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from cbe.blend import Loader, Plan, paged_view
from cbe.rope import apply_rope, cos_sin_table
from cbe.store import Store
from cbe.tq import TQLayer, block_table_of

DEV = torch.device("cuda")
PRESETS = ["turboquant_3bit_nc", "turboquant_k3v4_nc", "turboquant_4bit_nc"]   # docs/decisions.md: the variants tried
NKV, HD = 4, 128                                                                # Qwen3-30B-A3B (docs/config.md:7)


def ref_impl(cache_dtype):
    impl = TA.TurboQuantAttentionImpl.__new__(TA.TurboQuantAttentionImpl)
    impl.num_heads, impl.num_kv_heads, impl.head_size = 32, NKV, HD
    impl.num_kv_groups, impl.scale = 8, 1 / math.sqrt(HD)
    impl.tq_config = cfg = TurboQuantConfig.from_cache_dtype(cache_dtype, HD)
    impl._mse_bytes = math.ceil(HD * cfg.key_mse_bits / 8) if not cfg.key_fp8 else HD
    impl._val_data_bytes = math.ceil(HD * cfg.effective_value_quant_bits / 8)
    impl._soa_store = False
    layer = SimpleNamespace()
    impl._ensure_on_device(layer, DEV)
    return impl, layer


def paged_tq(cache_dtype, nb, bs, fill=0):
    """A layer as vLLM allocates it: physical [NB, BS, NH, C] (LBNHC), handed over as the logical [NB, NH, BS, C]."""
    c = TurboQuantConfig.from_cache_dtype(cache_dtype, HD).slot_size_aligned
    phys = torch.full((nb, bs, NKV, c), fill, dtype=torch.uint8, device=DEV)
    return phys.permute(0, 2, 1, 3)


@pytest.mark.parametrize("cdt", PRESETS)
def test_write_equals_backend_store_bytes(cdt):
    torch.manual_seed(0)
    nb, bs, N = 6, 32, 70
    k = torch.randn(N, NKV, HD, dtype=torch.bfloat16, device=DEV) * 3
    v = torch.randn(N, NKV, HD, dtype=torch.bfloat16, device=DEV)
    k[5], v[5] = 0, 0                                         # a gap row (cbe zero-fills them)
    slots = torch.randperm(nb * bs, device=DEV)[:N].long()   # scattered over blocks
    a, b = paged_tq(cdt, nb, bs, 0xAB), paged_tq(cdt, nb, bs, 0xAB)
    impl, layer = ref_impl(cdt)
    impl.do_kv_cache_update(layer, k.reshape(N, -1), v.reshape(N, -1), a, slots)
    TQLayer(b, cdt, NKV, HD, bs).write(k, v, slots)
    torch.cuda.synchronize()
    assert torch.equal(a, b)
    untouched = torch.ones(nb * bs, dtype=torch.bool, device=DEV)
    untouched[slots] = False
    pb = b.permute(0, 2, 1, 3).reshape(nb * bs, NKV, -1)
    assert (pb[untouched] == 0xAB).all() and not (pb[~untouched] == 0xAB).all()


@pytest.mark.parametrize("cdt", PRESETS)
def test_read_is_what_backend_continuation_attends_to(cdt, monkeypatch):
    torch.manual_seed(1)
    nb, bs, n, q_len = 8, 32, 77, 5
    k = torch.randn(n, NKV, HD, dtype=torch.bfloat16, device=DEV) * 2
    v = torch.randn(n, NKV, HD, dtype=torch.bfloat16, device=DEV)
    blocks = [6, 1, 4]                                         # out of order
    slots = [blocks[t // bs] * bs + t % bs for t in range(n)]
    kv = paged_tq(cdt, nb, bs)
    impl, layer = ref_impl(cdt)
    impl.do_kv_cache_update(layer, k.reshape(n, -1), v.reshape(n, -1), kv, torch.tensor(slots, device=DEV))
    tq = TQLayer(kv, cdt, NKV, HD, bs)
    bt = block_table_of(slots, n, bs, DEV)
    kr, vr = tq.read(bt, n)
    assert kr.shape == (n, NKV, HD) and kr.dtype == torch.float16 and torch.isfinite(kr).all()
    # sanity: close to what was written (quantization error only)
    cos = torch.nn.functional.cosine_similarity(kr.float().reshape(-1, HD), k.float().reshape(-1, HD), dim=1)
    assert cos.min() > 0.9, cos.min()
    # attention of a continuation chunk: the backend's own path vs SDPA over cbe's read
    q = torch.randn(q_len, 32, HD, dtype=torch.bfloat16, device=DEV)
    kc = torch.randn(q_len, NKV, HD, dtype=torch.bfloat16, device=DEV)
    vc = torch.randn(q_len, NKV, HD, dtype=torch.bfloat16, device=DEV)
    monkeypatch.setattr(TA, "_HAS_FLASH_ATTN", False)
    monkeypatch.setattr(TA, "current_workspace_manager", lambda: SimpleNamespace(
        get_simultaneous=lambda *specs: [torch.empty(s, dtype=d, device=DEV) for s, d in specs]))
    ref = impl._continuation_prefill(layer, q, kc, vc, kv.transpose(1, 2), bt, n, n + q_len,
                                     layer._tq_Pi, layer._tq_centroids)
    kf = torch.cat([kr.to(torch.bfloat16), kc]).transpose(0, 1).unsqueeze(0)
    vf = torch.cat([vr.to(torch.bfloat16), vc]).transpose(0, 1).unsqueeze(0)
    mask = torch.arange(n + q_len, device=DEV)[None] <= (torch.arange(q_len, device=DEV)[:, None] + n)
    out = torch.nn.functional.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0), kf, vf, attn_mask=mask,
                                                           scale=impl.scale, enable_gqa=True)[0].transpose(0, 1)
    assert torch.equal(out, ref)


def test_zero_rows_stay_zero_and_finite():
    for cdt in PRESETS:
        bs, n = 32, 40
        kv = paged_tq(cdt, 2, bs)
        tq = TQLayer(kv, cdt, NKV, HD, bs)
        z = torch.zeros(n, NKV, HD, dtype=torch.bfloat16, device=DEV)
        slots = list(range(n))
        tq.write(z, z, torch.tensor(slots, device=DEV))
        kr, vr = tq.read(block_table_of(slots, n, bs, DEV), n)
        assert torch.isfinite(kr).all() and torch.isfinite(vr).all(), cdt
        assert kr.abs().max() == 0 and vr.abs().max() == 0, (cdt, kr.abs().max(), vr.abs().max())


def test_block_table_of_checks_block_major_slots():
    assert block_table_of([64, 65, 66, 67, 8, 9], 6, 4, "cpu").tolist() == [[16, 2]]
    with pytest.raises(AssertionError):
        block_table_of([64, 65, 67, 66], 4, 4, "cpu")


def test_layer_shape_checks():
    with pytest.raises(AssertionError):     # BF16 layer handed to TQLayer
        TQLayer(torch.zeros(2, NKV, 32, 2 * HD, dtype=torch.bfloat16, device=DEV), PRESETS[0], NKV, HD, 32)
    with pytest.raises(AssertionError):     # wrong slot size (preset mismatch)
        TQLayer(paged_tq("turboquant_4bit_nc", 2, 32), "turboquant_3bit_nc", NKV, HD, 32)


@pytest.fixture(scope="module")
def pinned_store():
    """One pinned store for the module: Store registers host memory (cudaHostRegister) and never unregisters it (one
    store per engine process), so a later store in the same process can land on a registered range and fail."""
    return Store(4, NKV, HD, torch.bfloat16, cpu_bytes=500 * 4 * 2 * NKV * HD * 2, pin_memory=True)


@pytest.mark.parametrize("cdt", PRESETS)
def test_loader_mixed_bf16_and_tq_layers(cdt, pinned_store):
    """Loader over [BF16, TQ, TQ, BF16] layers: TQ layers hold exactly the bytes the backend writes for the loaded,
    RoPE-moved rows; BF16 layers are unchanged behaviour."""
    torch.manual_seed(2)
    L, bs, dt = 4, 32, torch.bfloat16
    st = pinned_store
    cs = cos_sin_table(HD, 4096, 1e6, dtype=torch.float32, device=DEV)
    xs = {}
    for key, n in ((cdt.encode() + b"a", 70), (cdt.encode() + b"b", 50)):
        e = st.reserve(key, n, 0)
        xs[key] = torch.randn(L, 2, n, NKV * HD, dtype=dt)
        for l in range(L):
            for t, hk, hv in st.kv(e, l):
                m = hk.shape[0]
                hk.copy_(xs[key][l, 0, t:t + m])
                hv.copy_(xs[key][l, 1, t:t + m])
        st.commit(e)
    ea, eb = st.acquire(cdt.encode() + b"a"), st.acquire(cdt.encode() + b"b")
    n = 130
    p = Plan("r", list(range(n)), [3 * bs + t for t in range(n)])
    p.hits, p.gaps = [(0, 70, ea), (75, 125, eb)], list(range(70, 75)) + list(range(125, 130))
    raw = [torch.zeros(12, NKV, bs, 2 * HD, dtype=dt, device=DEV), paged_tq(cdt, 12, bs), paged_tq(cdt, 12, bs),
           torch.zeros(12, NKV, bs, 2 * HD, dtype=dt, device=DEV)]
    views = [paged_view(raw[0], bs, NKV, HD), TQLayer(raw[1], cdt, NKV, HD, bs), TQLayer(raw[2], cdt, NKV, HD, bs),
             paged_view(raw[3], bs, NKV, HD)]
    src = Loader([p], st, views, bs, cs, HD, NKV, HD, overlap=True)
    impl, layer = ref_impl(cdt)
    rows = {}
    for l in range(L):
        K, V = src.layer(l)
        rows[l] = (K.clone(), V.clone())
        src.done(l)
    torch.cuda.synchronize()
    slots = torch.tensor(p.slots, device=DEV)
    for l in (1, 2):
        ref = paged_tq(cdt, 12, bs)
        impl.do_kv_cache_update(layer, rows[l][0], rows[l][1], ref, slots)
        torch.cuda.synchronize()
        assert torch.equal(ref, raw[l]), l
    for l in (0, 3):
        got = views[l][slots // bs, slots % bs]
        assert torch.equal(got[..., :HD], rows[l][0]) and torch.equal(got[..., HD:], rows[l][1])
    # the TQ rows read back are the moved keys up to quantization error
    kr, _ = views[1].read(block_table_of(p.slots, n, bs, DEV), n)
    k_ref = apply_rope(xs[cdt.encode() + b"b"][1, 0].view(50, NKV, HD).float().to(DEV), torch.arange(75, 125, device=DEV), cs)
    cos = torch.nn.functional.cosine_similarity(kr[75:125].float().reshape(-1, HD), k_ref.reshape(-1, HD), dim=1)
    assert cos.min() > 0.9, cos.min()


# ------------------------------------------------------------------ connector: register + store path on TQ layers
@pytest.fixture
def conn_mod(monkeypatch):
    """cbe.connector on a stand-in connector base class (the real one needs a full vLLM config); vLLM's TurboQuant
    modules stay the real ones."""
    import types
    base = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.base")

    class KVConnectorBase_V1:
        def __init__(self, vllm_config, role, kv_cache_config):
            self._kv_transfer_config = vllm_config.kv_transfer_config
            self._connector_metadata = None

    base.KVConnectorBase_V1, base.KVConnectorMetadata = KVConnectorBase_V1, type("KVConnectorMetadata", (), {})
    base.KVConnectorRole = SimpleNamespace(SCHEDULER=0, WORKER=1)
    monkeypatch.setitem(sys.modules, base.__name__, base)
    sys.modules.pop("cbe.connector", None)
    import cbe.connector as C
    C.SHARED.update(store=None, store_busy={}, delayed=set())
    yield C
    sys.modules.pop("cbe.connector", None)


def make_conn(C, cdt, skip, bs, n_layers, groups=1):
    hf = SimpleNamespace(num_hidden_layers=n_layers, num_key_value_heads=NKV, head_dim=HD, hidden_size=4096,
                         num_attention_heads=32)
    cfg = SimpleNamespace(kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"sep": [9, 9]}),
                          cache_config=SimpleNamespace(block_size=bs, cache_dtype=cdt,
                                                       kv_cache_dtype_skip_layers=list(skip)),
                          model_config=SimpleNamespace(hf_config=hf, dtype=torch.bfloat16, model=""))
    kcc = SimpleNamespace(kv_cache_groups=[object()] * groups)
    return C.CBEConnector(cfg, 1, kcc)


def test_connector_rejects_several_kv_groups_and_other_kv_dtypes(conn_mod):
    C = conn_mod
    with pytest.raises(AssertionError):
        make_conn(C, "turboquant_3bit_nc", ["0"], 32, 2, groups=2)
    c = make_conn(C, "fp8", [], 32, 2)
    with pytest.raises(AssertionError):
        c.register_kv_caches({f"model.layers.{i}.self_attn.attn": torch.zeros(2, NKV, 32, 2 * HD, device=DEV)
                              for i in range(2)})


@pytest.mark.parametrize("cdt", PRESETS)
def test_connector_store_from_tq_layers(conn_mod, pinned_store, cdt):
    """_store on [BF16, TQ, TQ, BF16]: the stored K of a TQ layer is vLLM's dequant of the slots, RoPE-inverted;
    V the dequant; BF16 layers as before."""
    C = conn_mod
    torch.manual_seed(3)
    L, bs = 4, 32
    c = make_conn(C, cdt, ["0", "3"], bs, L)
    C.SHARED["store"] = st = pinned_store
    impl, layer = ref_impl(cdt)
    raw = {0: torch.randn(10, NKV, bs, 2 * HD, dtype=torch.bfloat16, device=DEV),
           3: torch.randn(10, NKV, bs, 2 * HD, dtype=torch.bfloat16, device=DEV),
           1: paged_tq(cdt, 10, bs), 2: paged_tq(cdt, 10, bs)}
    c.register_kv_caches({f"model.layers.{i}.self_attn.attn": t for i, t in raw.items()})
    assert [type(p).__name__ for p in c.paged] == ["Tensor", "TQLayer", "TQLayer", "Tensor"]
    toks = list(range(100, 140)) + [9, 9] + list(range(200, 230)) + [9, 9] + [7, 8]   # chunks (0,40) (42,72), query
    n_pre = 72
    slots = C.slots_of([7, 2, 5], n_pre, bs)
    sl = torch.tensor(slots, device=DEV)
    for l in (1, 2):   # vLLM's prefill writes the TQ layers
        impl.do_kv_cache_update(layer, torch.randn(n_pre, NKV * HD, dtype=torch.bfloat16, device=DEV) * 2,
                                torch.randn(n_pre, NKV * HD, dtype=torch.bfloat16, device=DEV), raw[l], sl)
    from cbe import segments as SG
    segs, _ = SG.split([t + 1000 * (cdt == PRESETS[1]) + 2000 * (cdt == PRESETS[2]) if t != 9 else t for t in toks],
                       [9, 9])
    c.rope_cache = (cos_sin_table(HD, 4096, 1e6, dtype=torch.float32, device=DEV), HD)
    c._store([C.StoreReq("r1", segs, slots)])
    torch.cuda.synchronize()
    c._poll()
    bt = block_table_of(slots, n_pre, bs, DEV)
    cs = c.rope_cache[0].cpu()
    for s in segs:
        e = st.index[s.key]
        assert e.visible and e.pos0 == s.start
        pos = torch.arange(s.start, s.end)
        for l in range(L):
            (t, hk, hv), *rest = st.kv(e, l)
            hk = torch.cat([hk] + [x[1] for x in rest]) if rest else hk
            hv = torch.cat([hv] + [x[2] for x in rest]) if rest else hv
            if l in (1, 2):
                kq, vq = c.paged[l].read(bt, n_pre)
                k, v = kq[s.start:s.end].to(torch.bfloat16).cpu(), vq[s.start:s.end].to(torch.bfloat16).cpu()
            else:
                g = c.paged[l][sl[s.start:s.end] // bs, sl[s.start:s.end] % bs].cpu()
                k, v = g[..., :HD], g[..., HD:]
            k0 = rope_inv(k.float(), pos, cs).to(torch.bfloat16)
            # vLLM's rotary kernel computes in bf16 (fast path), the reference in fp32: error of one rotation
            # x1 cos - x2 sin rounded in bf16, i.e. a few ulp of the pair's magnitude, not of the (possibly ~0) result
            kin = k.float().reshape(s.n, NKV, 2, HD // 2)
            mag = torch.sqrt(kin[:, :, 0] ** 2 + kin[:, :, 1] ** 2).repeat(1, 1, 2).reshape(s.n, -1)
            d = (hk.float() - k0.reshape(s.n, -1).float()).abs()
            STATS.setdefault((cdt, l), []).append(float((d / (mag + 1e-6)).max()))
            assert (d <= 4 * 2 ** -8 * mag + 2 ** -10).all(), (l, float((d / (mag + 1e-6)).max()))
            assert torch.equal(hv, v.reshape(s.n, -1)), l


STATS = {}


def rope_inv(k, pos, cs):
    from cbe.rope import rope_
    return rope_(k.clone(), pos, cs, HD, inverse=True)


@pytest.mark.parametrize("fa_version", [2, None])
def test_blend_attention_on_tq_layer_calls_flash_attn_as_backend(monkeypatch, fa_version):
    """cbe.model.flash_attn on a TurboQuant layer passes what the backend's own prefill passes (the TQ impl has no
    FlashAttention fields: reading them crashed nothing yet only because no TQ run happened)."""
    import vllm.vllm_flash_attn as VFA
    from cbe.model import flash_attn
    impl, _ = ref_impl("turboquant_3bit_nc")
    impl.fa_version = fa_version
    calls = []

    def fake(**kw):
        calls.append(kw)
        return kw["q"]
    monkeypatch.setattr(TA, "flash_attn_varlen_func", fake)
    monkeypatch.setattr(VFA, "flash_attn_varlen_func", fake)
    q = torch.randn(5, 32, HD, device=DEV)
    k, v = torch.randn(9, NKV, HD, device=DEV), torch.randn(9, NKV, HD, device=DEV)
    cu_q, cu_k = torch.tensor([0, 5], device=DEV, dtype=torch.int32), torch.tensor([0, 9], device=DEV,
                                                                                   dtype=torch.int32)
    impl._flash_attn_varlen(q, k, v, cu_q, cu_k, 5, 9)
    ops = SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(impl=impl)))])
    flash_attn(ops)(q, k, v, cu_q, cu_k, 5, 9, 0)
    ref, got = calls
    assert ref.keys() == got.keys(), (sorted(ref), sorted(got))
    for key in ref:
        a, b = ref[key], got[key]
        assert (torch.equal(a, b) if torch.is_tensor(a) else a == b), key
