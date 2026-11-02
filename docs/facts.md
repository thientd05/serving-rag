# Tri thức từ paper, sự thật đã kiểm chứng từ source, giả thuyết

Chuyển từ CLAUDE.md ngày 2026-10-23. Danh sách `file:line` đầy đủ của repo CacheBlend gốc (@ `55ad026`):
`git show 682f7f0:archive/2026-11-01_r350/PLAN.md`.

## Tri thức cốt lõi từ paper CacheBlend

Nguồn: CacheBlend, arXiv 2405.16444, EuroSys'25. Trên Qwen3 không giữ được chất lượng: phần mở rộng
(`reports/cacheblend.md`); trong dãy vòng 1 là #7–#10 (tạm hoãn).

1. **Ghép KV theo chunk:** KV của từng chunk tính riêng rồi ghép ở vị trí bất kỳ. RoPE được sửa bằng phép xoay K
   theo độ lệch vị trí.
2. **HKVD:** ở layer kiểm tra, chọn r% token có độ lệch KV lớn nhất; các layer sau chỉ tính lại tập này.
   - Paper §1: "<15% thường đủ".
   - §7.3 Fig. 16: r 5–18% mất ≤ 0.002 (Yi-34B).
   - Paper mô tả gradual filtering qua nhiều layer (§4.3), nhưng code chỉ dùng một layer.
3. **Loading controller:** nạp KV của layer i+1 song song với lúc tính lại layer i. Chọn r sao cho
   `T_recompute(r) ≈ T_load`.

**Số liệu paper báo cáo:**
- Kết quả: TTFT nhanh hơn 2.2–3.3× (Fig. 12), throughput tăng 2.8–5× (Fig. 14) so với full recompute, chất lượng
  giảm ≤ 0.02 (§7.2).
- Setup (§7.1): A40; Mistral-7B, Yi-34B, Llama-70B (hai model sau quant 8-bit); chunk 512, top-6 chunk, NVMe 4.8 GB/s.
- Dataset (§7.1): 2WikiMQA 200, MuSiQue 150 (đo bằng F1), SAMSum 200, MultiNews 60 (đo bằng ROUGE-L). Ba bộ đầu
  có sẵn trong `inputs/` của repo gốc.
- Throughput (§7.1): "Musique/2WikiMQA extended", gồm 1500 query cộng 3 query tương tự mỗi query sinh bằng GPT-4,
  top-6 theo L2, quét request rate. **Không có Zipf.**

## Sự thật đã kiểm chứng từ source (2026-10-15)

**Repo gốc `YaoJiayi/CacheBlend`:**
- Là fork vLLM 0.4.1, chỉ có Python, không có kernel CUDA riêng.
- Dùng xformers với mask `LowerTriangularFromBottomRightMask`.
- Chỉ kiểm tra một layer (`check_layers=[1]`), đo độ lệch của **V**, batch size 1.
- r mặc định 0.16 (MuSiQue); script 2Wiki và SAMSum đặt 0.18 (`blend_wikimqa.py:107`, `blend_samsum.py:108`).
- Lỗi trong script: `last_len = len([q_ids+s_end])` = 1 (`blend_musique.py:62`, `blend_wikimqa.py:63`), nên chỉ
  token cuối được ép tính lại. Script SAMSum đúng (`blend_samsum.py:63`).
- Lưu K **trước** RoPE, xoay theo vị trí gốc lúc blend (`llama.py:177-183`). Ở layer kiểm tra dùng K/V mới của mọi
  token (`xformers.py:232-235` bị comment).
- Không có loading controller; KV cũ nằm sẵn trên GPU.

**Các điểm khác:**
- **Nguyên mẫu LMCache 0.5.6 (GĐ1–2a):** đã cất ở `682f7f0:archive/lmcache_proto/` (2026-10-22), **xóa 2026-11-02**; đọc lại bằng `git show 682f7f0:archive/lmcache_proto/<file>` (source LMCache: github.com/LMCache/LMCache v0.5.6 @ `3e11e10`). Không hỗ
  trợ Qwen3-MoE (`NotImplementedError`), không chạy với vLLM 0.31 nếu không vá. Các bẫy đã gặp ghi trong
  `682f7f0:archive/lmcache_proto/reports/`.
- **Split dataset:** 150 câu MuSiQue của repo ⊂ MuSiQue ans v1.0 dev; 200 câu 2Wiki ⊂ validation (kiểm 2026-10-15).
- **Token/request (Qwen3):** MuSiQue ~6.0K, 2Wiki ~6.1K, SAMSum ~3.3K, MultiNews ~2.6K (`data/quality/summary.json`).
- **vLLM PR #24722** (merged 2025-11-29): Marlin W4A8 (activation INT8 hoặc FP8) cho cả dense và MoE, có build cho
  sm89, bật bằng `VLLM_MARLIN_INPUT_DTYPE`. Kiểm trong vLLM 0.31.0 (2026-10-23): `envs.py:1545`,
  `marlin_utils.py:720-738` (FP8 chỉ cho sm89/sm12x), `fused_moe/oracle/int_wna16.py:624-640`.
- **Lượng tử hóa KV trong vLLM 0.31.0** (2026-10-23):
  - Danh sách kiểu: `config/cache.py:39-58`.
  - Backend: FLASH_ATTN `fp8`; FLASHINFER `fp8`, `nvfp4`; TRITON_ATTN thêm `*_per_token_head`; TURBOQUANT
    `turboquant_*` (`v1/attention/backends/*.py`).
  - FP8 per-tensor không có scale hiệu chỉnh thì dùng scale 1.0 (`model_executor/layers/attention/attention.py:136`).
  - Preset TurboQuant và mức tăng perplexity do vLLM ghi: `model_executor/layers/quantization/turboquant/config.py:20-75`.
  - **Mức nén thật của TurboQuant trên Qwen3-30B-A3B** (kiểm 2026-10-31, vLLM 0.31.0): byte mỗi head mỗi token =
    K (`ceil(128·bk/8)` + 2 byte norm; K8 = 128) + V (`ceil(128·bv/8)` + 4 byte scale/zero) (`turboquant/config.py`
    `key_packed_size`, `value_packed_size`); BF16 = 512. Mọi preset `turboquant_*` để 2 layer đầu + 2 layer cuối ở BF16
    (`engine/arg_utils.py:2236-2245`, `get_boundary_skip_layers` n = 2), tức 4/48 layer. Kết quả: K8V4 196 B (2.61×/layer,
    **2.30×** cả model), 4-bit 134 B (3.82×, **3.09×**), K3V4 118 B (4.34×, **3.39×**), 3-bit 102 B (5.02×, **3.76×**).
    Khớp pool đo được: 4-bit 3.1×, K8V4 2.3× (`reports/tune_full.md` §6). Docstring vLLM ghi K3V4 "~3.5×" (< 4-bit 3.8×)
    là không khớp code của chính nó.
  - **cbe + TurboQuant** (kiểm 2026-10-31 trên GPU laptop với backend thật, `tests/cbe/test_tq.py` 16 test): layer TQ vLLM
    giao cho connector là uint8 logic [NB, NH, BS, slot] (vật lý LBNHC), backend dùng view transpose(1, 2)
    (`turboquant_attn.py:521-522`); 4 layer biên vẫn BF16 cùng một nhóm KV, block size nâng lên 32
    (`platforms/interface.py:711-819`; log thật `logs/r1a/tq_3bit.log` đã xóa 2026-11-02), trước khi connector được dựng
    (`v1/executor/uniproc_executor.py:75`, `v1/worker/gpu_worker.py:802`). Impl TQ không có các trường FlashAttention
    (`alibi_slopes`, `vllm_flash_attn_version`): prefill của nó gọi flash-attn chỉ với scale, causal, fa_version
    (`turboquant_attn.py:372-407`). Prefill trong cùng chunk dùng K/V BF16 thô; chỉ phần đã cache và decode đọc bản nén.
- **vLLM không bảo đảm kết quả lặp lại theo mặc định:** chỉ lặp lại trên cùng phần cứng và cùng phiên bản
  (https://docs.vllm.ai/en/latest/usage/reproducibility.html).

## Giả thuyết của phần mở rộng CacheBlend (cập nhật 2026-10-16)

| # | Giả thuyết | Trạng thái (căn cứ) |
|---|---|---|
| H1 | MoE trên L4 giới hạn băng thông khi mỗi expert < ~100–135 token ⇒ latency gần phẳng theo r nhỏ | **Phù hợp:** phẳng 64–512 token, gãy ~512–1024 (`682f7f0:reports/p1.md`) |
| H2 | Nạp KV qua PCIe rẻ hơn tính lại ≥ ~12× (= 11.7/MFU) | **Phù hợp:** MFU prefill ~0.35 (`682f7f0:reports/p1.md`) |
| H3 | r* của Qwen3-MoE nằm trong 5–18% như paper | **Bác bỏ cho Qwen3:** r 0.05–0.5 mất 0.04–0.08; Mistral-7B đạt ở 0.16 (`reports/cacheblend.md (phần B)` §1, §6) |
| H4 | Overhead eager/Python chiếm phần lớn TTFT nhánh blend | **Xác nhận sau khi sửa B12:** GPU bận 42% trong cửa sổ blend (`682f7f0:archive/lmcache_proto/reports/weaknesses.md` B13) |
| H5 | Mask căn góc dưới-phải ảnh hưởng chất lượng | **Không phải nguyên nhân chính:** mask exact −0.067/−0.046 (`reports/cacheblend.md (phần B)` §2) |
