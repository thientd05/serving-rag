# Cấu hình cố định (chốt 2026-10-15)

Chuyển từ CLAUDE.md ngày 2026-10-23.

| Thành phần | Giá trị | Căn cứ |
|---|---|---|
| Model | `Qwen/Qwen3-30B-A3B-Instruct-2507` | config HF: hidden 2048, 48 layer, 32 Q head / 4 KV head, head_dim 128, 128 expert top-8, moe_intermediate 768 |
| Quant | W4A16 g128: `RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16` (dự phòng `stelterlab/...-AWQ`) | Marlin MoE của vLLM đọc được |
| GPU | NVIDIA L4 24 GB, sm_89, thuê trên vast.ai | |
| Engine | vLLM 0.31.0. `src/cbe/` (2026-10-22) là engine CacheBlend riêng, dùng cho #7–#10 của vòng 1 (tạm hoãn). LMCache 0.5.6 chỉ là nguyên mẫu GĐ1–2a (không hỗ trợ Qwen3-MoE, không chạy với vLLM 0.31 nếu không vá); **đã xóa khỏi repo và khỏi bước cài trên vast 2026-11-02** (`docs/decisions.md`). | PyPI |

## Vì sao chọn model này

- Qwen3.5 và Qwen3.6-35B-A3B là kiến trúc hybrid: 30/40 layer là `linear_attention` theo config HF (kiểm lại 2026-10-15).
- Nemotron 3 Nano phần lớn là Mamba-2.
- Cả hai loại trên đều không có KV riêng cho từng token, nên CacheBlend không áp dụng nguyên xi được.
- Model thinking bị loại vì output RAG ngắn (script gốc dùng `max_tokens` 32 cho QA, 128 cho SAMSum).
- Đổi model vẫn là phương án được cân nhắc nếu có căn cứ (`reports/cacheblend.md (phần C)`; Gemma 4 26B-A4B đã thử và bị loại 2026-10-17).

## Hệ quả của config

- **KV:** 48 × 2 × 4 × 128 × 2 B = 96 KiB/token (FP16).
- **Trọng số INT4:** 16.67 GB safetensors (HF API).
- **Đo trên L4** (2026-10-15, `682f7f0:results/p1_layers`), `gpu_memory_utilization` 0.92, `max_model_len` 16384:
  - param + buffer 15.59 GiB;
  - KV pool 38 480 token (3.52 GiB);
  - còn trống 1.91 GiB sau init.
- **Pool KV theo kiểu lượng tử hóa KV** (2026-10-23, máy 94602): `682f7f0:reports/quality_accept.md` §3 (log gốc đã xóa
  2026-11-02); số đo trên RAGPulse: `reports/tune_full.md` §6.
- **FLOP prefill mỗi token** (ước tính, prompt 5 500 token; tham số lấy từ config ở trên):
  - MoE 75.5 M/layer (48 %);
  - chiếu Q/K/V/O 37.7 M/layer (24 %);
  - attention lõi 4 · t · 4096 với t = L/2: 45.1 M/layer (28 %);
  - tổng ≈ 7.6 GFLOP/token.
