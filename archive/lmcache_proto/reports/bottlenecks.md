# P3: bảng nút thắt của đường CacheBlend (đầu vào giai đoạn 2, 2026-10-16)

**Đối tượng đo:** LMCache 0.5.6 in-process blend + `blend/patch.py` trên Qwen3-30B-A3B W4A16, 1×L4, r = 0.16,
check layer 1, MuSiQue top-6 (~3.1K token/prompt, 6 chunk). Đường đo là **bản đã sửa B12** (`--rope-gpu`), vì B12 đã
có cách sửa một dòng.

**Nguồn số:**
- nsys host dev 56083610 (PCIe 7.86 GB/s): `results/nsys/blend_r0.16_rg_musique_paper6_56083610.sqlite`,
  4 cửa sổ `start_load_kv` hợp lệ (384 / 282 / 294 / 283 ms; cửa sổ đầu có JIT). Phân rã bằng sqlite (`bench/nsys_win.py`).
- nsys host pcie 56133769 (25.4 GB/s): `results/nsys/*56133769*`.
- TTFT: `results/quality`, `results/serve` (bảng: `bench/analyze.py`).

**Tham số roofline:**
- L4: 121 TFLOPS FP16 dense, 300 GB/s (datasheet, PLAN.md `[L4]`); băng thông copy đo được 231 GB/s (`results/env`).
- Tham số model theo PLAN.md (công thức H1/H2, `config.json`):
  - Q/K/V/O mỗi layer 18.87M tham số.
  - Mỗi expert 4.72M tham số, top-8 trên 128 expert.
  - INT4 g128: 0.516 B/tham số ⇒ 2.43 MB/expert, 311 MB cho 128 expert mỗi layer.
- Số token tính trên mỗi layer: LMCache tính đủ ở layer 0 và check layer 1 (3127 token), còn 46 layer sau chỉ tính
  0.16 × 3127 ≈ 500 token. Tổng 2 × 3127 + 46 × 500 ≈ 29.3K token-layer (ước tính từ cấu hình r và check layer).

## 1. Một request (TTFT p50): full 0.52 s; blend LMCache gốc 1.10 s; blend sửa B12 0.32 s (host dev)

Phân rã cửa sổ blend (bản sửa B12, host dev, trung bình 4 cửa sổ = 311 ms, ổn định ~283 ms):

| Thành phần | ms/request | % cửa sổ (283 ms) | Hiệu suất roofline (ước tính, công thức) | Nhận xét |
|---|---|---|---|---|
| **GPU rảnh chờ CPU** (Python/generator theo layer, ~4350 kernel + 726 memcpy H2D + 146 memcpy D2H nhỏ mỗi request) | ~150–180 | **~53–58%** | — | `cudaLaunchKernel` 47.5 ms CPU; 146 D2H nhỏ và 145 `DeviceSelectSweep` (boolean index / `nonzero`, ~3 mỗi layer) là các điểm đồng bộ host. Trên host pcie GPU bận 52% ⇒ không phụ thuộc PCIe |
| Marlin MoE (2 GEMM × 48 layer) | 57.6 | 20% | Byte: 311 MB × 48 = 14.9 GB / 57.6 ms = **259 GB/s ≈ 86% của 300 GB/s** ⇒ chạm trần băng thông. FLOP: 2 × 8 × 4.72M × 29.3K = 2.2 TFLOP ⇒ 38 TFLOPS (31%) | Kernel gần trần; muốn nhanh hơn phải cho mỗi lượt nhiều token hơn (B8: 512 token 4.0 µs/token so với 6144 token 1.9 µs/token, `reports/p1.md`) |
| Marlin dense (QKV, O) | 17.6 | 6% | 2 × 18.87M × 29.3K = 1.1 TFLOP ⇒ **63 TFLOPS ≈ 52% đỉnh** | Còn dư ≤ 2× theo lý thuyết |
| flash-attn (query rải rác × đủ key) | 18.0 | 6% | 4 × 500 × 3127 × 32 × 128 × 46 + layer 0–1 nhân quả ≈ 1.26 TFLOP ⇒ ~70 TFLOPS ≈ 58% | Mask dưới-phải (A4) |
| Op eager nhỏ: HKVD (diff, reduce, top-k), gather/scatter, `cat`, shim KV 4-D (A7), RoPE fix | ~28 | 10% | — (hàng nghìn kernel, mỗi cái vài µs) | Ứng viên gộp kernel |
| MoE phụ (routing, `act_and_mul`, `moe_sum`, align/sort) | ~5.5 | 2% | — | |
| H2D nạp KV (306 MB, 726 lần copy) | 37.2 (dev) / 17.8 (pcie) | 13% (dev) | 306 MB / 37.2 ms = 8.2 GB/s ≈ băng thông host dev (7.86 GB/s đo) | Tuần tự với tính toán, `synchronize()` mỗi layer (B1/B2) |

Tổng kernel ~127 ms/request (con số đo, khớp với "GPU bận 42%" sau khi tính chồng lấp với copy).

## 2. Dưới tải (Fig. 14 tối thiểu, host pcie, MuSiQue extended, TTFT tính từ lúc request đến)

| | 0.6 req/s TTFT p50 / p90 | Capacity khi bão hòa |
|---|---|---|
| full | 0.69 / 1.84 s | ≥ 0.90 req/s |
| blend sửa B12 | 1.98 / 8.36 s | ~0.80 req/s |
| blend LMCache gốc | 2.73 / 11.3 s | ~0.55 req/s |

Fig. 15c (host dev, 60 request đến cùng lúc), TTFT p50 ở batch 2 / 6 / 10:
- full: 1.01 / 2.49 / 2.59 s.
- blend sửa B12: 0.56 / 1.59 / 2.83 s.

⇒ **B6 (blend tuần tự từng request trong `start_load_kv`, chặn cả bước của engine) xóa sạch lợi thế 1.6–2.3× của
request đơn lẻ.** Đây là nút thắt lớn nhất ở chế độ phục vụ.

## 3. Đề xuất giai đoạn 2, xếp theo lợi ích ước tính

Mọi con số "lợi ích" dưới đây là **giả thuyết/ước tính**, cách kiểm ghi kèm.

| # | Đề xuất | Nút thắt | Lợi ích ước tính | Cách kiểm |
|---|---|---|---|---|
| 1 | Batch hóa blend qua nhiều request: gộp token tính lại của các request trong cùng một bước engine, thay cho vòng tuần tự trong `start_load_kv` | B6, B8 | Ở tải: capacity tiến về mức của full trở lên (hiện 0.80 so với ≥ 0.90). MoE: 500 → 1000+ token mỗi lượt giảm µs/token ~1.5× (bảng H1) | Fig. 14 / 15c với cùng workload |
| 2 | Bỏ overhead CPU của vòng layer: CUDA graph theo layer (kích thước r cố định) hoặc kernel gộp; bỏ 146 điểm đồng bộ D2H (boolean index → index cố định) | B13, H4 | Cận dưới cửa sổ ≈ tổng kernel ~127 ms ⇒ cửa sổ 283 → ~130–150 ms (≈ 2×), TTFT một request ~0.32 → ~0.18 s | nsys: GPU bận → ~90%; TTFT `quality.py --rope-gpu` |
| 3 | Kernel gộp cho HKVD + gather/scatter + RoPE fix + ghi KV layout 4-D (thay shim PyTorch A7) | A7, B3, B4 | ≤ 28 ms GPU và ~1–2K launch mỗi request | microbench CUDA events |
| 4 | Loading controller [§5]: nạp KV layer i+1 trên stream riêng trong lúc tính layer i, bỏ `synchronize()` | B1, B2 | ≤ 37 ms (dev) / 18 ms (pcie) mỗi request; ít copy hơn (726 → ~48) | nsys: chồng lấp H2D với compute |
| 4b | Lookup/retrieve theo từng segment độc lập thay cho khớp prefix (A14) | A14, A5 | Fig. 14: tỉ lệ trúng hiện 3.8–8.4% ⇒ phần lớn token đang tính đủ; lợi ích phụ thuộc phân phối dùng lại của workload (chưa ước tính được) | Đếm token trúng mỗi request trong `serve_sim.py` |
| 5 | Đưa bản sửa B12 vào mặc định | B12 | Đã đo: TTFT 1.10 → 0.32 s | — |

Không đề xuất:
- Tối ưu riêng kernel Marlin MoE: đã ở ~86% trần băng thông theo ước tính trên. Chỉ có lợi gián tiếp qua đề xuất 1.
- W4A8-FP8: chậm hơn ở vùng ≤ 1024 token (B10).

## 4. Giới hạn của bảng này

- Một prompt cỡ ~3.1K token, r = 0.16. Số token tính lại ở layer 0–1 là suy ra từ cấu hình, chưa đếm trực tiếp.
- Mẫu nsys nhỏ: 4 cửa sổ trên host dev, 2 trên host pcie (trace cuối bị cắt khi process thoát bằng `os._exit`).
- Không có ncu (bị chặn trên vast), nên hiệu suất roofline là ước tính từ thời gian kernel và công thức, không phải
  counter phần cứng.
- **Chất lượng không đạt G2 ở r = 0.16 trên Qwen3** (p2_diagnosis). Các đề xuất trên làm nhanh đường blend, nhưng
  không sửa được chất lượng. Ở r = 0.8 (chất lượng đạt), MoE và attention tính gần như đủ token, nên lợi ích của
  đề xuất 1–4 sẽ nhỏ hơn bảng này.

## 5. Sau giai đoạn 2a (2026-10-18, host Brazil 56438516, PCIe 26.8 GB/s, không throttle; chi tiết `reports/p2a.md`)

**Đính chính §1–§2:** Fig. 14 GĐ1 đo trên host Utah bị throttle nhiệt (SM p50 270–615 MHz, cờ 0x20; `p2a.md` §3) ⇒ số
tuyệt đối dưới tải ở §2 bị kéo thấp. Số dưới đây lấy trên host không throttle.

| | GĐ1 (§1, host dev) | 2a (`blend/fix2a.py`, G6/G8) |
|---|---|---|
| TTFT một request, r = 0.16 (full_sep) | 0.32 s (0.52 s) | **0.245 s** (0.545 s) |
| Cửa sổ blend, một request, dưới nsys | 283–311 ms, GPU bận 42% | 306–325 ms, GPU bận 39% (nsys làm chậm phía CPU) |
| Cửa sổ blend dưới tải 1.2 req/s | — | 249 ms (G6) → **180 ms** (G8, bỏ 96 sync/request) |
| `cudaStreamSynchronize` trong cửa sổ | 15.2 ms (146 điểm) | 22.6 ms (96 lần, G6) → **0** (G8) |
| Kernel/cửa sổ (Marlin MoE / flash / Marlin dense) | 57.6 / 18.0 / 17.6 ms | 57.2 / 18.2 / 17.8 ms (không đổi: việc của 2b) |
| H2D KV | 37 ms (dev) / 18 ms (pcie) | 12.5 ms / 306 MB |
| Fig. 15c batch 6 (full) | 1.59 s (2.49 s) | **1.09 s** (2.60 s); tắt B6: 1.26 s |
| Fig. 14 MuSiQue kho 24 GB, p50 @0.6 / 0.9 / 1.2 | — | blend 0.70 / 0.96 / 1.57 s; full 0.52 / 0.54 / 0.74 s |

Nút thắt còn lại cho 2b, theo thứ tự lợi ích ước tính (giả thuyết; cách kiểm: TTFT Fig. 14 + nsys như G8):
1. **Chi phí cố định của đường blend khi trúng ít:** 52% request MuSiQue chỉ nạp < 10% prompt mà vẫn chậm hơn full
   ~0.25 s (`p2a.md` §5). Gồm vòng layer eager (`cudaLaunchKernel` 41–61 ms CPU/cửa sổ, ~3400–3650 launch) và bước
   lưu KV trong forward. Hướng: CUDA graph cho vòng blend; LMCache đã có chỗ cho ngưỡng bỏ qua blend
   (`blend_min_tokens`, chưa dùng) — chính sách, chờ người dùng.
2. **Kernel gộp** nạp + RoPE fix + zero gap + ghi paged (A7/B3/B4): ~3400 launch/cửa sổ phần lớn là op nhỏ.
3. **Marlin MoE ở 64–1024 token** (B8): 57 ms/cửa sổ, gần trần băng thông (§1), chỉ lợi qua gộp nhiều token hơn (B6
   đã làm ở mức request; gộp sâu hơn cần thay đổi lập lịch).
