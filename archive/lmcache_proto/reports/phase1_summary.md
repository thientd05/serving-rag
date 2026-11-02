# Giai đoạn 1: CacheBlend trên Qwen3-30B-A3B W4A16, 1×L4 (tổng hợp, chốt 2026-10-16 10:30)

Chi tiết: [p1.md](p1.md) (bộ nhớ, H1, H2), [g0.md](g0.md) (chọn nhánh), [p2_diagnosis.md](p2_diagnosis.md)
(chất lượng), [bottlenecks.md](bottlenecks.md) (P3: phân rã thời gian + đề xuất giai đoạn 2),
[weaknesses.md](weaknesses.md) (điểm yếu + căn cứ), [status.md](status.md) (nhật ký).
**Cái giá trên Qwen3 (chốt 2026-10-16 20:15): [p2_cost.md](p2_cost.md).**
Số thô trong `results/`, mọi bảng sinh bằng `python3 bench/analyze.py {p1,quality [exp],serve,kvdebug <file>}`.
Δ = ghép cặp theo request so với `full_sep-sA` (cùng token), khoảng tin cậy bootstrap 95%. Số của paper để riêng.
Máy: dev = vast 56083610 (L4, Czechia, PCIe H2D 7.86 GB/s); pcie = vast 56133769 (L4, Utah, 25.44 GB/s).

## 1. Kết luận ngắn

1. **Đường CacheBlend của LMCache 0.5.6 chạy được trên vLLM 0.31 + Qwen3-MoE**, sau khi vá 8 lỗi tương thích/tính
   đúng (`blend/patch.py` mục 1–6, 10 + separator `"# #"`). Bốn lỗi trong đó **sai âm thầm** (A2, A8, A10, A10b) và
   một lỗi **làm chết engine dưới tải** (A12).
2. **Harness đúng, tái hiện được paper trên model của paper:** Mistral-7B-Instruct-v0.2, r = 0.16: Δ F1 −0.009
   (MuSiQue) / +0.016 (2Wiki), trong ngưỡng ≤ 0.02 của paper [§7.2]; TTFT nhanh hơn full 2.6× (paper Fig. 12: 2.2–3.3×,
   khác GPU/tầng lưu trữ).
3. **Trên Qwen3 thì chất lượng không đạt (G2 trượt):** Qwen3-30B-A3B mất 0.05–0.08 ở r = 0.16 trên 5 bộ hợp lệ, vẫn
   mất 0.04–0.05 ở r = 0.5; phải tới r = 0.8 mới giữ, và ở đó blend (đã sửa B12) **chậm hơn** full (0.66 so với 0.52 s). Qwen3-4B dense mất tương tự ⇒ không đặc thù MoE, mà đặc thù họ
   Qwen3-2507. Đã loại trừ 6 nguyên nhân triển khai. **Cơ chế chưa rõ**: giả thuyết "độ lệch KV không thưa" (A11) bị
   chính số đo trên Mistral bác bỏ (Mistral cũng không thưa mà vẫn đạt).
4. **Hiệu năng:** nút thắt lớn nhất của LMCache là B12 (upload lại bảng RoPE 64 MiB ở mỗi layer, 3.5 GB H2D/request).
   Sửa 1 dòng: TTFT blend r = 0.16 từ 1.10 s xuống **0.32 s** (full 0.52 s) trên host dev. Sau đó GPU chỉ bận 42% trong
   cửa sổ blend (B13, overhead CPU/launch ~5230 op/request), và blend chạy tuần tự từng request (B6): ở batch 10 blend
   chậm hơn full.

## 2. Chất lượng và TTFT (số của ta; top-6, `*_paper6`)

| Model / cấu hình | MuSiQue Δ F1 | 2Wiki Δ F1 | TTFT p50 blend / full (host dev) |
|---|---|---|---|
| Qwen3-30B-A3B, r = 0.16 | −0.075 [−0.127, −0.025] | −0.047 [−0.090, −0.006] | 1.10 / 0.52 s (gốc); **0.32 / 0.52 s** (sửa B12) |
| Qwen3-30B-A3B, r = 0.05 / 0.3 / 0.5 | −0.066 / −0.062 / −0.048 | −0.025 / −0.054 / −0.040 | |
| Qwen3-30B-A3B, r = 0.8 (sửa B12) | +0.011 [−0.029, +0.049] | +0.000 [−0.034, +0.030] | **0.66 / 0.52 s** |
| Qwen3-30B-A3B, r = 1.0 | −0.017 [−0.041, +0.004] | +0.005 [0.000, +0.014] | 1.47 / 0.52 s |
| Qwen3-30B-A3B, full reuse (r = 0) | −0.070 | −0.074 | 0.35 / 0.31 s (sửa B12) |
| Qwen3-4B dense, r = 0.16 | −0.060 [−0.101, −0.020] | −0.063 [−0.105, −0.024] | 0.81 / 0.50 s (gốc) |
| **Mistral-7B, r = 0.16** | **−0.009 [−0.049, +0.028]** | **+0.016 [−0.024, +0.055]** | 0.39 / 1.01 s (gốc) |
| Mistral-7B, r = 0.05 | −0.027 [−0.067, +0.012] | +0.035 [−0.005, +0.079] | 0.32 / 1.01 s (gốc) |
| Mistral-7B, r = 1.0 | +0.007 | −0.011 | 1.27 / 1.01 s |

Bộ 10-ctx của repo gốc (Qwen3-30B-A3B, r = 0.16): MuSiQue −0.078, 2Wiki −0.052, SAMSum −0.056 (ROUGE-L).
MultiNews: **không có số blend hợp lệ** (A10b, mở). Mức nền (full_sep, F1): MuSiQue 0.345, 2Wiki 0.381.

**Số của paper (để đối chiếu, khác setup: A40, model dense 7–70B, NVMe):** chất lượng giảm ≤ 0.02 [§7.2]; TTFT nhanh
hơn 2.2–3.3× [Fig. 12]; throughput 2.8–5× [Fig. 14].

## 3. Hiệu năng đường blend (Qwen3-30B-A3B, r = 0.16)

| Phép đo | Kết quả | Nguồn |
|---|---|---|
| nsys, LMCache gốc (dev) | cửa sổ blend 1168 ms; H2D 835 ms cho 3.5 GB, trong đó 48 × 67 MB là bảng RoPE (B12) | `results/nsys/blend_r0.16_musique_paper6_56083610*` |
| nsys, sửa B12 (dev) | cửa sổ 311 ms (ổn định ~283); GPU bận 42%; H2D 37 ms/306 MB (= KV thật); Marlin MoE 57.6 ms, flash-attn 18, Marlin linear 17.6; `cudaLaunchKernel` 47.5 ms CPU | `results/nsys/blend_r0.16_rg_musique_paper6_56083610*`, `bench/nsys_win.py` |
| Tầng lưu trữ (pcie, n = 60) | full_sep 0.535 s; blend CPU 0.511 s; blend disk 0.564 s (cả hai chưa sửa B12) | `results/quality_pcie` |
| Fig. 15c, batch 2/6/10 (dev, n = 60) | full_sep 1.01 / 2.49 / 2.59 s; blend gốc 2.05 / 6.24 / 10.15 s; blend sửa B12 0.56 / 1.59 / 2.83 s | `results/quality` tag `-b*` |
| Fig. 14 (pcie, MuSiQue extended) | xem §4 | `results/serve` |

## 4. Fig. 14 tối thiểu (host pcie)

MuSiQue extended (workload §7.1 của ta, `data/workload/musique`), 1000 request warm-up không tính + 1000 request đo,
Poisson, prompt ~2.7K token, output ≤ 32 token. **Lựa chọn thu nhỏ của ta** (paper: 6000 request, 2 dataset, nhiều
mức tải). Kho LMCache CPU 8 GB (~170 chunk). TTFT tính từ lúc request đến (có xếp hàng). `served/s` = capacity khi bão hòa.

| Tải (req/s) | full: TTFT p50 / p90, served/s | prefix (APC) | blend r = 0.16, LMCache gốc | blend r = 0.16, sửa B12 |
|---|---|---|---|---|
| 0.3 | 0.57 / 1.09 s, 0.30 | 0.58 / 1.10 s, 0.30 | chết ở warm-up (A12) | chưa chạy (tối thiểu) |
| 0.6 | 0.69 / 1.84 s, 0.60 | 0.70 / 1.91 s, 0.60 | **2.73 / 11.3 s**, 0.60 | **1.98 / 8.36 s**, 0.60 |
| 0.9 | 2.92 / 11.2 s, 0.90 | **142 / 293 s, 0.70 (bão hòa)** | **242 / 433 s, 0.55 (bão hòa)**; crash sau 715/1000 request (A13) | **72.7 / 128 s, 0.80 (bão hòa)** |

- Capacity (served/s khi bão hòa): full ≥ 0.90 (chưa bão hòa), **blend sửa B12 ~0.80**, prefix ~0.70, **blend gốc
  ~0.55** ⇒ kể cả khi sửa B12, blend vẫn có throughput thấp hơn full (B6 tuần tự + B13 overhead CPU). Trên đường LMCache gốc, blend có TTFT **kém hơn** full ở mọi mức tải đo được. Lý do: B6 (blend tuần tự từng request)
  và B12. Kết quả này ngược với paper (Fig. 14: throughput tăng 2.8–5× trên A40, model dense, NVMe).
- **Lưu ý quan trọng (A14):** lookup của LMCache ở chế độ blend khớp theo prefix, dừng ở segment miss đầu tiên
  (`cache_engine.py:1219-1243`). Tỉ lệ trúng trong Fig. 14 chỉ 3.8% (kho 8 GB) / 8.4% (24 GB), nên các cột blend ở đây
  chủ yếu đo full prefill cộng overhead của blend, **không phải** lợi ích dùng lại KV mà paper đo.
- Ở 0.6 req/s (full chưa bão hòa), blend sửa B12 có TTFT p50 1.98 s so với full 0.69 s, dù khi chạy đơn lẻ nó nhanh
  hơn full 1.6–2.3×: blend chạy tuần tự trong `start_load_kv` nên chặn cả bước của engine (B6).
- Prefix caching (APC) bão hòa ở ~0.70 req/s, sớm hơn full. Đây là một lần chạy duy nhất ở gần điểm bão hòa nên
  rất nhạy với chênh lệch nhỏ của thời gian phục vụ; chưa giải thích.
- Kho 24 GB (blend sửa B12 @0.9): TTFT p50 13.3 s, p90 32.3 s, phục vụ **0.879 req/s** (kho 8 GB: 72.7 s, 0.80);
  tỉ lệ trúng 3.8% → 8.4% ⇒ dung lượng kho (cộng A14) là yếu tố lớn dưới tải.
- Không chạy (tối thiểu, đã đủ kết luận): blend sửa B12 @0.3, @1.2 (bão hòa từ 0.8), blend gốc @0.3 lần 2.
  Số chất lượng không đo ở Fig. 14 (chỉ TTFT).

## 5. Bảng điểm yếu cho giai đoạn 2 (xếp theo lợi ích ước tính; căn cứ đầy đủ ở weaknesses.md)

| # | Điểm yếu | Đã đo | Hướng giai đoạn 2 (giả thuyết, chưa đo) |
|---|---|---|---|
| B12 | Bảng RoPE 64 MiB upload mỗi layer mỗi request | TTFT 1.10 → 0.32 s khi sửa | Đã sửa 1 dòng (cần đưa vào bản chính) |
| B13 | Sau sửa B12: GPU bận 42%, ~5230 op/request, launch 47.5 ms | nsys | Gộp vòng layer của blend: CUDA graph / kernel gộp (RoPE-fix + diff + top-k + gather) |
| B6 | Blend tuần tự từng request trong `start_load_kv` | Fig. 15c: batch 10 chậm hơn full | Gộp token tính lại của nhiều request vào một lượt (cũng giúp B8) |
| B8 | MoE gần phẳng 64–512 token ⇒ tính lại 16% chỉ giảm MoE 4.2× | microbench (p1.md) | Batch hóa như B6; Marlin cho vùng 64–1024 token |
| B1/B2 | `synchronize()` mỗi layer, nạp và tính không chồng lấp | source + nsys | Loading controller đúng nghĩa [§5] |
| A7 | Đường layerwise không hỗ trợ layout KV 4-D, đang dùng shim PyTorch | lỗi thật | Kernel gather/scatter gộp |
| A12 | Engine chết dưới tải (assert) | lỗi thật ở Fig. 14 | Đã vá mục 10; cần xác định gốc |
| A10b | MultiNews: blend sai âm thầm từ request thứ 16 | 90/120 request rác | Mở |
| A11 | Qwen3 mất chất lượng, cơ chế chưa rõ | quality + hồ sơ độ lệch | Quyết định của người dùng (§7) |
| B10 | W4A8-FP8 chậm hơn W4A16 ở vùng token tính lại | microbench | Chọn dtype theo số token |

## 6. Còn mở / chưa làm

- Cơ chế mất chất lượng của Qwen3 (A11): giả thuyết QK-norm / độ nhạy output, cách đo trong p2_diagnosis §7.
- A10b (MultiNews), gốc của A12.
- A14 (lookup khớp prefix) nghĩa là Fig. 14 chưa đo được lợi ích non-prefix thật của CacheBlend trên cấu hình này.
- Quét r 0.10/0.15/0.18 (Fig. 16) chưa chạy trên Qwen3: đường đã gần phẳng từ 0.05 đến 0.5 nên giá trị thấp.

## 7. Quyết định cần người dùng

1. **Fig. 14 bản đầy đủ (~$25–30): khuyến nghị CHƯA chạy.** Bản tối thiểu đã trả lời câu hỏi chính: trên L4 cả full
   lẫn blend bão hòa dưới ~1 req/s, và đường LMCache gốc kém hơn full. Bản đầy đủ (6000 request × 2 dataset × nhiều
   mức tải) chỉ thu hẹp khoảng tin cậy chứ không đổi kết luận. Nên chạy lại *sau* giai đoạn 2, để so phiên bản đã tối ưu
   với bản gốc.
2. **Trọng tâm giai đoạn 2, vì chất lượng trên Qwen3 không đạt.** Số đo: ở r = 0.16, blend (sửa B12) nhanh hơn full
   1.6–2.3× nhưng mất 0.04–0.08; ở r = 0.8 chất lượng ngang full nhưng blend chậm hơn full. Các phương án:
   - (a) Giữ Qwen3-30B-A3B, tối ưu các điểm yếu hệ thống không phụ thuộc model (B13 overhead CPU, B6 batch hóa,
     A7 kernel gather/scatter, B1/B2 chồng lấp nạp-tính), và báo cáo chất lượng mất đi như một giới hạn đã đo.
   - (b) Đổi model chính sang model mà CacheBlend giữ được chất lượng (Mistral-7B đã đạt; cần chọn model có KV theo
     token, chạy được trên L4 24 GB), và giữ Qwen3 làm ca đối chứng.
   - (c) Trước khi chọn, dành ~1–2 giờ GPU (~$0.5) đo cơ chế ở Qwen3 (giả thuyết QK-norm / độ nhạy output,
     p2_diagnosis §7). Việc này là chẩn đoán, không phải thuật toán mới.
   **Khuyến nghị: (c) rồi (a).** Các điểm yếu B13/B6/A7 đều nằm trong đường blend chung, nên tối ưu được trên cả hai
   model. Riêng hướng "đổi model" là thay đổi cấu hình đã chốt, nên cần người dùng quyết.

## 8. Chi phí

Credit vast: $12.3 (2026-10-15 sáng) → $9.27 (2026-10-16 01:47) → **$4.49** (10:20, đã hủy hết máy). Đêm 2026-10-16
tiêu $4.78 cho 2 máy L4 on-demand (dev $0.337/h đến 05:30; pcie $0.41/h đến 10:20).
