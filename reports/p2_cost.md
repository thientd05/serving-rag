# Cái giá của CacheBlend trên Qwen3-30B-A3B W4A16, 1×L4 (chốt 2026-10-16 20:15)

Quyết định của người dùng (2026-10-16): chẩn đoán vì sao Qwen3 mất chất lượng, cải thiện trong phạm vi tri thức của
paper/code; nếu không cải thiện được thì báo cáo mức tụt so với chuẩn (full recompute) và coi đó là cái giá. Không loại
Qwen chỉ vì con số này. File này chốt cái giá; chi tiết chẩn đoán ở [p2_diagnosis.md](p2_diagnosis.md) §1–13.

**Một câu:** trên Qwen3-30B-A3B, CacheBlend nhanh hơn full recompute 1.6× ở r = 0.16 nhưng mất 0.04–0.07 F1. Muốn giữ
chất lượng trong ngưỡng của paper (≤ 0.02, [P §7.2]) thì phải lên r = 0.8, và ở đó blend đã chậm hơn full.

## 1. Bảng đánh đổi (số của ta)

Đường LMCache 0.5.6 in-process blend + `archive/lmcache_proto/blend/patch.py`, có sửa B12 (`-rg`), check layer 1, top-6 chunk (`*_paper6`).
Δ F1 ghép cặp theo request so với `full_sep-sA` (cùng token), CI bootstrap 95%. Mức nền F1: MuSiQue 0.345, 2Wiki 0.381.
Bảng sinh bằng `python3 bench/analysis/analyze.py quality`; số thô `results/quality`. Cột giám khảo (thêm 2026-10-17): mất ròng =
(câu full đúng mà blend sai − câu full sai mà blend đúng) / số câu, giám khảo LLM rubric v2, `python3 bench/quality/sig_table.py`
(`results/judge/sig_table_2026-10-17.txt`, có CI 95%). Mức nhiễu nền (full không separator): +0.7% / −1.0%.

| r | MuSiQue Δ F1 (n = 150) | 2Wiki Δ F1 (n = 200) | Giám khảo: mất ròng MuSiQue / 2Wiki (% số câu) | TTFT p50 blend (full_sep 0.52 s) | Host |
|---|---|---|---|---|---|
| 0 (full reuse) | −0.070 [−0.125, −0.014] | −0.074 [−0.125, −0.022] | +8.7% / +9.0% | 0.35 / 0.31 s | dev 56083610 |
| 0.16 | −0.067 [−0.119, −0.017] | −0.040 [−0.085, +0.003] | +7.3% / +3.0% | **0.32 s (1.6×)** | dev 56083610 |
| 0.3 | −0.059 [−0.107, −0.015] | −0.056 [−0.101, −0.014] | +7.3% / +4.5% | 0.41 / 0.36 s | dev 56240910 * |
| 0.5 | −0.050 [−0.102, +0.001] | −0.031 [−0.069, +0.005] | +4.0% / +2.5% | 0.49 / 0.47 s | dev 56240910 * |
| 0.8 | **+0.011 [−0.029, +0.049]** | **+0.000 [−0.034, +0.030]** | −0.7% / −0.5% | 0.66 s (chậm hơn full) | dev 56083610 |
| 1.0 (bản gốc, chưa sửa B12) | −0.017 [−0.041, +0.004] | +0.005 [0.000, +0.014] | +1.3% / −0.5% | 1.47 s | dev 56083610 |

\* full_sep chỉ đo trên host 56083610 (PCIe 7.86 GB/s); host 56240910 có PCIe 12.3 GB/s. TTFT đường blend phụ thuộc host
(B11) ⇒ hai dòng này so với 0.52 s chỉ mang tính xu hướng.

Các bộ khác ở r = 0.16 (bộ 10-ctx của repo gốc, ~6K token, có sửa B12): MuSiQue −0.072, 2Wiki −0.042, SAMSum −0.055
(ROUGE-L); TTFT 0.48 / 0.48 / 0.43 s so với full_sep 1.10 / 1.13 / 0.58 s (2.3× / 2.4× / 1.3×). MultiNews: không có số
blend hợp lệ (A10b, mở).

**Đối chứng, cùng harness:** Mistral-7B-Instruct-v0.2 (model của paper), r = 0.16: −0.009 / +0.016, TTFT nhanh hơn
2.6× (`results/quality_mistral7b`) ⇒ harness đúng; cái giá là đặc thù Qwen3 (Qwen3-4B dense cũng mất −0.060 / −0.063).

**Số của paper (khác setup: A40, model dense 7–70B, NVMe):** chất lượng giảm ≤ 0.02 [§7.2], TTFT nhanh hơn 2.2–3.3×
[Fig. 12].

**Cập nhật 2026-10-17 (giám khảo + phương pháp khác, `p2_diagnosis.md` §14–15):** đo bằng số câu đúng, 2Wiki ở r = 0.16
gần như không mất câu nào (engine HKVD exact +1.0% [−3.5, +5.5]); MuSiQue mất thật (~7% số câu). Ở r = 0.5, ProphetKV
(arXiv 2602.02579) giữ gần đủ: −0.015 / −0.001 F1, mất ròng +2.7% / +0.5%, 79% / 82% câu trả lời trùng hệt full (nhiễu
nền 83% / 88%) — nhưng ở r = 0.5 blend gần như hết lợi tốc độ (0.47–0.49 s đường LMCache; engine eager không đo tốc độ).
Không phương pháp nào (ProphetKV, EPIC, gradual, APE, khử sink) hơn HKVD exact có ý nghĩa ở cùng r.

## 2. Cách sửa trong phạm vi paper/code đã thử trên 30B

| Cách sửa | Nguồn tri thức | Kết quả trên 30B |
|---|---|---|
| Đo độ lệch trên V thay vì K | CB `xformers.py:210` | không khác (§2) |
| Check layer 4 thay vì 1 | tham số `blend_check_layers` (LMC `v1/config.py:142-156`) | không khác (§2) |
| Ép tính lại token gap | CB luôn tính lại suffix | không khác (§2) |
| Tính chunk sau prefix chỉ dẫn (tương tự BOS của CB) | CB `blend_musique.py:70-82` | không khác (§2, §6) |
| ProphetKV, EPIC, gradual filtering, APE, khử sink trước khi chọn | arXiv 2602.02579, 2410.15332, P §4.3, 2502.05431 | Không hơn HKVD exact có ý nghĩa ở cùng r (§14–15); ProphetKV r = 0.5 gần như không mất |
| **Mask nhân quả chính xác** | CB `xformers.py:219` (bị comment out) | **+0.02 F1 gộp 2 bộ** (r = 0.3: +0.022 [−0.001, +0.048]; r = 0.5: +0.018 [−0.003, +0.042]); 2Wiki đạt ngưỡng ở r = 0.3 (−0.018) và 0.5 (−0.006), MuSiQue vẫn −0.058 / −0.039 (§13) |

Gradual filtering nhiều layer [§4.3] không thử trên 30B: trên model nhỏ, chọn token theo độ lệch thật (oracle) không tốt
hơn HKVD (§8), nên một cách chọn tốt hơn theo độ lệch khó giúp (suy luận, chưa đo trực tiếp).

## 3. Vì sao (chẩn đoán, phần lớn trên model nhỏ ở laptop, §8–12)

1. **Không phải** do HKVD chọn sai token (oracle không tốt hơn), **không phải** do attention không thưa (top 15% key giữ
   97% mass).
2. Mỗi chunk tính riêng sinh **sink giả** ở token đầu chunk: ở full reuse, token câu hỏi dồn 41–50% attention vào đó
   (full: 0.2%). HKVD ở r ≥ 0.16 đã tự bắt các token này, nên đây là cái giá của baseline full reuse, không phải của
   CacheBlend.
3. **Mask căn góc dưới-phải** của cả hai bản code cho token tính lại nhìn thấy token sau nó: ~37% KL của Qwen3-0.6B ở
   r = 0.16. Trên 30B, sửa mask lấy lại ~0.02 F1 (§2 ở trên).
4. Phần còn lại phù hợp với **độ nhạy của Qwen3 với sai lệch K**: cùng nhiễu 30% trên K, KL đầu ra 15.2 so với 3.05 ở
   Qwen2.5 (attention "sắc" hơn: entropy layer cuối 0.96 so với 4.20). Đây là tính chất model, ngoài tri thức của paper.
   Chưa tách được QK-norm khỏi các khác biệt khác (giả thuyết).

## 4. Vì sao ở r cao blend không thể nhanh hơn nhiều (ước tính bằng công thức, chưa đo)

- Attention: query được tính lại vẫn đọc đủ N key. Với mask dưới-phải chi phí ≈ n·N − n²/2, full nhân quả ≈ N²/2 ⇒ tỉ
  lệ 2r − r²: 0.30 ở r = 0.16 nhưng **0.96 ở r = 0.8** (với mask chính xác ≈ r).
- MoE: gần phẳng dưới ~512 token (B8, `reports/p1.md`) ⇒ r nhỏ tiết kiệm ít hơn r; r = 0.8 tiết kiệm ~20%.
- Layer 0 và check layer luôn tính đủ (2/48); nạp KV ~300 MB (37 ms ở 7.86 GB/s) và HKVD/gather/RoPE-fix không giảm theo r.
- ⇒ Ở r = 0.8, kể cả cài đặt lý tưởng: phần tính ~0.85× full, TTFT ~0.46–0.49 s so với 0.52 s (≤ ~1.1×). Ở r = 1, blend
  chắc chắn chậm hơn full (làm đủ việc của full cộng nạp KV và HKVD).
- Phần chậm do cài đặt: đã đo ở r = 0.16 (nsys sau sửa B12: cửa sổ 283 ms, kernel ~127 ms, GPU rảnh chờ CPU ~55%, B13).
  Ở r = 0.8 **chưa đo nsys**; ước tính overhead CPU tương tự (~0.15–0.18 s, số op không phụ thuộc r) cộng ~0.85× phần
  tính của full ≈ 0.61 s, gần với 0.66 s đo được.

## 5. Điểm vận hành rút ra

| Nhu cầu | Lựa chọn | Cái giá |
|---|---|---|
| Ưu tiên TTFT, chấp nhận giảm chất lượng | r = 0.16 | −0.04…−0.07 F1 (QA), −0.055 ROUGE-L (SAMSum); TTFT 1.3–2.4× nhanh hơn |
| Giữ chất lượng (≤ 0.02) | r = 0.8, hoặc dùng full / prefix caching | Không còn lợi tốc độ (0.66 s so với 0.52 s; prefix-sA 0.46 s với chất lượng ngang full) |
| Workload kiểu 2Wiki | mask chính xác + r = 0.3 | −0.018 F1; cần kernel attention query rải rác có mask chính xác để có TTFT thật (đường hiện tại chỉ chẩn đoán) |

## 6. Giới hạn của các con số

- Một cấu hình (Qwen3-30B-A3B W4A16, 1×L4, LMCache 0.5.6), 2 bộ QA chính (n = 150/200), F1 là thước đo thô; một lần chạy
  mỗi điểm. TTFT đo trên 2 host dev khác nhau (ghi ở bảng §1).
- Phần lớn chẩn đoán cơ chế làm trên model ~0.5B (laptop), chỉ là manh mối; trên 30B mới kiểm mask (§13).
- Chưa có: nsys ở r = 0.8, MultiNews (A10b), quét r 0.10/0.15/0.18 (Fig. 16), Fig. 15 trục số/độ dài chunk.
