# Mở rộng: cứu chất lượng CacheBlend trên Qwen3-30B-A3B (không thành)

Gộp ngày 2026-11-02 (người dùng: giữ phần này làm phần mở rộng, bỏ mọi phần khác của bộ 350 câu) từ ba báo cáo cũ, giữ
nguyên văn: **A** = `p2_cost.md` (cái giá, chốt 2026-10-16), **B** = `p2_diagnosis.md` (chẩn đoán), **C** =
`model_survey.md` (khảo sát model thay thế). Liên kết chéo cũ trong văn bản ("§13", "p2_diagnosis.md §14") trỏ vào
phần B. Số đo trên bộ 350 câu (`musique_paper6` 150 + `wikimqa_paper6` 200), đường LMCache 0.5.6 + bản vá của ta
(code đã xóa khỏi repo 2026-11-02, còn ở commit `682f7f0`: `682f7f0:archive/lmcache_proto/`); số thô `results/quality*`,
`results/kvdebug*`, `results/diag*`, giám khảo `results/judge/`.

## Tóm tắt

- **Cái giá** (A §1): ở r = 0.16 CacheBlend nhanh hơn full recompute 1.6× (TTFT p50) nhưng mất 0.04–0.07 F1; muốn giữ
  chất lượng trong ngưỡng của paper (≤ 0.02, [P §7.2]) phải lên r = 0.8, ở đó blend đã chậm hơn full.
- **Đã thử mọi cách sửa trong phạm vi tri thức của paper và code** (A §2): đo lệch trên V, đổi check layer, ép tính lại
  token gap, tính chunk sau prefix, ProphetKV, EPIC, gradual filtering, APE, khử sink. Chỉ mask nhân quả chính xác giúp
  (+0.02 F1 gộp hai bộ); MuSiQue vẫn mất −0.039 ở r = 0.5.
- **Nguyên nhân phần còn lại là tính chất của model** (A §3, B §7–12): Qwen3 nhạy với sai lệch K hơn nhiều (cùng nhiễu
  30 % trên K: KL đầu ra 15.2 so với 3.05 ở Qwen2.5; attention lớp cuối "sắc" hơn). QK-norm là nghi phạm, **chưa tách
  được khỏi các khác biệt khác (giả thuyết)**.
- **Đối chứng trên model của paper, cùng harness** (A §1, B §6): Mistral-7B-Instruct-v0.2 ở r = 0.16 giữ chất lượng
  (−0.009 / +0.016 F1) và nhanh hơn full 2.6×; Qwen3-4B dense cũng mất (−0.060 / −0.063). Paper chỉ báo cáo các model
  Mistral-7B, Yi-34B, Llama-70B [P §7.2]. Mistral và Llama không có QK-norm (transformers 5.19.0: `modeling_mistral.py`,
  `modeling_llama.py` không có `q_norm`; Qwen3 có, `modeling_qwen3.py:229-230`); Yi-34B được cho là dùng kiến trúc Llama
  (chưa kiểm config). Kết quả CacheBlend tốt của paper vì vậy không chuyển được sang Qwen3; một nghiên cứu độc
  lập cũng thấy CacheBlend tụt 7–18 % trên Llama3.1-8B, Qwen3-8B, Mistral-7B-v0.3 ở r = 15 % [arXiv 2603.20218, Hình
  2] (C). Ta không có căn cứ về **ý đồ** chọn model của tác giả; chỉ ghi điều quan sát được.
- **Trên bộ 5 000 câu** (vòng 1, `reports/greedy.md` §2d): #7 = #6 + CacheBlend r = 0.8 trên cbe đo ra số không dùng
  được (lỗi cài đặt cbe + TurboQuant); #7–#10 tạm hoãn.

## A. Cái giá của CacheBlend trên Qwen3-30B-A3B W4A16, 1×L4 (chốt 2026-10-16 20:15)

Quyết định của người dùng (2026-10-16): chẩn đoán vì sao Qwen3 mất chất lượng, cải thiện trong phạm vi tri thức của
paper/code; nếu không cải thiện được thì báo cáo mức tụt so với chuẩn (full recompute) và coi đó là cái giá. Không loại
Qwen chỉ vì con số này. File này chốt cái giá; chi tiết chẩn đoán ở phần B §1–13.

**Một câu:** trên Qwen3-30B-A3B, CacheBlend nhanh hơn full recompute 1.6× ở r = 0.16 nhưng mất 0.04–0.07 F1. Muốn giữ
chất lượng trong ngưỡng của paper (≤ 0.02, [P §7.2]) thì phải lên r = 0.8, và ở đó blend đã chậm hơn full.

### 1. Bảng đánh đổi (số của ta)

Đường LMCache 0.5.6 in-process blend + `682f7f0:archive/lmcache_proto/blend/patch.py`, có sửa B12 (`-rg`), check layer 1, top-6 chunk (`*_paper6`).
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

### 2. Cách sửa trong phạm vi paper/code đã thử trên 30B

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

### 3. Vì sao (chẩn đoán, phần lớn trên model nhỏ ở laptop, §8–12)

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

### 4. Vì sao ở r cao blend không thể nhanh hơn nhiều (ước tính bằng công thức, chưa đo)

- Attention: query được tính lại vẫn đọc đủ N key. Với mask dưới-phải chi phí ≈ n·N − n²/2, full nhân quả ≈ N²/2 ⇒ tỉ
  lệ 2r − r²: 0.30 ở r = 0.16 nhưng **0.96 ở r = 0.8** (với mask chính xác ≈ r).
- MoE: gần phẳng dưới ~512 token (B8, `682f7f0:reports/p1.md`) ⇒ r nhỏ tiết kiệm ít hơn r; r = 0.8 tiết kiệm ~20%.
- Layer 0 và check layer luôn tính đủ (2/48); nạp KV ~300 MB (37 ms ở 7.86 GB/s) và HKVD/gather/RoPE-fix không giảm theo r.
- ⇒ Ở r = 0.8, kể cả cài đặt lý tưởng: phần tính ~0.85× full, TTFT ~0.46–0.49 s so với 0.52 s (≤ ~1.1×). Ở r = 1, blend
  chắc chắn chậm hơn full (làm đủ việc của full cộng nạp KV và HKVD).
- Phần chậm do cài đặt: đã đo ở r = 0.16 (nsys sau sửa B12: cửa sổ 283 ms, kernel ~127 ms, GPU rảnh chờ CPU ~55%, B13).
  Ở r = 0.8 **chưa đo nsys**; ước tính overhead CPU tương tự (~0.15–0.18 s, số op không phụ thuộc r) cộng ~0.85× phần
  tính của full ≈ 0.61 s, gần với 0.66 s đo được.

### 5. Điểm vận hành rút ra

| Nhu cầu | Lựa chọn | Cái giá |
|---|---|---|
| Ưu tiên TTFT, chấp nhận giảm chất lượng | r = 0.16 | −0.04…−0.07 F1 (QA), −0.055 ROUGE-L (SAMSum); TTFT 1.3–2.4× nhanh hơn |
| Giữ chất lượng (≤ 0.02) | r = 0.8, hoặc dùng full / prefix caching | Không còn lợi tốc độ (0.66 s so với 0.52 s; prefix-sA 0.46 s với chất lượng ngang full) |
| Workload kiểu 2Wiki | mask chính xác + r = 0.3 | −0.018 F1; cần kernel attention query rải rác có mask chính xác để có TTFT thật (đường hiện tại chỉ chẩn đoán) |

### 6. Giới hạn của các con số

- Một cấu hình (Qwen3-30B-A3B W4A16, 1×L4, LMCache 0.5.6), 2 bộ QA chính (n = 150/200), F1 là thước đo thô; một lần chạy
  mỗi điểm. TTFT đo trên 2 host dev khác nhau (ghi ở bảng §1).
- Phần lớn chẩn đoán cơ chế làm trên model ~0.5B (laptop), chỉ là manh mối; trên 30B mới kiểm mask (§13).
- Chưa có: nsys ở r = 0.8, MultiNews (A10b), quét r 0.10/0.15/0.18 (Fig. 16), Fig. 15 trục số/độ dài chunk.


## B. P2: vì sao CacheBlend mất chất lượng trên Qwen3-30B-A3B (chẩn đoán, 2026-10-15/16)

Số thô: `results/quality/*.jsonl` (bảng: `python3 bench/analysis/analyze.py quality`), `results/kvdebug*.jsonl`.
Máy: vast 56083610 (L4, Czechia, PCIe 7.86 GB/s). Delta = ghép cặp theo request so với `full_sep-sA`
(cùng token, separator `"# #"`), khoảng tin cậy bootstrap 95%. Bộ: top-6 theo §7.2 (`*_paper6`).

### 1. Hiện tượng (G2 không đạt)

| Cấu hình (LMCache in-process + `682f7f0:archive/lmcache_proto/blend/patch.py`) | MuSiQue Δ F1 | 2Wiki Δ F1 |
|---|---|---|
| r = 0.16, check layer 1 (mặc định LMCache) | −0.075 [−0.127, −0.025] | −0.047 [−0.090, −0.006] |
| r = 0.3 | −0.062 [−0.111, −0.017] | −0.054 [−0.095, −0.012] |
| r = 0.5 | −0.048 [−0.095, −0.003] | −0.040 [−0.077, −0.003] |
| r = 0.8 (sửa B12, 2026-10-16) | +0.011 [−0.029, +0.049] | +0.000 [−0.034, +0.030] |
| r = 1.0 | −0.017 [−0.041, +0.004] | +0.005 [+0.000, +0.014] |

r = 0.8 là r nhỏ nhất đã đo đạt G2 trên Qwen3-30B-A3B; TTFT p50 ở r = 0.8 (sửa B12) 0.66 s, **chậm hơn** full_sep
0.52 s (host dev). Paper: ≤ 0.02 ở r 5–18% [§7.2, Fig. 16, Yi-34B/Mistral-7B/Llama-70B]. Trên 4 bộ 10-ctx/SAMSum ở r = 0.16 cũng giảm
−0.05 … −0.08 (có ý nghĩa). Đường chất lượng gần như phẳng theo r < 1 rồi nhảy lên ở r = 1.

### 2. Các nguyên nhân đã loại trừ (có số đo)

| Giả thuyết | Phép thử | Kết quả |
|---|---|---|
| Token gap (separator, KV điền 0) | `--gaps force` r=0.16 | −0.074 / −0.031: không cứu |
| Độ lệch đo trên K (LMCache) thay vì V (repo gốc) | `--dev v` | −0.070 / −0.050: không khác |
| Mask căn góc dưới-phải (H5) | `--mask exact` (SDPA, mask nhân quả theo vị trí gốc) | −0.067 / −0.046 (n=90): không cứu |
| Sửa RoPE / nạp KV sai | So K cũ (sau sửa RoPE) với K mới ở layer 0 | lệch 0.33% = làm tròn bf16, như chunk đầu: **đúng** |
| Chọn token quá sớm | check layer 4 | −0.078 / −0.049: không cứu |
| Thiếu attention sink (Qwen3 không BOS; CB tính chunk sau BOS) | tính chunk sau prefix chỉ dẫn 43 token | độ lệch theo layer gần như không đổi (V L24: 0.852 → 0.833) |

### 3. Độ lệch KV xuyên chunk của Qwen3-MoE lớn và *không thưa* (đã đo; **nhưng không giải thích được việc mất chất lượng**, xem §7)

Hồ sơ độ lệch tương đối ‖KV_chunk-riêng − KV_đủ-ngữ-cảnh‖ / ‖KV_đủ-ngữ-cảnh‖, 2 request MuSiQue × 48 layer
(`results/kvdebug_layers.jsonl`, r=1.0 nên mọi token được tính lại ở mọi layer):

| Layer | 1 | 4 | 12 | 24 | 40 | 47 |
|---|---|---|---|---|---|---|
| V, trung vị | 0.09 | 0.29 | 0.50 | **0.85** | 0.88 | 0.75 |
| K, trung vị | 0.06 | 0.19 | 0.14 | 0.36 | 0.44 | 0.37 |
| Phần tổng độ lệch² nằm ở top-15% token (V) | 0.64 | 0.50 | 0.44 | 0.41 | 0.34 | 0.38 |
| Spearman thứ hạng độ lệch (V) với layer 1 | 1 | 0.71 | 0.61 | 0.51 | — | 0.47 |

- Paper [§4.3, Fig. 7]: "a small fraction, about 10-15%, of tokens have much higher KV deviation than others".
  Ở đây top-15% chỉ giữ 34–44% độ lệch ở các layer sâu; token *điển hình* lệch ~85% (V). Tính lại 15% không đủ.
- Paper [Fig. 8]: thứ hạng độ lệch tương quan cao giữa hai layer liền kề. **Khớp** (0.80–0.98), nhưng trôi dần:
  tập chọn ở layer 1 chỉ tương quan 0.47–0.61 với thứ hạng ở layer 12–47.
- Lưu ý so sánh: paper đo trên model dense, metric không hoàn toàn giống (không nêu chuẩn hóa); ta đo
  độ lệch tương đối theo token. Kết luận định tính (không thưa) là của ta, không phải số của paper.

### 4. Giả thuyết còn mở (chưa kiểm chứng)

- **Routing MoE khuếch đại sai lệch:** thay đổi nhỏ ở hidden state đổi tập top-8 expert ⇒ output MLP đổi lớn.
  Cách kiểm: hook router, đo tỉ lệ token đổi tập expert giữa tính riêng và đủ ngữ cảnh theo layer; so với
  một model dense cùng họ (Qwen3-8B, cùng tokenizer) ở cùng phép đo.
- **Lọc dần qua nhiều layer (§4.3)** có thể giảm bỏ sót do thứ hạng trôi; cả hai bản code không có.

### 5. Đối chứng dense (Qwen3-4B-Instruct-2507 W4A16, cùng harness; `results/quality_dense4b`, `results/kvdebug_dense4b_layers.jsonl`)

| | MuSiQue top-6 Δ F1 | 2Wiki top-6 Δ F1 |
|---|---|---|
| full (mức nền) | F1 0.232 | F1 0.333 |
| r = 0.05 | −0.063 [−0.110, −0.019] | −0.048 [−0.088, −0.009] |
| r = 0.16 | −0.060 [−0.101, −0.020] | −0.063 [−0.105, −0.024] |
| r = 0.3 | −0.042 [−0.086, +0.001] | −0.063 [−0.101, −0.031] |
| r = 1.0 | +0.001 [0.000, +0.002] | +0.005 [0.000, +0.015] |

- Hồ sơ độ lệch ở cùng độ sâu tương đối gần như trùng MoE (V trung vị 0.84 ở 50% độ sâu; top-15% giữ 0.48).
- ⇒ **Mất chất lượng không đặc thù MoE.** Giả thuyết "routing MoE khuếch đại sai lệch" (mục 4) yếu đi.
- r = 1.0 trên dense gần như khớp tuyệt đối với full_sep, còn trên MoE lệch output 8–15%: sai khác ở r = 1
  của MoE nhiều khả năng từ phần tính MoE (Marlin trên M khác nhau giữa hai đường), không phải từ đường blend chung.
- Còn mở: Qwen3 (cả họ) hay đường blend/harness? Phân định bằng model của paper, Mistral-7B-Instruct-v0.2 (đang chạy).

### 6. Đối chứng trên model của paper: Mistral-7B-Instruct-v0.2 (bf16, cùng harness; `results/quality_mistral7b`)

Máy dev 56083610 (L4, PCIe 7.86 GB/s), 2026-10-16. Template `[INST]`, BOS ở đầu prompt như CB (`blend_musique.py:46,54`).
Blend dùng đường LMCache gốc (chưa sửa B12; bảng RoPE của Mistral nhỏ hơn: max_position 32768 ⇒ 8 MiB/layer).

| | MuSiQue top-6 Δ F1 | 2Wiki top-6 Δ F1 | TTFT p50 |
|---|---|---|---|
| full_sep (mức nền) | F1 0.300 | F1 0.235 | 1.005 s |
| r = 0.05, chunk tính riêng | −0.027 [−0.067, +0.012] | +0.035 [−0.005, +0.079] | 0.321 / 0.327 s |
| r = 0.16, chunk tính riêng | **−0.009 [−0.049, +0.028]** | **+0.016 [−0.024, +0.055]** | 0.387 / 0.390 s |
| r = 0.16, chunk tính sau prefix chỉ dẫn | −0.026 [−0.063, +0.009] | −0.031 [−0.063, +0.002] | 0.386 / 0.391 s |
| r = 1.0 | +0.007 [−0.003, +0.020] | −0.011 [−0.023, −0.001] | 1.27 s |

- **Cùng đường blend, cùng harness, cùng r = 0.16: Mistral giữ chất lượng trong ngưỡng ≤ 0.02 của paper [§7.2]
  (G2 đạt), còn Qwen3-30B-A3B mất −0.075 / −0.047 và Qwen3-4B dense mất −0.060 / −0.063.** ⇒ Vấn đề chất lượng là
  đặc thù họ Qwen3 (2507), không phải lỗi đường blend/harness của ta. Nguyên nhân cơ chế: xem §3 (độ lệch không thưa);
  hồ sơ độ lệch của Mistral đo trong job night3 (`results/kvdebug_mistral7b_layers.jsonl`) để so trực tiếp.
- TTFT: blend nhanh hơn full recompute 2.6× trên Mistral (paper Fig. 12: 2.2–3.3× trên A40; số của paper và của ta
  khác GPU, khác tầng lưu trữ, chỉ so xu hướng).
- Biến thể "chunk sau prefix" không giúp, trên Mistral còn hơi tệ hơn (CI chồng lấp; không kết luận).

### 7. Hồ sơ độ lệch của Mistral-7B: chỉ số "không thưa" không phân biệt được model đạt và model không đạt (2026-10-16)

Cùng phép đo như §3 (`682f7f0:archive/lmcache_proto/blend/patch.py` mục 8, r = 1.0, 2 request MuSiQue, bỏ token gap), bảng sinh bằng
`python3 bench/analysis/analyze.py kvdebug results/<file>`; so ở cùng độ sâu tương đối:

| Độ sâu | Qwen3-30B-A3B (V med / top-15% / Spearman L1) | Qwen3-4B dense | Mistral-7B |
|---|---|---|---|
| 10% | 0.38 / 0.45 / 0.68 | 0.29 / 0.48 / 0.65 | 0.29 / 0.44 / 0.42 |
| 25% | 0.50 / 0.45 / 0.63 | 0.48 / 0.48 / 0.58 | 0.55 / 0.39 / 0.35 |
| 50% | 0.85 / 0.42 / 0.53 | 0.83 / 0.48 / 0.55 | 0.74 / 0.32 / 0.34 |
| 100% | 0.74 / 0.38 / 0.50 | 0.80 / 0.35 / 0.45 | 0.65 / 0.36 / 0.33 |

- Mistral cũng lệch lớn, cũng không thưa (top-15% giữ 0.32–0.44), thứ hạng còn trôi **mạnh hơn** Qwen3, vậy mà giữ
  chất lượng ở r = 0.16 (§6). ⇒ **Kết luận ở §3 / A11 ("tiền đề HKVD không đúng với Qwen3 nên mất chất lượng") không
  được số đo ủng hộ**: chỉ số độ lệch KV theo token không phân biệt được model đạt với model không đạt.
- Đã biết chắc: (1) mất chất lượng là đặc thù họ Qwen3-2507 (MoE và dense) trên cùng harness; (2) không do 6 nguyên
  nhân triển khai ở §2. **Cơ chế: chưa rõ.**
- Giả thuyết còn mở (chưa kiểm chứng), cách đo:
  - Độ nhạy của *output* với sai lệch KV khác nhau giữa hai họ model: đo KL của phân phối token đầu ra (blend vs full)
    theo r trên cả hai model; hoặc độ lệch hidden state của token query ở layer cuối sau khi blend.
  - Qwen3 dùng QK-norm (RMSNorm trên q/k theo head trước RoPE, transformers 5.19.0 `models/qwen3/modeling_qwen3.py:229-230`;
    `modeling_mistral.py` không có `q_norm`) còn Mistral không: K tái dùng có
    chuẩn cố định, có thể làm attention "sắc" hơn với sai lệch. Cách kiểm: đo độ lệch attention output (không phải K/V)
    ở token query.

### 8. Chẩn đoán trên model nhỏ, laptop (src/ref/diag.py, XONG n = 50 mỗi model, 2026-10-16 15:47)

Mục đích: tách xem Qwen3 mất chất lượng do *chọn token* hay do *độ nhạy của model*, và thử giả thuyết QK-norm bằng
cặp cùng dòng họ: Qwen3-0.6B (QK-norm) với Qwen2.5-0.5B-Instruct (không QK-norm). Reference PyTorch (`src/ref/cacheblend.py`,
đã tổng quát cho model dense), fp16 trên GTX 1650 (laptop), musique_paper6 (~3.16K token), không separator, câu hỏi và
đáp án luôn tính lại, đáp án chuẩn chấm bằng teacher forcing. Số thô: `results/diag_Qwen3-0_6B`,
`results/diag_Qwen2_5-0_5B-Instruct`; bảng: `python3 bench/analysis/analyze.py diag diag_Qwen3-0_6B diag_Qwen2_5-0_5B-Instruct`.
Kiểm tra đúng: r = 1.0 cho d_nll = 0 và KL = 0 tuyệt đối trên cả hai. top1 = token đầu ra đầu tiên khớp full; KL tại
token prompt cuối; [CI bootstrap 95% theo request].

| n = 50 mỗi model | Qwen3-0.6B: top1 / KL | Qwen2.5-0.5B: top1 / KL |
|---|---|---|
| blend r = 0.16 | 0.50 [0.36, 0.64] / 1.15 [0.82, 1.55] | 0.56 [0.42, 0.70] / 0.97 [0.71, 1.28] |
| oracle r = 0.16 (chọn token theo độ lệch V thật) | 0.48 / 1.23; oracle − blend KL +0.08 [−0.15, +0.30] | 0.56 / 0.87; oracle − blend KL −0.10 [−0.22, +0.02] |
| full reuse (r = 0) | **0.16 [0.06, 0.26] / 3.28 [2.72, 3.90]** | **0.60 [0.46, 0.74] / 1.51 [1.18, 1.87]** |
| độ lệch hidden ở token câu hỏi, blend r = 0.16, 25/50/75/100% độ sâu | 0.10 / 0.13 / 0.12 / 0.14 | 0.06 / 0.12 / 0.16 / 0.24 |
| như trên, full reuse | 0.34 / 0.40 / 0.39 / 0.39 | 0.29 / 0.36 / 0.40 / 0.54 |

**Đính chính (2026-10-16 15:47):** nhận xét tạm lúc 15:20 "Qwen3-0.6B đổi đầu ra nhiều hơn Qwen2.5 ở r = 0.16 (khớp
50% so với 70%)" dựa trên n = 10 của Qwen2.5, **không đứng vững ở n = 50**: 0.50 so với 0.56, KL 1.15 so với 0.97, khoảng
tin cậy chồng lấp gần hết. (Dòng status 12:04 ghi 86% cũng là số n nhỏ.)

Kết luận ở mức model nhỏ (chẩn đoán, chưa chuyển sang 30B):
- **Oracle không tốt hơn HKVD trên cả hai** (hiệu KL ghép cặp chứa 0) ⇒ với tiêu chí "độ lệch V", chọn token tốt hơn
  không cứu được. Hệ quả (suy luận, chưa đo): gradual filtering §4.3 cũng xếp hạng theo độ lệch nên ít khả năng giúp.
- **Ở r = 0.16, hai model nhỏ hỏng ngang nhau** (top1 ~0.5, KL ~1) ⇒ cặp model nhỏ này **không tái hiện** được khác biệt
  "Qwen3 hỏng, model không QK-norm giữ được" như Qwen3-30B-A3B so với Mistral-7B (§6). Có thể model ~0.5B quá nhạy với
  mọi sai lệch; chưa có model nhỏ nào làm đối chứng "đạt".
- **Khác biệt rõ duy nhất là ở full reuse (r = 0):** Qwen3-0.6B lệch đầu ra gấp ~2× (KL 3.28 so với 1.51; top1 0.16 so
  với 0.60) dù hidden ở token câu hỏi lệch **không lớn hơn** (lớp cuối 0.39 so với 0.54). Phù hợp với giả thuyết "Qwen3
  nhạy hơn với cùng mức sai lệch", nhưng chưa tách được QK-norm khỏi các khác biệt khác (dữ liệu, kích thước, checkpoint
  hybrid-thinking với khối `<think></think>` rỗng).
- NLL đáp án chuẩn **không dùng được** ở model ~0.5B (NLL full 3–5/token, d_nll toàn nhiễu). Dùng top1/KL.
- Việc tiếp (chờ người dùng duyệt chạy GPU laptop): `src/ref/diag_attn.py` (2026-10-16) đo trực tiếp độ nhạy bằng nhiễu
  tương đối cùng mức trên KV đúng (không qua HKVD), Δattn theo r (đại lượng của paper §4.1, Fig. 6) với r 0/0.16/0.5/0.8,
  và độ thưa attention của full prefill (§4.2). Bảng: `python3 bench/analysis/analyze.py diagattn diagattn_<model>...`.

### 9. Độ nhạy và attention ở token câu hỏi (src/ref/diag_attn.py, laptop, n = 20 mỗi model, 2026-10-16 16:35)

Cùng setup §8 (20 request đầu musique_paper6, fp16, GTX 1650). Số thô `results/diagattn_{Qwen3-0_6B,Qwen2_5-0_5B-Instruct}`;
bảng `python3 bench/analysis/analyze.py diagattn diagattn_Qwen3-0_6B diagattn_Qwen2_5-0_5B-Instruct`. Kiểm chéo: KL của
blend r = 0.16 và reuse trùng tuyệt đối với cùng 20 request ở §8. Δattn = đại lượng của paper [§4.1], trung bình theo
layer như Fig. 6; tính ở hàng token câu hỏi. Nhiễu: x + s·‖x‖·u (u ngẫu nhiên, đơn vị, theo token × KV head) trên KV
**đúng** của các passage, chunk chỉ dẫn giữ nguyên (lựa chọn của ta; 5 dòng đầu chạy bản nhiễu cả chunk 0 đã vào
`_invalid.jsonl`).

| KL [CI 95%] / Δattn | Qwen3-0.6B | Qwen2.5-0.5B |
|---|---|---|
| blend r = 0 (full reuse) | 3.45 [2.69, 4.33] / 0.484 | 1.50 [1.06, 2.00] / 0.379 |
| blend r = 0.16 | 1.71 [1.06, 2.49] / 0.048 | 0.73 [0.47, 1.04] / 0.050 |
| blend r = 0.5 | 2.31 [1.66, 3.10] / 0.045 | 0.82 [0.55, 1.14] / 0.036 |
| blend r = 0.8 | 1.39 [1.00, 1.83] / 0.031 | 0.81 [0.52, 1.14] / 0.028 |
| nhiễu K 10% | 0.20 [0.11, 0.35] / 0.043 | 0.80 [0.52, 1.14] / 0.105 |
| nhiễu K 30% | **15.2 [13.5, 16.8]** / 0.368 | **3.05 [2.30, 3.98]** / 0.246 |
| nhiễu V 10% / 30% | 0.003 / 0.018 | 0.005 / 0.050 |
| full prefill: entropy attention (layer cuối), mass ở key 0 (TB layer), top-15% key giữ % mass context | 0.96, 0.47, 97% | 4.20, 0.35, 97% |

Nhận xét (model nhỏ, chẩn đoán):
- **Đường theo r phẳng ở cả hai model** (KL gần như không giảm từ r = 0.16 đến 0.8, rồi = 0 ở r = 1), giống hình dạng
  của Qwen3-30B-A3B (§1). Qwen3-0.6B cao hơn Qwen2.5 ~2× ở mọi r < 1 (khoảng tin cậy ở r = 0.16 vừa chạm nhau).
- **Insight 1 của paper đúng về attention nhưng không đủ cho output:** HKVD r = 0.16 giảm Δattn ~10× so với reuse, tới mức
  của nhiễu K 10%, nhưng KL của blend gấp ~8× KL của nhiễu K 10% (Qwen3). Sai lệch của blend có cấu trúc; KL không đi
  theo Δattn trung bình.
- **Độ nhạy với K khác hẳn giữa hai họ, và phi tuyến:** Qwen3 *ít* nhạy hơn ở 10% (0.20 so với 0.80) nhưng sụp ở 30% (15.2
  so với 3.05, ~5×). Phù hợp với giả thuyết attention của Qwen3 "sắc" (entropy layer cuối 0.96 so với 4.20): sai lệch nhỏ
  không đổi thứ hạng logit, sai lệch lớn thì đổi hẳn. Chưa đo trực tiếp thang logit ‖q‖‖k‖/√d; chưa tách QK-norm khỏi các
  khác biệt khác.
- Nhiễu V ngẫu nhiên gần như vô hại ở cả hai (attention lấy trung bình nhiều token) ⇒ phép thử nhiễu V không đại diện
  cho sai lệch V có cấu trúc của blend.
- Attention rất thưa ở cả hai (top 15% key context giữ 97% mass) ⇒ tiền đề "attention sparsity" [§4.2] đúng; không phải
  nguyên nhân.
- **Attention sink:** câu hỏi dồn ~47% (Qwen3) / 35% (Qwen2.5) attention vào key 0 ⇒ dẫn tới phép thử §10.

### 10. Sink giả ở đầu mỗi chunk tính riêng (src/ref/diag_sink.py, laptop, n = 20 mỗi model, 2026-10-16 17:19)

Giả thuyết: chunk tính riêng bắt đầu ở vị trí 0 nên token đầu chunk thành attention sink giả. CacheBlend gốc tính mỗi
chunk sau BOS rồi bỏ hàng BOS [CB `example/blend_musique.py:70-82`, `s_start_1_len = 1` ở :51] nên sink rơi vào BOS;
Qwen không có BOS. Biến thể KV cũ của passage: `std` (tính riêng, như LMCache và mọi lần chạy trước), `bos` (sau 1 token
`<|im_start|>`, tương tự BOS của CB; lựa chọn của ta), `instr` (sau prefix chỉ dẫn 43 token, như phép thử §2 trên 30B).
cs = mass attention của token câu hỏi trên token đầu 6 passage, TB layer. Số thô `results/diagsink_*`; bảng
`python3 bench/analysis/analyze.py diagsink diagsink_Qwen3-0_6B diagsink_Qwen2_5-0_5B-Instruct`.

| KL [CI 95%] / cs | Qwen3-0.6B | Qwen2.5-0.5B |
|---|---|---|
| full prefill | — / 0.002 | — / 0.003 |
| std, r = 0 | 3.45 [2.69, 4.33] / **0.50** | 1.50 [1.06, 2.00] / **0.41** |
| bos, r = 0 | 1.85 [1.23, 2.51] / 0.010 | 0.81 [0.47, 1.22] / 0.016 |
| instr, r = 0 | 1.37 [0.99, 1.78] / 0.003 | 0.92 [0.54, 1.39] / 0.006 |
| std, r = 0.16 | 1.71 [1.06, 2.49] / 0.001 | 0.73 [0.47, 1.04] / 0.002 |
| bos, r = 0.16 | 1.86 [1.15, 2.72] / 0.001 | 0.72 [0.44, 1.02] / 0.002 |
| instr, r = 0.16 | 1.56 [0.91, 2.38] / 0.001 | 0.68 [0.42, 1.00] / 0.002 |

- **Sink giả có thật và là phần lớn tác hại của full reuse:** ở r = 0 câu hỏi dồn 41–50% attention vào token đầu chunk
  (full: 0.2–0.3%). Tính chunk sau một prefix gần như xóa hết (cs → 0.3–1.6%) và KL giảm ~2× trên cả hai model;
  `instr` r = 0 (không tính lại token context nào) đã ngang `std` r = 0.16.
- **Nhưng HKVD r = 0.16 tự bắt được các sink giả** (cs về 0.001, ngang full: token đầu chunk có độ lệch V lớn ở check
  layer nên được chọn), nên thêm prefix ở r = 0.16 **không cải thiện có ý nghĩa** (Qwen3 1.71 → 1.56, CI chồng lấp).
  ⇒ Phần KL còn lại ở r = 0.16 (cái "sàn" ở mọi r < 1, §9) **không do sink giả**.
- Phù hợp với §2: trên Qwen3-30B-A3B, biến thể chunk sau prefix chỉ dẫn gần như không đổi hồ sơ độ lệch.
- Hệ quả cho baseline "full KV reuse" (LMCache MP, §7.1 của paper): trên Qwen, baseline này bị sink giả làm tệ thêm.

### 11. Mask căn góc dưới-phải là "sàn" KL ở model nhỏ (src/ref/diag_mask.py, laptop, n = 20 mỗi model, 2026-10-16 18:06)

Với query rải rác, mask dưới-phải của cả hai bản code [CB `xformers.py:220`, LMC `compute/attention/flash_attn.py:91`]
cho token context được tính lại nhìn thấy token *sau* nó (A4); repo gốc có mask chính xác nhưng đã comment out
[CB `xformers.py:219`]. `exact` = nhân quả theo vị trí gốc (`src/ref/cacheblend.py` `attend(mask="exact")`). Số thô
`results/diagmask_*`; bảng `python3 bench/analysis/analyze.py diagmask diagmask_Qwen3-0_6B diagmask_Qwen2_5-0_5B-Instruct`.

| KL [CI 95%] | Qwen3-0.6B | Qwen2.5-0.5B |
|---|---|---|
| r = 0.16, dưới-phải | 1.71 [1.06, 2.49] | 0.73 [0.47, 1.04] |
| r = 0.16, exact | 1.08 [0.63, 1.59] | 0.63 [0.39, 0.91] |
| hiệu ghép cặp dưới-phải − exact, r = 0.16 | **+0.63 [+0.13, +1.39]** | +0.11 [+0.05, +0.17] |
| r = 0.8, dưới-phải | 1.39 [1.00, 1.83] | 0.81 [0.52, 1.14] |
| r = 0.8, exact | **0.14 [0.08, 0.21]** | 0.36 [0.22, 0.51] |
| hiệu ghép cặp, r = 0.8 | **+1.25 [+0.87, +1.68]** | +0.45 [+0.16, +0.78] |
| r = 0.16, exact, chunk sau prefix chỉ dẫn | 0.98 [0.68, 1.34] | 0.64 [0.40, 0.94] |

- **Ở model nhỏ, đường KL phẳng theo r (§9) là do mask:** với mask exact, r = 0.8 gần khớp full (Qwen3 KL 0.14, top1 0.85).
- **Qwen3 bị mask hại nhiều hơn hẳn** (r = 0.16: ~6× Qwen2.5). Phù hợp với §9 (Qwen3 nhạy với sai lệch K lớn): token
  context tính lại "nhìn trộm" tương lai ⇒ K/V mới của chúng sai theo cách mà full prefill không có.
- **Mâu thuẫn với 30B, chưa giải thích:** trên Qwen3-30B-A3B, `--mask exact` ở r = 0.16 không đổi F1 (ghép cặp với
  dưới-phải trên cùng request, `results/quality`: MuSiQue +0.008 [−0.018, +0.037], n = 150; 2Wiki +0.007
  [−0.027, +0.048], n = 90; output y hệt nhau ở 70–75% request). Cài đặt exact trên 30B đã kiểm lại từ source:
  `metadata.positions` được cập nhật thành vị trí gốc của token được chọn ngay ở check layer
  (LMC v0.5.6 `compute/blend/blender.py:109-110`) trước attention (`682f7f0:archive/lmcache_proto/blend/patch.py` `patch_exact_mask`). Khả năng: F1 thô
  hơn KL; hoặc ở 30B phần sai do mask nhỏ so với các nguồn sai khác ở r = 0.16. Trên 30B chưa đo exact ở r > 0.16.
- Đường KL theo r (n = 20, `results/diagmask2_*` cho r = 0.3/0.5; cùng 20 request):

  | r | 0.16 | 0.3 | 0.5 | 0.8 |
  |---|---|---|---|---|
  | Qwen3-0.6B, dưới-phải | 1.71 | 1.93 | 2.31 | 1.39 |
  | Qwen3-0.6B, exact | 1.08 | 1.03 | 0.70 | 0.14 |
  | Qwen2.5-0.5B, dưới-phải | 0.73 | 0.74 | 0.82 | 0.81 |
  | Qwen2.5-0.5B, exact | 0.63 | 0.63 | 0.59 | 0.36 |

  Bỏ mask dưới-phải thì đường của Qwen3 giảm đơn điệu theo r, nhưng vẫn cần r cao: ở r = 0.16 còn KL ~1.1 (gấp ~1.7×
  Qwen2.5), tức phần lớn sai lệch vẫn còn sau khi sửa mask.

### 12. Tổng kết chẩn đoán trên model nhỏ (2026-10-16 18:40)

Trên cặp Qwen3-0.6B / Qwen2.5-0.5B (laptop, KL ở token đầu ra; **chưa kiểm trên 30B trừ chỗ ghi rõ**):

| Nguyên nhân ứng viên | Kết luận | Căn cứ |
|---|---|---|
| HKVD chọn sai token | Không phải: oracle không tốt hơn | §8 |
| Tiền đề attention sparsity sai | Không phải: top 15% key giữ 97% mass | §9 |
| Sink giả ở đầu chunk tính riêng | Có thật, gây phần lớn tác hại của full reuse; HKVD r ≥ 0.16 đã tự sửa | §10 |
| Mask dưới-phải (A4) | **Phần lớn "sàn" ở r cao; ~37% KL của Qwen3 ở r = 0.16** (Qwen2.5 ~15%). Trên 30B ở r = 0.16: không đổi F1 | §11, §2 |
| Qwen3 nhạy hơn với sai lệch K (attention sắc) | Phù hợp: nhiễu K 30% KL 15 so với 3; còn lại sau khi sửa mask | §9, §11 |

- Hệ quả (giả thuyết, cần đo trên 30B): mask exact có thể hạ r cần thiết của Qwen3-30B-A3B xuống dưới 0.8; số 30B duy
  nhất hiện có ở r = 0.16 không ủng hộ. Phép thử tối thiểu cần GPU thuê: `bench/quality/quality.py --system blend --mask exact
  --rope-gpu --ds musique_paper6 wikimqa_paper6 --r R`, chạy hai lần với R = 0.3 và 0.5 (đã có baseline dưới-phải
  ở cùng r, §1).
- Nếu không: phần còn lại là tính chất của model (độ nhạy K của Qwen3), ngoài phạm vi tri thức của paper ⇒ báo cáo cái giá.

### 13. Mask exact trên Qwen3-30B-A3B ở r = 0.3 / 0.5 (vast dev 56240910, 2026-10-16 18:49–19:54, $0.45)

L4 Czechia, PCIe đo 12.3 GB/s (`results/env/56240910.json`); job `bench/run_p2mask.sh`; số thô `results/quality` tag
`blend-r{0.3,0.5}-cl1-sA{-mexact,}-rg`; lmc_hit ≥ 0.98 mọi dòng (cảnh báo "Failed to batched allocate" chỉ ở lúc lưu).
Δ F1 so với `full_sep-sA` (ghép cặp, CI bootstrap 95%), và hiệu ghép cặp exact − dưới-phải (cả hai có sửa B12, cùng request):

| | MuSiQue Δ (n = 150) | 2Wiki Δ (n = 200) | exact − dưới-phải, gộp 2 bộ (n = 350) |
|---|---|---|---|
| r = 0.3, dưới-phải | −0.059 [−0.107, −0.015] | −0.056 [−0.101, −0.014] | |
| r = 0.3, exact | −0.058 [−0.110, −0.008] | **−0.018 [−0.054, +0.019]** | +0.022 [−0.001, +0.048] (MuSiQue +0.001, 2Wiki +0.038 [+0.004, +0.076]) |
| r = 0.5, dưới-phải | −0.050 [−0.102, +0.001] | −0.031 [−0.069, +0.005] | |
| r = 0.5, exact | −0.039 [−0.085, +0.005] | **−0.006 [−0.034, +0.021]** | +0.018 [−0.003, +0.042] (MuSiQue +0.010, 2Wiki +0.025) |
| r = 0.8, dưới-phải (§1) | +0.011 | +0.000 | |

Output trùng full_sep (số request): r = 0.5 MuSiQue exact 88 / dưới-phải 73; 2Wiki 139 / 131; r = 0.3 MuSiQue 73 / 64;
2Wiki 130 / 114 ⇒ cùng một chiều: exact gần full hơn.

- **Mask exact giúp một ít trên 30B** (~+0.02 F1 gộp, CI vừa chạm 0; rõ ở 2Wiki), cùng chiều với model nhỏ (§11) nhưng
  nhỏ hơn nhiều. **Không đủ để đạt G2 (≤ 0.02) trên MuSiQue ở r ≤ 0.5** (−0.039 ở r = 0.5); 2Wiki đạt ở r = 0.3 và 0.5.
- TTFT: đường exact hiện dùng SDPA với mask dựng sẵn (chỉ để chẩn đoán, 1.3–2.0 s), không phản ánh hiệu năng. Đường
  dưới-phải có sửa B12: r = 0.3 0.36–0.41 s, r = 0.5 0.47–0.49 s so với full_sep 0.52 s ⇒ ở r = 0.5 blend gần như hết lợi
  thế tốc độ. Attention chỉ ~6% cửa sổ blend (bottlenecks.md §1) ⇒ một kernel exact hiệu quả ước tính (chưa đo) không
  đổi đáng kể TTFT so với dưới-phải.
- Hệ quả: trên Qwen3-30B-A3B, cách sửa trong phạm vi code gốc (mask chính xác) lấy lại ~0.02, phần mất còn lại
  (MuSiQue ~0.04–0.06 ở r ≤ 0.5) phù hợp với giả thuyết độ nhạy K của Qwen3 (§9) — tính chất model, ngoài tri thức paper.

### 14. Phương pháp đã công bố khác HKVD (blend/engine.py) + chấm bằng giám khảo LLM (2026-10-17)

**Engine** (`682f7f0:archive/lmcache_proto/blend/engine.py`, `682f7f0:archive/lmcache_proto/blend/patch.py` mục 11): LMCache chỉ nạp KV cũ vào bộ nhớ paged; engine tính lại token
được chọn trên layer của vLLM. Kiểm đúng: 58 test CPU so với `src/ref/` (r = 1 khớp full; HKVD/EPIC/ProphetKV khớp tham chiếu);
smoke trên L4: spec `full` cho output trùng full_sep 5/5. Máy: vast 56264537 (L4 Utah, PCIe 26 GB/s), MuSiQue 150 + 2Wiki
200 (`*_paper6`); mask exact trừ khi ghi `-br`; dòng trúng cache một phần bị loại (`analyze.py methods/flips`).

**Giám khảo LLM** (yêu cầu của người dùng: F1 đo trùng chữ, không đo đúng sai): 2787 cặp (câu hỏi, câu trả lời) khử trùng
lặp, giấu tên hệ, chấm bởi 8 subagent Claude song song theo `results/judge/RUBRIC.md`; 1110 ca ranh giới (có ghi chú, liệt kê,
yes/no) chấm lại bởi 3 subagent trọng tài theo rubric v2 (đổi 47 = 4.2%, 22 ⇒ 1, 25 ⇒ 0). Đối chứng nhiễu: full không
separator so với full_sep: ròng +1 / −2 câu. Lệnh: `python3 bench/analysis/analyze.py flips quality judge <tag...>`.
mất = full đúng ⇒ hệ sai; được = full sai ⇒ hệ đúng; ròng = mất − được; p = McNemar chính xác hai phía.

| Qwen3-30B-A3B, r = 0.16 trừ khi ghi khác | MuSiQue: % đúng, ròng (p) | 2Wiki: % đúng, ròng (p) | F1 Δ (MuSiQue / 2Wiki) |
|---|---|---|---|
| full_sep (mốc) | 32.0% | 37.5% | — |
| LMCache HKVD (sửa B12) | 24.7%, +11 (0.035) | 34.5%, +6 (0.33) | −0.067 / −0.040 |
| engine HKVD exact | 25.3%, +10 (0.064) | 36.5%, +2 (0.83) | −0.056 / −0.029 |
| engine HKVD bottom-right | 24.0%, +12 (0.029) | 33.5%, +8 (0.19) | −0.084 / −0.048 |
| ProphetKV 0.16 / 0.2 | 24.7% / 24.0%, +11 / +12 | 32.5% / 35.0%, +10 / +5 | −0.067 / −0.041; −0.072 / −0.026 |
| ProphetKV 0.3 | 28.0%, +6 (0.26) | 34.0%, +7 (0.12) | −0.034 / −0.039 |
| EPIC r = 0.16 / k = 32 (~6% token) | 22.0% / 24.0%, +15 / +12 | 35.5% / 36.5%, +4 / +2 | −0.072 / −0.030; −0.075 / −0.026 |
| gradual 1=0.24, 4=0.2, 8=0.16 | 24.7%, +11 (0.043) | 35.5%, +4 (0.50) | −0.054 / −0.040 |
| HKVD exact r = 0.5 (LMCache) | 28.0%, +6 (0.26) | 37.0%, +1 (1.0) | −0.039 / −0.006 |
| r = 0.8 (LMCache, bottom-right) | 32.7%, −1 (1.0) | 38.0%, −1 (1.0) | +0.011 / +0.000 |
| full reuse (r = 0) | 23.3%, +13 (0.029) | 28.5%, +18 (0.004) | −0.070 / −0.074 |

(Ghi chú: "full_sep" trên đây là tỉ lệ đúng tính trên đúng các câu của mỗi hàng; bảng flips in % theo hàng.)

Đối chứng mô hình khác, cùng giám khảo (`quality_mistral7b`, `quality_dense4b`):

| | MuSiQue % đúng full → blend r = 0.16 (ròng) | 2Wiki % đúng full → blend (ròng) |
|---|---|---|
| Mistral-7B (model của paper) | 26.0% → 23.3% (+4, p 0.45) | 34.5% → 34.5% (0) |
| Qwen3-4B dense | 24.0% → 16.0% (+12, p 0.008) | 32.0% → 28.0% (+8, p 0.19) |
| Qwen3-30B-A3B (engine HKVD exact) | 32.0% → 25.3% (+10, p 0.064) | 37.5% → 36.5% (+2, p 0.83) |

Kết luận (số của ta):
- **Trên 2Wiki, blend r = 0.16 gần như không làm mất câu đúng** (ròng +2/200, không có ý nghĩa) dù F1 báo −0.029:
  F1 phạt các câu đúng nghĩa khác chữ. **Trên MuSiQue mất thật**: ~7% số câu (10/150) ở mọi phương pháp chọn token
  r = 0.16; cần r ≈ 0.3–0.5 (ProphetKV 0.3 hoặc HKVD 0.5: ròng +6, không ý nghĩa) hoặc 0.8 (ròng −1).
- **Không phương pháp chọn token nào (ProphetKV, EPIC, gradual) hơn HKVD exact ở cùng r** — khớp với oracle không giúp
  (§8) và với 2603.20218 (EPIC ≈ CacheBlend). EPIC k = 32 (~6% token) ngang HKVD 16%.
- **Mask exact hơn bottom-right** ổn định (ròng ít hơn 2–6 câu; F1 +0.02–0.03).
- **So với model khác:** Qwen3-30B + blend vẫn đúng nhiều hơn hoặc bằng Mistral-7B tính đủ (MuSiQue 25.3% vs 26.0%,
  2Wiki 36.5% vs 34.5%).
- Vòng 3–5 (khử sink, APE, đường r của engine): §15.

### 15. Vòng 3–5: khử sink trước khi chọn, đường r của HKVD/ProphetKV, APE (2026-10-17, vast 56264537)

Máy: L4 Utah, PCIe 25.8 GB/s, on-demand $0.41/h; job `bench/run_p2methods{3,4,5}.sh`; số thô `results/quality`.
Giám khảo: thêm 336 cặp (`results/judge/out/new_0_0.jsonl`, `new_1_{0,1}.jsonl`, rubric v2) + 4 ca trọng tài
(`zz_adj_new1.jsonl`: năm/thập kỷ nằm trong khoảng "1950s–1970s" ⇒ 0 theo quy tắc 2 và tiền lệ "1967 era" = 0; liệt kê
3 thành viên khi câu hỏi cần một ⇒ 0 theo quy tắc 3). Bảng: `python3 bench/quality/sig_table.py <tag...>` (đã lưu
`results/judge/sig_table_2026-10-17.txt`), `python3 bench/analysis/analyze.py flips quality judge <tag...>`, `methods`.
mất ròng = (mất − được) / số câu; [CI bootstrap 95%]; "trùng" = câu trả lời trùng hệt full_sep sau chuẩn hóa.

**Mức nhiễu nền** (full không separator so với full_sep, thay đổi vô hại): mất ròng +0.7% [−2.0, +3.3] / −1.0%
[−3.5, +1.5]; trùng 83% / 88%. Đây là cận dưới của "dao động" khi chạy lại; chưa đo chạy lại đúng cùng cấu hình.

| Qwen3-30B-A3B (MuSiQue n = 150 / 2Wiki n = 200) | Mất ròng MuSiQue | Mất ròng 2Wiki | Trùng full | Δ F1 |
|---|---|---|---|---|
| full reuse r = 0 (LMCache, sửa B12) | +8.7% [+1.3, +16.0] | +9.0% [+3.5, +15.0] | 39% / 48% | −0.070 / −0.074 |
| LMCache HKVD r = 0.16 | +7.3% [+1.3, +14.0] | +3.0% [−2.0, +8.0] | 44% / 60% | −0.067 / −0.040 |
| engine HKVD exact r = 0.16 | +6.7% [+0.7, +13.3] | +1.0% [−3.5, +5.5] | 47% / 68% | −0.056 / −0.029 |
| engine HKVD exact r = 0.3 | +9.3% [+2.7, +16.0] | +2.5% [−1.0, +6.5] | 53% / 72% | −0.063 / −0.021 |
| engine ProphetKV r = 0.3 | +4.0% [−2.0, +10.0] | +3.5% [0.0, +7.0] | 58% / 73% | −0.034 / −0.039 |
| engine HKVD exact r = 0.5 | +3.3% [−2.0, +8.7] | −0.5% [−3.5, +2.5] | 61% / 78% | −0.033 / −0.002 |
| **engine ProphetKV r = 0.5** | **+2.7% [−1.3, +6.7]** | **+0.5% [−2.5, +3.5]** | **79% / 82%** | **−0.015 / −0.001** |
| LMCache r = 0.8 (dưới-phải) | −0.7% [−5.3, +4.7] | −0.5% [−3.5, +3.0] | 65% / 76% | +0.011 / +0.000 |

- **Đường r (vòng 4):** ở r = 0.5 cả HKVD lẫn ProphetKV giữ gần đủ câu đúng (2Wiki ≈ 0; MuSiQue +3–4 câu, CI chứa 0).
  ProphetKV − HKVD ghép cặp F1: r = 0.3 +0.029 [−0.013, +0.073] / −0.017; r = 0.5 +0.017 [−0.029, +0.065] / +0.001 ⇒
  **không có ý nghĩa**. Chỉ số "trùng full" thì tách rõ hơn: ProphetKV 0.5 trùng 79% / 82%, gần mức nhiễu nền (83% / 88%),
  HKVD 0.5 trùng 61% / 78% ⇒ ProphetKV r = 0.5 gần như không đổi đầu ra của model (số của ta, một lần chạy).
- **Không đơn điệu ở r nhỏ:** engine HKVD r = 0.3 mất nhiều hơn r = 0.16 trên MuSiQue (+14 so với +10 câu) dù trùng
  full nhiều hơn (53% so với 47%); CI chồng lấp hoàn toàn ⇒ dao động mẫu, không kết luận.
- **Khử sink trước khi chọn (vòng 3, `--chunk-ctx prefix`, chunk tính sau prefix chỉ dẫn):** HKVD 0.16 +8.1% / +3.1%
  so với không prefix +6.7% / +1.0%; ProphetKV 0.2 +4.7% / +4.2% so với +8.0% / +2.5% ⇒ không giúp ổn định, khớp §10
  (HKVD đã tự bắt sink giả).
- **APE (vòng 5, arXiv 2502.05431, T = nhiệt độ attention, S = hệ số scale, trên chunk-ctx prefix + HKVD 0.16):** dò
  14 cấu hình trên 50 câu MuSiQue đầu (`logs/p2methods5_select.log`, chọn theo tỉ lệ trùng full): T = S = 1 trùng 48%,
  chọn T = 0.9, S = 0.9 trùng 53% (ΔF1 −0.086 so với −0.115); T ≤ 0.7 hỏng (trùng 0–45%, ΔF1 tới −0.32). **Held-out
  (74 câu MuSiQue còn lại): APE −0.079 F1, mất/được 8/3 ⇒ y hệt đối chứng không APE (−0.079, 8/3); 98/125 câu trả lời
  trùng hệt đối chứng** ⇒ APE ở cấu hình chọn gần như không tác dụng.
  **Không chạy được phần còn lại:** bước 350 câu dừng vì OOM ở `682f7f0:archive/lmcache_proto/blend/engine.py:409` (`ape_attend` dựng ma trận
  attention 620 MiB khi sinh, sau 124/150 câu MuSiQue). 2Wiki và APE r = 0 không có số. Quyết định không chạy lại (của
  tôi, người dùng ngủ, đã duyệt hủy máy sau vòng 5): OOM sẽ lặp ở cùng request; held-out MuSiQue đã đủ kết luận.

**Trả lời 4 câu hỏi của handoff:**
1. *Có cách nào ≤ 0.02 F1 / không mất câu đúng ở r mà blend còn nhanh hơn full?* Về chất lượng: ProphetKV r = 0.5
   (−0.015 / −0.001 F1; mất ròng +2.7% / +0.5%) và LMCache r = 0.8. Về tốc độ: **chưa có**. Ở r = 0.5, đường LMCache (dưới-phải,
   sửa B12) đo 0.47–0.49 s so với full 0.52 s (`reports/cacheblend.md (phần A)` §1); engine eager không đo tốc độ được (2.4–2.6 s).
   Ước tính bằng công thức (p2_cost §4): r = 0.5 cài đặt tốt ≈ 1.1–1.3× full (chưa đo).
2. *Điểm đánh đổi tốt nhất (số hiện có):* r = 0.16 nếu chấp nhận mất ~7% câu MuSiQue / ~1–3% 2Wiki để nhanh 1.6×;
   r = 0.5 (ProphetKV) nếu cần gần như không mất, tốc độ gần bằng full cho tới khi tối ưu.
3. *Phần mất còn lại do đâu?* Không do chọn token (oracle §8, ProphetKV/EPIC/gradual ≈ HKVD ở cùng r), không do sink
   (§10, vòng 3), mask chỉ một phần (§11, §13). Phù hợp với giả thuyết Qwen3 nhạy với sai lệch K (§9); Attuner
   (2609.36722, Bảng 2) cũng đo CacheBlend mất 5.2 F1 MuSiQue trên Qwen3-8B (số của tác giả) ⇒ tính chất họ Qwen3.
4. Lựa chọn tiếp: do người dùng quyết (`682f7f0:archive/lmcache_proto/reports/phase1_report.html`).


## C. Khảo sát dòng model thay Qwen3-30B-A3B cho CacheBlend trên 1×L4 (2026-10-16, TẠM LƯU)

**Quyết định của người dùng (2026-10-16 21:10):** thử các phương pháp khác trên Qwen3 trước. Hướng đổi model tạm lưu ở
đây; Gemma 4 26B-A4B là ứng viên duy nhất đáng thử trong tương lai. Mọi số dưới đây là số tác giả/bên thứ ba công bố hoặc
ước tính bằng công thức (ghi rõ), **chưa đo trên máy của ta**.

### 1. Vì sao đổi model không phải đòn bẩy đầu tiên

CacheBlend làm tụt chất lượng ở mọi dòng model đã được công bố, không riêng Qwen3:
- [2603.20218] (Hình 2, r = 15%): Llama3.1-8B, Qwen3-8B, Mistral-7B-v0.3 đều kém full prefill 7–18%.
- [ProphetKV 2602.02579] (Bảng 1, LongBench TB, r = 20%): Llama-3.1-8B 50.2 → 39.8; Qwen2.5-14B 54.9 → 35.4;
  Qwen3-14B 61.1 → 50.2. ProphetKV đưa cả ba về 96–101% full.
- [2609.31415]: phương pháp tốt nhất đổi theo model; không có chiến lược nào bền vững qua mọi model.
- Số của ta: Mistral-7B-v0.2 đạt ≤ 0.02 ở r = 0.16 nhưng F1 nền thấp (0.300 / 0.235 so với Qwen3 0.345 / 0.381) —
  có thể là ngoại lệ (`reports/cacheblend.md (phần B)` §6).

⇒ Đổi model nâng chất lượng tuyệt đối, không xóa cái giá của CacheBlend; nâng cấp phương pháp tác động lên mọi model.

### 2. Gemma 4 26B-A4B: ứng viên để thử sau

**Vì sao đáng thử (chất lượng RAG, bên thứ ba):**
- Artificial Analysis, chế độ non-reasoning [AA]: AA-LCR (suy luận ngữ cảnh dài) 42% so với Qwen3-30B-A3B-2507 26%;
  AA-Omniscience −62 so với −66.
- FACTS Grounding 80.9%, dẫn nhóm open-weight (snapshot Kaggle do kết quả tìm kiếm trích, chưa tự mở leaderboard; Qwen3
  không có trên bảng) [FACTS].
- Một nghiên cứu RAG (7/2026) thấy Gemma 31B là generator trung thực nhất trong số họ thử (5.6% hallucination) [2607.24663].

**Triển khai được không (kiểm từ source/HF, 2026-10-16):**

| Thành phần | Trạng thái | Căn cứ |
|---|---|---|
| vLLM 0.31 | có `Gemma4ForCausalLM` | vLLM v0.31.0 `model_executor/models/gemma4.py`, `registry.py:111,418` |
| INT4 W4A16 | `amd/gemma-4-26B-A4B-it-w4a16-llmcompressor` (compressed-tensors, g64, 15.66 GB); AWQ `cyankiwi/...-AWQ-4bit` 17.19 GB; Google QAT q4_0 | HF API |
| LMCache lưu/nạp KV có sliding window | có | LMC v0.5.6 `integration/vllm/kv_cache_groups.py:74-130`, `lmcache_mp_metadata.py:278` |
| LMCache CacheBlend | **không**, phải tự viết model layerwise | LMC `v1/compute/models/` chỉ có `llama.py`, `qwen3.py` |
| Attention head 512 (layer global) trên sm_89 | FlashAttention chỉ qua FA4 (không có trên L4) ⇒ FlashInfer/Triton | vLLM `v1/attention/backends/flash_attn.py:421-427`, `flashinfer.py:511` |

Phải tự viết cho CacheBlend: QK-norm + V-norm, `scaling = 1.0` (`gemma4.py:398-447`); hai kiểu RoPE (sliding θ = 1e4
xoay đủ; global θ = 1e6, partial 0.25, "proportional") nên bước sửa RoPE khi ghép chunk phải xử lý cả hai; mask sliding
window 1024 trong attention của blend; K = V ở layer global (head 512, 2 KV head); MLP dense + MoE song song mỗi layer;
softcap logit 30; layout KV hai nhóm head_dim (nối A7).

**Ước tính từ `config.json` chính thức** (`results/model_survey/gemma-4-26B-A4B-it.config.json`; Qwen theo PLAN.md H1/H2):

| Tiêu chí | Gemma 4 26B-A4B | Qwen3-30B-A3B |
|---|---|---|
| Layer | 30 (25 sliding 1024 + 5 global) | 48 full |
| Tham số active không embedding | ≈ 3.08B | 2.73B |
| FLOP prefill/token ở N = 3.1K (2·active + attention) | ≈ 6.8 GFLOP | ≈ 6.7 GFLOP |
| Byte expert INT4 đọc mỗi lượt | ≈ 12.1 GB | ≈ 14.9 GB |
| KV/token lưu đủ để dùng lại | ≈ 220 KiB | 96 KiB |
| KV trên GPU mỗi request 3.1K (vLLM giữ 1024 cho sliding) | ≈ 260 MiB | ≈ 300 MiB |
| Trọng số INT4 | 15.66 GB (có vision tower) | 16.67 GB |
| Từ vựng | 262K | 151K |

- Thông lượng full recompute theo lý thuyết: ngang nhau ở prompt 3K (FLOP/token chênh ~1–2%), Gemma lợi khi prompt dài
  (sliding window). Decode ngang (đọc trọng số tương đương).
- Blend: Gemma lợi ở byte expert (−19%) và số layer (overhead B13 theo layer); thiệt ở KV 2.3× (kho CPU chứa ít chunk
  hơn 2.3×; nạp vẫn rẻ hơn tính lại 5–18×).
- Rủi ro (giả thuyết): Gemma 4 cũng có QK-norm (+ V-norm, scale 1.0), đúng các đặc điểm ta nghi khiến Qwen3 nhạy với sai
  lệch K (`p2_diagnosis.md` §9) ⇒ có thể chịu cái giá CacheBlend tương tự. Hiệu suất kernel trên L4 (head 512 qua
  FlashInfer/Triton; Marlin MoE với intermediate 704, g64) chưa biết. Một paper ghi sliding window (Gemma) là ngoại lệ
  khi ghép/sửa KV, cần giữ đủ KV từng token để mask áp window [2606.17107].

**Phép thử tối thiểu khi quay lại hướng này** (~1 h L4, không cần code CacheBlend): full recompute Gemma 4 trên harness
MuSiQue/2Wiki của ta, so ghép cặp với Qwen3 (F1 0.345 / 0.381), đo cả TTFT đơn lẻ và theo lô (`bench/quality/quality.py --batch`).
Quy tắc quyết định:
- Gemma full < Qwen blend r = 0.16 (0.278 / 0.341) ⇒ bỏ (kể cả blend không mất gì cũng không thắng).
- Ngang Qwen full (CI ghép cặp chứa 0) ⇒ ưu tiên thấp.
- Hơn Qwen full rõ ⇒ port CacheBlend.
- Thông lượng full kém Qwen > ~20% ⇒ bỏ bất kể chất lượng.

**Kết quả phép thử (2026-10-17, vast 56405647, L4 Brazil, PCIe 26.7 GB/s; `results/quality_gemma4/`, job
`scripts/jobs/run_gemma.sh`, ~$0.20 credit):** checkpoint `amd/gemma-4-26B-A4B-it-w4a16-llmcompressor`, vLLM 0.31.0 tự chọn
`TRITON_ATTN` (không có FA4 trên sm_89, `vllm/model_executor/models/config.py:263-268`); Qwen dùng FlashAttention. Prompt
Gemma khớp chat template chính thức ở cả 350 câu (kiểm trên laptop). Qwen = full_sep trên vast 56083610 (không chạy lại:
TTFT full của Qwen lệch ~2% giữa hai host 56083610/56133769 trên cùng 60 request).

| | Gemma 4 full | Qwen3 full | Gemma − Qwen (bootstrap 95% ghép cặp) |
|---|---|---|---|
| F1 MuSiQue (150) | 0.312 | 0.345 | −0.033 [−0.093, +0.025] |
| F1 2Wiki (200) | 0.318 | 0.381 | −0.063 [−0.118, −0.006] |
| TTFT trung vị, batch 1 | 0.66 s | 0.52 s | ×1.27 (p10–p90 1.24–1.30) |
| TTFT trung vị batch 2 / 6 / 10 (2Wiki 60) | 1.28 / 3.33 / 3.33 s | 1.01 / 2.49 / 2.59 s | ×1.27 / 1.34 / 1.28 |

- Gemma trả lời kiểu "Not mentioned in the passages" ở 134/350 câu (Qwen 17/350; regex trên output). Ở các câu Gemma có
  trả lời, F1 Gemma 0.482 / 0.534 so với Qwen 0.432 / 0.509 trên cùng câu. Giả thuyết (chưa kiểm): Gemma bám ngữ cảnh chặt
  hơn với prompt QA của CB; giám khảo LLM **chưa chạy** cho Gemma.
- **Quyết định theo quy tắc:** TTFT/thông lượng full kém Qwen 27–34% (> 20%) ⇒ **bỏ**; 2Wiki Gemma full 0.318 < Qwen blend
  r = 0.16 (0.341) cũng ⇒ bỏ. Hệ quả: không port CacheBlend sang Gemma 4.

**Giám khảo LLM (2026-10-17; 196 cặp mới, 2 subagent, `results/judge/out/new_2_{0,1}.jsonl`, rubric `RUBRIC.md`; còn lại
dùng lại phán quyết cũ cùng khóa).** Từ chối = output gốc dòng đầu khớp regex "not mentioned / do(es) not say / not
provided…" — **không** dùng nhãn `a` của giám khảo, vì `parse_generation` (`bench/metrics.py:13-19` = CB `utils.py:18-24`)
rút "Not mentioned…" thành "No" nên giám khảo thấy "No". Đã kiểm: không lời từ chối nào được tính đúng ở câu yes/no.
Chấm thêm theo CRAG (arXiv 2406.04744 §4.1–4.2: đúng +1, "không biết" 0, sai −1; truthfulness = accuracy − tỉ lệ sai).

| | MuSiQue Qwen | MuSiQue Gemma | 2Wiki Qwen | 2Wiki Gemma |
|---|---|---|---|---|
| F1 | 0.345 | 0.312 | 0.381 | 0.318 |
| Giám khảo: đúng (từ chối = sai) | 0.320 | 0.313 | 0.375 | 0.300 |
| Từ chối | 4.7% | 35.3% | 4.5% | 41.0% |
| Trả lời sai | 63.3% | 33.3% | 58.0% | 29.0% |
| Đúng trong số câu có trả lời | 0.336 | 0.485 | 0.393 | 0.508 |
| CRAG truthfulness | −0.313 | −0.020 | −0.205 | +0.010 |

- Ghép cặp giám khảo (Gemma − Qwen): MuSiQue mất 14 / được 13 (9 trong 14 câu mất là do Gemma từ chối), Δ −0.007
  [−0.073, +0.060], McNemar p = 1.0; 2Wiki mất 29 (20 do từ chối) / được 14, Δ −0.075 [−0.140, −0.010], p = 0.032.
- CRAG truthfulness Gemma − Qwen: +0.293 [+0.160, +0.427] / +0.215 [+0.090, +0.340].
- Đáp án chuẩn có nguyên văn trong 6 chunk chỉ ở 91/150 (MuSiQue) và 91/200 (2Wiki) câu (so chuỗi đã chuẩn hóa: cận dưới,
  lỡ yes/no và ngày viết khác dạng). Trong các lần Gemma từ chối, đáp án có nguyên văn trong chunk ở 30/53 và 25/82 câu
  (có chuỗi chưa chắc đủ chuỗi suy luận nhiều bước).
- Đọc: với tiêu chí của paper (F1, từ chối = sai) Gemma ngang (MuSiQue) hoặc kém (2Wiki); với tiêu chí phạt câu bịa (CRAG)
  Gemma tốt hơn rõ vì Qwen trả lời sai ~60% câu thay vì từ chối. Quy tắc tốc độ (> 20% chậm) vẫn loại Gemma.

### 3. Các dòng bị loại ngay

| Model | Lý do loại | Căn cứ |
|---|---|---|
| Qwen3.5 / Qwen3.6-35B-A3B | Kiến trúc lai, đa số layer `linear_attention`: không có KV theo token | CLAUDE.md (config HF, kiểm 2026-10-15) |
| Nemotron 3 Nano | Phần lớn Mamba-2 | CLAUDE.md |
| Mistral Small 4 | 119B MoE (6.5B active), không vừa 1×L4 24 GB | [Mistral Small 4] |
| Gemma 4 31B | Dense ~31B: INT4 ~17 GB còn ~4 GB cho KV; prefill ~9× FLOP của Qwen3 (ước tính 2·31B/2·3.3B); AA ghi "active 3.3B" mâu thuẫn với dense, cần kiểm | [AA 31B] |
| gpt-oss-20b | Chỉ có chế độ reasoning: thời gian tới token trả lời đầu 9.4 s (high) [AA gpt-oss]; RAG output ngắn nên token suy nghĩ lấn át. Chưa kiểm MXFP4 trên sm_89 và LMCache. (Điểm hay đáng nhớ: sink học sẵn mỗi head [2508.10925], có thể tránh sink giả đầu chunk — giả thuyết) | |
| Ministral 3 14B, Mistral Small 3.2 24B | Dense: prefill ~4–7× FLOP của Qwen3 (ước tính); không có bằng chứng RAG vượt Qwen3; Mistral-7B-v0.3 cũng tụt với CacheBlend [2603.20218] | [Ministral 3] |
| Llama-3.1-8B | Dense 8B (~2.4× FLOP); tụt ~10 điểm LongBench với CacheBlend [ProphetKV] | |
| Họ cần fine-tune để chịu được ghép KV (Attuner, KV Packet, SemPIC, Block-attention+CB) | Cần huấn luyện; fine-tune 30B không khả thi trên L4 với ngân sách hiện tại | [2609.36722], [2604.13226], [2609.09768] |

### 4. Fine-tune để chịu được ghép KV: bằng chứng (đọc bản HTML đầy đủ, 2026-10-17) — PHƯƠNG ÁN TIỀM NĂNG, TẠM LƯU

Số dưới đây là **số của tác giả**, chưa đo trên máy của ta.

| Paper | Huấn luyện gì | Model | Kết quả chính |
|---|---|---|---|
| Attuner [2609.36722] Bảng 2 | LoRA chỉ ở q_proj (< 0.05% tham số), chưng cất từ full prefill; KV cache giữ nguyên, **không tính lại** | Qwen3-4B, Qwen3-8B | MuSiQue F1: 4B full 61.01 / CacheBlend 54.82 / Attuner 58.06; 8B full 63.28 / CacheBlend 58.12 / Attuner 61.22. Ablation 4B: 8 192 mẫu ⇒ 61.15 (≈ full). Ngoài miền (TheoremQA, CHAMP): 4B 68.49 so với full 70.14 |
| KV Packet [2604.13226] §3.2, Bảng 1 | 8+8 vector soft-token, model đóng băng, 256–512 mẫu, 1×A100 | Llama-3.1-8B, Qwen3-4B | Không có bảng so full/CacheBlend (chỉ hình, Fig. 3); Llama MuSiQue 0.01 (không tính lại) → 0.43 |
| Block-attention [2409.15355] Bảng 1 | fine-tune **toàn bộ** model, ~20K mẫu RAG + Tulu-3, 8×H20 | Tulu3-8B | TB 4 bộ: full 71.3, ghép không FT ~50.0, FT 70.0; nhưng HumanEval 65.2 → 59.1, BBH 68.5 → 65.3 (Bảng 2) |
| FT + tính lại [2609.09768] Bảng 3 | Block-attention FT + tính lại 15% kiểu CacheBlend, 4×H200 ~5 h | Llama-3.1-8B | 2Wiki EM: full 79.5, CacheBlend 15% 65.9, FT+15% 70.8 ⇒ vẫn kém full ~9 điểm |

Nhận xét:
- Bằng chứng mạnh nhất cho ta là Attuner: cùng họ Qwen3, cùng bộ MuSiQue, thu hẹp phần lớn khoảng cách (8B: mất 5.2 → 2.1 F1).
  Nhưng MuSiQue là **trong miền** (adapter học trên tập train MuSiQue) và dùng giao thức chỉ đưa tài liệu đúng; ngoài miền
  chỉ lấy lại ~3 điểm. Một paper, chưa thấy bên khác lặp lại.
- Không paper nào thử model MoE 30B, model lượng tử INT4, hay GPU 24 GB. Fine-tune toàn bộ model (Block-attention) làm
  đổi chất lượng ở tác vụ khác và cần GPU lớn.
- Khả thi trên cấu hình của ta: **giả thuyết, chưa kiểm.** Cần (1) lan truyền ngược qua trọng số INT4 MoE (Marlin của vLLM
  chỉ cho suy luận), (2) vLLM 0.31 phục vụ LoRA trên Qwen3-MoE với Marlin MoE, (3) GPU huấn luyện (ít nhất một lần thuê
  GPU lớn hơn L4).

**Ước tính thời gian/tiền cho Attuner trên 1×L4 (ƯỚC TÍNH, chưa đo, 2026-10-17).** Attuner chỉ gắn adapter cho token
không nằm trong cache; cache do model gốc tạo; loss KL trên các vị trí câu trả lời do teacher (full prefill) sinh
[2609.36722 §3, Phụ lục A.2]. Paper không báo GPU-giờ. Dữ liệu: 8 192 mẫu MuSiQue, 1 epoch (ablation Fig. 7); 1 024 mẫu
đã lấy lại ~60% khoảng cách (4B: 48.70 → 56.40, full 61.01).

| Bước | Công thức / căn cứ | Ước tính cho 8 192 mẫu |
|---|---|---|
| Teacher: full prefill + sinh câu trả lời trong vLLM | 8 192 / capacity full ≥ 0.90 req/s (Fig. 14 tối thiểu của ta, chưa bão hòa; `682f7f0:archive/lmcache_proto/reports/phase1_summary.md:70`, `682f7f0:archive/lmcache_proto/reports/bottlenecks.md:42`) | ≤ ~2.5 h |
| Student: KV từng chunk bằng model gốc (không gradient) | ~1 full prefill/mẫu: 0.52 s trong vLLM (`p2_cost.md` §1); framework có backward (HF eager) chậm hơn 2–10× (giả thuyết) | 1.2–12 h |
| Student: forward + backward qua ~100 token câu hỏi/đáp án | MoE ~100 token đọc gần đủ 14.9 GB expert INT4 mỗi lượt (bảng §2) ÷ 231 GB/s (đo, CLAUDE.md) ≈ 65 ms; backward ~2× ⇒ ≥ 0.2 s; HF eager 0.5–3 s (giả thuyết) | 0.5–7 h |
| Viết và gỡ lỗi code huấn luyện trên GPU thật | kinh nghiệm engine của ta (giả thuyết) | 2–5 h |
| Đánh giá 350 câu | như các vòng trước | ~1 h |

Tổng ~7–27 h L4 ⇒ ~$3–11 ở $0.41/h on-demand (máy 56264537), ~$1–8 ở $0.14–0.31/h interruptible
(`results/2026-10-15_vast_search.txt`). Với 1 024 mẫu: khoảng 1/8 phần huấn luyện ⇒ ~4–8 h (phần lớn là gỡ lỗi).
Rủi ro chính (chưa kiểm): (1) backward qua INT4 MoE: Marlin chỉ suy luận; QLoRA NF4 (bitsandbytes) lại khác lượng tử
đang phục vụ; (2) HF eager chạy MoE 128 expert có thể chậm hơn dải trên; (3) không thể lưu KV của 8 192 mẫu
(~300 MB/mẫu = 96 KiB × 3.1K token ⇒ ~2.4 TB), phải tính lại mỗi bước.

### Nguồn

- [2603.20218] An experimental study of KV cache reuse strategies in chunk-level caching systems, https://arxiv.org/pdf/2603.20218
- [ProphetKV 2602.02579] https://arxiv.org/abs/2602.02579v3
- [2609.31415] Evaluating the accuracy of KV cache reuse techniques, https://arxiv.org/html/2609.31415
- [2606.17107] Models Take Notes at Prefill, https://arxiv.org/html/2606.17107v1
- [2607.24663] Corrective agentic hybrid RAG, https://arxiv.org/pdf/2607.24663
- [AA] https://artificialanalysis.ai/models/comparisons/gemma-4-26b-a4b-non-reasoning-vs-qwen3-30b-a3b-2507
- [AA 31B] https://artificialanalysis.ai/models/comparisons/gemma-4-31b-non-reasoning-vs-qwen3-30b-a3b-2507
- [AA gpt-oss] https://artificialanalysis.ai/models/comparisons/gpt-oss-20b-vs-qwen3-30b-a3b-2507
- [FACTS] https://www.kaggle.com/benchmarks/google/facts-grounding
- [2508.10925] gpt-oss model card, https://arxiv.org/pdf/2508.10925
- [Mistral Small 4] https://lucaberton.com/blog/mistral-small-4-119b-moe-2026/
- [Ministral 3] https://charonhub.deeplearning.ai/mistral-uses-cascade-distillation-on-mistral-3-to-build-ministral-family/
- [2609.36722] Attuner, https://arxiv.org/html/2609.36722v1 · [2604.13226] KV Packet, https://arxiv.org/html/2604.13226 · [2609.09768] Fine-tune + recompute, https://arxiv.org/html/2609.09768
- [2409.15355] Block-attention, https://arxiv.org/html/2409.15355v5
- Gemma 4 config (secondary, đã đối chiếu với config chính thức): https://kaitchup.substack.com/p/gemma-4-31b-and-26b-a4b-architecture

