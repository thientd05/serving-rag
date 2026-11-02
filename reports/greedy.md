# Cách làm từ trên xuống: chất lượng cấu hình super và các bước bớt dần (sổ kết quả)

Quyết định và luật: `docs/decisions.md` (Hướng dự án, người dùng 2026-10-31). Bộ câu hỏi: 5 000 câu
(`data/quality/{musique,wikimqa}_r15.jsonl`, `682f7f0:reports/quality_accept.md` §3i). Chấm: giám khảo theo §3i (chấm, chấm lại
mù 3 hội đồng, luật nhất quán), F1 kèm theo. Ngưỡng: người dùng tự xem, chưa có sẵn.

## 1. Lần chạy (máy 58530306, Hong Kong, L4, $0.177/h)

| Job | Cấu hình | Tag ledger `results/quality_r15/` | Trạng thái |
|---|---|---|---|
| g0 | super trừ CacheBlend: TQ 3-bit + top-k 6 + W4A8 FP8 | `full_sep-sA-kvturboquant_3bit_nc-a8fp8-topk6` | xong 2026-10-31 23:55 |
| g0 | full batch 1 (mốc) | `full_sep-sA` | xong 2026-11-01 00:44 |
| g1 | **super**: + CacheBlend r = 0.16 trên cbe, kho CPU 8 GB; smoke 20 câu trước | `cbe-r0.16-cl1-sA-cpu8-kvturboquant_3bit_nc-a8fp8-topk6` | **hủy** 2026-11-01 ~01:50 (người dùng bỏ CacheBlend) ở 2 157/5 000 câu; tốc độ đo được 1.7 s/câu |
| g3 | **#3 dãy nhị phân: TQ 3-bit một mình** (`G_PARTS=3`, step `tq3`) | `full_sep-sA-kvturboquant_3bit_nc` | xong 2026-11-01 03:13 (giờ VN; 19:22–20:14 UTC, 51 phút, ≈ 0.61 s/câu), rc 0; máy hủy 03:16 |
| gn | nhiễu: full batch 4 xáo 1 + batch 8 xáo 2 (§3i; `G_PARTS=n`), máy 139089 thuê lại = instance 58607850 | `full_sep-sA-b4-shuf1`, `full_sep-sA-b8-shuf2` | xong 2026-11-01 12:25 (tải model ~60 phút, mỗi lần full ~45 phút), rc 0; máy hủy 12:27 |
| g24 | #2 TQ K3V4 (`tqk3v4`) rồi #4 TQ 3-bit + W4A8 FP8 (`tq3_a8fp8`), instance 58622084 (máy 139089) | `full_sep-sA-kvturboquant_k3v4_nc`, `full_sep-sA-kvturboquant_3bit_nc-a8fp8` | #2 xong 2026-11-01 14:54 (53 phút); #4 xong 15:41 (47 phút); rc 0. Máy GIỮ (người dùng ~13:45), không hủy |
| gtk | #1 TQ 4-bit (`tq4`) rồi #5 TQ 3-bit + W4A8 FP8 + top-k 7 (`tq3_a8fp8_topk7`), cùng instance (người dùng ~15:10; xếp sau g24, `G_PARTS=tk`) | `full_sep-sA-kvturboquant_4bit_nc`, `full_sep-sA-kvturboquant_3bit_nc-a8fp8-topk7` | #1 xong 16:33, #5 xong 17:17, rc 0 |
| gw | #1.1 TQ 4-bit + W4A8 FP8 (`tq4_a8fp8`, `G_PARTS=w`), cùng instance, xếp sau gtk (người dùng ~16:55) | `full_sep-sA-kvturboquant_4bit_nc-a8fp8` | xong 2026-11-01 18:04, rc 0 |
| gx | #1.2 TQ 4-bit + W4A8 FP8 + top-k 7 (`tq4_a8fp8_topk7`, `G_PARTS=x`), cùng instance, xếp sau gw (người dùng ~17:55) | `full_sep-sA-kvturboquant_4bit_nc-a8fp8-topk7` | xong 2026-11-01 18:50 (45 phút), rc 0; chấm 517 câu trả lời mới (lô `g12_00/01`) |

**cbe + TurboQuant (code mới, 2026-10-31):** `src/cbe/tq.py` ghi slot bằng `triton_turboquant_store` của vLLM và đọc bằng
`_tq_full_dequant_kv` + nghịch đảo Hadamard như continuation prefill của backend. Hệ quả cần nhớ khi đọc số: K của chunk
dùng lại bị lượng tử hóa **hai lần** (lần tính đầu, rồi lần nạp sau khi RoPE dời vị trí); attention của các token được
tính lại trong blend đọc K/V dùng lại ở BF16 (đã giải nén). Kiểm trên laptop: 16 test so với backend TurboQuant thật
(byte ghi bằng nhau tuyệt đối; attention continuation bằng nhau tuyệt đối; Loader trộn BF16/TQ; đường lưu của connector;
đối số flash-attn của layer TQ), cộng 28 test cũ của cbe.

## 2. Kết quả (lượt chấm đầu, 2026-11-01 ~02:00)

Chấm: prompt chuẩn (`results/judge/PROMPT.md`), lô xáo, mù; 44 lô super trừ CacheBlend (`results/judge/batches/g0s_*`)
+ 8 lô cho 1 897 câu trả lời của full khác super (`g0f_*`; lô ~237 mục để bớt chi phí subagent). Mọi file ra kiểm khớp k
và thứ tự. Tính: `bench/quality/greedy_drop.py` (bootstrap ghép cặp như `bench/quality/r15_table.py`) → `results/judge/greedy_drop_2026-11-01_super_nocb.txt`.

| Cấu hình | n | Độ đúng giám khảo | Tụt | Cận dưới / trên 95 % (một phía) | Mất / được | F1 | Tụt F1 |
|---|---|---|---|---|---|---|---|
| full b1 | 5 000 | 0.4566 | | | | 0.4523 | |
| #5 TQ 3-bit + W4A8 FP8 + top-k 7 | 5 000 | 0.4266 | **6.57 %** | 5.15 % / 7.96 % | 279 / 129 | 0.4347 | 3.88 % |
| TQ 3-bit + top-k 6 + W4A8 FP8 | 5 000 | 0.4150 | **9.11 %** | 7.40 % / 10.78 % | 404 / 196 | 0.4239 | 6.28 % |
| #1 TQ 4-bit (một mình) | 5 000 | 0.4602 | **−0.79 %** | −1.79 % / 0.21 % | 85 / 103 | 0.4557 | −0.74 % |
| #1.1 TQ 4-bit + W4A8 FP8 | 5 000 | 0.4600 | **−0.74 %** | −1.92 % / 0.41 % | 123 / 140 | 0.4573 | −1.12 % |
| #1.2 TQ 4-bit + W4A8 FP8 + top-k 7 | 5 000 | 0.4412 | **3.37 %** | 1.98 % / 4.75 % | 231 / 154 | 0.4358 | 3.64 % |
| #2 TQ K3V4 (một mình) | 5 000 | 0.4462 | **2.28 %** | 1.16 % / 3.38 % | 148 / 96 | 0.4541 | −0.40 % |
| #3 TQ 3-bit (một mình) | 5 000 | 0.4408 | **3.46 %** | 2.30 % / 4.61 % | 172 / 93 | 0.4521 | 0.05 % |
| #4 TQ 3-bit + W4A8 FP8 | 5 000 | 0.4414 | **3.33 %** | 1.99 % / 4.66 % | 212 / 136 | 0.4499 | 0.52 % |

Theo bộ: MuSiQue 0.4084 → 0.3471, 2Wiki 0.5017 → 0.4785.

**#3 TQ 3-bit (2026-11-01 ~03:30, giám khảo lượt đầu):** 907 câu trả lời chưa có điểm (còn lại trùng câu trả lời đã chấm của full / #6, dùng chung khóa) chấm trong 4 lô `results/judge/batches/g3_00..03` (~227 mục, dựng bằng `bench/quality/judge_batch_build.py`, xáo `random.Random(20261101)`; kiểm: dựng lại g0s/g0f khớp 100 %), mọi file ra khớp k và thứ tự. Số thô: `results/judge/greedy_drop_2026-11-01_tq3.txt`. Theo bộ: MuSiQue 0.4084 → 0.3827, 2Wiki 0.5017 → 0.4952. F1 gần như không đổi (0.4523 → 0.4521) trong khi độ đúng giám khảo tụt 3.46 %. Chưa làm: chấm lại mù 3 hội đồng các câu quyết định (§3i),
luật nhất quán, nhiễu m_full trên bộ này (cần thêm 2 lần full). Ngưỡng: người dùng xem.

## 2b. Hiệu chỉnh theo nhiễu full (2026-11-01 ~12:40, giám khảo lượt đầu)

Người dùng 2026-11-01: đo nhiễu full trên bộ 5 000 câu, hiệu chỉnh mức tụt và độ lật của #3, #6. Ba lần full theo §3i:
b1 (g0, instance 58530306) + b4-shuf1, b8-shuf2 (gn, instance 58607850), **cùng máy vật lý 139089**. Chấm thêm 245 + 174
câu trả lời chưa có điểm (`results/judge/batches/gn4_00`, `gn8_00`; mọi file ra khớp k và thứ tự). Tính:
`bench/quality/noise_calib.py` (cùng ước lượng bootstrap với `bench/quality/r15_table.py`) → `results/judge/noise_calib_2026-11-01.txt`.
"Lật" = câu đổi kết luận đúng/sai so với full b1, như "flips" của Dutta et al., *Accuracy is Not All You Need*,
NeurIPS 2024 (arXiv 2407.09141).

| Cặp full vs full | Tụt | Cận trên 95 % | Mất / được | Lật |
|---|---|---|---|---|
| b1 vs b4-shuf1 | −0.22 % | 0.57 % | 59 / 64 | 123 (2.46 %) |
| b1 vs b8-shuf2 | −0.48 % | 0.30 % | 53 / 64 | 117 (2.34 %) |
| b4-shuf1 vs b8-shuf2 | −0.26 % | 0.57 % | 65 / 71 | 136 (2.72 %) |
| **Trung bình** | | **m_full = 0.48 %** | | **125.3 (2.51 %)** |

Độ đúng ba lần full: 0.4566 / 0.4576 / 0.4588.

| Cấu hình | Tụt | Cận trên 95 % | Xấu nhất = cận trên − m_full | Lật | Lật trừ nhiễu | Lật / nhiễu |
|---|---|---|---|---|---|---|
| #1 TQ 4-bit | −0.79 % | 0.21 % | **−0.27 %** | 188 (3.76 %) | +63 (+1.25 %) | **1.5×** |
| #1.1 TQ 4-bit + W4A8 FP8 | −0.74 % | 0.41 % | **−0.08 %** | 263 (5.26 %) | +138 (+2.75 %) | **2.1×** |
| #1.2 TQ 4-bit + W4A8 FP8 + top-k 7 | 3.37 % | 4.75 % | **4.26 %** | 385 (7.70 %) | +260 (+5.19 %) | **3.1×** |
| #2 TQ K3V4 | 2.28 % | 3.38 % | **2.90 %** | 244 (4.88 %) | +119 (+2.37 %) | **1.9×** |
| #3 TQ 3-bit | 3.46 % | 4.61 % | **4.13 %** | 265 (5.30 %) | +140 (+2.79 %) | **2.1×** |
| #4 TQ 3-bit + W4A8 FP8 | 3.33 % | 4.66 % | **4.18 %** | 348 (6.96 %) | +223 (+4.45 %) | **2.8×** |
| #5 TQ 3-bit + W4A8 FP8 + top-k 7 | 6.57 % | 7.96 % | **7.48 %** | 408 (8.16 %) | +283 (+5.65 %) | **3.3×** |
| #6 TQ 3-bit + W4A8 FP8 + top-k 6 | 9.11 % | 10.78 % | **10.30 %** | 600 (12.00 %) | +475 (+9.49 %) | **4.8×** |
| #7 #6 + CacheBlend r 0.8 (cbe; **nghi lỗi**, §2d) | 34.34 % | 36.45 % | **35.97 %** | 1 340 (26.80 %) | +1 215 (+24.29 %) | **10.7×** |

Ghi chú:
- m_full trên 5 000 câu (0.48 %) nhỏ hơn nhiều so với 2.13 % trên 350 câu (§3e): mẫu lớn hơn ⇒ cận trên của cặp
  full–full sát 0 hơn. Ngưỡng cũ "1 % + m_full" nếu áp lại sẽ là 1.48 % (chỉ để tham khảo; ngưỡng do người dùng chốt).
- Hai lần full của nhiễu chạy batch 4 / 8 xáo thứ tự, còn #3, #6 và mốc chạy batch 1 ⇒ nhiễu đo được gồm cả ảnh hưởng
  của batch. *Giả thuyết:* nhiễu b1-vs-b1 thuần (cùng máy) có thể nhỏ hơn; chưa đo.
- Cặp khác lần thuê (b1 vs b4/b8: 123, 117 lật) và cặp cùng lần thuê (b4 vs b8: 136 lật) cùng mức ⇒ không thấy lệch do
  thuê lại máy.

**#2 TQ K3V4 (2026-11-01 ~15:05, giám khảo lượt đầu):** 483 câu trả lời chưa có điểm, 2 lô `g2_00`, `g2_01` (khớp k và thứ tự). Theo bộ: MuSiQue 0.4084 → 0.3881, 2Wiki 0.5017 → 0.5006. Số thô: `results/judge/greedy_drop_2026-11-01_k3v4.txt`, `results/judge/noise_calib_2026-11-01_k3v4.txt`. F1 tăng nhẹ (0.4523 → 0.4541) trong khi độ đúng giám khảo tụt 2.28 %.

**#4 TQ 3-bit + W4A8 FP8 (2026-11-01 ~15:55, giám khảo lượt đầu):** 558 câu trả lời chưa có điểm, 2 lô `g4_00`, `g4_01` (khớp k và thứ tự). Theo bộ: MuSiQue 0.4084 → 0.3819, 2Wiki 0.5017 → 0.4971. **So ghép cặp trực tiếp #4 với #3** (kiểm giả định đơn điệu của dãy): độ đúng 0.4408 → 0.4414, tụt −0.14 % [cận dưới −1.41, cận trên +1.14], mất/được 142/145 ⇒ thêm W4A8 FP8 không đổi độ đúng đo được (khoảng tin cậy chứa 0), nhưng làm lật nhiều câu hơn (348 so với 265 câu so với full; 2.8× so với 2.1× nhiễu). Số thô: `results/judge/greedy_drop_2026-11-01_tq3a8.txt`, `noise_calib_2026-11-01_tq3a8.txt`, `pair_tq3a8_vs_tq3_2026-11-01.txt`.

## 2c. Kế hoạch #2 + #4 (người dùng 2026-11-01 ~12:50: "đo thêm cấu hình 2 và 4, đo liên tiếp, kéo về chấm")

- Job `g24` = `G_PARTS=24 scripts/jobs/run_greedy.sh`: `tqk3v4` (#2, `--kv-dtype turboquant_k3v4_nc`, tag
  `full_sep-sA-kvturboquant_k3v4_nc`) rồi `tq3_a8fp8` (#4, `--kv-dtype turboquant_3bit_nc --marlin-input fp8`, tag
  `full_sep-sA-kvturboquant_3bit_nc-a8fp8`), bộ 5 000 câu, batch 1.
- Máy: 139089 (Hong Kong), như full b1 và nhiễu ⇒ so thẳng với full b1, không đo lại mốc (cặp nhiễu khác lần thuê và
  cùng lần thuê cùng mức, §2b).
- Ước tính (từ số đo hôm nay): tải model ≤ 60 phút + 2 × ~50 phút ≈ 2.5–3 h ≈ $0.45–0.55 ở $0.177/h.
- Tự hủy không cần Claude: `finish_and_destroy` (không `--rc0`), `fallback_destroy` 20 phút, hạn chót 4.5 h (kéo + hủy),
  hủy cứng 5.5 h, `credit_guard`.
- Chấm: kéo về sau mỗi bước, `bench/quality/judge_batch_build.py` chỉ câu trả lời chưa có điểm, ≤ 30 lô / ≤ 4 agent (memory).
- Tính: `bench/quality/noise_calib.py` cho #2, #3, #4, #6 (xấu nhất = cận trên − m_full, lật / nhiễu) + so ghép cặp trực tiếp
  #4 với #3 (kiểm giả định đơn điệu của dãy).

## 2d. #7 = #6 + CacheBlend r 0.8 trên cbe (2026-11-01 ~21:33, giám khảo lượt đầu) — NGHI LỖI

Job gcb (instance 58622084, máy 139089), step `cb0.8` xong ~21:27 (5 000 câu: 20 smoke + 4 980; ≈ 1.88 s/câu). Chấm 2 855
câu trả lời chưa có điểm, 12 lô `g7_00..11` (khớp k, thứ tự, v ∈ {0,1}). Số thô: `results/judge/noise_calib_2026-11-01_cb08.txt`,
`greedy_drop_2026-11-01_cb08.txt`, `pair_cb08_vs_6_2026-11-01.txt`.

- Độ đúng 0.4566 → **0.2998**, tụt **34.34 %** [32.19, 36.45], xấu nhất 35.97 %, mất/được 1 062/278, lật 1 340 = 10.7× nhiễu,
  F1 0.4523 → 0.3159 (tụt 30.16 %). Theo bộ: MuSiQue 0.4084 → 0.2313, 2Wiki 0.5017 → 0.3639.
- **So ghép cặp với #6 (tác dụng riêng của CacheBlend r 0.8):** 0.4150 → 0.2998, tụt 27.76 % [25.37, 30.11], mất/được 909/333.
- **Dấu hiệu lỗi (memory baseline-sanity):** trên cùng 2 177 câu đã có của r 0.16 (job g1, 2026-10-31), F1: full 0.4037,
  #6 0.3714, **r 0.16 0.2287, r 0.8 0.2637**. Tính lại 80 % token mà gần như kém bằng tính lại 16 %, trong khi CacheBlend
  (Yao et al., EuroSys 2025, §7) báo ~15 % tính lại đã gần như không mất, và chính ta đo CacheBlend r 0.8 **không TQ** trên
  350 câu tụt ~2.4 % (`682f7f0:reports/quality_accept.md` §0/§3). Câu trả lời vẫn mạch lạc (không rác; rỗng 82 so với 127 của #6)
  nhưng sai kiểu lẫn ngữ cảnh. Dùng lại KV có thật: lmc_hit_tokens trung vị 2 853 / 2 925 token prompt.
- *Giả thuyết* (chưa kiểm): đường cbe + TurboQuant (`src/cbe/tq.py`, viết 2026-10-31, chỉ kiểm bằng unit test so byte, chưa
  kiểm chất lượng) làm hỏng KV dùng lại, vd. K bị lượng tử hai lần sau khi dời RoPE (§1), hoặc sai ở nghịch đảo Hadamard /
  layer BF16 trộn TQ. Cách kiểm rẻ nhất: cbe + TQ ở **r = 1.0** (tính lại toàn bộ ⇒ phải ≈ #6) và cbe r 0.8 **BF16 KV**
  (không TQ), mỗi cái ~200 câu, cùng máy.

**Kết quả kiểm (job gcz, 2026-11-01 21:37–21:51, cùng instance; người dùng ~21:35 chọn dừng gcb để kiểm):** 200 câu
MuSiQue đầu (`--limit 200`), F1 (chưa chấm giám khảo), so trên cùng 200 câu. Số thô:
`results/judge/sanity_cbe_tq_2026-11-01.txt`.

| Cấu hình | F1 | Trùng nguyên văn với #6 |
|---|---|---|
| full | 0.4088 | 125/200 |
| #6 TQ 3-bit + W4A8 FP8 + top-k 6 | 0.3703 | 200/200 |
| #7 cbe r 0.8 + TQ | 0.2776 | 57/200 |
| #9 cbe r 0.16 + TQ (g1 cũ) | 0.2415 | 29/200 |
| **cbe r 1.0 + TQ** (tính lại mọi hàng sau check layer) | **0.3255** | 59/200 |
| **cbe r 0.8, KV BF16** (bỏ TQ, giữ W4A8 FP8 + top-k 6) | **0.3770** | 98/200 |

**Kết luận:** CacheBlend r 0.8 trên KV BF16 không tụt (F1 ≈ #6); có TurboQuant thì kể cả r = 1.0 (không còn hàng
nào dùng lại sau check layer) vẫn lệch xa #6 ⇒ **lỗi ở đường cbe + TurboQuant** (`src/cbe/tq.py` / chỗ cbe đọc-ghi layer TQ),
không phải tổn hao của CacheBlend. Số #7 (§2d trên) và 2 177 câu #9 của g1 **không dùng được** để đánh giá CacheBlend.
gcb dừng ở #8 r 0.5 = 232 câu (ledger giữ, cũng thuộc đường lỗi). Chưa xác định chỗ sai cụ thể; *giả thuyết*: ở r = 1.0
lệch vẫn lớn ⇒ nghi đường ghi KV mới tính vào layer TQ hoặc đọc layer TQ (dequant / nghịch đảo Hadamard / trộn layer
BF16–TQ) hơn là K lượng tử hai lần khi dời RoPE (chỉ chạm hàng dùng lại). Bước tiếp: người dùng quyết.

**Tìm nguyên nhân (2026-11-01 ~22:00, đọc mã nguồn vLLM v0.31.0 tại `third_party/vllm`, commit db9527a):**
- Đường ghi TQ của cbe (`src/cbe/tq.py` `TQLayer.write`) dùng cùng hằng số với backend (Hadamard Sylvester, centroids,
  midpoints: `turboquant_attn.py:105-120, 455-467`; `_store_kv` :677-721) ⇒ không thấy sai.
- Layer BF16 ở biên trong chế độ TQ có trang đệm (`platforms/interface.py:707-819`), nhưng cbe ghi bằng
  `reshape_and_cache_flash` (lấy stride từ tensor) ⇒ không thấy sai.
- **Khác biệt cách so sánh (giả thuyết chính, có căn cứ mã nguồn):** backend TQ chỉ dùng K/V **thô** khi prefill lượt đầu
  (`max_query_len == max_seq_len`, flash attention: `turboquant_attn.py:736-748`); phần tiếp nối (continuation) đọc
  lại cache **đã lượng tử** (`:827-835`, ngưỡng `_CONTINUATION_DECODE_THRESHOLD = 128` :84). `bench/quality/quality.py` chạy
  `LLM` với max_num_batched_tokens mặc định 8192/16384 (`engine/arg_utils.py:2861-2917`, LLM_CLASS) ⇒ prompt ~2 950
  token prefill **một lượt** ⇒ ở #1–#6, câu hỏi attend KV ngữ cảnh chính xác, TQ chỉ tác động lúc decode. Với cbe,
  ngữ cảnh [0, L) được nạp vào cache TQ, câu hỏi là continuation ⇒ attend KV 3-bit, kể cả r = 1.0. Đây có thể là toàn
  bộ phần chênh r 1.0 + TQ (0.326) so với #6 (0.370), không phải lỗi code cbe.
- **Hệ quả rộng hơn (cần người dùng xem):** cấu hình phục vụ đã tune ở vòng 0 dùng max_num_batched_tokens 2048,
  long_prefill_token_threshold 1536 (`reports/tune_full.md`) ⇒ khi phục vụ thật, prompt ~2 950 token bị chia khúc,
  khúc sau (gồm câu hỏi) attend KV đã lượng tử ⇒ chất lượng #1–#6 đo bằng prefill một lượt có thể **lạc quan** so với
  lúc phục vụ. Cách kiểm: đo #6 (và #1) với prefill chia khúc như cấu hình phục vụ, 200 câu.

## 3. Quyết định sau bước super

Người dùng 2026-11-01 ~01:50: 9.11 % là quá lớn ⇒ bỏ CacheBlend, hủy g1 (`docs/decisions.md`). Bước tiếp theo:
chờ người dùng (thay thế kỹ thuật gây tổn thất lớn nhất trong quant KV / top-k / W4A8).

**#1 TQ 4-bit (2026-11-01 ~16:40, giám khảo lượt đầu; phiên serving-rag-73):** 322 câu trả lời chưa có điểm, lô `g1_00` (khớp k + thứ tự). Độ đúng 0.4566 → 0.4602 (tụt −0.79 % [−1.79, 0.21]): cận trên 0.21 % < m_full 0.48 % ⇒ thiệt hại xấu nhất âm (−0.27 %), tức không phân biệt được với full về độ đúng. Nhưng lật 188 câu = 1.5× nhiễu (+63 câu trừ nhiễu): TQ 4-bit vẫn đổi đáp án nhiều hơn full chạy lại, theo cả hai chiều (85 mất / 103 được). Theo bộ: MuSiQue 0.4084 → 0.4092, 2Wiki 0.5017 → 0.5079. Số thô: `results/judge/noise_calib_2026-11-01_tq4.txt`, `greedy_drop_2026-11-01_tq4.txt`.

**#5 TQ 3-bit + W4A8 FP8 + top-k 7 (2026-11-01 ~17:25, giám khảo lượt đầu):** 640 câu trả lời chưa có điểm, lô `g5_00..02` (khớp). Độ đúng 0.4566 → 0.4266, tụt 6.57 % [5.15, 7.96], xấu nhất 7.48 %, mất/được 279/129, lật 408 = 3.3× nhiễu (+283 trừ nhiễu = 5.65 %), F1 tụt 3.88 %. Theo bộ: MuSiQue 0.4084 → 0.3678, 2Wiki 0.5017 → 0.4816. Dãy #4 → #5 → #6 (top-k 8 → 7 → 6): tụt 3.33 → 6.57 → 9.11 %, đơn điệu. Số thô: `results/judge/noise_calib_2026-11-01_topk7.txt`, `greedy_drop_2026-11-01_topk7.txt`.

**#1.1 TQ 4-bit + W4A8 FP8 (2026-11-01 ~18:15, giám khảo lượt đầu):** 316 câu trả lời chưa có điểm, lô `g11_00` (khớp). Độ đúng 0.4566 → 0.4600, tụt −0.74 % [−1.92, 0.41], xấu nhất −0.08 % (cận trên dưới m_full), mất/được 123/140, lật 263 = 2.1× nhiễu (+138 trừ nhiễu = 2.75 %), F1 tụt −1.12 %. Theo bộ: MuSiQue 0.4084 → 0.4100, 2Wiki 0.5017 → 0.5068. **So ghép cặp với #1 (tác dụng riêng của W4A8 FP8):** 0.4602 → 0.4600, tụt +0.04 % [−1.15, 1.23], mất/được 140/139 ⇒ không đổi độ đúng đo được, nhưng lật tăng 188 → 263 (giống #3 → #4: W4A8 FP8 đổi thêm đáp án theo cả hai chiều). Số thô: `results/judge/noise_calib_2026-11-01_tq4a8.txt`, `greedy_drop_2026-11-01_tq4a8.txt`, `pair_tq4a8_vs_tq4_2026-11-01.txt`.

**#1.2 TQ 4-bit + W4A8 FP8 + top-k 7 (2026-11-01 ~19:05, giám khảo lượt đầu; job gx, xong 18:50):** 517 câu trả lời chưa có điểm, 2 lô `g12_00`, `g12_01` (khớp k, thứ tự, v ∈ {0,1}). Độ đúng 0.4566 → 0.4412, tụt **3.37 %** [1.98, 4.75], xấu nhất **4.26 %**, mất/được 231/154, lật 385 = 3.1× nhiễu (+260 trừ nhiễu = 5.19 %), F1 0.4523 → 0.4358 (tụt 3.64 %). Theo bộ: MuSiQue 0.4084 → 0.3906, 2Wiki 0.5017 → 0.4886. **So ghép cặp với #1.1 (tác dụng riêng của top-k 7):** 0.4600 → 0.4412, tụt 4.09 % [2.68, 5.46], mất/được 245/151 ⇒ top-k 7 gây tụt thật (cận dưới > 0), khác W4A8 FP8. Số thô: `results/judge/noise_calib_2026-11-01_tq4a8k7.txt`, `greedy_drop_2026-11-01_tq4a8k7.txt`, `pair_tq4a8k7_vs_tq4a8_2026-11-01.txt`.
