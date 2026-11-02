# Ngưỡng chất lượng chấp nhận được: quy tắc đã chốt, nguồn, kết quả

Chốt 2026-10-23 (người dùng). Số thô: `results/judge/accept_table_2026-10-23.txt` (ngưỡng cũ 4.2 %),
`results/judge/accept_table_2026-10-23b.txt` (**ngưỡng hiện hành 3.53 %**, §3d) (`python3 bench/quality/accept_table.py`).

## 1. Quy tắc

- **Đạt ⇔ cận trên 95 % (một phía) của mức tụt ≤ 1 % + nhiễu.**
- **Mức tụt** = (đúng_full − đúng_hệ) / đúng_full.
  - Chấm bằng giám khảo AI (Claude subagent, mù tên hệ, rubric `results/judge/RUBRIC.md` v2).
  - Gộp MuSiQue 150 + 2Wiki 200 (`*_paper6`) = 350 câu, ghép cặp theo câu.
  - So với full của **cùng thí nghiệm**.
- **Cận trên 95 %:** bootstrap ghép cặp (Efron 1979), bốc lại 350 cặp có hoàn lại, 5000 lần. Lấy giá trị thứ 4751
  trong 5000 giá trị đã xếp, rồi lấy trung vị qua seed 0–4.
- **Nhiễu = N1** = cận trên 95 % của phép so full với full: cùng cấu hình `full_sep-sA`, chạy trên máy 94602 ngày
  2026-10-23 (`results/quality_kvq`) và chạy trên máy khác ngày 2026-10-16 (`results/quality`).
  - Lật 3/3, mức tụt +0.0 %, **N1 = 3.2 %** (các seed 3.2–3.3 %).
  - ⇒ Ngưỡng hiệu dụng = 4.2 %. **Hết hiệu lực 2026-10-23 23:40:** thay bằng 1 % + m_full = **3.53 %** (§1b, §3d).
- **Lý do cộng nhiễu** (người dùng): bản thân full cũng dao động khi chạy lại. Với 350 câu, một hệ lật khoảng 10 câu
  thì đã có cận trên ~3.5 % dù không tụt thật.
- **Đối chứng thêm:** N2 = full bỏ separator so với full_sep (thay đổi vô hại), lật 5/6, cận trên 3.5 %. Không dùng.

## 1b. Đo lại nhiễu (quy tắc chốt trước khi đo, người dùng 2026-10-23)

- **Cách hiểu quy tắc** (người dùng): biên sai số mẫu ở vế trái (cận trên của phương pháp) được triệt tiêu bằng biên sai
  số mẫu của chính full ở vế phải. Viết lại: tụt đo được ≤ 1 % + (m_full − m_pp). Phương pháp dao động mạnh hơn full thì
  bị chặt hơn; phương pháp dao động như full thì so thẳng mức tụt với 1 %.
- **N1 cũ chỉ dựa trên một cặp lần chạy** (6 câu lật), nên bản thân nó cũng dao động. Đo lại như sau:
  - **m_full** = trung bình của cận trên 95 % (trung vị qua seed 0–4) qua **mọi cặp** lần chạy full_sep-sA đủ 350 câu
    **trên cùng một máy** (151023, `results/quality_noise`): batch 1, 4, 8 và thứ tự xáo trộn, tức dao động mà full gặp
    khi phục vụ thật.
  - Sửa ngày 2026-10-23, trước khi các lần chạy mới có kết quả: người dùng yêu cầu **bỏ các cặp khác máy**. Lý do:
    cần đo sai số thật trên cùng máy. Bản quy tắc đầu (tính cả các cặp khác máy) là đề xuất của tôi và đã bị bỏ.
  - Hệ quả: TQ K3V4, TQ 3-bit, top-k 6/7 và W4A8 INT8 (đo trên Texas, so với full trên Czechia) là phép so khác máy.
    Muốn xét công bằng dưới ngưỡng mới thì phải đo lại chúng cùng máy với full.
- **Đổi máy đo nhiễu (2026-10-23 ~23:05, người dùng, TRƯỚC khi có bất kỳ số nhiễu nào):** 151023 không thuê được (bid bị
  chiếm 3 lần, rồi cả 2 GPU bị thuê on-demand; 94602 offline) ⇒ đo cả 5 lần trên **Czechia 109442** on-demand (instance
  57393279). Phần còn lại của quy tắc giữ nguyên. Áp m_full này cho mọi nhóm dựa trên *giả thuyết*: nhiễu nội bộ một máy
  (kernel không bất biến theo batch/thứ tự, https://docs.vllm.ai/en/latest/usage/reproducibility.html) tương tự nhau giữa
  các máy L4 cùng bộ phần mềm (vLLM 0.31.0, torch 2.13.0; driver khác: 94602 595.84, 109442 615.71.09). Chặt nhất cho nhóm
  r1b (cùng máy 109442). Chưa kiểm được giả thuyết giữa các host.
  - Kiểm phụ (KHÔNG tính vào m_full): n_b1 (109442) so với full của `quality_r1b` (109442, batch 1, cùng phiên bản) từng
    câu. Trùng khít ⇒ tất định ở batch cố định trên cùng host, nhiễu chỉ do batch/thứ tự; có câu khác ⇒ có dao động
    lặp lại ngay cả khi không đổi gì (m_full đã bao gồm). Chỉ kiểm cùng host, không kiểm giữa các host.
  - **Kết quả kiểm phụ (2026-10-23 23:20):** đầu ra khác nhau ở **34/350 câu** (316 trùng khít) giữa n_b1
    (`results/quality_noise`, instance 57393279) và full của `quality_r1b` (instance 57375733), cùng máy 109442, batch 1,
    cùng lệnh và phiên bản ⇒ full KHÔNG tất định giữa các lần chạy ngay cả ở batch cố định. Nguyên nhân: *giả thuyết*
    (kernel cộng nguyên tử, vd. Marlin MoE `use_atomic_add`), chưa kiểm. Số câu lật đúng/sai: chờ giám khảo.
- Đường cong decode (`bench/profiling/decode_curve.py`) tạm bỏ (người dùng 2026-10-23): chỉ cần nếu sau ngưỡng mới còn nhiều ứng viên.
- **Ngưỡng mới = 1 % + m_full**, áp lại cho mọi phương pháp. Quy tắc chốt trước khi có số; dù m_full tăng hay giảm cũng
  áp đúng như vậy.

## 2. Nguồn tham khảo cho mức 1 % (gợi ý; quyết định là của người dùng)

| Nguồn | Mức tụt chấp nhận | Vị trí |
|---|---|---|
| MLPerf Inference (MLCommons), chính thức | ≤ 1 % ("99% of FP16/FP32"); bản độ chính xác cao ≤ 0.1 % | `inference_rules.adoc:266-271` (repo `mlcommons/inference_policies`, master, đọc 2026-10-23) |
| Kurtic et al., "Give Me BF16 or Give Me Death"?, ACL 2025 (arXiv 2411.02355) | ~1 % ("recover approximately 99%", §4.1); W4A16 99.36 % | §4.1 |
| Model card W4A16 đang dùng (RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16) | hồi phục 97.73–102.54 % | bảng đánh giá trên HF |
| ProphetKV (arXiv 2602.02579, preprint) | ≤ 4 % ("retains 96%-101% of full-prefill accuracy") | abstract |
| CacheBlend §7.2 | ≤ 0.02 F1 tuyệt đối ≈ 5–6 % tương đối trên F1 của ta | §7.2 |
| Miller, "Adding Error Bars to Evals" (arXiv 2411.00640) | cách phân tích ghép cặp, CI, power | toàn bài |

## 3. Kết quả (ngưỡng cũ 4.2 %; kết luận hiện hành ở §3d)

| Cấu hình | Tụt | Mất/được | Cận trên 95 % | Đạt |
|---|---|---|---|---|
| KV TurboQuant 4-bit (`turboquant_4bit_nc`) | −0.8 % | 2/3 | +2.2 % | ✅ |
| KV TurboQuant K8V4 (`turboquant_k8v4`) | −0.8 % | 4/5 | +3.2 % | ✅ |
| CacheBlend r = 0.8 | −1.6 % | 12/14 | +5.0 % | ❌ |
| KV FP8 (per-tensor, scale 1.0) | +0.8 % | 6/5 | +5.1 % | ❌ |
| KV INT8 per-token-head | +4.1 % | 6/1 | +7.6 % | ❌ |
| KV FP8 / INT4 per-token-head | +5.7 % / +2.4 % | 7/0 / 16/13 | +9.4 % | ❌ |
| CacheBlend r = 0 / 0.16 / 0.3 / 0.5 | +25.2 / +13.8 / +16.3 / +8.9 % | | +34.2 / +22.2 / +24.2 / +17.0 % | ❌ |
| (cần sửa cbe) HKVD exact / ProphetKV / mask exact, r = 0.5 | +3.3 … +5.7 % | | +9.7 … +12.5 % | ❌ |
| Đợt A: W4A8 FP8 / TurboQuant K3V4 / TurboQuant 3-bit | | | +2.5 / +3.6 / +3.9 % | ✅ (§3b) |
| Đợt A: top-k 6 / top-k 7 / W4A8 INT8 | | | +6.6 / +10.0 / lỗi chạy | ❌ (§3b) |

**Nguồn gốc số liệu:**
- CacheBlend (đường cbe: HKVD, mask dưới-phải): nguyên mẫu LMCache, 2026-10-16/17, so với `full_sep-sA` cùng đợt.
  cbe tương đương nguyên mẫu về chất lượng (C2, `reports/cbe_mapping.md`).
- KV quantization: full recompute, vLLM 0.31.0 `kv_cache_dtype`, máy 94602, 2026-10-23 (`scripts/jobs/run_kvq.sh`).

| KV | Backend | Pool KV | TTFT p50 (batch 1) |
|---|---|---|---|
| BF16 | FLASH_ATTN | 38 480 | 0.51 s |
| FP8 | FLASHINFER | 75 264 | 0.50 s |
| TurboQuant K8V4 | TURBOQUANT | 88 576 | 0.52 s |
| TurboQuant 4-bit | TURBOQUANT | 117 664 | 0.53 s |
| INT8/FP8/INT4 per-token-head | TRITON_ATTN | 74 624 / 74 624 / 144 480 | 0.84–1.00 s |

## 3b. Đợt A của vòng 1 (2026-10-23, `scripts/jobs/run_r1a.sh`, `results/quality_r1a`)

Mốc: full_sep-sA chạy lại trong cùng job. Full và W4A8 FP8 đo trên L4 Czechia 100181; năm cấu hình còn lại đo trên L4
Texas 154371 (vòng 1 chỉ phụ thuộc model, người dùng 2026-10-23). Giám khảo: 452 cặp mới, `results/judge/out/new_7_0*.jsonl`.

| Cấu hình | Δ F1 | Tụt | Mất/được | Cận trên 95 % | Đạt (≤ 4.2 %) | Ghi chú |
|---|---|---|---|---|---|---|
| W4A8 FP8 (`VLLM_MARLIN_INPUT_DTYPE=fp8`) | −0.003 | −1.7 % | 4/6 | +2.5 % | ✅ | TTFT 0.458 s so với 0.522 s của full cùng máy (−12 %) |
| KV TurboQuant K3V4 | +0.000 | −0.8 % | 5/6 | +3.6 % | ✅ | pool KV 129 088 token (3.4×) |
| KV TurboQuant 3-bit | −0.002 | +0.0 % | 4/4 | +3.9 % | ✅ | pool KV 143 008 token (3.7×) |
| MoE top-k 6 | −0.011 | +0.8 % | 10/9 | +6.6 % | ❌ | |
| MoE top-k 7 | −0.024 | +5.8 % | 8/1 | +10.0 % | ❌ | |
| W4A8 INT8 (`VLLM_MARLIN_INPUT_DTYPE=int8`) | −0.364 | +100 % | 121/0 | +100 % | ❌ **lỗi chạy** | Đầu ra là ký tự rác ở mọi câu, 0/350 câu trùng full: lỗi của đường kernel INT8 với model này, chưa rõ nguyên nhân. Không phải số đo tổn hao chất lượng. |

- **Chẩn đoán W4A8 INT8** (2026-10-23; dừng khi chưa có kết luận cuối cùng):
  - Đã loại trừ: cách vLLM làm tròn scale của expert (`marlin_utils.py:544-548`). Mô phỏng trên scale thật của layer 0
    trong checkpoint cho sai số tương đối trung vị 0.08 %, không scale nào về 0.
  - Đã loại trừ ở cỡ nhỏ: INT8 per-token tự nó không gây rác. Giả lập trên Qwen3-0.6B (`src/ref/diag_act8.py`,
    `results/diag_act8`): INT8 trùng bản gốc 6/12 câu, FP8 9/12, KL ~1e-4, đầu ra mạch lạc. Outlier activation có thật:
    max/trung vị theo token lên tới 68 000; INT8 làm tròn ~10 % giá trị về 0.
  - Trên 30B (`scripts/jobs/run_int8diag.sh`, `results/quality_int8diag`): bật INT8 **chỉ cho MoE** hoặc **chỉ cho attention**
    (`bench/quality/quality.py --marlin-scope`) đều ra rác, 0/20 câu trùng full. Như vậy lỗi không riêng một đường kernel.
  - **Kết luận (2026-10-23, `scripts/jobs/run_r1b.sh` phần chẩn đoán): lỗi nằm ở kernel Marlin W4A8-INT8 của vLLM 0.31.0 với
    checkpoint này trên sm_89 (H3); không phải do số học INT8 hay outlier (H2 bị bác bỏ).**
    - Trên chính 30B, eager, 20 câu, giả lập INT8 per-token ở đầu vào các lớp nhưng vẫn dùng kernel BF16
      (`bench/quality/quality.py --fake-act8`, hook qua `LLM.apply_model`), `results/quality_int8diag`:
      - INT8 ở attention: 17/20 câu trùng full eager, F1 bằng full.
      - INT8 ở đầu vào MoE (phía w13): 14/20 câu trùng, đầu ra mạch lạc.
      - Đối chứng FP8 ở attention: 18/20 câu trùng.
    - Cùng phạm vi đó, kernel Marlin INT8 thật cho 0/20 câu trùng và đầu ra rác.
    - Giả lập trên Qwen3-8B BF16 (`results/diag_act8_8b`): INT8 trùng 6/10, FP8 9/10, đầu ra mạch lạc, dù outlier rất mạnh
      (max/trung vị theo token tới ~980 000; INT8 làm tròn 17.5 % giá trị về 0).
    - Giới hạn: giả lập phía MoE mới phủ đầu vào w13, chưa phủ đầu vào w2.
    - Phép thử trên model nhỏ (lần 2) không làm được: các checkpoint RedHatAI Qwen3-0.6B/8B W4A16 không dùng kiểu trọng
      số `uint4b8`, nên Marlin không nhận W4A8 (`kernels/linear/mixed_precision/marlin.py:78-81`).
- vLLM ghi mức tăng perplexity của TurboQuant K3V4 và 3-bit là +10.63 % và +20.59 %
  (`turboquant/config.py:74-75`), nhưng trên bộ QA của ta cả hai vẫn đạt ngưỡng.
- Top-k 7 tụt nhiều hơn top-k 6. Hai khoảng tin cậy chồng nhau nên đây là dao động mẫu, không kết luận được gì.

## 3c. Đợt B: tổ hợp W4A8 FP8 × TurboQuant (2026-10-23, `scripts/jobs/run_r1b.sh`, `results/quality_r1b`)

Máy Czechia 109442, mốc full_sep-sA chạy lại trong cùng job (TTFT p50 0.534 s). Giám khảo: 46 cặp mới
(`results/judge/out/new_12_0.jsonl`).

| Tổ hợp | Δ F1 | Tụt | Mất/được | Cận trên 95 % | Đạt (≤ 4.2 %) | TTFT p50 | Pool KV |
|---|---|---|---|---|---|---|---|
| W4A8 FP8 + TurboQuant 4-bit | +0.004 | −0.8 % | 3/4 | +2.6 % | ✅ | 0.466 s (−13 %) | 119 552 (3.1×) |
| W4A8 FP8 + TurboQuant K8V4 | +0.002 | +0.0 % | 4/4 | +3.7 % | ✅ | 0.461 s (−14 %) | 90 144 (2.3×) |
| W4A8 FP8 + TurboQuant 3-bit | +0.008 | +0.0 % | 7/7 | +5.0 % | ❌ | 0.468 s | 145 344 (3.8×) |
| W4A8 FP8 + TurboQuant K3V4 | +0.002 | +1.6 % | 7/5 | +6.2 % | ❌ | 0.467 s | 131 200 (3.4×) |

Hai bản 3-bit qua vòng khi đứng riêng (3.6 % và 3.9 %), nhưng ghép với W4A8 thì số câu lật tăng (12–14 câu) và cận trên
vượt ngưỡng. Đây đúng là trường hợp tổn hao cộng dồn mà quy tắc "tổ hợp phải qua lại vòng 1" nhắm tới.

## 3d. Ngưỡng mới sau khi đo lại nhiễu (2026-10-23 23:40, quy tắc §1b)

Job `screen` trên Czechia 109442 (instance 57393279, on-demand), `results/quality_noise`, 5 lần full_sep-sA 350 câu:
batch 1, 4, 8, batch 4 xáo seed 1, batch 8 xáo seed 2. Giám khảo: 6 câu trả lời mới (`results/judge/out/new_13_0.jsonl`),
mọi câu trả lời khác trùng nguyên văn câu đã chấm trước. Số đúng theo giám khảo: 122, 122, 122, 122, 124 / 350.

| Cặp (cùng máy 109442) | Mất/được | Cận trên 95 % |
|---|---|---|
| b1 vs b4 / b8 / b4-xáo1 / b8-xáo2 | 3/3, 3/3, 3/3, 3/5 | 3.33, 3.28, 3.31, 2.27 % |
| b4 vs b8 / b4-xáo1 / b8-xáo2 | 2/2, 2/2, 2/4 | 2.59, 2.61, 1.61 % |
| b8 vs b4-xáo1 / b8-xáo2 | 3/3, 3/5 | 3.28, 2.17 % |
| b4-xáo1 vs b8-xáo2 | 1/3 | 0.85 % |

**m_full = 2.53 %** (trung bình 10 cặp) ⇒ **ngưỡng = 1 % + m_full = 3.53 %** (thay 4.2 %).

Kiểm phụ (không tính vào m_full): n_b1 vs full của `quality_r1b` (cùng máy, batch 1, khác lần thuê): 34/350 đầu ra khác
chữ, lật đúng/sai 3/3, cận trên 3.28 %.

| Ứng viên (vòng 1 đã đạt ở 4.2 %) | Cận trên 95 % | Máy so với full | Theo ngưỡng 3.53 % |
|---|---|---|---|
| KV TurboQuant 4-bit | 2.2 % | cùng máy (94602) | ✅ đạt |
| W4A8 FP8 | 2.5 % | cùng máy (Czechia 100181) | ✅ đạt |
| W4A8 FP8 + TurboQuant 4-bit | 2.6 % | cùng máy (109442) | ✅ đạt |
| KV TurboQuant K8V4 | 3.2 % | cùng máy (94602) | ✅ đạt |
| KV TurboQuant K3V4 | 3.6 % | **khác máy** (Texas vs Czechia 100181) | ❌ vượt 0.07 điểm; theo §1b phải đo lại cùng máy trước khi loại |
| W4A8 FP8 + TurboQuant K8V4 | 3.7 % | cùng máy (109442) | ❌ trượt (vượt 0.17 điểm) |
| KV TurboQuant 3-bit | 3.9 % | **khác máy** (Texas vs Czechia 100181) | ❌ vượt 0.37 điểm; theo §1b phải đo lại cùng máy trước khi loại |

Các phương pháp đã trượt ở 4.2 % vẫn trượt. Đường cong decode (quan hệ trội) chưa đo: người dùng tạm bỏ.

**Đo lại K3V4 / 3-bit cùng máy (người dùng duyệt 2026-10-23 ~23:55; quy tắc ghi TRƯỚC khi đo):** job `r1c`
(`scripts/jobs/run_r1c.sh`, `results/quality_r1c`): full_sep-sA rồi TurboQuant K3V4, 3-bit, cùng job, cùng máy. Kết luận của
hai cấu hình lấy theo cận trên của phép so trong r1c với ngưỡng 3.53 %; số r1a (khác máy) chỉ giữ để tham khảo.
- **Đưa về hệ quy chiếu 109442 (người dùng hỏi 2026-10-24 ~00:05; ghi TRƯỚC khi có số r1c):** mức tụt là tương đối so
  với full CÙNG máy nên lệch mức của máy đã bị trừ; ngưỡng 3.53 % là một ngưỡng chung. Giả định còn lại: nhiễu ở 108582 =
  nhiễu ở 109442. Hai phép kiểm (không tốn GPU), chỉ để xác nhận:
  1. full r1c (108582) vs 6 lần full trên 109442 (5 lần quality_noise + full quality_r1b): số câu đúng, lật, cận trên; nằm
     trong dải các cặp cùng máy (0.85–3.33 %) ⇒ hai máy cùng hệ quy chiếu.
  2. TQ K3V4 / 3-bit (108582) vs từng lần full 109442: trung bình cận trên = số "nhìn từ 109442", ghi cạnh số chính thức.
  Kết luận chính thức vẫn là phép so cùng máy (108582). Nếu 1–2 cho cùng kết luận đạt/trượt ⇒ báo cáo một ngưỡng, ghi cả
  hai số; nếu khác ⇒ báo cả hai, người dùng quyết.

**Kết quả r1c (2026-10-24 00:30; Czechia 108582, instance 57398119; `results/judge/accept_table_2026-10-24.txt`,
`results/judge/xref_check_2026-10-24.txt`).** Giám khảo 31 câu trả lời mới (`out/new_14_0`, `out/new_15_0`); 2 ca ranh giới
trọng tài chấm lại = 0 (`out/zz_adj_r1c.jsonl`: "São Miguel, Azores" cho Assomada, theo tiền lệ São Tomé = 0; "National
cycling route" cho gold "...route network").

| | Số đúng | Mất/được vs full 108582 | Cận trên (chính thức) | Nhìn từ 109442 (TB 6 lần full) | Kết luận |
|---|---|---|---|---|---|
| full 108582 | 123/350 | | | | |
| TurboQuant K3V4 | 118 | 7/2 | **8.11 %** | 7.73 % (7.09–9.38) | ❌ loại |
| TurboQuant 3-bit | 118 | 7/2 | **8.15 %** | 7.80 % (7.09–9.40) | ❌ loại |

- Kiểm 1: full 108582 vs 6 lần full 109442: lật 1–2 / 1–3, cận trên 1.57–3.20 % (TB 2.17 %), nằm trong dải các cặp cùng
  máy (0.85–3.33 %) ⇒ hai máy cùng hệ quy chiếu; một ngưỡng 3.53 % cho cả hai.
- Kiểm 2 cùng kết luận với phép so chính thức (trượt cả hai cách) ⇒ báo cáo dùng một ngưỡng.
- Hai cấu hình khớp số (7/2) chỉ là trùng hợp: câu bị lật khác nhau, pool KV khác (129 088 / 143 008), đầu ra trùng
  259/350. Độ nhạy: dùng điểm lượt đầu (không trọng tài) thì cận trên 7.44 % / 7.09 %, vẫn trượt.
- Lưu ý: ở r1a (khác máy) hai cấu hình này chỉ 3.6 % / 3.9 % (đúng 122 / 121 câu); ở r1c đúng 118 / 118. Một lần đo
  350 câu của cùng cấu hình dao động tới ~4 câu đúng giữa hai lần chạy. Kết luận theo quy tắc đã chốt là r1c.
- Mâu thuẫn tiền lệ cũ (chưa sửa): "National cycle network." = 1 (`new_2_1`) nhưng "National Cycle Network" = 0
  (`zz_adj2`), cùng câu hỏi. Không ảnh hưởng ứng viên còn lại; cần thống nhất nếu chấm lại.
  - **Cập nhật 2026-10-30:** chấm lại mù §3e không gỡ được mâu thuẫn: "National cycle network." (`d6930ced72ef`) và
    "national cycle network" (`158f3d06a2e2`) = 1 [1,1,1], còn "National Cycle Network" (`b275bbff47d5`) = 0 [0,0,0].
    Câu "không ảnh hưởng ứng viên còn lại" ở trên là SAI: câu hỏi `musique_paper6-11` có full trả lời "National cycling
    route network", còn TQ 4-bit, TQ K8V4 (`quality_kvq`) và W4A8 FP8 riêng (`quality_r1a`) trả lời "National Cycle
    Network" (điểm 0) ⇒ tính là một câu mất của cả ba. Chưa tính lại độ nhạy.

- **Lỗi quy trình chấm của tôi ở r1c (người dùng chất vấn 2026-10-24):** (1) tôi nêu nhận định "Azores sai chỗ" và ghi
  sẵn cách đọc chặt trong prompt trọng tài (dẫn dắt); (2) tôi tự chọn 1/4 ca ranh giới của `new_15` để phân xử, thay vì
  đưa toàn bộ như quy trình cũ; (3) prompt chấm `new_15` có thêm một câu diễn giải điều khoản 1 mà các lô trước không có.
  Cả ba nhắm vào ứng viên đang đo lại và đều bất lợi cho nó. Kiểm: (a) dùng điểm lượt đầu (mọi ca ranh giới nghiêng về
  ứng viên) ⇒ cận trên 7.44 % / 7.09 %, vẫn trượt; (b) chấm lại `new_15` bằng prompt chuẩn
  (`results/judge/new_15_recheck_standard_prompt.jsonl`) ⇒ 18/19 giống, câu khác duy nhất ("National cycling route") ra 0
  như trọng tài. ⇒ Kết luận loại không phụ thuộc các lỗi này. Quy tắc từ nay: chỉ dùng prompt chuẩn; mọi ca ranh giới đưa
  phân xử đồng đều, prompt trọng tài không nêu cách đọc nào là đúng.

**Ứng viên còn lại sau vòng 1 (ngưỡng 3.53 %): TurboQuant 4-bit, TurboQuant K8V4, W4A8 FP8, W4A8 FP8 + TurboQuant 4-bit.** *(Lỗi thời: xem §3e rồi §3g.)*

## 3g. Luật nhất quán của giám khảo (người dùng duyệt 2026-10-30; chốt TRƯỚC khi dò và chấm)

Lý do: sau §3e vẫn còn nhóm câu trả lời chỉ khác hoa/thường hoặc dấu câu mà khác điểm ("National Cycle Network" = 0,
"national cycle network" = 1, cùng câu hỏi). §3e chấm từng biến thể riêng nên không gỡ được.

- **Luật:** hai câu trả lời cho cùng một câu hỏi mà giống nhau sau chuẩn hóa thì phải cùng điểm. Chuẩn hóa =
  `bench/metrics.py` `normalize_answer` (CacheBlend utils.py:26-40, kiểu SQuAD: chữ thường, bỏ dấu câu ASCII, bỏ mạo từ
  a/an/the, gộp khoảng trắng), áp lên dòng đầu của câu trả lời; đúng định nghĩa nhóm đã dùng ở §3e.
- **Phạm vi:** mọi câu trả lời đã chấm có văn bản trong `results/judge/batches/` và có điểm hiệu lực (`analyze.judge_verdicts`,
  sau mọi lần ghi đè). Nhóm theo (câu hỏi, câu trả lời đã chuẩn hóa). **Nhóm mâu thuẫn** = nhóm có ≥ 2 điểm hiệu lực
  khác nhau. Nhóm đã nhất quán: không đụng tới. Quét máy móc bằng script, không lọc theo cấu hình.
- **Chấm lại:** mỗi nhóm mâu thuẫn thành **một mục**; câu trả lời đưa giám khảo = dạng đã chuẩn hóa (đúng thứ mà luật coi
  là tương đương; không chọn biến thể nào). Mục chỉ gồm id băm của nhóm, câu hỏi, đáp án chuẩn, câu trả lời; xáo thứ tự
  (seed 20261030). **Ba hội đồng độc lập** (mỗi hội đồng một subagent), prompt chuẩn y hệt §3e (nguyên văn lấy từ log
  phiên 2026-10-24, chỉ đổi đường dẫn file), điểm nhóm = **đa số 2/3**. Tôi không chấm, không phân xử, không sửa điểm.
- **Áp dụng:** điểm nhóm thay điểm của mọi biến thể trong nhóm, ở mọi cấu hình và ở full
  (`results/judge/out/zzzz_consistency.jsonl`, đọc sau `zzz_rejudge_majority.jsonl`). File cũ giữ nguyên.
- **Sau đó:** chạy lại `bench/quality/accept_table.py` (m_full và ngưỡng 1 % + m_full tính lại), báo mọi thay đổi đạt/trượt ở mọi
  cấu hình theo cả hai chiều, kể cả bất lợi cho ứng viên hiện tại; báo số nhóm, đồng thuận ba hội đồng, số câu đổi điểm.
- **Hạn chế đã biết (ghi trước):** bỏ mạo từ có thể làm mất nghĩa ở vài tên riêng ("The Who"); dạng chữ thường có thể
  khiến giám khảo đọc khác dạng viết hoa. Áp dụng đồng đều cho mọi nhóm, nên không thiên về cấu hình nào.

**Kết quả (2026-10-30; `bench/quality/rejudge_build.py cbuild/cmajority`, `results/judge/consistency/`, bảng
`results/judge/accept_table_2026-10-30_consistency.txt`, `results/judge/xref_check_2026-10-30_consistency.txt`).**
- Dò 4 453 nhóm (câu hỏi, câu trả lời chuẩn hóa): **1 nhóm mâu thuẫn**, gồm 3 câu trả lời cho `musique_paper6-11`
  ("National Cycle Network" = 0; "national cycle network", "National cycle network." = 1). Mục đưa chấm:
  "national cycle network". Ba hội đồng: **1 / 1 / 1** (đồng thuận). Đổi điểm 1 câu trả lời ("National Cycle Network" 0 → 1).
- Câu trả lời này do **nhiều cấu hình** sinh ra (full trả lời đúng nguyên văn đáp án) ⇒ mỗi cấu hình đó bớt 1 câu mất.
  Full của các lần đo nhiễu không trả lời như vậy ⇒ **m_full giữ 2.132 %, ngưỡng giữ 3.132 %.**
- Mỗi câu lật ≈ 0.8–1 điểm cận trên (350 câu), nên một câu đổi được kết luận ở các cấu hình sát ngưỡng:

| Cấu hình | Cận trên 2026-10-24 → 2026-10-30 | Theo ngưỡng 3.13 % |
|---|---|---|
| KV TurboQuant 4-bit | 2.2 → **0.8 %** | ✅ đạt (như trước) |
| KV TurboQuant K8V4 | 2.5 → **1.6 %** | ✅ đạt (như trước) |
| W4A8 FP8 + TurboQuant 4-bit | 2.1 → **2.1 %** (không đổi) | ✅ đạt (như trước) |
| **W4A8 FP8** | 3.20 → **2.3 %** | ✅ **trượt → đạt** |
| **CacheBlend r = 0.8** | 3.3 → **2.4 %** | ✅ **trượt → đạt** |
| KV TurboQuant K3V4 (r1a, khác máy) | 3.6 → 2.5 % | (đạt, nhưng kết luận theo r1c ở §3d) |
| KV TurboQuant K3V4 (cùng máy, r1c) | 8.0 → **7.0 %** | ❌ trượt (như trước); xref từ 109442 TB 6.47 % |
| KV TurboQuant 3-bit (cùng máy, r1c) | 8.1 → 8.1 % | ❌ |
| KV FP8 | 3.4 → 3.4 % | ❌ (như trước) |
| W4A8 FP8 + TQ K8V4 | 3.7 → 3.7 % | ❌ |
| W4A8 FP8 + TQ 3-bit | 4.9 → 3.9 % | ❌ |
| MoE top-k 6 / 7 | 5.8 / 9.8 → 4.9 / 8.8 % | ❌ |
| KV INT8 / INT4 per-token-head | 6.6 / 9.4 → 5.5 / 8.5 % | ❌ |
| CacheBlend r = 0 / 0.16 / 0.3 / 0.5; mask exact, HKVD, ProphetKV r = 0.5 | giảm 0.8–1 điểm mỗi dòng | ❌ |

- **Ứng viên sau vòng 1 (hiện hành, 2026-10-30): TurboQuant 4-bit, TurboQuant K8V4, W4A8 FP8 + TurboQuant 4-bit,
  W4A8 FP8, CacheBlend r = 0.8.** Hai ứng viên mới là hệ quả trực tiếp của luật đã chốt trước; số trong §3e là trước luật.
- Lưu ý độ bền: W4A8 FP8 và CacheBlend r = 0.8 đổi kết luận nhờ đúng **một** câu hỏi; cả hai vẫn sát ngưỡng (cách
  0.7–0.8 điểm ≈ một câu lật).

## 3h. Phân loại theo khoảng tin cậy (2026-10-30, phân tích, chưa đổi quy tắc)

Khung kiểm định không thua kém (CONSORT mở rộng cho non-inferiority, Piaggio et al., JAMA 2012;308(24):2594–2604;
số hình cụ thể chưa kiểm, sửa 2026-10-30): so **cả khoảng tin cậy 95 %** của mức tụt với biên M = 1 % + m_full = 3.13 %. Đạt: cận trên ≤ M (chính là quy
tắc §1b). **Trượt chắc chắn:** cận dưới > M. **Chưa kết luận:** khoảng tin cậy chứa M. Cận dưới/trên một phía 95 % =
phân vị 5 / 95 của cùng bootstrap như `accept_table` (5 000 lần, trung vị 5 seed). Số:
`results/judge/ni_classes_2026-10-30.txt`. Bỏ W4A8 INT8 (lỗi chạy); TQ K3V4 / 3-bit dùng số đo lại cùng máy (§3d).

- **Đạt (5):** TQ 4-bit, TQ K8V4, W4A8 FP8 + TQ 4-bit, W4A8 FP8, CacheBlend r = 0.8.
- **Trượt chắc chắn (3):** CacheBlend r = 0, 0.16, 0.3 (cận dưới 14.5 / 4.0 / 5.4 % > 3.13 %).
- **Chưa kết luận (15):** CacheBlend r = 0.5; mask exact, HKVD, ProphetKV r = 0.5; KV FP8; KV INT8 / FP8 / INT4
  per-token-head; MoE top-k 6, 7; W4A8 FP8 + TQ K8V4 / K3V4 / 3-bit; TQ K3V4, TQ 3-bit (cùng máy).
- Hệ quả: với 350 câu, chữ "trượt" ở §3e/§3g của 15 cấu hình này nghĩa là "chưa chứng minh được đạt", không phải
  "chứng minh được là tụt quá 1 %".

## 3i. Vòng 1.5 (người dùng duyệt 2026-10-30; chốt TRƯỚC khi đo, chưa có số nào trên bộ này)

**Mục đích:** 350 câu không đủ độ phân giải cho mục tiêu 1 % (nửa khoảng tin cậy 2.7–3.8 %, §3h). Đo lại trên bộ lớn
mọi cấu hình đạt hoặc chưa kết luận ở §3h; **bộ mới quyết định**, bộ 350 câu chỉ để tham khảo.

- **Dữ liệu** (`bench/quality/data_r15.py`, `data/quality/{musique,wikimqa}_r15.jsonl`): toàn bộ 2 417 câu MuSiQue answerable
  v1.0 dev + 2 583 câu 2WikiMQA validation (`random.Random(20261030)`), = 5 000. Ngữ cảnh: đoạn văn của chính câu hỏi,
  cắt 512 token; > 6 khúc thì lấy 6 khúc gần nhất (L2, all-mpnet-base-v2) như `qa_paper6`; < 6 khúc thì bù bằng các khúc
  đủ 512 token gần nhất của câu khác cho đủ 6 (prompt trung bình 2 934 / 2 893 token, thấp nhất ~2 650; bộ 350
  câu ~3.1K). Bản dựng đầu bù bằng mọi khúc, cho prompt 2Wiki chỉ 1.6K token, đã sửa trước khi đo.
  Kiểm 2026-10-30: mọi đoạn văn chứa bằng chứng (MuSiQue `is_supporting`, 2Wiki `supporting_facts`) nằm trong
  prompt ở 95.4 % câu MuSiQue (thiếu ở câu có > 6 khúc, chọn 6 khúc giống nhất) và 99.1 % câu 2Wiki. Lý do không dựng lại như CacheBlend: ngữ cảnh của
  họ là cửa sổ ~400 từ viết thường phủ nhiều đoạn liên tiếp, chọn bằng bộ truy hồi không công bố. Lý do không truy hồi
  trên toàn kho như tải thông lượng: 19.5 % câu MuSiQue không lấy được khúc nào của chính nó.
- **Cấu hình** (`scripts/jobs/run_r15.sh`, một máy, một job, theo thứ tự): full ×3 (batch 1; batch 4 xáo seed 1; batch 8 xáo
  seed 2); 4 cấu hình đạt không cần LMCache (TQ 4-bit, TQ K8V4, W4A8 FP8, W4A8 FP8 + TQ 4-bit); 11 cấu hình chưa kết
  luận không cần LMCache (KV FP8, TQ K3V4, TQ 3-bit, W4A8 FP8 + TQ K8V4 / K3V4 / 3-bit, top-k 6, 7, KV INT8 / FP8 / INT4
  per-token-head) = **phần A**. **Phần B** (cần người dùng duyệt riêng vì chi phí): CacheBlend r = 0.8, r = 0.5, mask
  exact r = 0.5, HKVD r = 0.5, ProphetKV r = 0.5, cờ như lần đo 350 câu, trừ kho CPU của LMCache 8 GB thay vì 20 GB
  (vừa máy RAM 21–25 GB; mỗi câu lưu ~0.3 GB rồi dùng ngay nên kho 8 GB không đẩy ra, không đổi kết quả). Cấu hình không đo được (lỗi, hết credit) thì
  không đủ điều kiện vào vòng 2 và được báo rõ. **Bổ sung 2026-10-31 (người dùng: không loại gì trước, trừ W4A8 INT8):**
  phần B thêm CacheBlend r = 0 (`--system reuse`), r = 0.16, r = 0.3 (trượt chắc ở 350 câu, §3e), đặt cuối ⇒ phần B có 8 cấu
  hình; vẫn trước khi đo trên bộ này.
- **Chấm:** mọi câu trả lời khác nhau được chấm một lượt (prompt chuẩn, rubric v2, mù, xáo lô); mọi câu trả lời quyết
  định mất/được ở bất kỳ phép so nào (cấu hình với full batch 1, các cặp full) được chấm lại mù bởi 3 hội đồng, lấy đa
  số (§3e); sau đó áp luật nhất quán (§3g).
- **Thống kê** (`bench/quality/r15_table.py`, test `tests/bench/test_r15_table.py`): bootstrap ghép cặp theo câu, 5 000 lần, seed 0–4,
  trung vị. m_full = trung bình cận trên 95 % qua 3 cặp full. M = 1 % + m_full. Đạt: cận trên ≤ M; trượt chắc: cận
  dưới > M; còn lại chưa kết luận.
- **Chọn vào vòng 2** (`docs/decisions.md`; người dùng 2026-10-30, thay luật k = 3 cùng ngày, vẫn trước khi đo):
  **chỉ top-1** = cấu hình có cận trên nhỏ nhất (hòa: mức tụt nhỏ hơn), dù đạt hay không; không đạt thì gắn nhãn "dưới
  ngưỡng mong muốn". Tập con chứa cái tốt nhất (với mọi cấu hình j khác, cận trên một phía của (acc_i − acc_j) ở mức
  1 − 0.05/(m − 1), Bonferroni, ≥ 0; Gupta, Technometrics 7:225–245, 1965; Hsu, Ann. Statist. 12(3):1136–1144, 1984)
  chỉ in ra để báo cáo top-1 có tách bạch thống kê hay không. Full luôn vào vòng 2 và được tune y hệt top-1.
  Luật cũ (k = 3): mục "Hết hiệu lực" của `docs/decisions.md`.
- **Báo cáo:** mọi cấu hình với mức tụt, cận dưới/trên, mất/được, loại; F1 kèm theo (memory eval-correctness-flips).

## 3f. Cách trình bày trong report.html (người dùng 2026-10-24)

Ngưỡng 1 %, so với **thiệt hại xấu nhất = cận trên 95 % − m_full (2.13 %)**. Tương đương với "cận trên ≤ 3.13 %"; mọi kết
luận ở §3e giữ nguyên. Ví dụ: TurboQuant K8V4 2.48 − 2.13 = 0.35 % ✅; W4A8 FP8 3.20 − 2.13 = 1.07 % ❌.

## 3e. Chấm lại mù các câu trả lời quyết định mất/được (người dùng duyệt 2026-10-24; quy trình chốt TRƯỚC khi chấm)

- **Phạm vi:** mọi câu trả lời mà ở đó full và phương pháp (hoặc hai lần full của phép đo nhiễu) trả lời khác nhau, qua
  36 phép so của `bench/quality/accept_table.py` (26 phương pháp + 10 cặp nhiễu): 1 588 câu trả lời duy nhất, cộng mọi câu trả lời
  thuộc 2 nhóm chấm không nhất quán ("national cycle network", "socialist party"). Câu trả lời giống nhau ở hai phía
  không ảnh hưởng mất/được nên không chấm lại.
- **Mù:** mỗi mục chỉ gồm id băm, câu hỏi, đáp án chuẩn, câu trả lời; xáo thứ tự (seed cố định) rồi chia lô ~115 mục, nên
  một lô trộn mọi cấu hình. Prompt = prompt chuẩn (chỉ rubric `RUBRIC.md` v2, không thêm diễn giải).
- **Ba hội đồng độc lập** chấm toàn bộ (mỗi hội đồng một lượt subagent riêng cho mỗi lô); điểm mới = **đa số 2/3**.
  Tôi không chấm, không phân xử, không sửa điểm nào.
- **Áp dụng:** điểm đa số thay điểm cũ cho các câu trả lời này ở **mọi** cấu hình và ở full (file
  `results/judge/out/zzz_rejudge_majority.jsonl`, đọc sau cùng). Điểm cũ giữ nguyên trong các file cũ để đối chiếu.
- **Sau đó:** chạy lại `accept_table` (m_full và ngưỡng 1 % + m_full tính lại theo điểm mới), báo mọi thay đổi đạt/trượt
  ở mọi cấu hình, cả thay đổi bất lợi cho ứng viên đang dẫn; báo tỉ lệ đồng thuận giữa ba hội đồng và giữa điểm mới với
  điểm cũ.

**Kết quả (2026-10-24 ~01:30; `bench/quality/rejudge_build.py`, `results/judge/rejudge/`, bảng
`results/judge/accept_table_2026-10-24_rejudge.txt`, `results/judge/xref_check_2026-10-24_rejudge.txt`).**
- 1 590 câu trả lời, 14 lô × 3 hội đồng (42 subagent, prompt chuẩn). Cả ba đồng thuận 1 589 / 1 590 (99.9 %). Đa số khác
  điểm cũ ở **5 câu (0.3 %)**: "Cape Verde Islands" ×2 (0 → 1, rubric v2 điều 1), "Ur" cho "Akkadian empire" (0 → 1),
  "Socialist Party" ×2 cho "Socialist Party of America" (1 → 0, rubric v2 điều 6). Ba hội đồng cùng một mô hình ⇒ đồng
  thuận = nhất quán, chưa phải độ đúng so với người.
- 5 câu này là câu trả lời phổ biến (xuất hiện trong nhiều lần full) nên đổi nhiều phép so. **m_full = 2.132 %** (10 cặp:
  0–3.88 %) ⇒ **ngưỡng = 3.132 %** (trước: 2.53 % / 3.53 %).

| Cấu hình | Cận trên trước → sau | Theo ngưỡng mới |
|---|---|---|
| W4A8 FP8 + TurboQuant 4-bit | 2.6 → **2.1 %** | ✅ đạt |
| KV TurboQuant 4-bit | 2.2 → **2.2 %** | ✅ đạt |
| KV TurboQuant K8V4 | 3.2 → **2.5 %** | ✅ đạt |
| **W4A8 FP8** | 2.5 → **3.20 %** (seed 3.10–3.28) | ❌ **trượt 0.07 điểm** (đạt → trượt) |
| CacheBlend r = 0.8 | 5.0 → 3.3 % | ❌ |
| KV FP8 | 5.1 → 3.4 % | ❌ |
| W4A8 FP8 + TQ K8V4 | 3.7 → 3.7 % | ❌ |
| TQ K3V4 / 3-bit (cùng máy, r1c) | 8.1 / 8.2 → 8.0 / 8.1 % | ❌ |
| Các phương pháp còn lại | | ❌ như trước |

- Kiểm hệ quy chiếu (r1c): full 108582 vs 6 full 109442 cận trên 0.85–3.17 %, trong dải cùng máy (0–3.88 %) ⇒ vẫn một ngưỡng.
- **Ứng viên sau vòng 1 theo §3e (lỗi thời từ 2026-10-30, xem §3g): TurboQuant 4-bit, TurboQuant K8V4, W4A8 FP8 + TurboQuant 4-bit.** W4A8 FP8 đứng
  riêng trượt sát trong khi tổ hợp chứa nó đạt: chênh lệch nằm trong độ phân giải của 350 câu (mỗi câu lật ≈ 0.6–1 điểm).
- Số trong §3–§3d là trước khi chấm lại; kết luận hiện hành là bảng này.

## 4. Giới hạn đã biết

- N1 cũ đo từ **một** cặp khác máy, khác ngày; đã thay bằng m_full (10 cặp cùng máy, §3d). m_full áp cho các nhóm đo trên
  máy khác (94602, 100181) dựa trên giả thuyết nhiễu nội bộ máy tương tự nhau (§1b).
- Với 350 câu, quy tắc này phạt các hệ làm đổi đáp án nhiều câu (CI rộng), kể cả khi mức tụt trung bình gần 0
  (vd. FP8 có tụt +0.8 % nhưng cận trên 5.1 %, CacheBlend r = 0.8 có tụt −1.6 % nhưng cận trên 5.0 %).
  Muốn phân biệt các ca sát ngưỡng cần thêm câu hỏi (ước tính ~1 500–4 000 câu).
- Bộ chất lượng (top-6, chunk tính riêng) khác tải đo thông lượng (MuSiQue top-12 extended).
- Thông lượng của các cấu hình đạt **chưa đo**. Pool KV lớn hơn chỉ giúp khi số request đồng thời bị giới hạn bởi
  bộ nhớ (giả thuyết).
