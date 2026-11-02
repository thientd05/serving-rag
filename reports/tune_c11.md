# Vòng 2: tune cấu hình 1.1 (TQ 4-bit + W4A8 FP8) trên RAGPulse (nhật ký kết quả, cập nhật ngay khi có số)

Quyết định: người dùng 2026-11-01 ~22:15 chọn 1.1 vào vòng 2, tune tối đa; ~22:30 giữ điểm xuất phát = cấu hình cuối
của full vòng 0 (`docs/decisions.md`). Quy trình như vòng 0 (`reports/tune_full.md`): trace RAGPulse, SLO mức TTFT 10 s,
lưới 0.125 × 2^(j/8) req/s, thách đấu + luật hòa, rồi combo + refine. Code: `scripts/jobs/run_tune_c11.sh`, `bench/serving/tune.py`
(`--sys '["--kv-dtype", "turboquant_4bit_nc", "--marlin-input", "fp8"]'`, `--skip attention_backend`,
`--block-sizes 64,128`), `bench/serving/serve2a.py`.

- **Máy:** vast instance 58622084, máy 139089 (Hong Kong), L4, on-demand $0.177/h; cùng máy vật lý với vòng 0
  (instance 58495942, 58530306). Job `t11`, bắt đầu 2026-11-01 ~22:21.
- **Exp:** `tune_c11` (`results/tune_c11/`); mốc kiểm lại: `tune_full3_recheck2`.
- **Miền quét:** như vòng 0, trừ `attention_backend` (KV TurboQuant chỉ chạy trên backend TURBOQUANT:
  `vllm/v1/attention/backends/registry.py`, `platforms/cuda.py:165` v0.31.0) và `block_size` thử 64, 128 (TQ hỗ trợ
  16/32/64/128, `turboquant_attn.py:164-165`; mặc định đã là 32 do vLLM nâng, `platforms/interface.py:707-819`).

## 1. Kiểm lại mốc full cuối vòng 0 trên lần thuê này (j = 13, 0.386 req/s)

| Lần đo | Kết quả ở j = 13 | Ngắt ở n | TTFT q99 lúc ngắt | Preempt |
|---|---|---|---|---|
| Vòng 0, instance 58530306 (2026-10-31, `results/tune_full3/refine_final.json`) | TRƯỢT | 58 | 17.8 s | — |
| Lần này, instance 58622084 (2026-11-01 ~22:32, `results/tune_full3_recheck2/final_j13.json`) | TRƯỢT | **53** | 14.5 s | 8 |

- Kết luận trên lưới **không đổi** (trượt ở 0.386 req/s, cùng bậc với vòng 0) ⇒ so điểm gãy của 1.1 với full vòng 0 vẫn
  hợp lệ ở mức bậc lưới.
- **[Đính chính 2026-11-02 13:45]** Nhận định bên dưới ("nhiễu ≤ 5 request") bị số đo bác bỏ: r3n lặp cùng cấu hình, cùng máy, cùng job ở bậc trượt cho 38 / 38 / 126 (`reports/round3.md` §8e); luật mới ở `docs/decisions.md`.
- Chỉ số mịn của luật hòa (số request trụ được) lệch **5** (58 → 53) giữa hai lần thuê cùng máy, cùng cấu hình. Lần kiểm
  trước (cấu hình khởi điểm, 2026-10-31) lặp lại đúng 45 = 45. ⇒ chênh lệch vài request trong luật hòa có thể nằm trong
  nhiễu giữa các lần thuê; các quyết định hòa với cách biệt ≤ 5 request (vd. vòng 0: 1536 so với 1024, 58 so với 57) nên
  được coi là ngang nhau. So sánh trong vòng 2 vẫn công bằng vì mọi ứng viên 1.1 chạy trên cùng lần thuê này.

## 2. Tìm điểm gãy của cấu hình xuất phát (xong 2026-11-02 ~00:50)

Cấu hình xuất phát = full cuối vòng 0 + TQ 4-bit + W4A8 FP8. Kiểm 16 câu MuSiQue: F1 0.380 (full vòng 0: 0.367–0.374).

| Tốc độ (j) | Kết quả | Ngắt ở n | Lý do | Log scheduler |
|---|---|---|---|---|
| 0.5 (16) | **TRƯỢT** | 32 | TTFT q99 25.0 s (4 request > 10 s); hạn decode đạt (fluidity q01 0.98) | KV max 40.4 %, 0 preempt, running max 16 (= max_num_seqs), waiting max 26, prefill 7.7 % số bước |
| 0.25 (8) | **TRƯỢT** | 54 | **hạn decode**: 4 request có < 90 % token đúng hạn 150 ms (fluidity q01 0.21); TTFT q99 8.2 s đạt | KV max 47.9 %, 0 preempt, running max 16, waiting max 11 |
| 0.125 (0) | **ĐẠT** | 300 | TTFT q99 2.83 s, hạn decode đạt hết (fluidity q01 1.0) | (log sched: chưa kéo) |
| 0.177 (4) | **ĐẠT** | 300 | TTFT q99 3.03 s, hạn decode đạt hết (fluidity q01 1.0) | |
| 0.210 (6) | **ĐẠT** | 300 | TTFT q99 4.02 s, fluidity q01 0.99 | |
| 0.229 (7) | **ĐẠT** | 300 | TTFT q99 3.97 s, fluidity q01 0.98 | |

- **So với full cùng máy (vòng 0: đạt 0.354, trượt 0.386): 1.1 trượt cả ở 0.25 req/s.** Nút nghẽn không còn là dung
  lượng KV (≤ 48 %, 0 preempt) mà là tốc độ bước decode (trượt hạn 150 ms/token khi ~16 request cùng decode).
- *Giả thuyết* (chưa kiểm): kernel decode TurboQuant (giải nén KV 4-bit mỗi bước, `triton_turboquant_decode`) và/hoặc
  Marlin W4A8 FP8 ở decode chậm hơn đường BF16. Cách kiểm: thời gian bước decode theo số request từ log scheduler
  (`bench/profiling/sched_breakdown.py`) so với full (`results/sched_breakdown_2026-10-31.txt`: ≈ 13 ms + 3.2–3.4 ms/request).
- Lượt tìm tiếp tục xuống dưới (j < 8), rồi lượt quét thách đấu như quy trình.

**Kiểm giả thuyết (2026-11-01 ~22:45):** thời gian bước chỉ-decode theo số request decode (`bench/profiling/sched_breakdown.py`,
*ước tính* = khoảng cách giữa hai lần schedule(); cùng máy, cùng lần thuê). Số thô:
`results/sched_breakdown_c11_start_p8_2026-11-01.txt`, `..._p16_...`, `results/sched_breakdown_full_recheck2_p13_2026-11-01.txt`.

| Số request decode | 1 | 8 | 12 | 14 | 16 |
|---|---|---|---|---|---|
| full cuối vòng 0 (recheck2, j = 13) | 13 ms | 47 ms | 52 ms | 55 ms | — |
| 1.1 xuất phát (j = 8) | 17 ms | 62 ms | 109 ms | 119 ms | 145 ms |

- Độ dốc (tính từ bảng): full ≈ (55 − 13)/13 ≈ 3.2 ms/request; 1.1 ≈ (119 − 17)/13 ≈ 7.8 ms/request (≈ 2.4×). Ở 16
  request bước decode của 1.1 ≈ 130–145 ms, sát hạn 150 ms ⇒ khớp với việc trượt hạn decode ở 0.25 req/s.
- Bước có prefill: trung vị 316 ms (1.1) so với 284 ms (full), cùng ~1 350–1 400 token prefill/bước.
- Chưa tách được phần nào do TurboQuant (đọc + giải nén KV mỗi request mỗi bước), phần nào do W4A8 FP8: cần thời gian bước
  của #1 (TQ 4-bit một mình) hoặc profile kernel (`nsys -t cuda`). Đây là đầu vào cho vòng 3.
- Đọc mã nguồn (chưa đo): kernel decode TQ `_tq_decode_stage1` chạy lưới (B, Hq, NUM_KV_SPLITS), BLOCK_KV = 4
  (`vllm/v1/attention/ops/triton_turboquant_decode.py:552-553` v0.31.0) ⇒ mỗi KV head bị 8 Q head (32/4, `docs/config.md`)
  giải nén riêng. *Giả thuyết* nguyên nhân chính của độ dốc 7.8 ms/request. Người dùng 2026-11-02 ~00:50: để sang vòng 3,
  vòng 2 chỉ tune cờ.

**Điểm gãy xuất phát của 1.1: đạt 0.229 req/s (j = 7), trượt 0.25 (j = 8)**; full cuối vòng 0 cùng máy: đạt 0.354 (j = 12),
trượt 0.386 ⇒ 1.1 thấp hơn **5 bậc lưới** (0.229 / 0.354 ≈ −35 %). Nguồn: `results/tune_c11/cfg/06372c0c005a-full.json`.

## 3. Lượt quét 1 (thách đấu ở j = 8, 0.25 req/s; mốc: trượt sau 54 request)

| Cờ | Giá trị | Kết quả ở j = 8 | Ghi chú |
|---|---|---|---|
| (xuất phát) | 2048 / 16 / APC / gmu 0.98 / lptt 1536 | TRƯỢT, n = 54 | trượt hạn decode (fluidity q01 0.21), TTFT q99 8.25 s |
| max_num_batched_tokens | 512 | TRƯỢT, n = 42 | TTFT q99 15.0 s; 4 trượt decode (q01 0.69); 0 preempt; lo=None hi=8 |
| max_num_batched_tokens | 768 | TRƯỢT, n = 49 | TTFT q99 7.7 s; 4 trượt decode (q01 0.73); 0 preempt; lo=None hi=8 |
| max_num_batched_tokens | 1024 | TRƯỢT, n = 52 | TTFT q99 9.5 s; 4 trượt decode (q01 0.25); 0 preempt; lo=None hi=8 |
| max_num_batched_tokens | 1536 | TRƯỢT, n = 52 | TTFT q99 8.3 s; 4 trượt decode (q01 0.32); 0 preempt; lo=None hi=8 |
| max_num_batched_tokens | 4096 | TRƯỢT, n = 54 | TTFT q99 9.6 s; 4 trượt decode (q01 0.21); 0 preempt; lo=None hi=8 |
| max_num_seqs | 8 | TRƯỢT, n = 25 | TTFT q99 26.8 s; 0 trượt decode (q01 1.00); 0 preempt; lo=None hi=8 |
| max_num_seqs | 32 | TRƯỢT, n = 41 | TTFT q99 3.2 s; 4 trượt decode (q01 0.68); 0 preempt; lo=None hi=8 |
| max_num_seqs | 64 | TRƯỢT, n = 41 | TTFT q99 3.0 s; 4 trượt decode (q01 0.69); 0 preempt; lo=None hi=8 |
| max_num_seqs | 128 | TRƯỢT, n = 40 | TTFT q99 3.0 s; 4 trượt decode (q01 0.69); 0 preempt; lo=None hi=8 |
| max_num_seqs | 256 | TRƯỢT, n = 39 | TTFT q99 3.2 s; 4 trượt decode (q01 0.68); 0 preempt; lo=None hi=8 |
| max_num_active_seqs | 8 | TRƯỢT, n = 25 | TTFT q99 26.4 s; 0 trượt decode (q01 1.00); 0 preempt; lo=None hi=8 |
| long_prefill_token_threshold | tắt (mặc định) | TRƯỢT, n = 54 | TTFT q99 9.7 s; 4 trượt decode (q01 0.15); 0 preempt; hòa 54 = 54 ⇒ giữ 1536 |
| long_prefill_token_threshold | 128 | TRƯỢT, n = 5 | TTFT q99 11.9 s; 4 trượt decode (q01 0.00); 0 preempt; lo=None hi=8 |
| long_prefill_token_threshold | 256 | TRƯỢT, n = 41 | TTFT q99 20.8 s; 3 trượt decode (q01 0.78); 0 preempt; lo=None hi=8 |
| long_prefill_token_threshold | 512 | TRƯỢT, n = 44 | TTFT q99 12.6 s; 4 trượt decode (q01 0.72); 0 preempt; lo=None hi=8 |
| long_prefill_token_threshold | 1024 | TRƯỢT, n = 50 | TTFT q99 5.9 s; 4 trượt decode (q01 0.35); 0 preempt; lo=None hi=8 |
| long_prefill_token_threshold_adaptive | True | TRƯỢT, n = 54 | TTFT q99 9.8 s; 4 trượt decode (q01 0.26); hòa 54 = 54 ⇒ giữ mặc định |
| enable_prefix_caching | off | TRƯỢT, n = 42 | TTFT q99 12.2 s; 4 trượt decode (q01 0.73); 0 preempt |
| moe_backend | triton | TRƯỢT, n = 6 | TTFT q99 3.5 s; 4 trượt decode (q01 0.00): decode rất chậm, như vòng 0 |
| moe_backend | marlin | TRƯỢT, n = 54 | TTFT q99 9.6 s; 4 trượt decode (q01 0.28); hòa 54 = 54 ⇒ giữ mặc định |
| moe_backend | humming | **LỖI khởi động** | `NVRTC_ERROR_BUILTIN_OPERATION_FAILURE` trong `humming.jit.compiler.NVRTCCompiler` (`logs/tune/t11_tune.log:2847`), cùng lỗi như vòng 0; tính là thua |
| performance_mode | interactivity | TRƯỢT, n = 54 | TTFT q99 8.0 s; 4 trượt decode (q01 0.24); hòa 54 = 54 ⇒ giữ mặc định |
| block_size | 64 | TRƯỢT, n = 54 | TTFT q99 10.5 s; 4 trượt decode (q01 0.19); hòa 54 = 54 ⇒ giữ mặc định (32) |
| block_size | 128 | TRƯỢT, n = 54 | TTFT q99 10.1 s; 4 trượt decode (q01 0.24); hòa 54 = 54 ⇒ giữ mặc định |
| VLLM_MARLIN_USE_ATOMIC_ADD | 1 | TRƯỢT, n = 54 | TTFT q99 10.8 s; 4 trượt decode (q01 0.22); hòa 54 = 54 ⇒ giữ mặc định |

**Lượt quét 1 xong (2026-11-02 02:58, `results/tune_c11/tune_final.json`): hội tụ ngay, không giá trị nào đạt ở
0.25 req/s và không giá trị nào trụ quá 54 request** ⇒ cấu hình xuất phát giữ nguyên (2048 / 16 / APC / gmu 0.98 /
lptt 1536), điểm gãy vẫn đạt 0.229, trượt 0.25. Combo (`--combo auto`): không có giá trị "hòa nhưng tốt hơn" nào để gộp
(`logs/tune/t11_combo.log`: `ties to fold in: {}`). Đang refine (mnbt 1792 trước).
- Hai kiểu trượt đối nhau: cho nhiều request chạy cùng lúc (max_num_seqs ≥ 32, lptt 1024) thì TTFT tốt (3–6 s) nhưng
  trượt hạn decode; cho ít (max_num_seqs 8, max_num_active_seqs 8) thì decode đạt hết nhưng xếp hàng, TTFT > 26 s. Mọi
  cờ lập lịch chỉ dịch giữa hai kiểu này ⇒ nút thắt là thời gian bước decode (đầu vào vòng 3), không phải cờ lập lịch.
- Ghi chú cho vòng 3: `performance_mode interactivity` đổi `cudagraph_capture_sizes` từ [1, 2, 4, 8, 16, 24, 32] (mặc
  định) thành dày đặc 1–32 (log engine trong `logs/tune/t11_tune.log`), và chỉ hòa (54) ⇒ đệm batch tới kích thước graph
  kế tiếp *không* phải phần đáng kể của bước decode.
## 4. Refine các cờ liên tục (`--refine`, bắt đầu 2026-11-02 ~02:58; mốc: trượt ở j = 8 sau 54 request)

| Cờ | Giá trị | Kết quả ở j = 8 | Luật hòa |
|---|---|---|---|
| max_num_batched_tokens | 1792 | TRƯỢT, n = 54, TTFT q99 10.3 s | 54 = 54: không giữ |
| max_num_batched_tokens | 3072 | TRƯỢT, n = 54, TTFT q99 9.5 s | 54 = 54: không giữ |
| max_num_seqs | 12 | TRƯỢT, n = 35, TTFT q99 12.6 s; decode đạt hết (q01 0.99) | 35 < 54: không giữ |
| max_num_seqs | 24 | TRƯỢT, n = 41, TTFT q99 3.0 s; 4 trượt decode (q01 0.69) | 41 < 54: không giữ |
| long_prefill_token_threshold | 1280 | TRƯỢT, n = 54, TTFT q99 9.7 s | 54 = 54: không giữ |

Nguồn: `logs/tune/t11_refine.log`, `results/tune_c11/refine_final.json`. Job t11 ALL DONE 2026-11-02 03:28 (rc 0).

## 5. Kết luận vòng 2 (2026-11-02 03:35)

- **Cấu hình cuối của 1.1 = cấu hình xuất phát**: `max_num_batched_tokens` 2048, `max_num_seqs` 16, prefix caching bật,
  `gpu_memory_utilization` 0.98, `long_prefill_token_threshold` 1536, + KV `turboquant_4bit_nc` + W4A8 FP8 (Marlin
  input fp8); các cờ khác mặc định vLLM 0.31 (`results/tune_c11/refine_final.json`). 35 giá trị cờ thử (lượt quét 1 +
  refine), không giá trị nào đạt ở 0.25 req/s hay trụ quá 54 request.
- **Điểm gãy: đạt 0.229 req/s (j = 7), trượt 0.25 (j = 8).** Full cuối vòng 0 cùng máy 139089: đạt 0.354, trượt 0.386
  (kiểm lại trên lần thuê này: vẫn trượt ở 0.386, §1). ⇒ **1.1 đã tune thấp hơn full 5 bậc lưới (0.229 / 0.354 ≈ −35 %)**.
  Theo lưới ~9 %/bậc, đây là khác biệt rõ, vượt xa nhiễu lệch giữa hai lần thuê (§1: ≤ 5 request trong luật hòa, cùng
  bậc).
- Nguyên nhân (đo, §2): bước decode của 1.1 tăng ≈ 7.8 ms/request so với 3.2 của full (2.4×); ở 16 request ≈ 145 ms, sát
  hạn 150 ms. Mọi cờ lập lịch chỉ đổi giữa trượt hạn decode (nhiều request cùng chạy) và trượt TTFT (xếp hàng) ⇒ cờ không
  gỡ được; tách phần do TurboQuant và phần do W4A8 FP8 là việc của vòng 3 (`reports/round3.md`, job r3 chạy từ 03:30).

