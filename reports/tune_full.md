# Vòng 2: tune full BF16 trên RAGPulse (nhật ký kết quả, cập nhật ngay khi có số)

Quy trình và quyết định: `docs/decisions.md` (SLO mức TTFT 10 s, workload RAGPulse chữ tiếng Anh ghép, mẫu phân tầng
≥ 600 s/probe, luật thách đấu + dò tăng dần, nhiễu là tính chất bài toán). Code: `bench/serving/tune.py`, `bench/serving/serve2a.py`.

- **Máy:** vast instance 58495942, máy 139089 (Hong Kong), L4, on-demand $0.177/h kể cả đĩa
  (`results/env/58495942.json`: H2D 25.0 GB/s, xung tối đa 2040 MHz). Mọi số dưới đây cùng máy này.
- **Exp:** `tune_full3` (`results/tune_full3/`; mỗi lượt tìm: `results/tune_full3/cfg/<id>-<full|cLO_HI>.json`).
  Exp bỏ: `tune_full` (cửa sổ request lệch), `tune_full2` (token ngẫu nhiên, decode nhanh giả ~24 %).
- **Lưới tốc độ:** 0.125 × 2^(j/8) req/s (j = 12: 0.354, 13: 0.386, 14: 0.420, 16: 0.5).

## 1. Cấu hình khởi điểm (2048 token/bước, max_num_seqs 16, APC bật, gpu_memory_utilization 0.92)

| Tốc độ (j) | Step | Async | Ghi chú (step, log scheduler) |
|---|---|---|---|
| 0.25 (8) | ĐẠT, TTFT q99 3.12 s | ĐẠT, 3.10 s | KV max 99.9 %, p90 51.9 %, 0 preempt |
| 0.354 (12) | **ĐẠT**, 8.12 s | **ĐẠT** | KV max 100 %, p90 70.8 %, 2 preempt, running max 13 |
| 0.386 (13) | **TRƯỢT** (ngắt ở n = 45, TTFT q99 17.2 s) | **TRƯỢT** (n = 45) | |
| 0.420 (14) | TRƯỢT (n = 100) | TRƯỢT (n = 103) | |
| 0.5 (16) | TRƯỢT (n = 46, 18.53 s) | TRƯỢT (n = 46, 18.53 s) | KV max 99.5 %, waiting max 13 |

- **Điểm gãy: đạt 0.354, trượt 0.386 req/s** (cả hai harness). Mọi lần trượt do TTFT > 10 s; hạn decode không trượt
  (fluidity q01 ≥ 0.96). Tổng preemption của lượt tìm step: 8.
- **Step vs async: trùng khớp** ở cả 5 probe ⇒ tune bằng step (có log scheduler). Nguồn: `logs/tune/async.log`,
  `logs/tune/tune.log`, `results/tune_full3/async_start.json`, `results/tune_full3/cfg/8bc1791f7a1d-full.json`.
- Nút nghẽn: **dung lượng KV** (đầy 100 % ngay ở mức đạt, prefill chỉ ~2 % số bước).

## 2. Lượt quét 1 (thách đấu ở j = 13, 0.386 req/s)

| Cờ | Giá trị | Kết quả | Ghi chú |
|---|---|---|---|
| (cấu hình khởi điểm, probe j = 13) | 2048 / 16 | TRƯỢT (n = 45, TTFT q99 17.2 s) | 1 preempt; F1 0.370 |
| max_num_batched_tokens | 512 | TRƯỢT (ngắt ở n = 39, TTFT q99 11.0 s) | 2 preempt; F1 0.433 |
| max_num_batched_tokens | 768 | TRƯỢT (n = 45, 23.2 s) | F1 0.345 |
| max_num_batched_tokens | 1024 | TRƯỢT (n = 45, 22.1 s) | F1 0.378 |
| max_num_batched_tokens | 1536 | TRƯỢT (n = 45, 20.4 s) | F1 0.436 |
| max_num_batched_tokens | 4096 | TRƯỢT (n = 45, 18.6 s) | 3 preempt; F1 0.362 |

- **max_num_batched_tokens: giữ 2048** (không giá trị nào đạt ở 0.386). TTFT q99 lúc bị ngắt giảm dần khi token budget
  tăng (512 ngắt sớm hơn vì trượt nhanh ở n = 39); không giá trị nào có hạn decode trượt. Phù hợp với nút nghẽn là KV,
  không phải lập lịch prefill. Nguồn: `logs/tune/tune.log`, `results/tune_full3/cfg/*-c12_13.json`.
- Mỗi giá trị thua mất ~5 phút (nạp engine + kiểm 16 câu + 1 probe bị ngắt sau ~2 phút).
- Kiểm 16 câu MuSiQue (greedy) cho F1 0.345–0.436 giữa các token budget: đầu ra greedy đổi theo cách chia batch
  (số học dấu phẩy động), không phải lỗi; tất cả ≫ ngưỡng 0.1.

| Cờ | Giá trị | Kết quả ở j = 13 | Ghi chú |
|---|---|---|---|
| max_num_seqs | 8 | TRƯỢT (n = 38, TTFT q99 19.2 s) | 0 preempt; F1 0.396 |
| max_num_seqs | 32 | TRƯỢT (n = 45, 21.9 s) | 1 preempt; F1 0.441 |
| max_num_seqs | 64 | TRƯỢT (n = 45, 21.4 s) | 5 preempt; F1 0.370 |
| max_num_seqs | 128 | TRƯỢT (n = 43, 20.5 s) | 4 preempt; F1 0.370 |
| max_num_seqs | 256 | TRƯỢT (n = 34, 10.5 s) | 2 preempt; F1 0.396 |
| max_num_active_seqs | 8 | TRƯỢT (n = 38, 20.1 s) | 0 preempt; F1 0.370 |
| long_prefill_token_threshold | 128 | TRƯỢT (n = 32, 24.5 s) | **39 preempt**; F1 0.433 |
| long_prefill_token_threshold | 256 | TRƯỢT (n = 35, 16.9 s) | 32 preempt; F1 0.396 |
| long_prefill_token_threshold | 512 | TRƯỢT (n = 42, 21.6 s) | 21 preempt; F1 0.366 |
| long_prefill_token_threshold | 1024 | TRƯỢT (n = 46, 20.3 s) | 11 preempt, 1 request trượt decode; F1 0.428 |
| enable_prefix_caching | off | TRƯỢT (n = 37, 11.7 s) | 3 preempt; F1 0.374 |
| attention_backend | FLASH_ATTN | TRƯỢT (n = 45, 19.5 s) | 2 preempt; F1 0.396 |
| attention_backend | FLASHINFER | TRƯỢT (n = 45, 17.6 s) | 2 preempt; F1 0.392 |
| attention_backend | TRITON_ATTN | TRƯỢT (n = 45, 23.0 s) | 4 preempt; F1 0.378 |
| moe_backend | triton | TRƯỢT **vì hạn decode** (ngắt ở n = 4: 4/4 request fluidity < 0.9, q01 0.14; TTFT q99 3.0 s) | decode rất chậm; F1 0.363 |
| moe_backend | marlin | TRƯỢT (n = 45, 19.6 s) | 2 preempt; F1 0.424 |
| moe_backend | humming | **LỖI khởi động** (2 lần): `humming.jit.compiler.NVRTCCompiler run failed` khi repack trọng số MoE (`humming/kernel/repack_weight.py:71` → `humming/jit/compiler.py:100`, vLLM `quantization/utils/humming/moe.py:606`) | tính là thua; nguyên nhân NVRTC chưa đọc (log không in thông báo của trình biên dịch) |
| performance_mode | interactivity | TRƯỢT (n = 44, 21.8 s) | 5 preempt; F1 0.374 |
| block_size | 32 | TRƯỢT (n = 45, 20.0 s) | 2 preempt; F1 0.370 |
| block_size | 64 | TRƯỢT (n = 45, 19.5 s) | 2 preempt; F1 0.378 |
| VLLM_MARLIN_USE_ATOMIC_ADD | 1 | TRƯỢT (n = 45, 19.1 s) | 2 preempt; F1 0.441 |
| gpu_memory_utilization | 0.95 | TRƯỢT (n = 51, 17.5 s) | 2 preempt; F1 0.370 |
| gpu_memory_utilization | 0.98 | TRƯỢT (n = 58, 15.5 s) | 1 preempt; F1 0.367 |

**Lượt quét 1 xong (2026-10-31 ~18:45, 28 giá trị): không giá trị nào đạt ở 0.386 req/s ⇒ hội tụ ngay, cấu hình
khởi điểm (2048 token/bước, 16 request, APC bật, gmu 0.92) là tốt nhất trên lưới ~9 %.** Điểm gãy vẫn: đạt 0.354,
trượt 0.386 req/s.
- gpu_memory_utilization càng lớn thì probe trụ được lâu hơn (0.92 / 0.95 / 0.98 bị ngắt ở n = 45 / 51 / 58, TTFT q99
  lúc ngắt 17.2 / 17.5 / 15.5 s): thêm KV có giúp, nhưng không đủ để vượt đợt dồn đầu probe j = 13 (mục "Kiểm" ở trên).
- Thứ tự thử gmu đổi thành 0.98 trước (người dùng) sau khi lượt này đã chạy; không ảnh hưởng vì cả hai đều thua.

## 3. Tinh chỉnh cờ liên tục (`bench/serving/tune.py --refine`, bắt đầu ~18:45)

Quanh cấu hình khởi điểm: max_num_batched_tokens thử 1792, 3072; max_num_seqs thử 12, 24 (hai cờ còn lại đang tắt nên
bỏ qua). Mỗi giá trị thách đấu ở j = 13.

| Cờ | Giá trị | Kết quả |
|---|---|---|
| max_num_batched_tokens | 1792 | TRƯỢT (n = 45, TTFT q99 20.1 s) |
| max_num_batched_tokens | 3072 | TRƯỢT (n = 45, 18.9 s) |

- **Sự cố 11:52 UTC:** job refine nhận SIGTERM (`jobs/refine.done.143`: rc=143) khi đang thử giá trị kế tiếp; nguồn tín
  hiệu chưa rõ (log chỉ có "Terminated"; không OOM). `finish_and_destroy` đã bắt đầu kéo kết quả để hủy máy; đã chặn nó,
  chạy lại refine (các lượt tìm đã xong được dùng lại từ cache) rồi bật lại `finish_and_destroy`.
| max_num_batched_tokens | 1792 | TRƯỢT (n = 45, 20.1 s; 1 preempt; F1 0.370) |
| max_num_batched_tokens | 3072 | TRƯỢT (n = 45, 18.9 s; 2 preempt; F1 0.374) |

- moe_backend triton: kernel Triton MoE làm mỗi bước decode chậm tới mức trượt hạn 150 ms ngay ở 4 request đầu (khớp ghi
  chú cũ "Triton không có config cho L4", memory pending-plan-full-diagnosis; chưa đo thời gian bước).
- **Giữ:** max_num_seqs 16, max_num_active_seqs mặc định, long_prefill_token_threshold tắt, prefix caching bật.
  long_prefill_token_threshold càng nhỏ càng nhiều preemption (39 ở 128 → 11 ở 1024): giới hạn prefill mỗi request làm
  nhiều request cùng ở pha prefill hơn, giữ KV lâu hơn (giả thuyết).
- Quan sát: mọi giá trị đến giờ đều bị ngắt ở cùng một chỗ (request thứ ~38–45 của probe j = 13), dù cấu hình khác nhau.
  Giả thuyết (chưa kiểm): đoạn đầu probe này có một đợt request đến dồn (Poisson seed 13) hoặc vài request rất dài, làm
  hàng đợi vượt 10 s với mọi cấu hình. Theo quyết định "nhiễu là tính chất bài toán", mọi cấu hình đều phải vượt cùng đợt
  này.
- **Kiểm (2026-10-31 17:40, cấu hình khởi điểm, step):** 45 request đầu của probe j = 13 đến trong 90.4 s, trong khi kỳ
  vọng ở 0.386 req/s là 114 s, tức một đợt dồn ~26 % (Poisson seed 13). 4 request trượt TTFT là request thứ 42, 44, 46,
  50 (đến ở 86–107 s, TTFT 15–17 s), đúng cuối đợt dồn, sau đó probe bị ngắt. Như vậy ở j = 13 kết quả đạt/trượt được
  quyết định bởi khả năng chịu một đợt dồn ~2 phút đầu, không phải trạng thái ổn định 600 s. Mọi ứng viên gặp cùng đợt
  này (cùng request, cùng thời điểm đến), nên phép so vẫn công bằng; đây là đặc điểm của p99 trên một mẫu cố định.

**Đính chính (2026-10-31 ~19:00):** bảng §2 ban đầu ghép nhầm F1 kiểm 16 câu của max_num_batched_tokens lệch một dòng
(dòng log "sanity" in TRƯỚC probe của chính cấu hình đó, mình đã gán cho cấu hình trước), và so gmu với TTFT 19.1 s
(của atomic add) thay vì 17.2 s của cấu hình khởi điểm. Đã sửa theo dữ liệu gốc: khóa `*-sanity` và `*-gprobe13` trong
`results/tune_full3/*.jsonl`. Kết luận đạt/trượt không đổi.

## 4. Sự cố 2026-10-31 ~19:00 và luật hòa

- Lần thử gộp (gmu 0.98 + long_prefill_token_threshold 1024) và max_num_seqs 24 **không đo được**: một job refine cũ
  (do một script chuỗi sót lại trên laptop khởi động lại) chạy song song trên cùng GPU, nên engine của lần thử gộp không
  đủ bộ nhớ để khởi động. max_num_seqs 12 bị chia làm hai lần chạy. Cả ba bị bỏ (`results/tune_full3_discarded/README.md`).
  Máy 58495942 bị hủy khi job gộp kết thúc. Bảng §3 chỉ còn 1792 và 3072 là hợp lệ.
- **Luật hòa (người dùng):** ứng viên không vượt bậc nhưng trụ được nhiều request hơn trên cùng lượt đo thì được giữ.
  Theo luật này, từ lượt quét 1: gpu_memory_utilization 0.98 (58 so với 45) và long_prefill_token_threshold 1024 (46)
  là các giá trị "hòa nhưng tốt hơn", được gộp. Mọi giá trị khác trụ ≤ 45 request.
- Lần thuê sau là máy khác (hoặc cùng máy 139089 nếu thuê lại được): phải đo lại cấu hình khởi điểm trên máy đó trước khi
  thách đấu (A/B cùng máy).

## 5. Lần thuê lại cùng máy 139089 (instance 58530306, 2026-10-31 tối)

- Tải model có token HF vẫn mất ~50 phút (4–10 MB/s); đêm 30/10 cùng máy 4 phút 39 s.
- **Kiểm lặp lại cấu hình khởi điểm ở j = 13 (exp `tune_full3_recheck`):** kiểm 16 câu F1 0.370 (lần trước 0.370);
  probe TRƯỢT, ngắt ở **n = 45** (lần trước 45), TTFT q99 lúc ngắt 20.2 s (lần trước 17.2 s). Số request trụ được —
  chỉ số của luật hòa — lặp lại đúng; TTFT q99 trên ~45 request lúc ngắt lệch 3 s. Nguồn: `logs/tune/recheck.log`,
  `results/tune_full3_recheck/`. ⇒ So sánh tiếp với mốc 45 của tune_full3 là hợp lệ.
- **Thử gộp (gpu_memory_utilization 0.98 + long_prefill_token_threshold 1024), thách đấu ở j = 13:** TRƯỢT, ngắt ở
  **n = 57** so với 45 của cấu hình khởi điểm (TTFT q99 21.7 s; 2 request trượt hạn decode, fluidity q01 0.83; 10 preempt, khởi điểm 1–2); kiểm 16
  câu F1 0.429. Theo luật hòa ⇒ **GIỮ cấu hình gộp** (`results/tune_full3/combo_final.json`: tie-break 45 → 57).
  Điểm gãy trên lưới không đổi (đạt 0.354, trượt 0.386). Ghi chú: 0.98 riêng lẻ trụ 58 ở lần thuê trước; gộp thêm
  1024 cho 57, tức 1024 không cộng thêm gì đo được.
- Đang tinh chỉnh các cờ liên tục trên cấu hình gộp (luật hòa).

### 5.1 Tinh chỉnh trên cấu hình gộp (mốc: trượt ở j = 13 sau 57 request)

| Cờ | Giá trị | Kết quả ở j = 13 | Luật hòa |
|---|---|---|---|
| max_num_batched_tokens | 1792 | TRƯỢT, n = 53, TTFT q99 15.7 s; 9 preempt; F1 0.366 | 53 < 57: không giữ |
| max_num_batched_tokens | 3072 | TRƯỢT, n = 50, TTFT q99 13.0 s; 2 trượt decode; 15 preempt | 50 < 57: không giữ |
| max_num_seqs | 12 | TRƯỢT, n = 46, TTFT q99 15.1 s | 46 < 57: không giữ |
| max_num_seqs | 24 | TRƯỢT, n = 47, TTFT q99 13.1 s | 47 < 57: không giữ |
| long_prefill_token_threshold | 768 | TRƯỢT, n = 56, TTFT q99 18.0 s; 1 trượt decode | 56 < 57: không giữ |
| long_prefill_token_threshold | 1536 | TRƯỢT, n = 58, TTFT q99 17.8 s; 1 trượt decode | **58 > 57: GIỮ** (luật hòa); mốc mới 58 |
| long_prefill_token_threshold | 1280 | TRƯỢT, n = 57, TTFT q99 19.1 s; 1 trượt decode | 57 < 58: không giữ |

(Vòng 2 quanh 1536 chỉ còn 1280: điểm trên, (1536 + 3072)/2 = 2304, không nhỏ hơn max_num_batched_tokens 2048.)

**Kết quả tune full, xong 2026-10-31 21:26 (`results/tune_full3/refine_final.json`):**
`max_num_batched_tokens` 2048, `max_num_seqs` 16, prefix caching bật, **`gpu_memory_utilization` 0.98**,
**`long_prefill_token_threshold` 1536**, các cờ khác mặc định vLLM 0.31.
- Trên lưới ~9 %: đạt 0.354, trượt 0.386 req/s, **không khác cấu hình khởi điểm**.
- Theo chỉ số mịn (số request trụ được ở 0.386 req/s trước khi trượt): 45 → 58. Phần lớn đến từ gmu 0.98 (thêm KV);
  1536 so với 1024 chỉ hơn 1 request (58 vs 57; 768 được 56, 1280 được 57) ⇒ nhiều khả năng nằm trong nhiễu.
- Cần đo chính thức (mẫu lớn, async, cả mức 2 s và 10 s) để biết cải thiện mịn này có thành thông lượng thật không.


## 6. Nút thắt của full đã tune, và hệ quả cho việc chọn kỹ thuật lossy (2026-10-31)

Nguồn: log bộ lập lịch của các probe (`bench/profiling/sched_breakdown.py` → `results/sched_breakdown_2026-10-31.txt`). Thời gian
mỗi bước = khoảng cách giữa hai lần gọi schedule(), là *ước tính* (async scheduling chạy trước GPU một bước).

| | Khởi điểm, 0.354 req/s (đạt) | Khởi điểm, 0.386 (trượt) | Cấu hình cuối, 0.386 (trượt) |
|---|---|---|---|
| GPU bận | 93 % | 100 % | 100 % |
| Thời gian ở bước có prefill | 17 % (bước ~305 ms, ~1 500 token) | 23 % | 26 % |
| Thời gian ở bước chỉ decode | 83 % | 77 % | 74 % |
| Request đang chạy, TB / max | 3.9 / 13 | 6.3 / 12 | 7.5 / 16 |
| Khi có request phải chờ: KV ≥ 95 % | 54 % số bước | 62 % | 77 % |

**Bước decode dài ra tuyến tính theo số request:** 13 ms (1 request), 26 ms (4), 39 ms (8), 48 ms (12), 58 ms (15), tức
~3.2 ms thêm cho mỗi request.
- *Ước tính* phần đọc KV của mỗi request mỗi bước: ngữ cảnh ~3.8K token (prompt TB 3 647 + nửa câu trả lời ~180) × 96 KiB
  (`docs/config.md`) ≈ 365 MB, chia 231 GB/s (băng thông copy VRAM đo được, `docs/environment.md`) ≈ 1.6 ms, tức khoảng
  một nửa phần tăng 3.2 ms. Phần còn lại (giả thuyết): đọc thêm trọng số expert khi batch lớn hơn (hợp các expert được
  chọn), tính attention.
- 13 ms ở batch 1 ≈ đọc trọng số active (~3B tham số INT4 ≈ 1.5 GB / 231 GB/s ≈ 6.5 ms) + chi phí khác (*ước tính*).

**Kết luận:** ở điểm gãy, GPU bận ~100 %; ~75 % thời gian là decode, và decode bị giới hạn bởi **băng thông bộ nhớ**
(trọng số + đọc KV). Dung lượng KV chỉ là nút thắt *phụ*, lộ ra trong các đợt request dồn: thêm 45 % KV (gmu 0.98) cho hệ
trụ lâu hơn (45 → 58 request) nhưng không vượt một bậc lưới, vì có thêm request chạy cùng lúc thì mỗi bước decode lại dài
thêm ~3.2 ms/request. Prefill chiếm ~20–25 %.

**Hệ quả cho các kỹ thuật lossy đã qua vòng 1 (*ước tính*, chưa đo):**
| Kỹ thuật | Tác động vào | Ước tính trần lợi ích |
|---|---|---|
| Lượng tử hóa KV (TurboQuant 4-bit: pool 117 664 token = 3.1×; K8V4: 88 576 = 2.3×) | đọc KV mỗi bước decode (~½ phần tăng theo batch) + dung lượng KV | lớn nhất trong các ứng viên, NẾU kernel attention TurboQuant giải nén đủ nhanh: chưa đo bước decode của nó |
| W4A8 FP8 | phép nhân ma trận lúc prefill (~20–25 % thời gian); decode vẫn đọc trọng số 4-bit như cũ | ≤ phần prefill × mức tăng tốc GEMM |
| W4A8 FP8 + TurboQuant 4-bit | cả hai | cộng hai dòng trên |
| CacheBlend r = 0.8 | prefill (đoạn tài liệu "hot" của RAGPulse được dùng lại) | ≤ phần prefill; TTFT batch 1 từng chậm hơn full |
| Giảm top-k expert (đã trượt chất lượng) | đọc trọng số decode (phần lớn nhất) | lớn, nhưng đã bị loại |

Cách kiểm rẻ nhất trước khi chọn: đo bước decode theo batch (và 1 probe thách đấu ở j = 13) cho từng ứng viên.
