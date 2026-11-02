# Chẩn đoán full theo SLO mới: thí nghiệm tối thiểu (báo cáo tạm, 2026-10-31)

Báo cáo **tạm**: số thăm dò. Người dùng yêu cầu chạy một thí nghiệm tối thiểu để hiểu hệ thống trước khi chốt kế
hoạch tune full (memory *pending-plan-full-diagnosis*). Đây **không** phải số chính thức của vòng 2: máy không chuẩn,
probe nhỏ, lượt tìm bị giới hạn.

## Tóm tắt

1. **Full ở cấu hình khởi điểm (2048 token/bước) đạt dưới 0.125 req/s** ở cả 3 độ dài prompt. Lý do: **mọi lần trượt
   đều do hạn decode**, không phải TTFT hay KV. Bước có prefill mất khoảng 250 ms, vượt hạn 150 ms. Output trung bình
   chỉ 6–7 token, nên trễ 1 token là request trượt.
2. **Hạ `max_num_batched_tokens` xuống 512 làm hết lỗi decode** (0 request trượt ở mọi probe):
   - SLO TTFT 2 s: thông lượng **[0.5, 0.75) req/s**;
   - SLO TTFT 10 s: thông lượng **[1.5, 2.0) req/s**.

   Tức tăng ít nhất 4 lần (TTFT 2 s) và ít nhất 12 lần (TTFT 10 s).
3. **Sau khi sửa, nút nghẽn là sức tính prefill**, không phải dung lượng KV. Ở 2.0 req/s: 100 % số bước có prefill,
   mỗi bước dùng 511/512 token, hàng đợi lên tới 21 request, hệ chỉ phục vụ được 1.56 req/s. Nhưng KV usage chỉ 22 %,
   0 preemption.
4. **KV usage tối đa ≤ 40 % ở mọi cấu hình, mọi độ dài, 0 preemption.** Chưa thấy cơ sở thông lượng cho lượng tử hóa
   KV ở workload này.
5. Harness step và async cho kết quả trùng khớp (chỉ mới so ở cấu hình trượt).

## 1. Thiết lập

| Mục | Giá trị | Nguồn |
|---|---|---|
| Máy | vast 139089 (Hong Kong, unverified), instance 58428279, on-demand $0.177/h kể cả đĩa, 00:06–02:27 ngày 2026-10-31 (giờ local). **Không phải máy chuẩn** 151023 | `results/env/58428279.json`, `logs/finish.log` |
| GPU | L4 sm_89, driver 595.91.07, H2D 25.1 GB/s, xung tối đa 2040 MHz | như trên |
| Phần mềm | vLLM 0.31.0, torch 2.13.0, flashinfer 0.7.0.post1 | như trên |
| Model | Qwen3-30B-A3B-Instruct-2507 W4A16, KV BF16 | `docs/config.md` |
| Cấu hình khởi điểm | `max_num_batched_tokens` 2048 (mặc định API server của vLLM khi GPU < 70 GiB), `max_num_seqs` 16, `gpu_memory_utilization` 0.92, prefix caching bật, harness step, async scheduling bật (mặc định) | `scripts/jobs/run_diag_a.sh`, `docs/decisions.md` |
| SLO | TTFT p99 ≤ 2 s (job diaga) hoặc ≤ 10 s (job diagb); hạn decode 150 ms/token, cộng dồn kiểu Etalon; p99 request có ≥ 90 % token đúng hạn | `reports/slo_sources.md` |
| Tìm nhị phân | Poisson, 300 request mỗi probe (p99 cho phép 3 request trượt mỗi tiêu chí), ngắt sớm khi có > 3 request trượt | `bench/serving/serve2a.py` |
| Chẩn đoán | Log mọi bước của scheduler (số token, số request decode, running/waiting, KV usage, preemption; `--sched-log`, mới) + log xung nhịp GPU | `results/diag_a/sched/`, `logs/gpu/` |
| Workload | MuSiQue top-6 (prompt TB 2 780 token), 2Wiki top-6 (1 730), MuSiQue top-12 (5 424); output TB 6.1–6.9 token (`max_tokens` 32) | `results/diag_a` (cột `prompt_tokens`, `out_tokens`) |

**Lệch kế hoạch trong lúc chạy** (người dùng ngủ, đã dặn không hỏi; ghi ở `reports/status.md`):
1. Kế hoạch ban đầu cho mỗi lượt tìm tối đa 7 probe. MuSiQue 2048 trượt cả 3 probe đầu chỉ vì hạn decode. Tìm tiếp sẽ
   phải xuống khoảng 0.015 req/s, tức probe đạt mất tới 300 / 0.0156 s ≈ 5.3 h. Vì vậy mỗi lượt tìm bị giới hạn còn 3
   probe.
2. Thêm bước `mq6_512` (`max_num_batched_tokens` 512) để kiểm giả thuyết "bước prefill dài hơn hạn 150 ms".
3. Người dùng nhắc mức SLO TTFT 10 s, nên thêm job `diagb` (`scripts/jobs/run_diag_b.sh`): cấu hình 512, TTFT 10 s, tối đa 4
   probe. Mức 10 s không chạy cho cấu hình 2048, vì cấu hình này chỉ trượt ở tiêu chí decode, mà tiêu chí đó giống
   nhau ở cả hai mức SLO.

## 2. Kết quả

### 2.1 Bộ nhớ

`gpu_memory_utilization` 0.98 khởi động được và phục vụ được 16 prompt top-12. Pool KV đạt **55 776 token**. Ở mức
0.92, pool là 38 480 token (`docs/config.md`, đo trên máy khác), tức tăng khoảng 45 %.

### 2.2 Thông lượng dưới SLO

| Workload | Token/bước | SLO TTFT | Probe (req/s: kết quả, n) | Thông lượng | Tiêu chí trượt |
|---|---|---|---|---|---|
| MuSiQue top-6 | 2048 | 2 s | 0.5: trượt, 11; 0.25: trượt, 34; 0.125: trượt, 97 | **< 0.125** | chỉ hạn decode (TTFT q99 ≤ 1.14 s) |
| MuSiQue top-6, harness async | 2048 | 2 s | 0.5: trượt, 11; 0.25: trượt, 34; 0.125: trượt, 97 | < 0.125 | chỉ hạn decode; trùng khớp harness step |
| 2Wiki top-6 | 2048 | 2 s | 0.5: trượt, 67; 0.25: trượt, 59; 0.125: trượt, 141 | **< 0.125** | chỉ hạn decode (TTFT q99 ≤ 0.83 s) |
| MuSiQue top-12 | 2048 | 2 s | 0.5: trượt, 11; 0.25: trượt, 15; 0.125: trượt, 45 | **< 0.125** | hạn decode; ở 0.5 có thêm TTFT (3 request > 2 s) |
| MuSiQue top-6 | **512** | 2 s | 0.5: **đạt**, 300 (TTFT q99 1.53 s); 1.0: trượt, 61; 0.75: trượt, 89 | **[0.5, 0.75)** | chỉ TTFT (4 request > 2 s; q99 2.23–2.41 s) |
| MuSiQue top-6 | **512** | 10 s | 0.5: đạt (q99 1.52 s); 1.0: đạt (2.40 s); 2.0: trượt, 57 (10.3 s); 1.5: **đạt** (4.50 s) | **[1.5, 2.0)** | chỉ TTFT |

n = số request đã xong khi probe đạt, hoặc khi probe bị ngắt. Ở mọi probe của cấu hình 512, số request trượt hạn
decode là 0.

### 2.3 Chẩn đoán từ log scheduler và log GPU

| Cấu hình | KV usage tối đa | Preemption | Running / waiting tối đa | Bước chỉ decode, trung vị / p90 (ms) | Bước có prefill, trung vị (ms) | GPU util trung bình |
|---|---|---|---|---|---|---|
| MuSiQue top-6, 2048 | 14–20 % | 0 | 4 / 1 | 12–13 / 182–229 | ~250 (khúc < 1 536 token), ~70–80 (khúc ≥ 1 536)* | 12 % |
| 2Wiki top-6, 2048 | 10–12 % | 0 | 3 / 0 | 13 / 171–234 | ~245–256 / ~70–75* | 7 % |
| MuSiQue top-12, 2048 | 28–40 % | 0 | 4 / 2 | 14–17 / 350–396 | ~250–460 | 17 % |
| MuSiQue top-6, 512, TTFT 2 s | 21–22 % | 0 | 4 / 3 | 13 / 110–175 | **~80–120** | 32 % |
| MuSiQue top-6, 512, TTFT 10 s | 19–27 % | 0 | 5 / **21** (ở 2.0 req/s) | 13 / 107–138 | **~82–121** | 49 % |

\* Thời gian một bước được tính bằng khoảng cách giữa hai lần gọi `schedule()`. Khi bật async scheduling, scheduler
chạy trước GPU một bước, nên thời gian không gán chính xác được cho từng bước. Đây là **ước tính**. Phép hồi quy tuyến
tính trong `bench/analysis/diag_a_report.py` cho hệ số âm (khoảng cách giữa hai bước có lẫn thời gian GPU rỗi), nên **không
dùng được**.

**Xung nhịp GPU** (`logs/gpu/serve2a-*20261030T1[789]*.csv`): không throttle nhiệt (cờ 0x20 = 0 %), nhiệt độ tối đa
71 °C, SM p50 khi bận 1185–1290 MHz. Chạm trần công suất 72 W ở 12–57 % số mẫu; nhiều nhất là cấu hình 512 dưới
TTFT 10 s, chính là cấu hình làm GPU bận nhất.

## 3. Diễn giải

1. **Điểm yếu đầu tiên của full dưới SLO này là prefill chen vào làm decode trễ**, không phải dung lượng KV hay sức
   tính.
   - Ở 2048 token/bước, mọi lần trượt đều có trượt hạn decode.
   - KV usage tối đa ≤ 40 %, 0 preemption.
   - GPU util trung bình chỉ 7–17 %.
   - Bước có khúc prefill mất khoảng 250 ms, vượt hạn 150 ms.
2. **Output rất ngắn (TB 6–7 token) làm tiêu chí fluidity ≥ 90 % thành "không được trễ token nào".** Khoảng 5 token
   decode thì trễ 1 token là fluidity ≤ 0.8. Vì vậy chỉ cần một request đến trùng lúc request khác đang decode là đủ
   làm trượt, kể cả ở 0.125 req/s với tối đa 2 request chạy cùng lúc. Đây là hệ quả trực tiếp của định nghĩa SLO
   (`reports/slo_sources.md` §3) gặp workload QA có output ngắn. Có nên giữ định nghĩa này là quyết định của người
   dùng; báo cáo này chỉ nêu ra.
3. **Giảm `max_num_batched_tokens` xuống 512 sửa được ngay.** Bước có prefill còn khoảng 80–120 ms, 0 request trượt
   decode ở mọi probe, thông lượng tăng từ < 0.125 lên ≥ 0.5 req/s (TTFT 2 s) và ≥ 1.5 req/s (TTFT 10 s). Kết quả này
   khớp luật chọn token budget của Sarathi-Serve §4.3: lấy số token lớn nhất mà một bước vẫn kịp hạn TBT.
4. **Sau khi sửa, nút nghẽn là sức tính prefill.** Ở 2.0 req/s, 100 % số bước có prefill, mỗi bước dùng trung bình 511
   token, hàng đợi lên tới 21 request, và hệ chỉ phục vụ được 1.56 req/s.
   - *Ước tính:* khoảng 511 token / khoảng 120 ms ≈ 4.3K token/s, chia cho 2 780 token/request ≈ 1.5 req/s, khớp số
     phục vụ được. Ở batch 1, một prompt khoảng 3.1K token có TTFT 0.51 s (`reports/quality_accept.md` §3), tức khoảng
     6K token/s. Chunk 512 làm mất khoảng 28 % tốc độ prefill, cùng cỡ với mức "tối đa khoảng 25 %" mà Sarathi-Serve
     §5.4.1 báo cho chunk 512.
   - Theo roofline (*ước tính*): khoảng 6.5–7.6 GFLOP/token (`docs/config.md`; prompt ngắn hơn 5.5K thì phần
     attention nhỏ hơn) × 4.3K token/s ≈ 28–33 TFLOPS, tức khoảng 37–44 % của trần khoảng 75 TFLOPS ở mức 72 W
     (PLAN.md:94).
5. **Chưa thấy cơ sở thông lượng cho lượng tử hóa KV ở workload này.** Ngay cả khi bão hòa tính toán (2.0 req/s), KV
   usage chỉ 22 %, vì request đang xếp hàng chưa được cấp KV (`vllm/v1/core/sched/scheduler.py:1209`). Phần
   `gpu_memory_utilization` 0.98 (pool +45 %) cũng không có tác dụng ở tải này.
6. **Harness step và async trùng khớp** ở cả 3 probe (cùng số request trước khi ngắt, TTFT q99 chênh ≤ 0.02 s). Giả
   thuyết "harness step thiên vị thông lượng" chưa được ủng hộ, nhưng mới so ở cấu hình trượt; cần so lại ở cấu hình
   đạt.

## 4. Hệ quả cho kế hoạch (đề xuất, chưa duyệt)

- **`max_num_batched_tokens` là cờ quyết định, phải tune đầu tiên.** Có một đánh đổi đo được:
  - token budget lớn thì prefill nhanh hơn (2048 nhanh hơn 512 khoảng 28 %), nhưng bước dài hơn hạn 150 ms;
  - nhỏ thì decode an toàn nhưng tốn chi phí chunk.

  *Ước tính:* nghiệm nằm khoảng 512–768, vì bước 512 mất khoảng 120 ms; nội suy tuyến tính thì khoảng 640–768 token
  mới chạm 150 ms. Phải đo, ví dụ 384 / 512 / 640 / 768 / 1024.
- Sau đó mới đến các cờ ảnh hưởng tới hàng đợi và tốc độ prefill: `long_prefill_token_threshold`, backend MoE /
  linear (Humming), `performance_mode`.
- **Họ phương pháp có cơ sở là giảm sức tính prefill**, vì đây là nút nghẽn sau khi tune:
  - tái dùng KV (CacheBlend r = 0.8 đã qua chất lượng ở bộ 350 câu, nhưng TTFT batch 1 chậm hơn full);
  - W4A8 FP8 (tensor core FP8);
  - giảm top-k expert (đã trượt chất lượng).

  Lượng tử hóa KV và nâng `gpu_memory_utilization` *dự kiến* không giúp thông lượng ở workload này. Phải kiểm lại ở
  nghiệm đã tune.
- **Mức TTFT 10 s cho thông lượng gấp khoảng 3 lần mức 2 s** ở cùng cấu hình. Báo cáo chính nên giữ cả hai số, như
  `reports/slo_sources.md` đã định.

## 5. Giới hạn

- Máy không chuẩn. 300 request mỗi probe. Lượt tìm bị giới hạn 3–4 probe, nên điểm gãy rất thô: khoảng 0.25 req/s
  (TTFT 2 s) và 0.5 req/s (TTFT 10 s).
- Chỉ có một cấu hình chưa tune (2048) và một điểm thử (512); chưa đo 256, 768, 1024. Cấu hình 512 chỉ chạy trên
  MuSiQue top-6.
- Thời gian mỗi bước chỉ là ước tính, do async scheduling. Chưa chạy nsys.
- Số đếm mất ở probe bị ngắt: chỉ biết probe trượt, không biết tỉ lệ trượt cuối cùng.

## 6. Chi phí

Credit $10.268 → $9.819, tức **$0.449** tổng cộng. Gồm instance 58428279 ($0.177/h, khoảng 2 h 21 phút), một lần lỡ
tạo 58428020 ($0.538/h, khoảng 1 phút, trước khi người dùng chặn giá), và phí tải xuống. Máy đã hủy lúc 02:27, sau khi
`infra/finish_and_destroy.sh` xác nhận mọi file kết quả trên máy remote đều đã có trên laptop.

## 7. Tệp

- Số thô: `results/diag_a/*.jsonl` (từng request + tóm tắt probe + mem probe), `results/diag_a/sched/*.json` (từng
  bước scheduler), `logs/gpu/serve2a-*20261030T1[789]*.csv`, `logs/diaga.log`, `logs/diagb.log`.
- Script: `scripts/jobs/run_diag_a.sh`, `scripts/jobs/run_diag_b.sh`, `bench/serving/mem_probe.py`, `bench/serving/serve2a.py --sched-log` (test
  `tests/bench/test_serve2a_harness.py::test_sched_hook_and_dump`), bảng: `bench/analysis/diag_a_report.py`.

## 8. Chấm lại tiêu chí decode theo định nghĩa khác (offline, 2026-10-31)

Người dùng hỏi nên làm gì với tiêu chí decode khi output ngắn. Chấm lại số sẵn có, không tốn GPU:
`bench/analysis/diag_a_altslo.py`, kết quả `results/diag_a_altslo_2026-10-31.txt`. Đếm số request trượt decode trên các request
đã xong. Probe bị ngắt sớm, nên đây **không** phải thông lượng mới.

| Cấu hình | Probe (req/s) | n | Hiện tại (Etalon, mốc t_first) | TPOT TB > 150 ms (MLPerf) | Etalon, mốc D_p = đến + 2 s |
|---|---|---|---|---|---|
| MuSiQue top-6, 2048 | 0.125 / 0.25 / 0.5 | 97 / 34 / 11 | 4 / 4 / 4 (bị ngắt) | 1 / 2 / 1 | **0 / 0 / 0** |
| 2Wiki top-6, 2048 | 0.125 / 0.25 / 0.5 | 141 / 59 / 67 | 4 / 4 / 4 | 2 / 0 / 0 | **0 / 0 / 0** |
| MuSiQue top-12, 2048 | 0.125 / 0.25 / 0.5 | 45 / 15 / 11 | 4 / 4 / 4 | 3 / 3 / 4 | 2 / 1 / 2 |
| MuSiQue top-6, 512 (cả hai job) | mọi probe | | 0 | 0 | 0 |

- Ghi chú: file đầu của MuSiQue 2048 còn một probe 0.0625 req/s bị dừng giữa chừng (n = 40, 0 trượt mọi định nghĩa).
- Khoảng cách lớn nhất giữa hai token: 0.27–0.47 s ở 2048, ≤ 0.15 s ở 512.
- **Luật chốt 2026-10-31** (dư tới 2 s, hạn 150 → 200 ms; cột `new`, `viol(new)` trong file kết quả): cho đúng số
  trượt như cột Etalon mốc D_p ở mọi probe. MuSiQue/2Wiki top-6 2048: 0 trượt ở 0.125–0.5 req/s (n 11–141, probe bị
  ngắt nên chưa biết thông lượng). MuSiQue top-12 2048: vẫn 1–2 trượt decode trên 15–45 request. Cấu hình 512: không
  đổi (chỉ trượt TTFT), nên [0.5, 0.75) và [1.5, 2.0) req/s giữ nguyên.
- Hệ quả: nếu đổi định nghĩa, cấu hình 2048 (prefill nhanh hơn ~28 %) có thể thắng 512, nên phải chốt SLO trước khi
  tune. Ở mốc D_p với TTFT 10 s, độ trễ dư lên tới ~10 s nên tiêu chí decode gần như không còn tác dụng.
