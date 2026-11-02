# Plan: thông lượng RAG tối đa cho Qwen3-30B-A3B W4A16 trên 1×L4 (vLLM 0.31)

Viết lại 2026-11-01 theo yêu cầu người dùng: bốn vòng 0–3, chất lượng đo trên bộ 5 000 câu. Bản cũ (ba vòng lọc trên
350 câu, các giai đoạn P0–2b của nhánh CacheBlend) lưu nguyên ở `archive/2026-11-01_r350/PLAN.md`; tóm tắt các mốc ở
`docs/history.md`. Quyết định và nguồn: `docs/decisions.md`. Báo cáo cho người ngoài: `report.html` (hình:
`bench/analysis/make_figures.py`, tự cập nhật khi có cấu hình mới đo + chấm xong).

**Mục tiêu:** số request/s tối đa dưới SLO (`reports/slo_sources.md`, memory throughput-slo-goal) trên trace RAGPulse,
kèm sai số. Không thuật toán mới; chỉ cấu hình vLLM, kỹ thuật đã công bố có sẵn trong vLLM, và kernel riêng cắm qua
điểm cắm chính thức.

| Vòng | Việc | Trạng thái |
|---|---|---|
| 0 | Tune full tối đa: chỉ cờ không tổn hao của vLLM | **xong** 2026-10-31 (`reports/tune_full.md`) |
| 1 | Chọn kỹ thuật có tổn hao: dãy cấu hình, chất lượng trên 5 000 câu; người dùng 2026-11-01 ~15:10: đo **mọi** cấu hình 1–6 | **đang làm** (#1–#6, #1.1, #1.2 đã đo; #7–#10 đang đo, job gcb) |
| 2 | Tune tối đa **một** cấu hình: người dùng chọn #1.1 (TQ 4-bit + W4A8 FP8) 2026-11-01 ~22:15 | **xong** 2026-11-02 03:28 (`reports/tune_c11.md`): không cờ nào cải thiện; đạt 0.229, trượt 0.25 req/s, thấp hơn full 5 bậc (≈ −35 %) |
| 3 | Gỡ phần còn nghẽn của #1.1: cờ → op vLLM → CUDA graph → kernel riêng (mở rộng vLLM) | **đang làm** (`reports/round3.md`): kernel decode TQ vLLM ~22 GB/s; bản gom nhóm GQA (`src/tqgqa/`, `register_backend`) ⇒ bước decode 103 → 52 ms, + `max_num_seqs` 32 ⇒ **đạt 0.545 (0.595 sát biên) / trượt 0.648 req/s, +54 % so với full** (`reports/round3.md` §10); F1 5 000 câu = full, giám khảo chưa chấm; tiếp theo cần ncu (host) |

## Vòng 0: tune full (xong)

- Quy trình: trace RAGPulse, lưới tốc độ 0.125 × 2^(j/8) req/s, mỗi lần thử ≥ 600 s; thách đấu ở bậc vừa trượt, dò tăng
  dần; luật hòa (không ai vượt bậc ⇒ giữ cấu hình trụ được nhiều request hơn). **[2026-11-02 13:45: luật hòa theo số request trụ được hết hiệu lực — r3n lặp cùng cấu hình 38 / 38 / 126; luật mới: `docs/decisions.md` mục "Luật so sánh thông lượng mới"]** Code: `bench/serving/tune.py`, `bench/serving/serve2a.py`.
- Kết quả (máy 139089): `max_num_batched_tokens` 2048, `max_num_seqs` 16, prefix cache bật, `gpu_memory_utilization`
  0.98, `long_prefill_token_threshold` 1536 (`results/tune_full3/refine_final.json`). Điểm gãy: đạt 0.354, trượt 0.386
  req/s (không đổi so với khởi điểm); trụ 45 → 58 request ở 0.386.
- Nút thắt (`reports/tune_full.md` §6): GPU bận ~100 %, ~75 % thời gian là decode, bước decode ≈ 13 ms + ~3.2–3.4 ms mỗi
  request ⇒ giới hạn băng thông bộ nhớ (trọng số + KV).

## Vòng 1: dãy cấu hình có tổn hao (đang làm)

Luật (người dùng 2026-11-01): xếp cấu hình thành dãy mạnh dần, đo ở giữa; quá ngưỡng ⇒ bỏ nửa mạnh hơn, đạt ⇒ bỏ nửa yếu
hơn; loại nào không đạt thì bỏ cả loại. CacheBlend đã bỏ (2026-11-01). Đo từng lần một, người dùng quyết bước sau.
Ngưỡng chấp nhận: **chưa chốt** (người dùng xem số rồi quyết).

- Bộ đo: 5 000 câu (`data/quality/{musique,wikimqa}_r15.jsonl`, `bench/quality/data_r15.py`), batch 1, so ghép cặp với full b1
  **cùng máy 139089**. Lệnh: `scripts/jobs/run_greedy.sh` (`G_PARTS`), ledger `results/quality_r15/`.
- Chấm: giám khảo LLM, prompt chuẩn `results/judge/PROMPT.md` (First pass), lô dựng bằng `bench/quality/judge_batch_build.py`
  (chỉ câu trả lời chưa có điểm); ≤ 30 lô mỗi cửa sổ 5 h (memory judge-batch-cost). F1 ghi kèm.
- Số: `bench/quality/noise_calib.py` (mức tụt, cận 95 % bootstrap ghép cặp, thiệt hại xấu nhất = cận trên − m_full, câu lật so
  với nhiễu). Nhiễu 3 lần full (b1, b4 xáo 1, b8 xáo 2): **m_full 0.48 %, lật 125.3 (2.51 %)**.

### Dãy tìm nhị phân hiện hành (người dùng 2026-11-01 ~02:10)

| # | Cấu hình | Trạng thái |
|---|---|---|
| 0 | full | đo rồi (mốc, `reports/greedy.md`); nhiễu 3 lần full (2026-11-01): m_full 0.48 %, lật 2.51 % |
| 1 | TQ 4-bit | đo rồi 2026-11-01: tụt −0.79 % [−1.79, 0.21], xấu nhất −0.27 % (trong nhiễu), mất/được 85/103 (lật 3.76 % = 1.5× nhiễu, trừ nhiễu 1.25 %), F1 tụt −0.74 % (giám khảo lượt đầu) |
| 1.1 | TQ 4-bit + W4A8 FP8 (nhánh phụ của #1) | đo rồi 2026-11-01: tụt −0.74 % [−1.92, 0.41], xấu nhất −0.08 % (trong nhiễu), mất/được 123/140 (lật 5.26 % = 2.1× nhiễu, trừ nhiễu 2.75 %), F1 tụt −1.12 %; so ghép cặp với #1: +0.04 % [−1.15, 1.23] (giám khảo lượt đầu) |
| 1.2 | TQ 4-bit + W4A8 FP8 + top-k 7 (nhánh phụ) | đo rồi 2026-11-01: tụt 3.37 % [1.98, 4.75], xấu nhất 4.26 %, mất/được 231/154 (lật 7.70 % = 3.1× nhiễu, trừ nhiễu 5.19 %), F1 tụt 3.64 %; so ghép cặp với #1.1: 4.09 % [2.68, 5.46], mất/được 245/151 (giám khảo lượt đầu) |
| 2 | TQ K3V4 | đo rồi 2026-11-01: tụt 2.28 % [1.16, 3.38], xấu nhất 2.90 %, mất/được 148/96 (lật 4.88 % = 1.9× nhiễu, trừ nhiễu 2.37 %), F1 tụt −0.40 % (giám khảo lượt đầu, `reports/greedy.md`) |
| 3 | TQ 3-bit | đo rồi 2026-11-01: tụt 3.46 % [2.30, 4.61], xấu nhất (− m_full 0.48 %) 4.13 %, mất/được 172/93 (lật 5.30 % = 2.1× nhiễu, trừ nhiễu 2.79 %), F1 tụt 0.05 % (giám khảo lượt đầu, `reports/greedy.md` §2, §2b) |
| 4 | TQ 3-bit + W4A8 FP8 | đo rồi 2026-11-01: tụt 3.33 % [1.99, 4.66], xấu nhất 4.18 %, mất/được 212/136 (lật 6.96 % = 2.8× nhiễu, trừ nhiễu 4.45 %), F1 tụt 0.52 %; so ghép cặp với #3: −0.14 % [−1.41, 1.14], mất/được 142/145 (giám khảo lượt đầu) |
| 5 | TQ 3-bit + W4A8 FP8 + top-k 7 | đo rồi 2026-11-01: tụt 6.57 % [5.15, 7.96], xấu nhất 7.48 %, mất/được 279/129 (lật 8.16 % = 3.3× nhiễu, trừ nhiễu 5.65 %), F1 tụt 3.88 % (giám khảo lượt đầu) |
| 6 | TQ 3-bit + W4A8 FP8 + top-k 6 | đo rồi: tụt 9.11 % [7.40, 10.78], xấu nhất 10.30 %, lật 12.00 % = 4.8× nhiễu, trừ nhiễu 9.49 % (giám khảo lượt đầu) |
| 7 | #6 + CacheBlend r = 0.8 (cbe) | đo rồi 2026-11-01 (job gcb): tụt **34.34 %** [32.19, 36.45], xấu nhất 35.97 %, mất/được 1 062/278 (lật 26.80 % = 10.7× nhiễu, trừ nhiễu 24.29 %), F1 tụt 30.16 %; so ghép cặp với #6: 27.76 % [25.37, 30.11]. **SỐ KHÔNG DÙNG ĐƯỢC: lỗi cài đặt cbe + TurboQuant** (kiểm gcz 2026-11-01: cbe r 1.0 + TQ F1 0.326 so với #6 0.370; cbe r 0.8 KV BF16 0.377; `reports/greedy.md` §2d). #8–#10 dừng (gcb dừng ở #8 = 232 câu), chờ người dùng quyết |
| 8 | #6 + CacheBlend r = 0.5 (cbe) | duyệt đo (job gcb) |
| 9 | #6 + CacheBlend r = 0.16 (cbe) | duyệt đo (job gcb); đã có 2 177/5 000 câu từ job g1 (cùng máy 139089, tag `cbe-r0.16-cl1-sA-cpu8-kvturboquant_3bit_nc-a8fp8-topk6`), dùng lại được |
| 10 | #6 + CacheBlend r = 0 (cbe) | duyệt đo (job gcb) |

**Ước tính chi phí #7–#10** (2026-11-01, chưa đo; *ước tính*): cbe đo được 1.69 s/câu ở r = 0.16 (g1, 2 177 câu); các r khác ước bằng 1.69 + (r − 0.16) × 3 000 token / ~5 000 token/s prefill (log vLLM) ⇒ r 0.8 ~2.1, r 0.5 ~1.9, r 0 ~1.6 s/câu. GPU ≈ 2.9 + 2.6 + 1.3 (#9 dùng lại 2 177 câu) + 2.2 + 0.3 (nạp engine, smoke 20 câu) ≈ 9.3 h ≈ $1.65 ở $0.177/h. Chấm: 81 % câu trả lời của g1 là mới ⇒ ~12 000–16 000 câu ≈ 50–65 lô ≈ 2 cửa sổ 5 h (≤ 30 lô/cửa sổ). Chạy: cần case mới trong `scripts/jobs/run_greedy.sh` (`--system cbe --cpu-gb 8 --r <r>` + cờ của #6) và chép ledger g1 lên máy cho #9.

"TQ" = quant KV TurboQuant (`kv_cache_dtype turboquant_*`); nén KV cả model 4-bit 3.09×, K3V4 3.39×, 3-bit 3.76×
(`docs/facts.md`). Khi đo #4: so ghép cặp thêm #4 với #3 để kiểm giả định đơn điệu của dãy.

## Vòng 2: tune cấu hình thắng (xong 2026-11-02, `reports/tune_c11.md` §5)

Kết quả: cấu hình cuối của #1.1 = cấu hình xuất phát (cờ của full vòng 0 + TQ 4-bit + W4A8 FP8); 35 giá trị cờ không cải thiện; điểm gãy đạt 0.229 / trượt 0.25 req/s so với full 0.354 / 0.386 (cùng máy 139089). Nút thắt: bước decode +7.8 ms/request (full +3.2).

Quy trình (giữ làm tài liệu):

- Người dùng chọn một cấu hình trong #2, #3, #4 sau khi có số của #2, #4.
- Tune bằng đúng quy trình vòng 0 (cùng trace, lưới, luật thách đấu, luật hòa), cùng máy với full của vòng 0 (hoặc đo lại
  full trên máy mới làm mốc). Thêm các cờ riêng của cấu hình đó nếu có (vd. backend attention TurboQuant).
- Báo: thông lượng tối đa dưới SLO của full và của cấu hình thắng, kèm ± sai số; chất lượng lấy từ vòng 1.

## Vòng 3: kernel CUDA riêng (đang làm, `reports/round3.md`)

- **Đo chính thức** (± sai số, full + cấu hình cuối cùng job, TTFT 2 s và 10 s): chỉ một lần, sau khi xong hết vòng 3 kể cả giai đoạn ncu; chấm giám khảo chất lượng của cấu hình cuối cũng ở cuối (`docs/decisions.md` 2026-11-02 ~09:05–09:10).
- **Sau đo chính thức:** sắp xếp lại thư mục dự án (người dùng 2026-11-02, `docs/decisions.md`).
- **Thứ tự cuối vòng 3:** chốt kernel (ncu) → quét lại tham số chạy kernel + thách đấu mọi biến thể nhanh hơn (không ngưỡng) → `tune.py --refine` cờ liên tục tới giới hạn nhiễu đo → đo chính thức + giám khảo (`docs/decisions.md` ~09:38).

- Profile cấu hình thắng sau vòng 2 (nsys/log scheduler; công cụ bị chặn trên vast: `docs/environment.md`), tìm phần còn
  nghẽn, viết kernel chỉ cho phần đó.
- Cắm qua điểm cắm chính thức (`CustomOp.register_oot`, plugin, `torch.library`, KV connector); thứ tự: cấu hình → op có
  sẵn của vLLM → CUDA graph → kernel riêng (CLAUDE.md quy tắc 8).
- Ứng viên (*giả thuyết*, từ nút thắt vòng 0, chưa đo trên cấu hình thắng): attention decode đọc KV TurboQuant (giải nén
  + attention một lượt); MoE Marlin ở batch nhỏ.
- Mỗi kernel: test tương đương số với op gốc trên laptop trước, A/B cùng máy, cùng job.

## Quy tắc chạy GPU

CLAUDE.md quy tắc 6, 7, 9; `docs/environment.md` (vast, proxy SSH, resume); memory auto-destroy-when-done,
rented-gpu-alarm, bid-preemption (job phải xong ⇒ on-demand). Mọi job: `infra/remote.py run`, `infra/finish_and_destroy.sh`
(+ `infra/fallback_destroy.sh`, hạn chót, `infra/credit_guard.py`).
