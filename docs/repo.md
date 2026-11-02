# Cấu trúc repo

Chuyển từ CLAUDE.md ngày 2026-10-23, cập nhật cùng ngày.

```
CLAUDE.md        quy tắc + bảng chỉ đường (không ghi kết quả)
PLAN.md          kế hoạch hiện hành (ba vòng lọc, ở đầu file) + lịch sử các phase của nhánh CacheBlend
report.html      báo cáo kiểu paper cho người ngoài cuộc; hình ở figures/ (sinh bằng bench/make_figures.py)
docs/            tài liệu nội bộ của Claude: config, facts, environment, decisions, history, repo
infra/rent.py    thuê/hủy máy vast (--machine 151023 94602: máy chuẩn rồi tới máy dự phòng)
infra/ckpt.py    ghi kết quả append + fsync, resume theo key
infra/remote.py  push/run/pull/watch/status job trên vast (job.sh, autoresume.sh)
infra/           setup_remote.sh, probe.cu, finish_and_destroy.sh, fallback_destroy.sh (dự phòng: job xong + N phút mà máy còn ⇒ kéo ≤ 15 phút rồi hủy, kể cả khi finish từ chối vì thiếu file; 2026-11-01), wait_rent_run.sh, credit_guard.py, requeue_bid.sh (máy bid bị chiếm: tự `vastai start` lại tới khi job xong)
ref/             reference CacheBlend PyTorch + test trên Qwen3-MoE thu nhỏ (P0); diag_act8.py: giả lập INT8/FP8 activation
bench/           harness đo
  quality.py       chất lượng + TTFT từng request (--kv-dtype, --marlin-input, --topk cho các phương pháp lossy)
  serve2a.py       phục vụ dưới tải, --slo TTFT,DEADLINE,X: tìm nhị phân theo SLO 2026-10-23 (fluidity kiểu Etalon,
                   pass_prob bootstrap mỗi probe); test: test_serve2a_slo.py. Từ 2026-10-30: --kv-dtype /
                   --marlin-input chọn ứng viên vòng 2 (tag như quality.py); --harness step|async (async = AsyncLLM,
                   engine core ở tiến trình riêng như vllm serve, chỉ full/prefix, tag -async); test:
                   test_serve2a_harness.py (engine giả)
  run_kvq.sh, run_r1a.sh, run_r1b.sh   job vòng 1 (lượng tử hóa KV; đợt A; đợt B = tổ hợp W4A8 FP8 × TurboQuant)
  run_int8diag*.sh chẩn đoán W4A8 INT8 (quality.py --marlin-scope, --model)
  accept_table.py  bảng đạt/trượt theo ngưỡng chất lượng; quality_rel.py, kvq_verdict.py: bảng phụ; xref_check.py: kiểm hai máy cùng hệ quy chiếu (r1c vs 109442); run_r1c.sh, run_noise.sh: job đo lại / đo nhiễu; rejudge_build.py: chấm lại mù (lô + đa số 3 hội đồng → out/zzz_rejudge_majority.jsonl)
  make_figures.py  hình của report.html (fig01–fig10: dữ liệu, vòng 0, vòng 1; tự thêm cấu hình mới đo + chấm đủ); bản cũ 350 câu: archive/2026-11-01_r350/make_figures_r350.py
  gpu_clock_summary.py  tóm tắt logs/gpu/*.csv theo file: xung SM p10/p50, nhiệt, công suất, tỉ lệ cờ throttle
  analyze.py       judge_todo (tạo lô cho giám khảo), flips, rows
cbe/             engine CacheBlend cắm vào vLLM; từ 2026-10-31 chạy được với KV TurboQuant (`cbe/tq.py`, test `cbe/test_tq.py`
                 chạy bằng `.venv-vllm` + `LD_LIBRARY_PATH=.venv-vllm/.../nvidia/cu13/lib`, so với backend TurboQuant thật)
bench/run_greedy.sh  cách làm từ trên xuống: G_PARTS=0 super trừ CacheBlend + full, G_PARTS=1 super (cbe), G_PARTS=3 TQ 3-bit (#3 dãy nhị phân); push bằng PUSH_R15=1
bench/judge_batch_build.py  lô chấm giám khảo (chỉ câu trả lời chưa có điểm, bộ 5 000 câu); bench/greedy_drop.py  tụt so với full_sep-sA; bench/noise_calib.py  m_full + độ lật nhiễu (3 lần full), hiệu chỉnh cấu hình
archive/         nguyên mẫu LMCache GĐ1–2a, chỉ để tra cứu (không push lên vast; riêng `blend/` được `PUSH_R15=1` đẩy về `blend/` trên máy cho vòng 1.5)
results/         số đo thô kèm metadata máy (append, resume được); results/judge/: giám khảo
reports/         phân tích; status.md = nhật ký theo giờ; cbe_mapping.md = sổ nguồn gốc số liệu (nội bộ)
figures/         hình PNG/PDF của report.html
```
