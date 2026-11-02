# Cấu trúc repo

Chuyển từ CLAUDE.md ngày 2026-10-23. **Sắp xếp lại 2026-11-02** (người dùng, `docs/decisions.md`): trước đó phẳng
(`bench/` ~95 file, `cbe/ tqgqa/ ref/` ở gốc). Bảng đổi tên ở cuối file.

```
CLAUDE.md        quy tắc + bảng chỉ đường (không ghi kết quả; không có trong git, .gitignore)
PLAN.md          kế hoạch hiện hành (bốn vòng 0–3, ở đầu file) + lịch sử các phase của nhánh CacheBlend
report.html      báo cáo kiểu paper cho người ngoài cuộc; hình ở figures/ (sinh bằng bench/analysis/make_figures.py)
pyproject.toml   khai báo gói (bench, cbe, tqgqa, ref) + cấu hình pytest; không ghi phụ thuộc (ghim ở infra/setup_remote.sh)
docs/            tài liệu nội bộ của Claude: config, facts, environment, decisions, history, repo, handoff
src/             phần mở rộng vLLM của ta (gói Python, cắm qua điểm cắm chính thức)
  cbe/             engine CacheBlend cắm vào vLLM (KV connector); từ 2026-10-31 chạy được với KV TurboQuant (src/cbe/tq.py)
  tqgqa/           vòng 3: stage 1 decode TurboQuant gom nhóm GQA, cắm bằng register_backend (plugin.py, backend.py;
                   backend_r3g.py = bản nguyên văn trước lớp chặn, không sửa); bench_decode.py, e2e_check.py: đo / kiểm e2e
  ref/             reference CacheBlend PyTorch trên Qwen3-MoE thu nhỏ (P0); diag*.py: chẩn đoán; diag_act8.py: giả lập
                   INT8/FP8 activation
bench/           harness đo (gói Python)
  common.py        dựng engine, nạp dữ liệu, log xung/công suất GPU (make_llm bật tqgqa khi có TQGQA)
  metrics.py       chỉ số chất lượng CacheBlend §7.1; guard.py: bất biến dừng-để-sửa (exit 3)
  serving/         thông lượng dưới SLO
    serve2a.py       phục vụ dưới tải, --slo TTFT,DEADLINE,X: tìm nhị phân theo SLO (fluidity kiểu Etalon, pass_prob
                     bootstrap mỗi probe); --kv-dtype / --marlin-input chọn cấu hình; --harness step|async
    tune.py          tune theo tọa độ (PLAN.md "Quy trình tune"); tune_table.py: bảng thách đấu
    ragpulse*.py     workload RAGPulse (trace, mẫu lồng nhau, phân phối); build_english_stream.py, text_ab.py: chữ thật
    workload.py, prompts.py, gen_similar.py   workload Fig. 14 (MuSiQue / 2WikiMQA extended)
    mem_probe.py     gpu_memory_utilization an toàn lớn nhất; tok_per_word.py: token/từ cho tốc độ đọc
  quality/         chất lượng (batch 1) + giám khảo
    quality.py       chất lượng + TTFT từng request (--kv-dtype, --marlin-input, --topk, --system cbe)
    data.py, data_r15.py   dựng bộ câu hỏi (CacheBlend §7.1; bộ 5 000 câu)
    judge_batch_build.py   lô chấm giám khảo (chỉ câu trả lời chưa có điểm); rejudge_build.py: chấm lại mù
    r15_table.py, greedy_drop.py, noise_calib.py   tụt so với full, m_full + độ lật nhiễu, hiệu chỉnh cấu hình
    accept_table.py, kvq_verdict.py, quality_rel.py, sig_table.py, xref_check.py   bảng của bộ 350 câu (cũ)
    r3_broken.py, r3_sched_sim.py   vòng 3: đếm câu trả lời hỏng; dự đoán câu dính lỗi đường nhanh prefill
  analysis/        phân tích offline (không GPU)
    make_figures.py  hình của report.html (tự thêm cấu hình mới đo + chấm đủ); CHÚ Ý: xóa hình cũ ngay khi nạp
    analyze.py       rows, judge_verdicts, judge_todo, flips (thư viện chung của các bảng)
    diag_a_*.py, decode_dominance.py, sim_store.py, sim_cbe_store.py, skip_threshold.py, apc_sim.py, analyze_cal.py
  profiling/       đo nút thắt: profile_decode.py, sched_breakdown.py, nsys_*.py, decode_curve.py, p1_layers.py,
                   disk_bench.py, gpu_clock_summary.py (tóm tắt logs/gpu/*.csv: xung SM, nhiệt, công suất, throttle)
tests/           pytest, cùng cấu trúc: tests/bench, tests/cbe, tests/tqgqa, tests/ref
scripts/jobs/    job vast (run_*.sh), mỗi file một lần chạy; gọi bằng infra/remote.py run <tên> -- bash scripts/jobs/run_X.sh
infra/           công cụ máy (script thường, không phải gói; import nhau bằng sys.path tới infra/)
  rent.py          thuê/hủy máy vast; remote.py: push/run/pull/watch/status job (job.sh, autoresume.sh)
  ckpt.py          ghi kết quả append + fsync, resume theo key
  setup_remote.sh  dựng máy idempotent (venv, vLLM ghim, `pip install -e .`, model, nsys, probe PCIe)
  finish_and_destroy.sh, fallback_destroy.sh, credit_guard.py, requeue_bid.sh, wait_rent_run.sh, chain_*.sh
archive/         nguyên mẫu LMCache GĐ1–2a + bản cũ 350 câu, chỉ để tra cứu (không push; riêng blend/ được PUSH_R15=1
                 đẩy về /root/serving-rag/blend/, quality.py và serve2a.py thêm gốc repo vào sys.path cho nó)
results/         số đo thô kèm metadata máy (append, resume được); results/judge/: giám khảo
reports/         phân tích; status.md = nhật ký theo giờ; cbe_mapping.md = sổ nguồn gốc số liệu (nội bộ)
figures/         hình PNG/PDF của report.html
```

## Cài đặt và chạy

- Mỗi venv cài gói của repo một lần: `.venv/bin/python -m pip install --no-deps -e .` (tương tự `.venv-vllm`). Trên
  vast, `infra/setup_remote.sh` bước `project` làm việc này (`uv pip install --no-deps -e .`). Bước này dừng nếu
  thấy `cbe/ tqgqa/ ref/` kiểu cũ ở gốc repo: push không bao giờ xóa file, nên máy đã nhận code trước 2026-11-02
  phải xóa các thư mục đó và `bench/*.py` cũ trước.
- Chạy mọi lệnh từ gốc repo: `python bench/serving/serve2a.py ...`, `python -m bench.quality.data`.
- Test (đủ bộ, cần vLLM):
  `LD_LIBRARY_PATH=$PWD/.venv-vllm/lib/python3.12/site-packages/nvidia/cu13/lib .venv-vllm/bin/python -m pytest -q`
  (117 test qua ngày 2026-11-02, trước và sau khi sắp xếp). `.venv` không có vLLM: 12 test của tests/tqgqa fail vì
  `No module named 'vllm'`.
- Import trong repo luôn theo gói: `from bench.serving import serve2a`, `from bench.common import make_llm`,
  `import tqgqa.plugin`. Riêng infra là `sys.path.insert(0, str(ROOT / "infra"))` rồi `from ckpt import Ledger`.

## Bảng đổi tên 2026-11-02

Đường dẫn cũ vẫn còn trong `results/*` (trường `argv` của dòng `_meta`), `archive/`, và các commit trước 2026-11-02.
Xem lịch sử một file: `git log --follow <đường dẫn mới>`.

| Cũ | Mới |
|---|---|
| `cbe/`, `tqgqa/`, `ref/` | `src/cbe/`, `src/tqgqa/`, `src/ref/` (tên gói không đổi, nên chuỗi `tqgqa.backend` của register_backend vẫn đúng) |
| `bench/test_*.py`, `cbe/test_*.py`, `tqgqa/test_*.py`, `ref/test_*.py` | `tests/{bench,cbe,tqgqa,ref}/test_*.py` |
| `bench/run_*.sh` | `scripts/jobs/run_*.sh` |
| `bench/{common,metrics,guard}.py` | không đổi |
| `bench/{serve2a,tune,tune_table,ragpulse,ragpulse_sample,ragpulse_stats,build_english_stream,text_ab,prompts,workload,gen_similar,tok_per_word,mem_probe}.py` | `bench/serving/` |
| `bench/{quality,data,data_r15,accept_table,r15_table,greedy_drop,noise_calib,judge_batch_build,rejudge_build,kvq_verdict,quality_rel,sig_table,xref_check,r3_broken,r3_sched_sim}.py` | `bench/quality/` |
| `bench/{analyze,analyze_cal,make_figures,diag_a_report,diag_a_altslo,decode_dominance,sim_store,sim_cbe_store,skip_threshold,apc_sim}.py` | `bench/analysis/` |
| `bench/{profile_decode,sched_breakdown,nsys_ranges,nsys_sync,nsys_win,p1_layers,decode_curve,disk_bench,gpu_clock_summary}.py` | `bench/profiling/` |
