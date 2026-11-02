# serving-rag

Tăng tối đa thông lượng phục vụ RAG dưới SLO cho Qwen3-30B-A3B W4A16 trên một GPU L4, đứng trên vLLM 0.31.

- Báo cáo: `report.html` (hình trong `figures/`, sinh bằng `bench/analysis/make_figures.py`).
- Kế hoạch: `PLAN.md`. Quyết định: `docs/decisions.md`. Cấu trúc repo, cài đặt, chạy test: `docs/repo.md`.

```
src/            phần mở rộng vLLM (cbe, tqgqa, ref)
bench/          harness đo: serving/ quality/ analysis/ profiling/
tests/          pytest
scripts/jobs/   job trên máy thuê
infra/          thuê máy, đẩy/chạy/kéo job, ghi kết quả resume được
results/        số đo thô kèm metadata máy
reports/        phân tích
```

Cài đặt: `python -m pip install --no-deps -e .` (phiên bản phụ thuộc ghim trong `infra/setup_remote.sh`).
