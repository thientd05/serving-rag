# Nguyên mẫu LMCache (GĐ1–2a, 2026-10-15 → 2026-10-19): cất để tham khảo, không dùng nữa

Engine chính là `cbe/` trên vLLM 0.31. Thư mục này giữ lại để tra cứu khi cần:

- `third_party/LMCache`: LMCache v0.5.6 @ `3e11e10`, source để đối chiếu `file:line`.
- `blend/`: các bản vá LMCache (`patch.py`, `fix2a.py`) và engine chẩn đoán phương pháp (`engine.py`: HKVD / EPIC /
  ProphetKV / APE), kèm test của chúng.
- `bench/`: script chạy và phân tích của nguyên mẫu (`run_*.sh`, `serve_sim.py`, `lazy_bench.py`, `est_store.py`,
  `analyze2a.py`, ...).
- `reports/`: báo cáo của nguyên mẫu (`weaknesses.md`, `p2a.md`, `bottlenecks.md`, `handoff*.md`, báo cáo GĐ1).
- `cbe/test_cbe_vs_fix2a.py`: test cũ chứng minh `cbe.blend_rows` bằng `fix2a.blend_rows` tuyệt đối. Thay bằng
  `cbe/test_ref.py`, test so với bản tham chiếu `ref/`.

Số đo thô vẫn nằm ở `results/` (Ledger, kèm metadata máy). Sổ nguồn gốc số liệu: `reports/cbe_mapping.md` (nội bộ).
Code ở đây import theo đường dẫn cũ (`blend.*`, `bench.*`); muốn chạy lại phải đặt về chỗ cũ.
