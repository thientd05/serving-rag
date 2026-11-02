# Lịch sử dự án (các mốc chính)

Mỗi dòng là một mốc đã hoàn tất kèm nơi lưu chi tiết. Nhật ký theo giờ: `reports/status.md` (từ 2026-10-31). Rút gọn
2026-11-02 khi xóa các pha cũ; bản đầy đủ: `git show 682f7f0:docs/history.md`.

## Phần mở rộng: CacheBlend trên Qwen3-30B-A3B (2026-10-15 → 10-17, `reports/cacheblend.md`)

- **2026-10-15/16:** dựng CacheBlend trên vLLM 0.31 + LMCache 0.5.6 (đã xóa khỏi repo); Qwen3-30B-A3B mất 0.04–0.07 F1
  ở r = 0.16 trên bộ 350 câu; Mistral-7B (model của paper) giữ ≤ 0.02 cùng harness.
- **2026-10-16:** chẩn đoán trên model nhỏ (sink giả, mask dưới-phải, độ nhạy của Qwen3 với sai lệch K); trên 30B mask
  chính xác lấy lại ~0.02 F1; chốt cái giá (`reports/cacheblend.md` phần A).
- **2026-10-17:** các phương pháp khác (ProphetKV, EPIC, gradual, APE, khử sink) không hơn HKVD exact có ý nghĩa; khảo
  sát model thay thế (phần C).
- **2026-10-22:** engine `src/cbe/` (CacheBlend riêng trên vLLM, không LMCache).

## Dự án hiện hành: bốn vòng (`PLAN.md`)

- **2026-10-23:** SLO và nguồn (`reports/slo_sources.md`).
- **2026-10-30/31:** bộ chất lượng 5 000 câu (`bench/quality/data_r15.py`); workload RAGPulse chữ tiếng Anh
  (`reports/workload_mix.md`).
- **2026-10-31 (vòng 0):** tune full xong: đạt 0.354 / trượt 0.386 req/s, nút thắt decode băng thông
  (`reports/tune_full.md`).
- **2026-11-01 (vòng 1):** đo #1–#6, #1.1, #1.2 trên 5 000 câu; nhiễu m_full 0.48 %; #7 (CacheBlend trên cbe) lỗi cài
  đặt ⇒ #7–#10 hoãn (`reports/greedy.md`).
- **2026-11-02 03:28 (vòng 2):** tune #1.1 xong: không cờ nào cải thiện, đạt 0.229 / trượt 0.25 req/s
  (`reports/tune_c11.md`).
- **2026-11-02 (vòng 3, phần không cần host):** kernel gom nhóm GQA `src/tqgqa/` ⇒ bước decode 103 → 52 ms; + max_num_seqs
  32 ⇒ đạt 0.545 / trượt 0.648 req/s (+54 % so với full); bỏ W4A8 FP8; vá lỗi đường nhanh prefill TurboQuant của vLLM
  (`reports/round3.md`). Giai đoạn ncu hoãn: chưa thuê được VM L4 có quyền host.
- **2026-11-02 chiều:** sắp xếp thư mục (`docs/repo.md`); xóa LMCache; xóa mọi kết quả / log / code / kế hoạch không còn
  dùng (`docs/decisions.md` mục cuối).
