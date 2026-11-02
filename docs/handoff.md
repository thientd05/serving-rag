# Bàn giao phiên (cập nhật 2026-11-02 15:50)

Đọc file này trước, rồi các file ở §2. Trả lời người dùng bằng tiếng Việt. Bản bàn giao cũ (các phiên 2026-10-23 →
11-02): `git show 682f7f0:docs/handoff.md`.

## 1. Trạng thái

- **Không máy, không job.** Máy cuối 58622084 (vast, máy 139089 HK) hủy 2026-11-02 13:57; credit lúc đó $2.43. Lớp nền
  có thể còn: `infra/credit_guard.py` (vô hại khi không có máy).
- **Vòng 0, 1 (trừ #7–#10 hoãn), 2 xong; vòng 3 đang làm dở.** Cấu hình đang tối ưu: TQ 4-bit + TQGQA (fp16) +
  max_num_seqs 32 (đạt 0.545 / trượt 0.648 req/s, +54 % so với full; `reports/round3.md` §10–11). Phần mở rộng
  CacheBlend: `reports/cacheblend.md`.
- **Repo vừa dọn (2026-11-02 chiều):** cấu trúc mới + cài đặt (`docs/repo.md`; mỗi venv `pip install --no-deps -e .`);
  LMCache đã xóa; mọi thứ của bộ 350 câu (trừ phần mở rộng) và các pha cũ đã xóa (`docs/decisions.md` mục cuối).
  **Chưa chạy trên GPU sau khi dọn.**

## 2. Việc tiếp theo (cần người dùng)

1. **Giai đoạn ncu của vòng 3** cần VM L4 có quyền host (ncu bị chặn trong docker vast). Đề xuất: GCP g2-standard-4,
   cần tài khoản + quota GPU; các nền tảng đã xét và vướng mắc: `docs/environment.md`. Chuẩn bị không tốn GPU: script
   dựng VM + script ncu cho `_tq_decode_stage1_gqa`.
2. Lần thuê đầu sau khi dọn: smoke trước job chính (setup, `pytest tests/tqgqa`, một probe serve2a ngắn), và so
   `results/env/<id>.json` (phiên bản torch / vLLM) với lần trước vì bước cài đã bỏ lmcache.
3. Lần thuê vast kế tiếp: microbench tile Marlin MoE ở shape decode (PLAN.md vòng 3; `docs/decisions.md` "Rẻ nhất
   trước", 2026-11-02). Script chưa viết.
4. Sau ncu: thứ tự cuối vòng 3 (`docs/decisions.md`, mục "Thứ tự cuối vòng 3") rồi đo chính thức + giám khảo một lần.

## 3. Đọc để lấy lại bối cảnh

1. `CLAUDE.md` (quy tắc + chỉ đường), memory `MEMORY.md` (nạp tự động).
2. `docs/decisions.md`, `PLAN.md`.
3. `reports/round3.md` (§3–§12), `reports/tune_c11.md`, `reports/greedy.md`, `reports/tune_full.md`,
   `reports/slo_sources.md`.
4. `docs/environment.md`, `docs/repo.md`, `reports/status.md` (các dòng cuối).
5. `report.html` (hình sinh bằng `bench/analysis/make_figures.py`, không vẽ bằng HTML).

## 4. Cách làm việc người dùng muốn

- Căn cứ cho mọi thứ: paper / URL, `file:line`, hoặc file trong `results/`; giả thuyết ghi rõ là giả thuyết. Báo lỗi
  của chính mình thẳng thắn, kèm chi phí.
- Người dùng chất vấn kỹ lập luận thống kê: giải thích bằng ví dụ có số; quy tắc chốt trước khi đo, không đổi sau khi
  thấy kết quả.
- Câu hỏi của người dùng không phải lệnh: chỉ trả lời, không tự chạy / dừng job.
- Báo trước khi thuê; job xong tự kéo kết quả và hủy máy. Gộp thí nghiệm vào một lần thuê. Mỗi bước có giá trị:
  commit + push ngay, message ghi lý do / lỗi / cách sửa.

## 5. Bẫy đã gặp

- `pkill -f "<chuỗi>"` tự giết shell nếu chuỗi có trong lệnh: dùng `ps -eo pid,args | grep "[x]..."` rồi `kill`. Dừng
  script nền phải giết cả nhóm tiến trình.
- `setsid nohup ... &` in "Done" ngay; kiểm tiến trình con bằng `ps`.
- Tìm máy vast: thêm `verified=any` (máy rẻ HK/MY là unverified); `vastai destroy` cần `-y`; máy dừng vẫn tính phí đĩa.
- `remote.py run` chỉ chuyển AUTOSTOP / AUTOSTOP_MIN / JOB_TRIES sang máy: biến khác phải nằm trong lệnh (`env X=1 ...`).
- `remote.py status` chậm > 120 s khi nhiều job ⇒ watcher đọc marker `jobs/<J>.done` qua ssh.
- Push không xóa file trên máy: máy đã nhận code trước 2026-11-02 phải xóa `cbe/ tqgqa/ ref/` cũ ở gốc
  (`setup_remote.sh` bước `project` dừng nếu thấy).
- `bench/analysis/make_figures.py` xóa hình cũ ngay khi được nạp: không chạy top-level của nó để "kiểm import".
- Dòng log "sanity" in TRƯỚC probe của chính cấu hình đó; dựng bảng từ ledger, không ghép dòng log bằng mắt.
