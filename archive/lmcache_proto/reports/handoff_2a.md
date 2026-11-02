# HANDOFF #3: giai đoạn 2a — vá LMCache + đo lại làm mốc cho 2b (viết 2026-10-18)

Bạn là Claude Code tiếp quản dự án `serving-rag`. **Người dùng đang ngủ và sẽ không trả lời. KHÔNG hỏi gì, không dừng
chờ xác nhận, không dùng AskUserQuestion.** Nếu bạn treo thì máy GPU cũng treo theo và tốn tiền. Mọi chỗ phải chọn:
- Tự chọn theo §1 và §5, ưu tiên phương án rẻ nhất mà vẫn đúng kế hoạch.
- Ghi quyết định kèm lý do vào `reports/status.md`, rồi làm tiếp.

Trả lời bằng tiếng Việt. Đọc theo thứ tự rồi làm:
1. File này.
2. `CLAUDE.md` ("Quy tắc bắt buộc").
3. `PLAN.md` §2a: danh mục lỗi, invariant, ngân sách.
4. `reports/weaknesses.md` §A–C.
5. `reports/bottlenecks.md`.
6. `reports/handoff.md` §4 và §7 (bẫy đã gặp).
7. Dòng cuối của `reports/status.md`.

## 0. Trạng thái lúc bàn giao

- Không có máy vast, tiến trình nền hay báo thức nào. Credit **$6.92** (2026-10-18).
- Test local: `CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q ref/ blend/` → 58 passed.
- Chưa viết code nào của 2a. Có sẵn `bench/sim_store.py` + `results/sim_store_2026-10-18.txt` (dùng cho invariant I5).

## 1. Quyết định đã chốt (người dùng giao toàn quyền chọn, tối ưu cho credit còn lại)

- **Vá LMCache như PLAN §2a**, không tự viết connector. Không đề xuất lại phương án khác.
- **Dừng khi xong 2a hoặc khi credit gần hết.** `infra/credit_guard.py --min 0.75` pull rồi hủy mọi máy.
- **Chạy tiếp từ kết quả gần nhất, không chạy lại thứ đã xong** (Ledger của `infra/ckpt.py`; `remote.py push` gửi
  `results/` của laptop lên trước).
  - Nếu một bản vá làm số đo đã xong mất hiệu lực: không chạy lại. Ghi `invalidated_by=<bản vá>` vào status/báo cáo,
    rồi đi tiếp.
  - Smoke trước mỗi bước dài là để chuyện này gần như không xảy ra.
- Memory của người dùng vẫn áp dụng:
  - Căn cứ cho mọi quyết định.
  - Tối thiểu trước.
  - Chạy tới gần hết credit.
  - Báo thức 20 phút.
  - Báo F1 và giám khảo cạnh nhau.
  - Job xong là pull rồi hủy máy ngay.
- Quy tắc 6 của CLAUDE.md ("báo trước khi thuê"): chỉ cần **ghi thông báo** vào chat + status. Không chờ trả lời.

| Điểm | Chọn | Lý do |
|---|---|---|
| Kho KV Fig. 14 | CPU RAM, mục tiêu 40 GB. Đọc cgroup `memory.max` của container và để lại ≥ 12 GiB cho process; không đủ thì 24 GB | Rẻ, không cần A21. Mô phỏng 40 GB: MuSiQue 32%, 2Wiki 65% chunk-hit |
| Bộ dữ liệu Fig. 14 | **MuSiQue** (so trước/sau với giai đoạn 1). 2Wiki chỉ khi credit còn ≥ ước tính bước đó + $0.75 | Ngân sách §5 |
| Mức tải Fig. 14 | 0.6 / 0.9 / 1.2 cho cả 3 hệ; thêm 1.5 chỉ cho blend nếu capacity blend > 1.0 | Bớt điểm vô ích sau bão hòa (full bão hòa ở ~0.9, `reports/bottlenecks.md` §2) |
| Máy | Một máy profile `pcie` cho mọi bước, kể cả gỡ lỗi (tránh setup hai lần). On-demand, trừ khi interruptible rẻ hơn ≥ 25% | Chạy đêm không người trông; autoresume khi máy interruptible resume chưa từng được kiểm |
| Invariant vỡ khi đang chạy | Giữ máy tối đa 30 phút để vá + chạy tiếp; quá thì pull, hủy, vá trên laptop, thuê lại | Hủy rồi thuê lại tốn ~0.3 h setup |

## 2. Thứ tự làm

**A. Laptop, 0 giờ GPU. Làm hết trước khi thuê** (PLAN §2a.3, bước 1–6):
1. Cài LMCache source-only vào `.venv` (`NO_NATIVE_EXT=1`, `third_party/LMCache/AGENTS.md`).
2. Viết test CPU.
3. Vá A14, A5, A16, A17, A18–A20, A10b, A22, B12 trong `blend/patch.py`.
4. Viết B6, B1/B2, B13s.
5. M1–M4 + `bench/guard.py` (I1–I5, thoát mã 3).
6. `job.sh` không retry khi mã 3. Script 2a dừng ở lỗi đầu tiên.
7. `rent.py` kiểm RAM.
8. Thêm pattern `GUARD` vào `infra/watch_events.sh`.
9. Viết sẵn mọi script G1–G7 (resumable) **trước khi thuê**.

**B. Kiểm hai lớp bảo vệ** trước khi thuê:
- Chạy thử `infra/credit_guard.py` (dry: một vòng đọc credit) và cú pháp `finish_and_destroy.sh`.
- Nếu bị chặn quyền: dùng phương án dự phòng:
  - `remote.py run … --autostop stop`: máy tự stop sau 20 phút không có job.
  - Báo thức 20 phút tự pull + destroy (§3b) thay cho hai script.
  - Ghi rõ vào status.

**C. GPU:** chạy G1 → G7 theo thứ tự PLAN §2a.3. Mỗi bước dài có smoke 30–50 request với đủ invariant ngay trước nó.
Bước sau chỉ chạy khi bước trước qua.

## 3. Báo thức (đặt ngay khi có máy; xóa hết khi không còn máy)

### 3a. Chuông sự kiện: Monitor tool

Chạy suốt thời gian có máy:
- `WATCH_ID=<id> bash infra/watch_events.sh <job> 120`. Đổi job thì đặt lại.
- `tail -F logs/credit_guard.log logs/finish.log`.

| Sự kiện | Dấu hiệu | Xử lý (tự làm, không hỏi) |
|---|---|---|
| Bước/job xong | `JOBDONE rc=0`, `batch finished`, dòng `[<job> <time>]` | Pull, kiểm số, ghi status, khởi động bước tiếp |
| Job lỗi | `JOBDONE rc≠0`, `STEP FAILED`, `Traceback`, `OOM`, `Killed` | Đọc log, vá, chạy tiếp từ Ledger (cửa sổ 30 phút, §1) |
| Invariant vỡ | dòng `GUARD …` (mã 3) | Như trên |
| Máy có vấn đề | `INSTANCE <status>` khác running, SSH không vào được > 10 phút | `rent.py status`. Bị stop: `vastai start` một lần. Không lên trong 15 phút: hủy, thuê máy mới, push, chạy tiếp |
| Credit thấp | `credit_guard` báo pull/destroy | Xác nhận 0 máy (`rent.py status`), xóa báo thức, viết báo cáo |
| `finish_and_destroy` | `logs/finish.log`: "destroying" / "MISSING" | MISSING: pull lại tới khi đủ rồi mới hủy |

### 3b. Báo thức định kỳ 20 phút: CronCreate `13,33,53 * * * *`

Mỗi lần dậy:
1. `rent.py status`, tiến độ (số dòng Ledger mới), credit.
2. Grep log tìm "Double unpin", "Failed to batched allocate", "skip blend", "Mismatch in tokens".
3. Kiểm Monitor còn sống; chết thì đặt lại.
4. Phát hiện máy đang chạy mà không có job nào trong 20 phút: pull, hủy.
5. Ghi một dòng `- <giờ VN> — [báo thức] …` vào `reports/status.md`.

Không còn máy thì xóa cron.

## 4. Báo cáo cuối (khi xong hoặc hết credit)

- `reports/bottlenecks.md` viết lại từ nsys mới (nếu G6 đã chạy).
- `reports/p2a.md`:
  - Lỗi nào đã vá, cách kiểm.
  - Bảng trước/sau.
  - Fig. 12 / 14 / 15c.
  - Tỉ lệ trúng so với mô phỏng.
  - Chất lượng khi phục vụ: F1 + giám khảo (memory `eval-correctness-flips`).
  - **Bước nào chưa làm và vì sao.**
- Cập nhật CLAUDE.md (trạng thái, ngày), `reports/weaknesses.md` (lỗi mới, đính chính).
- Tin nhắn cuối cho người dùng: bảng ngắn dễ hiểu + credit còn lại + xác nhận 0 máy, 0 báo thức, 0 tiến trình nền.

## 5. Ngân sách và cắt giảm khi thiếu credit (tự áp dụng)

Ước tính PLAN §2a.5: ~10–12.5 h L4 cho MuSiQue (≈ $3.4–5.3); credit dùng được ~$6.2.
- **Trước mỗi bước GPU:** ước tính chi phí (giờ × giá máy hiện tại). Không đủ credit để làm xong thì vẫn chạy (resumable),
  nhưng chọn thứ tự để phần quan trọng xong trước.
- **Ưu tiên:**
  1. Ổn định và đúng: A14, A5, A16, A17, A18–A20, A10b, A22, B12.
  2. G3 hồi quy chất lượng.
  3. Fig. 14 MuSiQue.
  4. G5 TTFT theo r.
  5. B6.
  6. G6 nsys.
  7. B1/B2, B13s.
  8. Fig. 15c.
  9. 2Wiki.
- **Giới hạn gỡ lỗi trên GPU:** mỗi bản vá tối đa 45 phút GPU. B6 tối đa 1.5 h. Quá hạn mà chưa chạy: tắt bản vá đó
  (cờ env, mặc định = hành vi LMCache), ghi vào status/báo cáo là "chưa xong", đo phần còn lại.
- Máy không được ngồi không trong lúc bạn viết code dài. Việc vá > 30 phút thì pull, hủy, vá trên laptop, thuê lại.
- Số paper và số của ta luôn tách bạch. Ước tính ghi rõ là ước tính. Bước bị bỏ qua thì nói thẳng.
