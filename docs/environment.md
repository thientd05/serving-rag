# Môi trường: laptop, vast.ai, cách đo, resume khi sự cố

Chuyển từ CLAUDE.md ngày 2026-10-23.

## Máy local

- GTX 1650 Mobile 4 GB (sm_75).
- Dùng để viết code, chạy test reference trên model thu nhỏ, biên dịch `-arch=sm_89`. Không dùng để đo hiệu năng.
- Môi trường Python:
  - `.venv`: phân tích và vẽ hình (matplotlib, pillow, cài 2026-10-23).
  - `.venv-vllm`: vLLM 0.31.0 để đọc source. Không chạy được trên laptop vì thiếu `libcudart.so.13`.

## vast.ai

- CLI `vastai`, SSH key `~/.ssh/vast`, lệnh destroy cần `-y`.
- `infra/rent.py` có các profile:
  - `dev`: L4 rẻ nhất.
  - `pcie`: L4 có PCIe ≥ 20 GB/s.
  - `proxy`: sm_89 rẻ nhất, chỉ để kiểm tra tính đúng, không lấy số liệu.
- Mặc định thuê interruptible.
- **Máy chuẩn:** 151023 (Brazil), dự phòng 94602 (Utah) (`docs/decisions.md`).
  - Thuê: `python3 infra/rent.py up dev --machine 151023 94602`.
  - Khi cả hai đang bị thuê: `infra/wait_rent_run.sh NAME MAX_MIN "151023 94602" -- CMD` thử lại mỗi 2 phút, thuê được
    thì chạy job và tự hủy máy.
- **Băng thông tính tiền theo GB** (`inet_down_cost`, $/GB). Mỗi lần thuê phải tải ~21 GB (model + môi trường), nên phải
  tính chi phí GPU cộng chi phí tải xuống. Ví dụ 2026-10-23: Texas 154371 $0.02/GB, tức ~$0.42 mỗi lần thuê, gấp nhiều lần
  phí GPU của các job ngắn. Brazil 151023 $0.0026, Czechia $0.0013, Iowa 154909 miễn phí. Profile `cheap` lọc
  `inet_down_cost ≤ 0.005`; `rent.py search` in ra ước tính phí tải mỗi lần thuê.
- **Tải model luôn dùng token HuggingFace** (người dùng 2026-10-31): token ở `~/.cache/huggingface/token` trên laptop,
  `infra/remote.py push` chép sang `/root/.cache/huggingface/token` (mode 600, qua stdin ssh). Không token: 2026-10-31
  tải ~55 phút ở 2–3 MB/s, đêm trước cùng máy 4 phút 39 s (`logs/tune.log`, `logs/diaga.log`).
- **Driver:** vLLM 0.31 cần CUDA 13 (driver ≥ 580). Các máy driver 550 / CUDA 12.4 (vd. Ireland 27440) không dùng được
  (kiểm 2026-10-23).

## Đo trên vast L4 docker (2026-10-15, host Utah 49883396)

- **Bị chặn:** ncu (`ERR_NVGPUCTRPERM`, driver đặt `RmProfilingAdminOnly=1`), `nsys --gpu-metrics-devices`,
  `nvidia-smi -lgc` và `-pl`.
- **Chạy được:** `nsys -t cuda --sample=none`, CUDA events, compute-sanitizer, cuobjdump, `nvidia-smi --query-gpu`,
  pinned memory 8 GB.
- **Số đo:** H2D 25.4 GB/s, D2H 22.6 GB/s, kernel copy trong VRAM 231 GB/s. RAM container khoảng 54 GB,
  `/dev/shm` 12 GB.
  - Host pcie 56133769 (Utah): cgroup `memory.max` 54 GiB (listing vast ghi 25 GB, sai; kiểm 2026-10-16).
- **Throttle theo từng máy:**
  - Máy Utah 109523 throttle nhiệt khi tải kéo dài: SM 270–600 MHz, 88–91 °C, cờ 0x20 (2026-10-18, cả Fig. 14 GĐ1).
  - Máy Brazil 151023 không throttle: PCIe 26.8 GB/s, cgroup 31.9 GiB.
  - Máy 94602 (2026-10-23, `logs/gpu/quality-full_sep-sA*.csv`): chỉ chạm trần công suất 72 W (cờ 0x4), SM
    1200–1365 MHz, ≤ 79 °C, không có cờ nhiệt.
  - **Luôn kiểm cột `clocks_event_reasons` trong `logs/gpu/*.csv` trước khi tin số thời gian.**
- **Không dựa vào ncu:** offer "VM" 4090 trên vast cũng chạy dạng docker, vẫn bị chặn ncu. Thay bằng `nsys` + CUDA
  events + roofline tự tính + `cuobjdump -sass` + `cudaOccupancy*`.
- **Không khóa được xung nhịp** (L4 giới hạn 72 W). Quy trình đo: warmup, chạy xen kẽ A/B, báo trung vị + p10/p90, ghi
  log xung nhịp và công suất song song.
- **PCIe khác nhau giữa các host** (Czechia khoảng 6–12 GB/s, Utah khoảng 24 GB/s). Mọi kết quả liên quan PCIe phải ghi
  kèm băng thông đo được.
- Một số host bắt buộc `--onstart-cmd` sửa quyền `/root/.ssh` (`rent.py` đã có sẵn).

## Resume khi có sự cố (2026-10-15)

- **`remote.py run NAME -- CMD`:** push code, chạy job tách khỏi SSH (`setsid nohup`), job tự retry 3 lần.
- **`pull` / `watch --every 5 --down`:** kéo `results/` + `logs/` về laptop, không xóa gì. `pull` có `--update` để không
  ghi đè file mới hơn.
- **`infra/credit_guard.py`** (2026-10-16, chạy `setsid nohup` trên laptop): pull 10 phút/lần; credit ≤ $0.75 thì pull
  lần cuối rồi destroy mọi máy.
- **`infra/finish_and_destroy.sh ID JOB [--rc0]`:** job xong thì pull, kiểm đủ file rồi hủy máy. Script này chạy trên
  laptop, nên tắt laptop thì nó dừng.
- **Autostop:** job xong mà không còn job nào chạy thì sau 20 phút máy tự `vastai stop` bằng key riêng của instance
  (docs vast: [FAQ instances](https://docs.vast.ai/guides/reference/faq/instances)). Stop giữ dữ liệu nhưng vẫn tính
  phí lưu trữ.
- **Đã kiểm trên vast thật (2026-10-18):** máy interruptible bị dừng, `vastai start` thì onstart chạy `autoresume.sh`,
  job chạy tiếp từ Ledger. Mã thoát 3 (invariant `bench/guard.py`) không retry. `finish_and_destroy.sh ID JOB --rc0`
  không hủy máy khi rc ≠ 0.
