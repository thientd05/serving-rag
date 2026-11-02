# Môi trường: laptop, vast.ai, cách đo, resume khi sự cố

Chuyển từ CLAUDE.md ngày 2026-10-23.

## Máy local

- GTX 1650 Mobile 4 GB (sm_75).
- Dùng để viết code, chạy test reference trên model thu nhỏ, biên dịch `-arch=sm_89`. Không dùng để đo hiệu năng.
- Thông số đo 2026-11-02 (`cudaGetDeviceProperties`): 14 SM, L2 1 MB, smem 64 KB/SM, bus 128 bit, băng thông đỉnh lý
  thuyết 192 GB/s. Driver 580.178.04, nvcc 12.0, ncu 2022.4.1.
- **ncu trên laptop (2026-11-02):** chạy không root thì `ERR_NVGPUCTRPERM` (`RmProfilingAdminOnly: 1` trong
  `/proc/driver/nvidia/params`). Máy của ta nên mở được bằng `sudo ncu ...`, hoặc lâu dài bằng
  `options nvidia NVreg_RestrictProfilingToAdminUsers=0` trong `/etc/modprobe.d/` rồi khởi động lại (NVIDIA:
  https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-nsightcompute). Chưa thử, vì cần mật
  khẩu sudo. Số đo sm_75 không thay được số đo L4 sm_89.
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
  tải ~55 phút ở 2–3 MB/s, đêm trước cùng máy 4 phút 39 s (`logs/tune.log`; `logs/diaga.log` đã xóa 2026-11-02).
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

## Máy L4 có quyền host để chạy ncu (khảo sát 2026-11-02 ~10:05; giá thay đổi, kiểm lại trang chính thức trước khi thuê)

ncu cần quyền đọc bộ đếm hiệu năng: root trong một VM có driver riêng (hoặc `NVreg_RestrictProfilingToAdminUsers=0`), không
được trong container trên host người khác (lỗi `ERR_NVGPUCTRPERM`; NVIDIA:
https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-nsightcompute).

| Lựa chọn | Kiểu máy | Giá 1× L4 | ncu | Ghi chú / nguồn |
|---|---|---|---|---|
| vast L4 (hiện tại) | docker | $0.10–0.50/h | **bị chặn** (đo 2026-10-15) | `vastai search offers 'gpu_name=L4 vms_enabled=true'` 2026-11-02: **không có L4 nào bật VM** |
| vast sm_89 bật VM (không phải L4) | "VM" | RTX 4060 Ti $0.111 (JP), RTX 4000 Ada $0.241 (HU), RTX 4090 $0.298 (US) | không chắc: lần thử 2026-10-15 offer "VM" vẫn chạy docker, ncu bị chặn | khác số SM / băng thông với L4 ⇒ tối ưu kernel có thể không chuyển sang L4 |
| Google Cloud g2-standard-4 | VM, root | on-demand $0.707/h (us-central1); spot ~$0.28/h (động) | được (VM tự cài driver) | https://cloud.google.com/products/compute/pricing/accelerator-optimized ; cần tài khoản trả tiền + xin quota GPU (mặc định thường 0); credit dùng thử $300 / 90 ngày; **tài khoản Free Trial chưa nâng cấp: không gắn GPU, không xin tăng quota**; nâng cấp lên Paid thì mở khóa, credit còn lại vẫn dùng cho dịch vụ thuộc trial trong 90 ngày (tài liệu chính thức, đọc 2026-11-02: https://docs.cloud.google.com/free/docs/free-cloud-features; GPU có trừ vào credit không: trang không nói rõ, kiểm trên hóa đơn sau lần chạy đầu); **đăng ký Free Trial từ Việt Nam đòi nạp trước tối thiểu 800 000 VND, KHÔNG hoàn lại**, để chống tạo nhiều tài khoản lấy $300 (người dùng báo lại 2026-11-02 ~15:00; thay cho ghi chú "hoàn lại khi hết trial" trước đó cùng ngày). Có thể khoản này được cộng vào số dư tài khoản (forum: https://discuss.google.dev/t/i-need-help-with-the-pre-payment/295408 , chưa có trang chính thức cho Cloud) ⇒ nếu đúng thì dùng được để trả tiền GPU; kiểm trên trang Billing sau khi nạp |
| AWS g6.xlarge | VM, root | on-demand $0.805/h (us-east-1); spot ~$0.60 (một nguồn) | được | https://jarvislabs.ai/blog/l4-gpu-price , https://getdeploying.com/gpus/nvidia-l4 ; quota GPU mặc định 0 |
| TensorDock | VM KVM, root, GPU passthrough | ~$0.23–0.34/h (trang tổng hợp, **chưa đối chiếu trang chính thức**) | *khả năng cao* được (VM riêng) | https://computeprices.com/compare/tensordock-vs-vast , https://www.runpod.io/articles/comparison/runpod-vs-tensordock |
| Seeweb / UpCloud | cloud server | $0.424 / $0.637/h | chưa rõ (cần xác nhận là VM) | https://computeprices.com/gpus/l4 (cập nhật 2026-11-01) |
| Jarvis Labs | (có lẽ container) | $0.29–0.44/h | chưa rõ | như trên |
| Scaleway / OVHcloud | VM | $0.877 / ~$0.91–1.00/h | được | như trên, https://gputracker.dev/provider/ovhcloud |

Credit vast không dùng được ở nền tảng khác.

### TensorDock: cách dùng (đọc tài liệu chính thức 2026-11-02, chưa thuê lần nào)

- **2026-11-02 ~14:50: TensorDock đóng đăng ký tài khoản mới.** JS của dashboard.tensordock.com có dòng "Sign ups are
  temporarily disabled … New account creation is paused right now". Nút "Get in touch" trỏ tới
  https://lightning.ai/lightning-cloud, trang này trả 404 (người dùng gặp). Bối cảnh: Voltage Park mua TensorDock 3/2025
  (https://voltagepark.com/blog/voltage-park-acquires-tensordock-expanding-gpu-cloud-services-for-ai-and-machine-learning),
  rồi sáp nhập với Lightning AI (https://voltagepark.com/blog/lightning-ai-voltage-park-merger-to-create-the-first-cloud-built-for-ai).
  ⇒ Hiện không dùng được TensorDock. Phần dưới chỉ còn giá trị khi họ mở lại đăng ký.

- Nạp tiền qua Stripe, số dư trừ dần theo mức dùng (https://docs.tensordock.com/llms-full.txt). Trang CPU ghi "start with
  $5" và nói có KYC (https://tensordock.com/cloud-cpus). API tạo máy đòi số dư ≥ $1, ổ đĩa ≥ 100 GB, bắt buộc SSH key
  (https://dashboard.tensordock.com/api/docs/instance-creation). Tính theo giây hay theo giờ, máy dừng có tính tiền
  đĩa không: tài liệu không nói.
- Chọn location có nhãn "Core Compute": có IP riêng, không cần port forward. Location khác phải forward một cổng tới 22.
  User mặc định `user`. Key thêm ở tab Secrets (type "SSH Key"). Image `ubuntu2404`, driver NVIDIA đã cài và bị khóa
  phiên bản; tài liệu không nói CUDA toolkit có sẵn hay không.
- Giá GPU (`price_per_hr`) tách riêng với vCPU/RAM/đĩa. `GET /api/v2/locations` không có token thì trả danh sách rỗng
  ⇒ phải có tài khoản mới biết hiện có L4 hay không. Giá L4 ~$0.23–0.34/h chỉ là số của trang tổng hợp.
- **ncu chạy được hay không: giả thuyết** (VM KVM có driver riêng, `user` có sudo). Tài liệu không nói gì về bộ đếm hiệu
  năng. Kiểm bằng `sudo ncu --section SpeedOfLight` trên một kernel vector-add ngay sau khi máy lên; fail thì xóa máy.

### Kiểm định uy tín (2026-11-02 ~10:15; người dùng ưu tiên ổn định, chắc chắn chạy được, tránh nạp dư)

- **TensorDock** — rẻ nhưng **rủi ro**: marketplace, không cam kết uptime (https://deploybase.ai/articles/tensordock-vs-runpod);
  Trustpilot 2026 có phàn nàn VM sập, không khởi động được 2 ngày, hỗ trợ chậm (https://www.trustpilot.com/review/tensordock.com);
  bị Voltage Park mua 3/2025, phục hồi "không đều" (https://www.thundercompute.com/blog/tensordock-alternatives, nguồn đối
  thủ); review khác cho 4.1/5, uptime 99.1 % host data-center (https://www.gpucloudlist.com/en/blog/tensordock-review-cheapest-h100).
  Mức nạp tối thiểu: chưa tìm thấy.
- **Google Cloud** — uy tín cao, VM thật; **ncu trên L4 ở GCP đã có người làm** (g2-standard-16 L4, cần `sudo modprobe` bật bộ
  đếm: https://huggingface.co/datasets/rtferraz/cuda-kernel-engineering/blob/main/01-vector-add/README.md). Trả sau theo giờ
  (không có mức nạp tối thiểu ⇒ không dư). **Rủi ro chính: quota GPU** tài khoản mới = 0, xin tăng có thể mất 24–48 h hoặc
  bị từ chối tự động (https://discuss.google.dev/t/stuck-requesting-l4-gpu-quota-verified-personal-account-directed-to-sales-sales-refuses/186968 ,
  https://discuss.google.dev/t/cloud-run-gpu-quota-not-activated-after-50-hours-on-paid-account/323795); trial $300 không gắn
  GPU khi chưa nâng cấp tài khoản.
- **AWS** — uy tín cao, VM thật, trả sau; quota "Running On-Demand G and VT instances" mặc định 0, phải xin (thời gian chưa
  rõ) (https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html). $0.805/h.
- **Scaleway / OVHcloud** — nhà cung cấp châu Âu lâu năm, VM; ~$0.88–1.00/h; một số GPU Scaleway cần xác minh danh tính
  (KYC 1–2 ngày), quota theo tổ chức (https://www.scaleway.com/en/docs/organizations-and-projects/organization/organization-quotas/).
- **RunPod / Jarvis Labs / Modal** — container/pod ⇒ bộ đếm do driver host quyết định, mặc định bị chặn
  (https://docs.lium.io/pod-users/gpu-profiling) ⇒ không chắc chạy được ncu.
