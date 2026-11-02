# L4: nhiệt, xung nhịp, sai khác giữa máy, và cơ hội đóng góp vLLM (2026-10-30)

Sổ nội bộ. Số của ta và số/khẳng định của người khác (issue/PR vLLM) được tách riêng.

## 1. Số đo của ta

Nguồn: `results/gpu_clock_summary_2026-10-30.txt` (sinh bằng `bench/profiling/gpu_clock_summary.py` từ 230 file `logs/gpu/*.csv`,
chỉ lấy mẫu có util ≥ 50 %). Log GPU ghi giờ UTC.

| Chế độ | Số file (≥ 200 mẫu) | SM trung vị (min / trung vị / max theo file) | Công suất trung vị | Nhiệt độ max |
|---|---|---|---|---|
| Throttle nhiệt (cờ 0x20 > 30 % mẫu) | 19 | 300 / 555 / 1260 MHz | 49.6 W | 89–91 °C |
| Trần công suất (cờ 0x4 ≥ 95 % mẫu) | 140 / 162 file không throttle nhiệt | 1110 / 1268 / 1905 MHz | 71.2 W | 50–85 °C |

- Không file nào có cờ HW slowdown / power brake (0x8, 0x80).
- Toàn bộ log throttle nhiệt thuộc máy Utah 109523: Fig. 14 GĐ1 (2026-10-15) và G3 (2026-10-17 18:59–19:51 UTC =
  2026-10-18 01:59–02:51 giờ VN, `reports/status.md:149`). Trong cùng một lần chạy, TTFT tăng từ 0.24 lên 0.6 s
  (`reports/status.md:149`).
- **Trạng thái bình thường của L4 khi chịu tải là chạm trần 72 W**: SM khoảng 1.2–1.3 GHz, tức khoảng 62 % xung boost
  2040 MHz. Xung bộ nhớ giữ 6 251 MHz.
- Ta chưa có phép A/B hiệu năng nào được kiểm soát giữa hai máy. Dải 1110–1300 MHz giữa các file trần công suất trộn
  nhiều workload khác nhau, nên không quy được cho máy. Sai khác giữa máy mà ta *đã đo* được: nhiệt (một host), PCIe
  6–27 GB/s, cgroup RAM, đĩa (`docs/environment.md`).
- Hệ quả: roofline ở PLAN.md (H1) đã chỉnh 2026-10-30, ridge n ≈ 84 thay vì 104/135 (*ước tính*).

## 2. Tình trạng phía vLLM (kiểm 2026-10-30, GitHub API + source 0.31.0 trong `.venv-vllm`)

| Mục | Căn cứ | Liên quan tới ta |
|---|---|---|
| CI tắt mặc định mọi job L4 (chỉ còn nightly), 2026-10-17 | PR #62106 | Lỗi hồi quy riêng của L4 dễ lọt khi lên bản mới |
| Dao động thông lượng boot-to-boot trên L4 (CV 13.92 % ở 0.29.0). Tác giả *đoán* do trần 72 W nhưng tự nhận dữ liệu không kiểm được | issue #59548 (mở) | Ta có đúng loại dữ liệu họ thiếu: `clocks_event_reasons` theo thời gian |
| Heuristic `block_size_m` của Marlin MoE viết cứng, không theo thiết bị (`# TODO: tune this further`) | `fused_moe/experts/marlin_moe.py:340-344` (0.31.0); issue #48066; PR #48067 (env override, mở từ 07-2026); PR #38054 (chính sách SM89 cho GPT-OSS, draft, có conflict) | Đường MoE mặc định của ta (E = 128, top-k 8) |
| **Humming**: kernel trộn độ chính xác, có ở 0.31 (`--moe-backend humming`, `--linear-backend humming`), hỗ trợ từ sm75 | `config/kernel.py:133,204,266`; `experts/fused_humming_moe.py:402-408`; dep `humming-kernels[cu13]==0.1.16` (METADATA) | Checkpoint của ta là int4 g128 đối xứng (HF config). Đây đúng là sơ đồ vLLM đã chuyển sang ưu tiên Humming |
| Humming được ưu tiên hơn Marlin trên SM90 (đã merge) và SM100 (mở). Theo PR: prefill 4k nhanh hơn 3.1×, decode như cũ (B200, dense) | PR #56997, #63561 | **Chưa ai đo trên SM89** (không tìm thấy). Lợi thế SM90 đến từ WGMMA, sm89 không có ⇒ lợi trên L4 là *giả thuyết* |
| CI có bước `lm-eval-humming-l4` | PR #61831 | Có kiểm tính đúng của Humming trên L4 |
| Không có file tune Triton fused-MoE nào cho L4 (0/335; L40S có 4) | `fused_moe/configs/` (0.31.0) | Nếu A/B `moe_backend=triton` thì Triton chạy config mặc định ⇒ so không công bằng |
| Tile Q prefill lớn hơn cho Triton unified attention; theo PR: kernel prefill nhanh 2.17× trên L4 | PR #63746 (mở) | Chỉ khi ta dùng TRITON_ATTN |

## 3. Đề xuất (chờ người dùng duyệt)

1. Vòng 2: thêm `humming` vào miền tune của `moe_backend` và `linear_backend` (hiện `docs/decisions.md` chỉ có
   auto / triton). Phải smoke trước (checkpoint có `actorder: static`; chưa kiểm Humming có nhận không).
2. Microbench `block_size_m` ∈ {8, 16, 32, 48, 64} cho shape của ta, ở cỡ M của decode và chunk prefill.
3. Đóng góp upstream, theo thứ tự chi phí tăng dần: (a) comment dữ liệu xung nhịp/công suất vào #59548; (b) nếu Humming
   thắng trên L4: PR "prefer Humming over Marlin for int4 g128 on SM89", theo mẫu #56997/#63561; (c) số đo
   `block_size_m` vào #48066. Mọi đăng bài ra ngoài phải được người dùng đồng ý trước.

## 4. Có nên đổi GPU? Ảnh chụp thị trường vast (2026-10-30, `vastai search offers ... driver_version>=580`)

| GPU | Offer on-demand | Rẻ nhất on-demand | Offer bid | Rẻ nhất bid |
|---|---|---|---|---|
| L4 | 5 | $0.497/h (94602) | 1 | $0.364/h (94602) |
| RTX 4090 | 47 | $0.328/h | 44 | $0.202/h |
| RTX 5090 | 42 | $0.473/h | – | – |
| A100 40 GB | 13 (PCIe + SXM4) | $0.536/h | – | – |
| L40S | 4 | $0.734/h | – | – |

- Máy chuẩn 151023 không có trong danh sách lúc kiểm (đang bị thuê hoặc offline).
- Thông số 4090 (bên thứ ba, chưa đối chiếu whitepaper Ada): 1008 GB/s, FP16 tensor 165 TFLOPS dense (FP32 accumulate),
  sm_89, 24 GB. L4: 300 GB/s, 121 TFLOPS dense, 72 W (datasheet, PLAN.md `[L4]`).
- Khuyến nghị (chờ người dùng quyết): giữ L4 làm GPU mục tiêu; đo độ lặp lại thông lượng cùng máy ở đầu vòng 2; chỉ xét
  đổi nếu nguồn cung 151023/94602 chặn vòng 2. Lý do: xem trả lời phiên 2026-10-30.

## 5. Chọn GPU theo nơi người ta triển khai + khoảng trống trong vLLM (2026-10-30)

Tiêu chí của người dùng: chọn theo GPU được triển khai thật (ngoài A100/H100), còn lỗi/khoảng trống để làm.

**Cloud (nguồn chính thức):** AWS G7e = RTX PRO 6000 Blackwell Server Edition, GA 01-2026, mở rộng vùng 07-2026
(https://aws.amazon.com/about-aws/whats-new/2026/01/amazon-g7e-instances-generally-available,
https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-g7e-additional-regions/); AWS so G7e với G6e (L40S): 2.3× suy
luận (số của AWS). GCP G4 = RTX PRO 6000 Server, GA
(https://cloud.google.com/blog/products/compute/g4-vms-powered-by-nvidia-rtx-6000-blackwell-gpus-are-ga).

**Số issue/PR GitHub vLLM tạo từ 2026-05-01** (`results/vllm_gpu_issue_counts_2026-10-30.txt`; cột 1 = tổng issue+PR,
cột 2 = issue còn mở). Đây là *đại lượng thay thế* cho số người dùng + số vấn đề: so khớp văn bản, nên tính cả bản dump
môi trường; số "L4" bị thổi phồng bởi PR CI (bước `device: l4`); hai dòng `-"[CI]"` cuối file không nhất quán, bỏ.

| GPU | Tổng | Issue mở |
|---|---|---|
| H100 (tham chiếu) | 1921 | 264 |
| SM120/121 (5090, RTX PRO 6000, GB10) | 1200 | 330 |
| DGX Spark / GB10 | 890 | 254 |
| RTX PRO 6000 | 728 | 216 |
| RTX 5090 | 480 | 129 |
| RTX 4090 | 364 | 106 |
| SM89 | 321 | 86 |
| L40S | 157 | 35 |
| L4 | (814, phần lớn PR CI) | 26 |

**Khoảng trống SM120 khớp với chuyên môn của ta (KV lượng tử, MoE int4, serving):** #49011 KV NVFP4 chưa được nối trên
SM120 dù FlashInfer có kernel (đã có prototype của người khác, 34 comment); #50416 prefill với KV NVFP4 chậm hơn FP8
1.7–1.8× trên SM120; #47749 checkpoint NVFP4 trên 5090 rơi về Marlin W4A16; #63473 MoE flashinfer_cutlass cho output
sai âm thầm trên SM120 (PR mở); file tune Triton MoE: RTX PRO 6000 Server 4, WS 2 (H100: 62).

**vast (on-demand):** RTX PRO 6000 S 13 offer, từ $1.668/h; WS 17 offer, từ $1.402/h; RTX 5090 48 offer, từ $0.459/h.
Cả ba đều compute_cap 12.0 theo listing vast.

Quyết định chờ người dùng.

## 6. Khoảng trống còn sống bao lâu? (2026-10-30, `results/vllm_issue_decay_2026-10-30.txt`)

Issue tạo 2026-04-15..05-31 (cách ~5–6.5 tháng, xấp xỉ khoảng tới ngày bảo vệ): chỉ 29–42 % được đóng "completed";
phần còn lại vẫn mở hoặc bị bot stale đóng ("not planned"). Đóng "completed" không chắc là đã sửa, "not planned" không
chắc là chưa sửa ⇒ chỉ là đại lượng thay thế. PR: SM120 merge 30 %, Ada/L4 50 %, H100 51 % ⇒ SM120 nhiều PR cạnh tranh.

## 7. Nếu tiêu chí là dễ được merge (2026-10-30, `results/vllm_pr_merge_stats_2026-10-30.txt`)

- Mẫu 1202 PR tạo 06-01..06-14 (đã ~4.5 tháng). Merge chung 43 %. Theo loại: refactor 83 %, CI 76 %, perf 65 % (n=40),
  bugfix 45 % (n=318), feature 32 %, kernel 29 %, không gắn tag 22 %. PR chỉ thêm config tune: 27–33 % (03–08/2026).
- Vùng SM89: n=17, merge 47 %, nhưng trung vị 23.5 ngày mới merge (chung: 2 ngày) ⇒ ít người review.
- `author_association` là trạng thái hôm nay (người mới được merge ⇒ thành CONTRIBUTOR) ⇒ "NONE 0 %" là hiển nhiên,
  không dùng. Ước tính đúng: ~41 % tác giả mới có ≥ 1 PR được merge (mẫu 18/45, khoảng thô 26–55 %).
- Quy định (docs/contributing/README.md trên main, đọc 2026-10-30): PR có hỗ trợ AI phải ghi rõ, người gửi phải tự review
  mọi dòng và kiểm đầu-cuối, cấm PR "thuần agent" và PR vặt; > 500 LOC (không tính kernel/data/config/test) cần RFC;
  kernel mới phải đăng ký torch.library + opcheck; docs cập nhật trong cùng PR.
- **Ứng viên cụ thể:** PR #61405 (mở 2026-10-13, chưa ai review, tác giả mới) sửa đúng triệu chứng W4A8 INT8 của ta
  (compressed-tensors WNA16 MoE + `VLLM_MARLIN_INPUT_DTYPE=int8` ⇒ đầu ra rác; `reports/quality_accept.md` §3b). Nhưng
  chẩn đoán của ta thấy cả phạm vi chỉ-dense cũng ra rác, mà #61405 chỉ sửa MoE ⇒ *giả thuyết*: còn lỗi thứ hai ở đường
  dense (có thể liên quan #59895, scale nhóm âm). Kiểm: áp #61405 (+ #59895) lên 0.31, chạy lại smoke 20 câu INT8 trên L4.
