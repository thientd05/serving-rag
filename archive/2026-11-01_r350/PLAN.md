# Plan: CacheBlend cho Qwen3-30B-A3B INT4 trên 1×L4

**Mục tiêu:** mang tri thức cốt lõi của CacheBlend (EuroSys'25) lên cấu hình của ta, đo, và lập danh sách điểm chưa tối ưu có số liệu làm đầu vào cho giai đoạn custom (sửa 2026-10-22: custom có chọn lọc trên nền vLLM, §2b). Không nghiên cứu thuật toán mới. Workload và metric **bám theo §7 của paper** để số của ta so được với số của paper.

## Kế hoạch hiện hành (2026-10-31, người dùng): từ trên xuống

Xuất phát từ cấu hình super (biến thể mạnh nhất mỗi loại), đo chất lượng; mất nhiều thì thay thế trước / bỏ hẳn sau, thằng
gây tổn thất lớn nhất trước (`docs/decisions.md`). Đoạn "tham lam" ngay dưới là cách làm cũ cùng tối, giữ để tham khảo.

### Dãy tìm nhị phân hiện hành (người dùng 2026-11-01 ~02:10)

Quy luật: loại nào không đạt thì bỏ luôn cả loại. CacheBlend đã bỏ (`docs/decisions.md`). "TQ" = quant KV TurboQuant.
Dãy mạnh dần (bộ 5 000 câu, so với full b1 cùng máy):

| # | Cấu hình | Trạng thái |
|---|---|---|
| 0 | full | đo rồi (mốc, `reports/greedy.md`); nhiễu 3 lần full (2026-11-01): m_full 0.48 %, lật 2.51 % |
| 1 | TQ 4-bit | |
| 2 | TQ K3V4 | |
| 3 | TQ 3-bit | đo rồi 2026-11-01: tụt 3.46 % [2.30, 4.61], xấu nhất (− m_full 0.48 %) 4.13 %, mất/được 172/93 (lật 5.30 % = 2.1× nhiễu), F1 tụt 0.05 % (giám khảo lượt đầu, `reports/greedy.md` §2, §2b) |
| 4 | TQ 3-bit + W4A8 FP8 | |
| 5 | TQ 3-bit + W4A8 FP8 + top-k 7 | |
| 6 | TQ 3-bit + W4A8 FP8 + top-k 6 | đo rồi: tụt 9.11 % [7.40, 10.78], xấu nhất 10.30 %, lật 12.00 % = 4.8× nhiễu (giám khảo lượt đầu) |

Cứ đo từng lần một, xong rồi tính tiếp. Bước sau #3: chưa định (người dùng quyết; số của #3 đã có 2026-11-01).

### (cũ, cùng tối) tham lam kiểu kỹ sư

Từ full đã tune, áp lần lượt từng phương pháp lossy (mỗi loại một), theo thứ tự nghi khắc phục nút thắt lớn nhất trước;
mỗi bước đo thông lượng + mức tụt chất lượng cộng dồn; biến thể hỏng thì lùi biến thể nhẹ hơn, cả loại hỏng thì bỏ loại
đó và sang loại kế, đi hết mọi loại (ngưỡng xét sau khi đo).
Chi tiết, lý do và phần chưa chốt: `docs/decisions.md` (Hướng dự án). Vòng 1/2 bên dưới là lịch sử.

## Kế hoạch cũ: ba vòng lọc (chốt 2026-10-23; vòng 1 + top-1 hết hiệu lực 2026-10-31)

CacheBlend đã trượt vòng chất lượng (`reports/quality_accept.md`), nên dự án chuyển sang lọc mọi phương pháp tăng
thông lượng qua **ba vòng**. Các phần §P0–§2b bên dưới giữ lại làm lịch sử của nhánh CacheBlend.
Báo cáo tổng hợp: `report.html` (hình sinh bằng `bench/make_figures.py`).

| Vòng | Việc | Tiêu chí | Trạng thái |
|---|---|---|---|
| **1. Lọc chất lượng** | Mỗi phương pháp lossy chạy full recompute trên MuSiQue 150 + 2Wiki 200; giám khảo LLM chấm; `bench/accept_table.py` | Cận trên 95 % (bootstrap ghép cặp, một phía) của mức tụt độ đúng ≤ 1 % + m_full (nhiễu full-vs-full cùng máy, 10 cặp) = **3.13 %** sau chấm lại mù (trước đó 3.53 %, 4.2 %) | CacheBlend: loại mọi r. KV quant: TurboQuant 4-bit và K8V4 đạt. **Đợt A** (`bench/run_r1a.sh`, `reports/quality_accept.md` §3b): đạt W4A8 FP8, TurboQuant K3V4, TurboQuant 3-bit; trượt top-k 6/7; W4A8 INT8 lỗi chạy (đầu ra rác). **Đợt B** (`reports/quality_accept.md` §3c): đạt W4A8 FP8 + TurboQuant 4-bit / K8V4; trượt + K3V4 / 3-bit. W4A8 INT8: lỗi kernel Marlin (§3b). Vòng 1 (ngưỡng 4.2 %) ra 7 ứng viên. **Đo lại nhiễu cùng máy + chấm lại mù (§3d, §3e): m_full = 2.13 % ⇒ ngưỡng 3.13 %: còn 3 ứng viên** (TurboQuant 4-bit, TurboQuant K8V4, W4A8 FP8 + TurboQuant 4-bit; W4A8 FP8 riêng trượt sát 3.20 %); trượt W4A8 FP8 + K8V4 (3.7 %); TurboQuant K3V4 / 3-bit: đo lại cùng máy (r1c, §3d) cận trên 8.1 % ⇒ loại. Bước lọc bằng đường cong decode / quan hệ trội **bỏ hẳn** (người dùng 2026-10-24: giả định các thành phần đồng biến với thông lượng là không đáng tin); vòng 2 vào thẳng với 3 ứng viên. Smoke `serve2a --slo` mới chạy được; phát hiện: cấu hình mặc định prefill cả prompt trong một bước nên decode khựng ~0.38 s ⇒ cờ `max_num_batched_tokens` phải chỉnh đầu tiên ở vòng 2. Nén hoặc tỉa prompt (LLMLingua-2, Provence) **ngoài phạm vi** (tầng ứng dụng; người dùng 2026-10-23, `docs/decisions.md`). |
| **2. Tune lossless tới hội tụ, chọn 1 ứng viên thắng** | Mọi ứng viên qua vòng 1, cùng mốc full BF16, được tune bằng các kỹ thuật lossless có sẵn (không viết kernel): cố định cho mọi cấu hình: async scheduling, torch.compile + CUDA graph, chunked prefill, `stream_interval` 1; tune: `max_num_batched_tokens` (từ 2048), `long_prefill_token_threshold` (+ `_adaptive`), `max_num_seqs` + `max_num_active_seqs`, `moe_backend`, prefix caching (mặc định bật, A/B trên full; ước tính offline trúng 0.6–2.8 % token prompt, `results/apc_sim/2026-10-24_apc_sim.txt`), backend (full); ưu tiên thấp: `performance_mode=interactivity`, `block_size`, `VLLM_MARLIN_USE_ATOMIC_ADD`, speculative decoding ngram (cuối); `gpu_memory_utilization` / `watermark` chỉ khi có preemption. Harness đa tiến trình: đã viết (`serve2a --harness async`, 2026-10-30), chưa chạy GPU; A/B step vs async là bước đầu vòng 2. Căn cứ: `docs/decisions.md` (2026-10-24) | Thông lượng tối đa dưới SLO (CLAUDE.md), tìm nhị phân, ± sai số | Chờ vòng 1 |
| **3. Custom CUDA** | Chỉ cho ứng viên thắng vòng 2: viết lại phần còn nghẽn ở mức kernel, đăng ký qua điểm cắm chính thức của vLLM | Thông lượng dưới SLO tăng vượt sai số so với cuối vòng 2 | Chờ vòng 2 |

**Cập nhật 2026-10-30 (người dùng): vòng 1 chỉ chọn top-1** (thay luật "mọi ứng viên đạt" / k = 3; chi tiết
`docs/decisions.md`, mục chọn ứng viên):
- Vòng 1.5 (5 000 câu, `reports/quality_accept.md` §3i) quyết định; top-1 = thiệt hại xấu nhất nhỏ nhất, không ngưỡng
  loại (`bench/r15_table.py`).
- Vòng 2 chỉ có **top-1 + full BF16**, cả hai tune **tối đa mọi cờ** trong danh sách tune, cùng ngân sách, cùng máy.
- Vòng 3: custom CUDA cho top-1. **Chưa chốt:** làm gì nếu top-1 đã tune không nhanh hơn full đã tune vượt sai số.
- Đề xuất cách tune (2026-10-30, **chưa duyệt**): khoanh miền `max_num_batched_tokens` bằng profile một lần theo
  Sarathi-Serve §4.3 (arXiv 2403.02310) và miền `max_num_seqs` theo pool KV + bước decode; sàng cờ hai mức bằng
  Plackett–Burman (Biometrika 33(4), 1946); tune chung 3 cờ liên tục tương tác bằng lưới trong miền đã khoanh (hoặc BO
  kiểu SCOOT, arXiv 2408.04323); quét pool bằng `num_gpu_blocks_override` (`vllm/config/cache.py:136`) để tách hiệu ứng
  pool khỏi hiệu ứng kernel. Bước 0: A/B harness + KV usage/preemption trên full.

**Quy trình tune của vòng 2** (giải thích cho người dùng 2026-10-23):
- **Không gian tìm kiếm:** danh sách cờ và miền giá trị viết ra trước, mỗi cờ kèm `file:line` vLLM 0.31. Top-1 và
  full dùng cùng danh sách và cùng ngân sách số lần thử, để không bên nào được tune kỹ hơn (2026-10-30).
- **Phép thử rẻ:** một tốc độ đến cố định gần điểm gãy SLO, ~10 phút, đo % request đạt SLO.
- **Chỉnh từng cờ một** (coordinate descent): đổi một cờ, giữ các cờ khác; chỉnh xong thì giữ giá trị tốt nhất rồi
  sang cờ tiếp theo.
- **Quét lại cả danh sách** vì các cờ ảnh hưởng lẫn nhau. Cặp cờ ảnh hưởng mạnh (cỡ khúc × số request đồng thời)
  được thử thêm vài tổ hợp chéo.
- **Hội tụ:** một lượt quét trọn mà không cờ nào cải thiện vượt sai số đo.
- **Kiểm nsys:**
  - GPU còn có lúc rỗi, có preempt, hay hàng đợi phình do cấu hình ⇒ chưa xong, quay lại chỉnh cờ.
  - GPU bận liên tục, thời gian dồn vào kernel ⇒ phần còn lại là việc của vòng 3.
- **So với trần roofline** của L4: báo thông lượng đạt được dưới dạng % của trần.
- **Đo chính thức:** chỉ cấu hình cuối của top-1 và của full được tìm nhị phân đầy đủ, kèm ± sai số.
- **Kết quả vòng 2:** thông lượng top-1 so với full, cùng máy, ± sai số (trước 2026-10-30: chọn ứng viên thắng trong nhiều ứng viên).
- **Tổ hợp** (vd. TurboQuant + W4A8): mỗi tổ hợp đưa vào vòng 2 phải qua lại vòng 1.

**Máy chuẩn:** vast 151023 (Brazil), dự phòng 94602 (Utah). Mọi so sánh trong một vòng nằm trên cùng một máy.

---

**Ký hiệu nguồn** (kiểm lại 2026-10-15):
- `[P §x]`: CacheBlend, arXiv 2405.16444 **v3** (3 Apr 2025).
- `[CB file:line]`: repo gốc `YaoJiayi/CacheBlend` @ `55ad026`.
- `[LMC file:line]`: `LMCache/LMCache` tag `v0.5.6` @ `3e11e10`.
- `[L4]`: datasheet https://www.nvidia.com/en-us/data-center/l4/ (FP16 tensor 242 TFLOPS *có sparsity* ⇒ 121 dense; 300 GB/s; 24 GB; 72 W).
- `[HF]`: `config.json` của `Qwen/Qwen3-30B-A3B-Instruct-2507`.

**Cấu hình cố định**

| | |
|---|---|
| Model | `Qwen3-30B-A3B-Instruct-2507`, W4A16 g128 (`RedHatAI/...-quantized.w4a16`, 16.67 GB safetensors theo HF API; dự phòng `stelterlab/...-AWQ`) |
| GPU | NVIDIA L4 24 GB (sm_89), thuê trên vast.ai |
| Engine | vLLM 0.31.0 + LMCache 0.5.6 (bản mới nhất trên PyPI ngày 2026-10-15; pin ở P0) |
| Ngân sách | $12.3 credit vast. Giá L4 interruptible lúc 2026-10-15 08:24 UTC: $0.14–0.31/h (`results/2026-10-15_vast_search.txt`; cả thị trường chỉ có 2–3 offer L4) |

---

## Tri thức cốt lõi lấy từ paper (thứ ta mang sang, không phải tái hiện)

1. **Ghép KV theo chunk:** KV của từng chunk được tính riêng, ghép lại ở vị trí bất kỳ, và sửa RoPE bằng phép xoay theo độ lệch vị trí.
2. **Tính lại có chọn lọc (HKVD) [P §4.3]:** chọn r% token có độ lệch KV lớn nhất. Paper mô tả *gradual filtering* qua nhiều layer (Fig. 9). Cả hai bản code đều chỉ kiểm tra một layer (xem dưới).
3. **Che thời gian nạp bằng thời gian tính [P §5]:** nạp KV của layer i+1 song song với lúc tính lại layer i. Chọn r sao cho `T_recompute(r) ≈ T_load`.

## Những điều đã biết về code hiện có (đã đọc source)

- **Repo gốc:**
  - Một layer kiểm tra, r = 0.16 [CB `vllm_blend/vllm/model_executor/models/llama.py:300-303`].
  - Độ lệch đo trên **V**, topk [CB `vllm_blend/vllm/attention/backends/xformers.py:209-211`].
  - Mask `LowerTriangularFromBottomRightMask` [CB `xformers.py:220`]. Ngay dòng trên có một mask chính xác `_make_partial_bias_gqa` bị comment out [CB `xformers.py:219`].
- **LMCache in-process (deprecated theo `docs/source/kv_cache_optimizations/blending.rst:6`):**
  - Độ lệch đo trên **K sau RoPE** [LMC `lmcache/v1/compute/blend/blender.py:87-101`].
  - Attention `flash_attn_varlen(causal=True)` [LMC `lmcache/v1/compute/attention/flash_attn.py:91`].
  - Chỉ hỗ trợ Llama, Qwen2, Qwen3 dense; model khác báo `NotImplementedError` [LMC `lmcache/v1/compute/models/utils.py:16-33`].
  - `blend_check_layers` và `blend_recompute_ratios` mặc định `None`, phải tự đặt [LMC `lmcache/v1/config.py:142-156`].
- **LMCache MP mode (`engine_type == "blend"`, [LMC `lmcache/v1/multiprocess/server.py:255`]):**
  - Chỉ tính lại đoạn trống [LMC `lmcache/v1/multiprocess/custom_types.py:262`].
  - Không có topk/độ lệch/check layer nào trong `lmcache/v1/multiprocess/` (grep `topk|deviation|check_layer` không ra kết quả). Tương đương baseline "full KV reuse" [P §7.1].
- **Kernel:** cả hai bản đều là PyTorch eager (topk, gather/scatter) cộng kernel attention của thư viện; không có kernel CUDA riêng.

## Giả thuyết cần đo

| # | Giả thuyết | Căn cứ / công thức | Đo bằng gì |
|---|---|---|---|
| H1 | Layer MoE bị giới hạn băng thông khi mỗi expert nhận dưới khoảng 100–135 token (khoảng 1.7–2.2K token mỗi lượt forward), nên latency gần phẳng theo r khi r nhỏ | Xem **Công thức H1** dưới bảng | Microbench Marlin MoE, quét số token |
| H2 | Nạp KV qua PCIe rẻ hơn tính lại ít nhất khoảng 12 lần (cận dưới ở MFU 100%) | Xem **Công thức H2** dưới bảng | Đo prefill thật (ra MFU), đo H2D thật |
| H3 | r* của Qwen3-MoE nằm trong khoảng 5–18% như paper | [P §1]: "<15% thường đủ"; [P §7.3, Fig. 16]: 5–18% mất ≤ 0.002 trên Yi-34B | Quét r, đo F1/ROUGE-L |
| H4 | Khi tỉ lệ hit cao, overhead eager/Python của nhánh blend chiếm phần lớn TTFT | Code là PyTorch eager (mục trên) | Timeline `nsys` |
| H5 | Mask căn góc dưới-phải làm lệch chất lượng ở mức đo được | Với query rải rác, mask này cho query nhìn thấy token sau nó; repo gốc từng có mask chính xác nhưng đã comment out [CB `xformers.py:219`] | So mask chính xác với mask xấp xỉ trên reference |

**Công thức H1** (giả định routing đều; bỏ qua zero-point):
- Trọng số một expert: `3 × hidden 2048 × moe_inter 768` = 4.72M tham số [HF]. Ở INT4 g128 tốn `0.5 + 2/128` = 0.516 B/tham số, tức khoảng 2.43 MB.
- FLOP: `2 × 4.72M` = 9.44 MFLOP/token/expert. Cường độ số học = 3.88·n FLOP/B, với n là số token mỗi expert.
- Điểm ridge:
  - Theo datasheet [L4]: 121 TFLOPS / 300 GB/s = 403 FLOP/B, tức n ≈ 104.
  - Theo băng thông copy đo được (231 GB/s, CLAUDE.md): n ≈ 135.
  - **Chỉnh 2026-10-30:** 121 TFLOPS là đỉnh ở xung boost 2040 MHz. Khi chạy tải kéo dài, L4 chạm trần 72 W và SM chỉ
    giữ trung vị khoảng 1 270 MHz (140 file log, `results/gpu_clock_summary_2026-10-30.txt`); xung bộ nhớ giữ 6 251 MHz.
    *Ước tính* (giả định FLOPS tỉ lệ thuận với xung SM): 121 × 1270/2040 ≈ 75 TFLOPS. Ridge khi đó ≈ 75e12/231e9 ≈
    326 FLOP/B, tức n ≈ 84. Trên máy throttle nhiệt (SM ~555 MHz) ridge còn thấp hơn nữa. Phân tích:
    `reports/l4_hw_upstream.md`.
- Mỗi token chọn 8/128 expert [HF], nên n ≈ T/16 với T là số token mỗi lượt forward.
- Hiệu suất thật của Marlin chưa biết, nên ngưỡng thật cần đo.

**Công thức H2:**
- Tham số active không tính embedding, mỗi layer:
  - Q/K/V: 2048×(4096+512+512).
  - O: 4096×2048.
  - Router: 2048×128.
  - 8 expert: 8×4.72M.
  - Cộng lại 56.9M/layer; 48 layer ra 2.73B [HF].
- Tính một token: ≥ 2 × 2.73B = 5.46 GFLOP, tức 45 µs ở 121 TFLOPS. Con số này chưa tính FLOP của attention, nên là cận dưới.
- Nạp KV một token: 96 KiB / 25.4 GB/s (H2D đo được) = 3.87 µs.
- Tỉ lệ = 11.7 / MFU.
- Trên host PCIe 8 GB/s (Czechia), tỉ lệ cận dưới chỉ còn khoảng 3.7×. Vì vậy số PCIe chỉ lấy trên profile `pcie`.

---

## Quy tắc thuê máy (rẻ nhất trước)

`infra/rent.py` tự chọn offer rẻ nhất tại thời điểm thuê, mặc định là interruptible.

| Profile | Dùng cho | Giá quan sát (2026-10-15, `results/2026-10-15_vast_search.txt`) |
|---|---|---|
| `dev` | Porting, kiểm tra tính đúng, benchmark compute, quét chất lượng | L4 Czechia $0.14–0.21/h (PCIe 8–11.6 GB/s) |
| `pcie` | Mọi thứ đi qua PCIe (nạp KV từ CPU, số TTFT cuối cùng) | L4 Utah $0.308/h (PCIe 23.9 GB/s), offer duy nhất |
| `proxy` | Chỉ khi không có L4 nào trống: kiểm tra tính đúng, **không lấy số liệu** | sm_89 rẻ nhất có ≥ 24 GB (chưa search) |

Quy tắc:

- Chỉ thuê khi script đã sẵn sàng. Chạy theo lô, kéo kết quả về, rồi `rent.py down`.
- Không để máy ở trạng thái stop lâu, vì phí lưu trữ ổ đĩa vẫn tính.
- Script phải resume được (`infra/ckpt.py`, `infra/remote.py run`). Chi tiết trong CLAUDE.md.
- Mọi file kết quả kèm metadata: host id, băng thông PCIe đo được, driver, và log xung nhịp/công suất (`nvidia-smi --query-gpu`).
- Không có ncu. Profiling dùng `nsys -t cuda`, CUDA events, roofline tự tính, `cuobjdump`.

---

## P0: Chuẩn bị trên máy local (0 giờ GPU)

1. **Khung repo:** `infra/`, `ref/`, `bench/`, `blend/`, `results/`, `reports/`.
2. **`infra/setup_remote.sh`:** cài thư viện đã pin, tải model, cài `nsys`, chạy `probe.cu` đo PCIe và băng thông VRAM. Thời gian dựng môi trường đo ở lần thuê đầu.
3. **Reference CacheBlend** (`ref/`): PyTorch thuần trên một Qwen3-MoE thu nhỏ khởi tạo ngẫu nhiên, chạy trên CPU hoặc GTX 1650. Test:
   - r = 100% phải khớp prefill toàn bộ.
   - Dịch RoPE đúng.
   - Chọn HKVD đúng.
   - So mask chính xác với mask xấp xỉ.
4. **Dataset chất lượng, bám [P §7.1]:**
   - **MuSiQue 150, 2WikiMQA 200, SAMSum 200:** dùng nguyên `inputs/{musique_s,wikimqa_s,samsum}.json` của repo gốc. Số case khớp đúng §7.1 (đã đếm). Mỗi case có 10 ctx; ctx của MuSiQue/2Wiki có trung vị khoảng 410 từ.
   - **Prompt và độ dài output theo script gốc:**
     - "Answer within 5 words" [P §7.1 chú thích 7; CB `example/blend_musique.py:17-18`].
     - `max_tokens` = 32 cho QA [CB `blend_musique.py:103`], 128 cho SAMSum [CB `blend_samsum.py:105`].
     - Chỉ đổi template sang chat template của Qwen3.
   - **MultiNews 60 case:** repo không có. Lấy từ LongBench `multi_news` [P ref 12], chia chunk 512 token, chọn 60 case với seed cố định. Paper không nói cách chọn 60 case, nên đây là lựa chọn của ta và ghi vào metadata.
   - **Metric:** F1 cho QA, ROUGE-L cho tóm tắt [P §7.1]. Dùng `compute_f1` của repo [CB `example/utils.py:57`].
   - **Chênh lệch đã biết:** [P §7.2] nói mỗi request có 6 chunk top, còn script gốc dùng toàn bộ 10 ctx [CB `blend_musique.py:27`]. Mặc định theo script (artifact chạy được) và ghi rõ chênh lệch.
   - Số token mỗi request theo tokenizer Qwen3 (đo 2026-10-15, `results/2026-10-15_token_counts.txt`): MuSiQue trung bình khoảng 6.0K, 2Wiki khoảng 6.1K (mỗi ctx khoảng 600 token), SAMSum khoảng 3.3K sau khi cắt ở `max_ctx_len` 3400 [CB `blend_samsum.py:22`].
5. **Workload throughput, bám "Musique/2WikiMQA extended" [P §7.1]:**
   - **Paper làm như sau:**
     - Lấy 1500 query mỗi dataset.
     - Chia context của từng query thành chunk 512 token bằng Langchain để tạo kho chunk.
     - Dùng GPT-4 sinh thêm 3 query tương tự cho mỗi query, tổng cộng 6000 query.
     - Mỗi query lấy top-6 chunk theo L2 (embedding SentenceTransformers [P §7.2]), xếp theo thứ tự ngẫu nhiên.
     - Bỏ kết quả của 1K query đầu (lúc kho còn trống).
     - Đo TTFT theo "average request rate" (Fig. 14, trục 0–1 req/s).
   - **Paper không nêu, nên ta phải tự chọn và ghi rõ là lựa chọn, không phải tái hiện:**
     - Split nào của MuSiQue/2Wiki gốc.
     - Tokenizer dùng để đếm 512 token.
     - Model SentenceTransformers nào.
     - Phân phối thời gian đến. Dự định dùng Poisson theo `--request-rate` của `vllm bench serve`; kiểm lại trong source vLLM 0.31.0 ở P0.
     - Dung lượng kho KV.
   - **Cần người dùng chọn:** model nào thay GPT-4 để sinh query tương tự.
6. **Gate G0:** cài vLLM + LMCache trên local (chỉ import) và chọn nhánh triển khai HKVD:
   - **(a)** Đăng ký `Qwen3MoeForCausalLM` vào blender in-process của LMCache. Mới là *giả thuyết* rằng việc này chỉ cần ít code. Kiểm bằng cách đối chiếu `vllm/model_executor/models/qwen3_moe.py` (0.31.0) với [LMC `lmcache/v1/compute/models/qwen3.py`].
   - **(b)** Nếu (a) không tương thích: tự hook vào forward của Qwen3-MoE trong vLLM, giống cách repo gốc làm.

## P1: Baseline trên L4

1. **Smoke test** (`dev`):
   - Dựng môi trường, kiểm tra W4A16 chạy được qua Marlin MoE.
   - Đo bộ nhớ thật. "Còn khoảng 5 GB cho KV" hiện chỉ là ước tính: 24 GB − 16.67 GB trọng số − activation/CUDA graph chưa biết.
2. **Microbenchmark** (`dev`):
   - Layer MoE: latency theo số token, W4A16 so với W4A8-FP8 Marlin (`VLLM_MARLIN_INPUT_DTYPE`, PR #24722). Kiểm tra H1.
   - Prefill toàn bộ, tính ra MFU. Kiểm tra H2.
3. **Baseline end-to-end, bám [P §7.1–7.2]:**

   | Baseline của paper | Bản của ta | Khác biệt |
   |---|---|---|
   | Full KV recompute | vLLM, prefix caching tắt | |
   | Prefix caching | vLLM APC + LMCache offload | Paper dùng kiểu SGLang và giả định nạp không tốn thời gian (idealized) |
   | Full KV reuse | LMCache MP blend | Paper dùng PromptCache |

   Đo:
   - TTFT và chất lượng trên 4 dataset (tương đương Fig. 12).
   - TTFT theo request rate trên workload extended (tương đương Fig. 14, `pcie`).
4. Đo H2D thật và so với prefill thật để kiểm tra H2.
5. **Gate G1:** số baseline hợp lý, và biết rõ ngân sách bộ nhớ (trọng số, KV, activation).

## P2: Áp CacheBlend lên Qwen3-MoE

1. **Bật HKVD** theo nhánh đã chọn ở G0. So với reference P0; với r = 100% phải khớp prefill toàn bộ (`dev`).
2. **Quét chất lượng** (`dev`):
   - r ∈ {5, 10, 15, 18}% (khoảng của Fig. 16), thêm 16% (mặc định repo gốc), 0% (= full reuse) và 100% (= full recompute).
   - Check layer = [1], như cả hai bản code. Gradual filtering [P §4.3] không có trong code nào; chỉ thử nếu G2 không đạt.
   - Độ nhạy trên 2WikiMQA theo trục Fig. 15 [P §7.3]: số chunk {3, 6, 9, 12}, độ dài chunk {300, 600, 900}, batch {2, 6, 10}.
   - Kiểm tra H3 và H5. Báo cáo kèm khoảng tin cậy bootstrap, vì tập đánh giá chỉ 60–200 case.
3. **Tầng lưu trữ** (`pcie`):
   - KV đặt ở GPU (như repo gốc), CPU RAM, và disk (Fig. 17 dùng RAM và disk chậm 4 Gbps; thí nghiệm chính của paper dùng NVMe 4.8 GB/s).
   - Đặt số của ta cạnh số của paper (TTFT nhanh hơn 2.2–3.3× ở Fig. 12; throughput tăng 2.8–5× ở Fig. 14) trong **bảng tách riêng**, ghi rõ khác biệt về setup: A40 so với L4, model dense 8-bit so với MoE INT4.
4. **Gate G2:** chất lượng giảm ≤ 0.02 so với full recompute [P §7.2]. Nếu không đạt, điều chỉnh r hoặc layer kiểm tra trước khi đi tiếp.

## P3: Phân tích nút thắt (`pcie`)

1. Chạy `nsys` trên nhánh blend, tách thời gian theo thành phần:
   - H2D.
   - Xoay RoPE.
   - Độ lệch và top-k.
   - Gather/scatter.
   - Attention với query rải rác.
   - MoE trên tập token được chọn.
   - Khoảng trống CPU/Python.
   - Mức chồng lấp giữa nạp và tính.
2. Tính roofline cho từng thành phần (công thức như H1/H2, thay bằng số đo). Vẽ TTFT theo r để kiểm tra H1.
3. **Bảng nút thắt** (`archive/lmcache_proto/reports/bottlenecks.md`). Mỗi dòng gồm: thành phần, thời gian, % TTFT, hiệu suất roofline, nguyên nhân, đề xuất custom, lợi ích ước tính. Đây là đầu vào của giai đoạn custom CUDA.

Các ứng viên dự kiến (đều là giả thuyết, chờ số liệu):

- Op eager và overhead Python (H4).
- Chuyển KV ở dạng FP16 thay vì FP8.
- Nạp KV không chồng lấp với tính toán (cả hai bản code không có loading controller).
- MoE GEMM quanh điểm ridge (công thức H1).
- Blend chỉ chạy batch 1.
- Mask xấp xỉ (H5).

---

## Ngân sách giờ GPU

**Cập nhật 2026-10-15:** người dùng đồng ý nạp thêm credit, yêu cầu bám paper (Fig. 14 đầy đủ). Số giờ vẫn là
**ước tính**, thay bằng số đo sau P1.2. Giá quan sát 2026-10-15: `dev` interruptible $0.19–0.21 (lần thuê đầu bị
dừng trước khi chạy, phải chuyển on-demand $0.32–0.34), `pcie` $0.308.

| Hạng mục | Cách tính (ước tính) | Giờ |
|---|---|---|
| P1.1–1.2 (`bench/run_p1a.sh`) | setup + 2 rep × 2 dtype + eager | `dev` 1.5–2.5 |
| P1.3 + P2.1–2.2 (`bench/run_quality.sh`) | 10 hệ × 960 request × ~2.5 s (giả định MFU 20–50%) | `dev` 6–8 |
| P2.2 độ nhạy Fig. 15 | 10 setting × 200 × 3 hệ × ~1.5 s | `dev` 1.5–3 |
| P2.3 tầng lưu trữ | 3 tầng × 4 r × 200 request | `pcie` 1–2 |
| Fig. 14 (`bench/serve_sim.py`) | 3 hệ × 2 dataset × Σ(5000/rate) + warm-up; với 5 mức 0.2–1.0: 57 000 s/điểm-hệ | `pcie` ~95 |
| P3 nsys | | `pcie` 2–3 |

Fig. 14 chiếm phần lớn chi phí (~$30 ở $0.31/h). Lưới rate chốt sau khi đo thời gian phục vụ ở P1.
Chưa tính: phí lưu trữ khi stop, giá biến động, giờ GPU sinh query tương tự (nếu dùng model trên L4).

## Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| L4 hết máy (lúc search chỉ có 2–3 offer, chỉ 1 đạt `pcie`) | Dùng profile `proxy` để kiểm tra tính đúng; các thí nghiệm lấy số liệu xếp lịch khi có L4 |
| Máy interruptible bị tạm dừng | Script resume được; lần chạy cuối dùng `--ondemand` |
| LMCache in-process blend hỏng với vLLM mới | Chuyển sang nhánh (b) ở G0 |
| PCIe khác nhau giữa các host (8–24 GB/s trong search) | Số PCIe chỉ lấy trên `pcie`, mọi kết quả ghi kèm băng thông đo được |
| Không khóa được xung nhịp | Warmup, chạy xen kẽ A/B, báo trung vị + p10/p90, ghi log xung nhịp |
| Workload extended không tái hiện y hệt paper (GPT-4, embedding, split không rõ) | Ghi mọi lựa chọn vào metadata; so với paper theo xu hướng và tỉ lệ cải thiện, không so số tuyệt đối |

---

## Giai đoạn 2a: vá toàn bộ lỗi + đo lại làm mốc cho 2b (chốt kế hoạch 2026-10-18)

**Quyết định người dùng (2026-10-18):** 2a gồm vá mọi lỗi đã biết **và** các sửa cấu trúc không cần kernel tự viết, rồi
đo lại một bộ số làm mốc cho 2b. 2b chỉ dùng CUDA để vắt hiệu năng (**sửa 2026-10-22:** 2b chỉ thay phần
chưa tối ưu, đứng trên vLLM, xem §2b). Có hai yêu cầu:
- Rà soát kỹ để không sót lỗi.
- Khi đang đo mà gặp lỗi chưa vá thì **dừng ngay, vá, rồi đo tiếp**, không đo hết rồi mới vá.

Nguồn: LMCache v0.5.6 @ `3e11e10`, vLLM v0.31.0 @ `db9527a` (đều có trong `third_party/`). Chi tiết từng lỗi trong
`archive/lmcache_proto/reports/weaknesses.md`.

**Kết quả (2026-10-18): `archive/lmcache_proto/reports/p2a.md`.** Mọi mục 2a.1 đã vá (A21 không cần), thêm phần `st` (đường lưu không
sync); Fig. 14 đo ở kho 24 GB (không phải 40 GB, lý do trong báo cáo §3). Gate G2a: đủ bộ mốc, I3 nới cửa sổ 100 (§2a.2,
lý do trong `bench/guard.py`).

### 2a.1 Danh mục lỗi phải vá (rà soát 2026-10-18)

**Đánh dấu:**
- **[đo]**: đã gặp hoặc đã đo được.
- **[src]**: suy ra từ source, chưa gặp. Kiểm trên CPU nếu được, rồi kiểm lại bằng invariant trên GPU.

| Nhóm | # | Lỗi | Căn cứ | Cách vá |
|---|---|---|---|---|
| Dùng lại non-prefix | A14 | `lookup` **và** `retrieve_layer` dừng ở segment miss đầu tiên [đo: trúng 3.8%/8.4%] | LMC `v1/cache_engine.py:1227-1243` (`return res`), `:1082` (`else: break`) | Tra/nạp từng segment độc lập. Lookup trả về cuối segment trúng cuối cùng, không tính segment câu hỏi |
| | A5 | Segment miss ở giữa bị điền KV = 0 rồi đi tiếp [src] | LMC `gpu_connector/gpu_connectors.py:915-917` | Ép tính lại toàn bộ token của segment miss (hợp với top-r chọn trên token trúng) |
| | A16 | Segment miss ở giữa được tính lại nhưng **không bao giờ được lưu**: `num_saved_tokens = lmcache_cached_tokens` [src] | LMC `integration/vllm/vllm_v1_adapter.py:193,247` | Lưu các segment miss sau request |
| | A17 | Chunked prefill (bật, `max_num_batched_tokens=8192`, `logs/pcie.log:31`) tách prompt qua nhiều bước. Bước không cuối bị cắt về bội số 256 token, và segment vắt qua ranh giới bị bỏ qua khi lưu [src] | LMC `vllm_v1_adapter.py:337,351-355`, `v1/token_database.py:551` | Lưu segment khi đã đủ token (ở bước prefill cuối). Giữ chunked prefill như mặc định để không đổi baseline full |
| Pin/evict/crash | A18 | `retrieve_layer` unpin mọi object đang pin (kể cả pin của lookup), rồi `wait_for_save` unpin lần nữa ⇒ "Double unpin" [đo: handoff §4] ⇒ mất pin của request khác dùng chung chunk ⇒ chunk bị evict giữa lookup và retrieve (giả thuyết cơ chế của A13) | LMC `cache_engine.py:1140`, `vllm_v1_adapter.py:1134`, `v1/memory_management.py:1013` | Chỉ unpin object staging của disk; mỗi pin của lookup unpin đúng một lần |
| | A19 | Lookup theo layer pin các layer trúng ngay cả khi không trúng đủ 48 layer, nhưng không ghi vào `lookup_pins` ⇒ pin rò, kho không evict được (giả thuyết cho "Failed to batched allocate") [src] | LMC `cache_engine.py:1227-1243`, `storage_backend/abstract_backend.py:288-293` | Unpin ngay các key của chunk trúng một phần |
| | A20 | `retrieve_layer` chỉ kiểm layer 0; `batched_get_non_blocking` dùng `hot_cache[key]` ⇒ `KeyError` nếu layer khác đã bị evict ⇒ engine chết [src] | LMC `cache_engine.py:1069`, `storage_backend/local_cpu_backend.py:234` | Kiểm và pin đủ layer lúc retrieve; thiếu thì coi là miss (A5) thay vì crash |
| | A13 | Crash khi xếp hàng lâu [đo] | weaknesses.md | Kỳ vọng hết sau A18–A20; kiểm bằng invariant I1 |
| | A21 | `retrieve_layer` assert mọi chunk cùng một nơi lưu ⇒ crash khi trộn CPU và disk [src] | LMC `cache_engine.py:1077` | Chỉ cần nếu chọn kho disk (2a.4) |
| Segment câu hỏi | A10b | Ở chế độ blend, lookup server dùng token DB của engine nên bản vá mục 6 (chỉ gắn vào client) không có hiệu lực ⇒ segment câu hỏi được tính là trúng [đo: MultiNews hỏng từ request 16] | LMC `v1/lookup_client/lmcache_lookup_client.py:250-260`, `archive/lmcache_proto/blend/patch.py` mục 6 | Bỏ segment cuối ở phía server; fail-fast nếu phần trúng phủ câu hỏi |
| | A22 | Segment câu hỏi được lưu ở mọi request (~50 token ≈ 4.7 MiB, không bao giờ dùng lại) ⇒ chiếm chỗ kho [src] | đường lưu không qua mục 6 | Không lưu segment cuối |
| Ngữ nghĩa | A23 | Khi phục vụ, KV của chunk được lưu ngay trong ngữ cảnh request đầu tiên chứa nó (đã attend tới các chunk đứng trước), không tính riêng như bộ chất lượng (`bench/quality.py:189-198`) ⇒ **chất lượng khi phục vụ chưa từng được đo** | đường lưu LMCache | Giữ hành vi LMCache (lựa chọn của ta, ghi rõ); đo chất lượng khi phục vụ (M1) |
| Hiệu năng cấu trúc | B6 | Blend tuần tự từng request, batch 1 [đo] | LMC `vllm_v1_adapter.py:820-873` | Gộp mọi request cần nạp trong một bước: ghép token, attention varlen, top-k theo từng request, MoE trên token ghép |
| | B1/B2 | `synchronize()` mỗi layer; nạp và tính tuần tự [src+nsys] | LMC `gpu_connectors.py:898`, `compute/blend/blender.py:137-148` | Loading controller [P §5]: stream riêng + event |
| | B13s | ~146 điểm đồng bộ host mỗi request (boolean index, `nonzero`) [nsys] | `archive/lmcache_proto/reports/bottlenecks.md` §1 | Đổi sang index kích thước cố định (CUDA graph để 2b) |
| | B12 | Bản sửa RoPE đang mặc định tắt [đo] | `archive/lmcache_proto/blend/patch.py` mục 9 | Bật mặc định |
| Đo đạc | M1 | `serve_sim.py` không ghi output ⇒ kết quả rác không phát hiện được (đã từng xảy ra: A8, A10) | `bench/serve_sim.py:115-125` | Ghi output, F1 (workload có đáp án cho cả query tương tự) |
| | M2 | Tỉ lệ trúng lấy từ "External prefix cache hit rate" của vLLM ⇒ sau A14 sẽ tính cả segment miss được ép tính lại | vLLM log | Tự đếm theo request: token nạp thật, token ép tính, token top-r |
| | M3 | Mỗi điểm Fig. 14 chạy warm-up riêng (10–31 phút, `results/serve`); full không cần warm-up | `bench/serve_sim.py:99` | Một process mỗi hệ: warm 1000 một lần, rồi chạy lần lượt các mức tải trên các request kế tiếp (lựa chọn của ta, ghi metadata) |
| | M4 | `run_*.sh` dùng `step … \|\| echo STEP FAILED` rồi **chạy tiếp**; `job.sh` tự retry 3 lần | `bench/run_pcie_min.sh`, `infra/job.sh` | Script 2a dừng ở lỗi đầu tiên; mã thoát 3 = invariant vỡ, không retry |
| Hạ tầng | I1 | `credit_guard` / `finish_and_destroy` bị bộ phân loại quyền chặn (2026-10-17 21:26) | `reports/status.md` | Cấp quyền trước khi thuê |

**Không thuộc 2a** (để 2b hoặc ngoài phạm vi):
- A4 mask chính xác bản nhanh: cần kernel. Mốc 2a đo với mask dưới-phải như LMCache.
- Kernel gộp A7/B3/B4; Marlin vùng 64–1024 token (B8/B10); CUDA graph; KV FP8 (B7).
- A11 (Qwen3 nhạy với sai lệch K) là đặc tính model.

### 2a.2 Quy tắc dừng-vá khi đo

**Invariant kiểm trực tiếp trong script** (`bench/guard.py`, mới). Vỡ ⇒ ghi lý do, thoát mã 3, không retry:

| # | Invariant | Bắt được lỗi nào |
|---|---|---|
| I1 | Token nạp thật = token lookup báo, cho từng request | A13, A18–A21 |
| I2 | Blend không có TTFT < 0.1 s hay output rỗng; phần trúng không phủ segment câu hỏi | A10, A10b |
| I3 | F1 trượt 50 request của blend không thấp hơn full (cùng request) quá 0.15 | lỗi KV âm thầm |
| I4 | Log không có "Double unpin", "Failed to batched allocate", "Mismatch in tokens", "skip blend", Traceback | A12, A18, A19 |
| I5 | Sau warm-up, tỉ lệ trúng chunk đo được ≥ 0.8× mô phỏng `bench/sim_store.py` cùng dung lượng kho | A16, A17, A22 |

**Thứ tự chạy trên GPU:** đi từ việc rẻ và dễ lộ lỗi nhất tới việc dài. Mỗi bước dài có smoke 30–50 request với đủ
invariant ngay trước nó.

**Khi invariant vỡ:** giữ máy tối đa 30 phút để vá. Không vá kịp ⇒ pull rồi hủy máy (chờ người dùng duyệt quy tắc này,
vì memory `auto-destroy-when-done` nói hủy ngay khi job xong). Ledger resume nên vá xong chỉ chạy phần còn thiếu.
Phần số đo đã ghi trước khi vá **chỉ giữ nếu bản vá không chạm đường đo đó**, và ghi rõ vào metadata.

### 2a.3 Các bước

**Trên laptop (0 giờ GPU):**
1. Cài LMCache source-only (`NO_NATIVE_EXT=1`, theo `third_party/LMCache/AGENTS.md`) vào `.venv`.
2. Viết test CPU với `StorageManager` thật, nếu không được thì mock:
   - Mask lookup/retrieve theo segment.
   - Pin cân bằng với nhiều request dùng chung chunk, có evict.
   - Lưu segment miss và segment bị tách qua nhiều bước prefill.
   - Không lưu segment câu hỏi.
3. Vá A14, A5, A16, A17, A18–A20, A10b, A22, B12 trong `archive/lmcache_proto/blend/patch.py`.
4. Viết B6, B1/B2, B13s. Test: blend gộp nhiều request phải bằng blend tuần tự về số học, trên model ref (`ref/`).
5. Sửa mã đo: M1–M4, `bench/guard.py`.
6. Sửa hạ tầng: I1; `rent.py` kiểm RAM container (cgroup) đủ cho kho đã chọn.

**Trên GPU** (một máy `pcie`, chạy theo lô, thứ tự cố định):

| Bước | Nội dung | Số request |
|---|---|---|
| G1 | Setup | — |
| G2 | Smoke từng bản vá trên 30B + gỡ lỗi tích hợp | nhỏ |
| G3 | Chất lượng hồi quy r = 0.16 (MuSiQue/2Wiki); hoàn tất Fig. 12 (SAMSum, MultiNews sau A10b); phép thử trúng một phần (lưu 3/6 chunk, A5) | 350 + 260 + 350 |
| G4 | Smoke phục vụ cho từng hệ, kiểm I1–I5 | 200 |
| G5 | TTFT một request theo r ∈ {0.16, 0.3, 0.5, 0.8} + full; Fig. 15c batch 2/6/10 | 60 mỗi điểm |
| G6 | nsys P3: một request và dưới tải ⇒ lập lại `archive/lmcache_proto/reports/bottlenecks.md` | — |
| G7 | Fig. 14: full / prefix / blend, các mức tải 0.6 / 0.9 / 1.2 / 1.5 req/s | 1000 warm + 1000 mỗi mức |

**Gate G2a:**
- Mọi invariant qua trên mọi lần chạy.
- Đủ bộ mốc cho 2b: TTFT theo r, Fig. 12 (4 bộ), Fig. 14, Fig. 15c, bảng nút thắt nsys, tỉ lệ trúng so với mô phỏng, chất lượng khi phục vụ.

### 2a.4 Dung lượng kho: yếu tố quyết định tỉ lệ trúng (mô phỏng, `results/sim_store_2026-10-18.txt`)

Mô phỏng khớp xu hướng với số đo: prefix-hit mô phỏng 2.2% / 7.1% so với 3.8% / 8.4% đo được (số đo tính thêm
segment chỉ dẫn luôn trúng).

| Kho | Trúng chunk MuSiQue (sau A14 / hôm nay) | 2Wiki |
|---|---|---|
| 8 GB | 7.9% / 2.2% | 32.6% / 9.8% |
| 40 GB | 32.3% / 12.3% | 65.5% / 34.1% |
| Đủ mọi chunk (176 / 115 GiB cho 2000 request đầu) | 84.0% / 63.8% | 90.1% / 73.6% |

Paper đặt KV trên NVMe 4.8 GB/s [P §7.1], không nêu dung lượng. Kho disk ~250 GB:
- Phí lưu trữ ở host Utah là $0.6/GB/tháng ⇒ +$0.21/h, và host đó chỉ còn ~170 GB trống.
- Ở Czechia: $0.16/GB/tháng, nhưng PCIe 8–12 GB/s (vast search 2026-10-18).
- Disk listing 1.8–2.7 GB/s.

**Chờ người dùng chọn:** RAM lớn nhất máy cho phép (~40 GB) hay disk.

### 2a.5 Ngân sách (ước tính 2026-10-18, credit $6.92)

| Bước | Giờ L4 | Căn cứ |
|---|---|---|
| G1 | 0.3 | Lần thuê gemma: cài gói 3 phút + tải model (`reports/status.md` 2026-10-17 21:26–21:29) |
| G2 | **2–4 (đoán)** | Không có số đo. Laptop không chạy được vLLM/LMCache: thiếu `libcudart.so.13`, GPU sm_75 4 GB, LMCache blend dùng flash-attn |
| G3 | ~1.0 | 60 request ≈ 3–4 phút (`logs/pcie.log` 18:19 → 18:22) |
| G4 | ~0.5 | |
| G5 | ~0.9 | 5 điểm × 60 request + 6 điểm batch |
| G6 | ~0.5 | P3 lần trước (`logs/pcie2.log` 01:04 → 01:08 cho phần `run_p3.sh`) + phần dưới tải |
| G7, một bộ dữ liệu | 4.6–5.2 | Mỗi hệ: warm 10–30 phút (`results/serve`) + 1000/rate giây mỗi mức tải, mức vượt bão hòa kéo dài tới 1000/capacity |
| G7, hai bộ | 9.2–10.4 | |
| **Tổng, một bộ** | **~10–12.5 h ≈ $3.4–5.3** | Giá `pcie` $0.34–0.42/h (search 2026-10-18; on-demand trước đó $0.41/h) |
| **Tổng, hai bộ** | **~14.5–17.5 h ≈ $4.9–7.4** | Có thể vượt credit dùng được (~$6.2, vì guard hủy máy ở $0.75) |

Chưa tính:
- Phí disk nếu chọn kho disk (+$0.05–0.21/h tùy host).
- Số lần dừng-vá ngoài G2.

---

## Giai đoạn 2b: custom có chọn lọc trên nền vLLM (sửa 2026-10-22, thay bản "2b chỉ dùng CUDA")

**Quyết định người dùng (2026-10-22):** không viết lại model hay thư viện bằng CUDA, vì ba lý do:
- Như vậy là phát minh lại bánh xe.
- Khó nhanh hơn vLLM, thứ đã được rất nhiều kỹ sư tối ưu.
- Không thực tế: đổi model là phải viết lại.

Cách làm thực tế là đứng trên thư viện: chỉ viết lại phần chưa tối ưu, rồi đăng ký vào thư viện qua điểm cắm chính
thức của nó. vLLM là nền. Kết quả nguyên mẫu LMCache được chuyển sang cbe theo `reports/cbe_mapping.md`.

**Các tầng:**

| Tầng | Ai làm | Gồm |
|---|---|---|
| Nền | vLLM 0.31 (**không sửa**) | model, scheduler, paged KV, Marlin MoE / Marlin dense, flash-attn, runtime CUDA graph |
| Custom #1 (Python) | ta, `cbe/` | engine CacheBlend: segment, kho RAM + đĩa, HKVD, loading controller; cắm qua KV connector |
| Custom #2 (CUDA) | ta, `cbe/csrc/` (chưa có) | chỉ những op glue của CacheBlend mà vLLM, PyTorch và FlashInfer không có, hoặc có nhưng đo được là chưa đủ |

**Điểm cắm chính thức của vLLM 0.31** (`third_party/vllm` @ `db9527a`):
- **KV connector** `kv_connector_module_path`: đang dùng (`cbe/connector.py`).
- **Layer ngoài cây** `CustomOp.register_oot` / `PluggableLayer` (`vllm/model_executor/custom_op.py:83-100`): thay một
  layer của vLLM bằng bản của ta mà không sửa vLLM. Ví dụ, RoPE là CustomOp `rotary_embedding`
  (`model_executor/layers/rotary_embedding/base.py:14`).
- **Plugin** qua entry point `vllm.general_plugins` (`vllm/plugins/__init__.py:18,77`): cài hook của cbe trong mọi process
  (thay cho lời gọi `cbe.install()`). Đây là điều kiện để chạy với `vllm serve` nhiều process; hiện cbe chỉ chạy
  in-process.
- **Op CUDA của ta:** đăng ký bằng `torch.library` (extension C++/CUDA, build `-arch=sm_89`). Nhờ vậy CUDA graph và
  `torch.compile` coi nó như mọi op khác.

**Thang ưu tiên cho mỗi nút thắt.** Đi theo thứ tự; ghi số đo ở từng bậc trước khi lên bậc sau.
1. Cấu hình hoặc tính năng có sẵn.
2. Op có sẵn của vLLM, PyTorch hoặc FlashInfer.
3. CUDA graph (runtime có sẵn, dùng theo cách vLLM dùng).
4. Kernel CUDA riêng: chỉ khi bậc 1–3 đã đo là chưa đủ, và chỉ cho glue của CacheBlend.

**Không làm:**
- Marlin MoE: ~86% trần băng thông (`archive/lmcache_proto/reports/bottlenecks.md` §1).
- GEMM và attention của full prefill; viết lại layer model; sửa core vLLM.
- KV FP8 (B7): vLLM có sẵn (`kv_cache_dtype`), nhưng làm đổi chất lượng ⇒ để quyết định riêng.

**Đầu vào** (giả thuyết lấy từ nguyên mẫu 2a, phải đo lại trên cbe ở 2b.0):
- Trong cửa sổ blend, GPU chỉ bận 39–52%: ~3400–3650 launch, `cudaLaunchKernel` 41–61 ms CPU (`bottlenecks.md` §5).
- Kernel của model trong cửa sổ: Marlin MoE 57 ms, flash-attn 18 ms, Marlin dense 18 ms. Đây là cận dưới nếu không
  đổi lượng tính.
- Chi phí cố định khi trúng hết chunk: ~0.22 s, so với full 0.30 s (2Wiki h = 6, `p2a.md` §10).

### Các bước

**2b.0 Mốc cbe:** chính là lần đo hiệu chỉnh C0–C4 trong `reports/cbe_mapping.md` §5 (script `bench/run_cbe_cal.sh`).
- **Xong trên laptop (2026-10-22):**
  - D4: `Arena` nhiều extent, tỉ lệ trúng bằng LMCache.
  - Chính sách bỏ qua blend (`min_load_tokens`).
  - `quality.py --system cbe`, `serve2a.py` `CBE_MIN_LOAD`.
- Gate: invariant I1–I4 qua; chất lượng nằm trong CI của `quality2a`; có bảng nút thắt nsys **của cbe**.

**2b.1 Bậc 2: thay glue PyTorch eager trong cbe bằng op có sẵn của vLLM** (không viết kernel).

**Trạng thái 2026-10-22:**
- Ba dòng đầu đã làm (`cbe/vops.py`) và đã test trên laptop bằng thư viện của wheel vLLM 0.31 (sm_75): bằng nhau,
  hoặc lệch 1 ulp bf16. Có nhánh PyTorch dự phòng.
- Dòng top-r chưa làm.
- Phát hiện: `reshape_and_cache_flash` treo khi H × D < 32 (`cbe_mapping.md` §1).

| Việc | cbe hiện tại | Op có sẵn | Căn cứ | Cần kiểm |
|---|---|---|---|---|
| Nạp RAM → GPU, lưu GPU → RAM | `copy_` từng ô, cho mỗi layer × chunk × K/V | `swap_blocks_batch`: cả lô bản chép trong một lời gọi driver (`cuMemcpyBatchAsync` khi CUDA ≥ 12.8) | `vllm/_custom_ops.py:2852-2875` | Phiên bản CUDA trên host. Cho phép ô 64 token (sửa D4) mà không tăng số launch |
| Sửa RoPE | `rotate_by`: ~10 op PyTorch fp32 | `rotary_embedding` của vLLM. Lưu K **trước RoPE** (xoay ngược bằng `inverse=True` lúc lưu, nằm ngoài đường găng); lúc nạp, xoay theo vị trí mới. Repo gốc CacheBlend cũng lưu K trước RoPE (`llama.py:177-183`) | `vllm/_custom_ops.py:210-234` | Truyền K ở vị trí `query`, `key=None`. Sai số so với bản fp32 |
| Ghi vào paged cache | `index_put` K, V riêng | `reshape_and_cache_flash` (theo slot mapping) | `vllm/_custom_ops.py:2544` | Layout 4-D của vLLM 0.31 |
| Top-r theo từng request | `torch.topk` + `sort` cho mỗi request | `top_k_per_row_prefill` (kernel top-k theo đoạn của indexer DSA) | `vllm/_custom_ops.py:3016` | Giới hạn của k (r = 0.5 ⇒ k ~1.4K). Mỗi request có k khác nhau |

Test: so với bản PyTorch (bằng nhau, hoặc trong sai số bf16).
- Chạy được trên laptop: nạp `_C_stable_libtorch.abi3.so` của wheel vLLM 0.31 cùng CUDA 13 runtime vào torch 2.11
  (`CBE_VLLM_LIB`, `cbe/vops.py`).
- Engine vLLM đầy đủ vẫn không chạy được trên laptop.

**2b.2 Bậc 3: CUDA graph cho vòng blend.**
- Điều kiện: vòng layer không còn đồng bộ host (đã có từ B13s) và không đổi kích thước trong một bucket.
- Capture theo bucket (tổng token, tổng số hàng tính lại), giống cách vLLM capture decode theo `cudagraph_capture_sizes`.
- Phần chờ đĩa giữ ngoài graph (chờ theo layer bằng event).
- Đo: GPU bận trong cửa sổ blend (mục tiêu ≥ 85%, ước tính) và TTFT, A/B cùng host.

**2b.3 Bậc 4: kernel CUDA riêng** (`cbe/csrc/`, `torch.library`, sm_89). Chỉ làm những mục còn là nút thắt trong nsys
sau 2b.2:
- **K1 loader gộp:** trong một kernel mỗi layer, đọc ô pinned qua UVA, xoay RoPE, điền 0 cho gap và ghi vào paged cache
  (thay 2–4 op của 2b.1).
- **K2 HKVD gộp:** tính độ lệch K và top-k theo đoạn. Chỉ làm nếu `top_k_per_row_prefill` không dùng được.
- **K3 mask chính xác (A4):** cải thiện chất lượng ~+0.02 F1 (`p2_diagnosis.md` §13), không phải tốc độ.
  - Trước hết thử `custom_mask` của FlashInfer. vLLM pin `flashinfer-python==0.7.0.post1` (`requirements/cuda.txt:17`);
    API ở https://docs.flashinfer.ai/api/prefill.html, cần kiểm trên đúng bản này.
  - Chỉ viết kernel riêng nếu FlashInfer chậm hơn flash-attn quá ngưỡng. Ngưỡng chốt khi có số đo.

Mỗi kernel cần đủ ba thứ: test bằng nhau với bản PyTorch, microbench bằng CUDA events, A/B TTFT cùng host.

**2b.4 Ngoài CUDA** (chỉ làm nếu C3 cho thấy đọc đĩa còn nằm trên đường găng): đọc đĩa ngoài GIL. Thử cơ chế có sẵn
trước (cbe đã dùng `fadvise` + `preadv`), sau đó mới viết bộ đọc C++.

**Gate G2b:**
- Mỗi bậc có A/B cùng host và nsys; chất lượng nằm trong CI.
- Fig. 12 TTFT và Fig. 14 (kho đĩa, MuSiQue + 2Wiki) đo lại trên cbe + 2b.
- Full và prefix không cần đo lại: chỉ dùng vLLM (`cbe_mapping.md` §2a).

**Ngân sách (ước tính, 2026-10-22):**

| Phần | Giờ L4 | Cách tính |
|---|---|---|
| 2b.0 | ~1.6 + gỡ lỗi (không biết trước) | `cbe_mapping.md` §4 |
| 2b.1–2b.3 | ~0.5–1 mỗi bậc | Smoke + A/B 60 request + nsys, theo G5/G6 của 2a |
| Fig. 14 cuối, chỉ blend, 2 bộ | ~2.7 | Mỗi bộ: 1000/0.6 + 1000/0.9 + 1000/1.2 + 1000/1.5 = 4278 s, cộng làm nóng 5–8 phút (2d) |
| **Tổng** | **~6–7.5 + gỡ lỗi** | ≈ $2–3 ở mức $0.30–0.38/h. **Credit hiện $1.20 ⇒ cần nạp thêm trước 2b** |
