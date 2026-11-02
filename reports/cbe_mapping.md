# Engine `src/cbe/` so với nguyên mẫu LMCache: tối ưu, ánh xạ kết quả, phần phải đo (cập nhật 2026-10-22)

**Yêu cầu (người dùng, 2026-10-22):**
- `src/cbe/` là engine chính, cắm vào vLLM 0.31 qua `kv_connector_module_path`, không dùng LMCache.
- cbe phải **ít nhất bằng**, tốt nhất là **hơn**, nguyên mẫu LMCache đã vá (GĐ1–2a) ở mọi điểm.
- Kết quả cũ chuyển sang cbe theo cách rẻ nhất. Chỉ những gì thật sự phải đo mới đem đi đo, và chỉ đo sau khi đã tối
  ưu hết mức có thể trên laptop.

**Sổ nội bộ, không phải báo cáo chính.** Quyết định người dùng (2026-10-22):
- Số đã chuyển với độ tin cậy rất cao (tương đương theo code/test **và** hiệu chỉnh C1/C2 nằm trong vùng nhiễu) được
  dùng trong báo cáo chính như kết quả của cbe, **không kèm dòng phương pháp**.
- Nguồn gốc của từng số chỉ ghi ở sổ này và trong metadata `results/`.
- Số chưa kiểm chứng như vậy không đưa vào báo cáo chính như số của cbe; chúng nằm ở danh sách chờ ngân sách §6.

**Nhãn nội bộ.** Mỗi số mang một trong bốn nhãn:
  - **[đo-cbe]**: đo trên cbe.
  - **[chuyển: căn cứ]**: số của nguyên mẫu, áp dụng cho cbe nhờ chứng minh tương đương.
  - **[ước tính]**: tính offline từ số đo, có ghi giả định.
  - **[nguyên mẫu]**: chỉ đúng cho nguyên mẫu.
- Cách trình bày với hội đồng (có căn cứ):
  - LMCache 0.5.6 không hỗ trợ Qwen3-MoE (`NotImplementedError`, LMC `compute/models/utils.py`).
  - LMCache không chạy với vLLM 0.31 nếu không vá (CLAUDE.md, "Sự thật đã kiểm chứng").
  - Vì vậy ta dựng nguyên mẫu trên LMCache có vá (hơn 20 lỗi, `archive/lmcache_proto/reports/weaknesses.md`), rồi viết engine riêng.

## 1. Từng điểm khác nhau: cbe giờ bằng hay hơn nguyên mẫu

Code: `src/cbe/`. Test: 17 test trong `tests/cbe/test_cbe.py`. Cả bộ cbe + blend + ref có 98 test qua và 1 test bỏ qua (test cần
op vLLM, chạy riêng với `CBE_VLLM_LIB`, qua). Các bộ test trước đây nhiễm chéo `default_dtype`; đã sửa thành fixture
theo module.

| # | Thành phần | Nguyên mẫu (LMCache + `archive/lmcache_proto/blend/fix2a.py`) | cbe hiện tại | So sánh, căn cứ |
|---|---|---|---|---|
| D1 | Toán blend (HKVD check layer 1, top-r, A5, mask dưới-phải) | `fix2a.blend_rows` | Chép nguyên văn | **Bằng**: test bằng nhau tuyệt đối (`test_blend_rows_equals_phase_2a`) |
| D2 | Attention của blend | `flash_attn_varlen_func(causal=True)` | Cùng hàm của vLLM, cùng tham số | **Bằng** |
| D3 | Sửa RoPE | Xoay về vị trí cũ rồi tới vị trí mới, bf16 | Lưu K **trước RoPE** như repo gốc CacheBlend (`llama.py:177-183`): xoay ngược lúc lưu (stream phụ), xoay tới vị trí mới lúc nạp, bằng `rotary_embedding` của vLLM | **Bằng về số học**: cùng hai lần làm tròn bf16 như nguyên mẫu. **Hơn về chi phí**: 1 kernel/layer thay ~15 |
| D4 | Dung lượng kho | Mỗi segment đúng kích thước | Mỗi chunk đúng n hàng, gồm 1–8 extent (`cbe.store.Arena`); file đĩa đúng số byte | **Bằng**: mô phỏng bằng chính `Arena`, lệch ≤ 0.3 điểm % (§2) |
| D5 | Đường lưu | Host chờ D2H một lần ở `wait_for_save` | D2H trên stream phụ, không chờ; chép theo lô | **Hơn** (bớt việc trên đường TTFT; chưa đo) |
| D6 | Lookup | Lookup server qua ZMQ; có thể trả `None` (đang tra) để vLLM thử lại ở bước sau (LMC `vllm_v1_adapter.py:1400-1440`) | Đồng bộ, trong process | **Hơn** (chưa đo; xem §4) |
| D7 | Đọc đĩa | 16 luồng, đọc nguyên chunk, đồng bộ trước blend (0.04–0.07 s/request trên đường găng, `p2a.md` §10b) | `fadvise` + một `preadv`/layer, chờ theo từng layer (chồng với tính) | **Hơn** (chưa đo trên L4) |
| D8 | Nạp RAM → GPU, ghi paged | Chép từng object/layer + shim | 1 lời gọi `swap_blocks_batch` cho mọi extent của mọi chunk + 1 `reshape_and_cache_flash` mỗi layer: đúng op vLLM tự dùng (`kv_offload/cpu/gpu_worker.py:33-65`, `flash_attn.py:1523-1541`) | **Hơn**: theo đếm trong code, 6 chunk 1 extent: ~31 → 5 lệnh/layer (~1500 → 240/request); test bằng nhau ở cỡ Qwen3 (4 × 128, bf16) |
| D9 | Ngữ nghĩa phục vụ (A5, A16–A20, A22, A23) | `fix2a.py` | `src/cbe/connector.py`, `src/cbe/store.py` | **Bằng** (test CPU) |
| P1 | Bỏ qua blend khi nạp được ít | LMCache có tham số `blend_min_tokens` nhưng không dùng (LMC `v1/config.py:157`, TODO ở `blender.py:46`) | `min_load_tokens = 1500`: nạp ít hơn thì để vLLM tính lại cả prompt (chunk mới vẫn được lưu) | **Hơn** (§3, ước tính offline) |

**Hai giới hạn tìm thấy khi test trên laptop:**
- **`reshape_and_cache_flash` của vLLM treo khi số head × head_dim < 32.** Kernel chạy với `block = min(H × D, 512)`
  luồng (`csrc/libtorch_stable/cache_kernels.cu:886`), và nhánh dành cho layout này lặp theo `head += luồng / 32`.
  Qwen3 có 4 × 128 nên không bị. cbe tự chuyển về nhánh PyTorch khi tích nhỏ hơn 32.
- **Cách chạy op vLLM trên laptop:** nạp thư viện `_C_stable_libtorch.abi3.so` của wheel 0.31 vào torch 2.11, cộng
  CUDA 13 runtime. Cả 3 op đều chạy trên sm_75. Engine vLLM đầy đủ thì không chạy được trên laptop: cần torch 2.13
  cùng ~60 gói, mạng chỉ ~200 kB/s, và flash-attn cần sm_80 trở lên.

## 2. Tỉ lệ trúng kho (offline, `bench/analysis/sim_cbe_store.py` → `results/sim_cbe_store_2026-10-22.txt`)

**Cách mô phỏng:**
- LRU theo byte, độ dài token thật của từng chunk, dung lượng theo **GiB**. Cả hai kho đều tính theo GiB: LMC
  `local_cpu_backend.py:933` và `cpu_gb × 2^30` của cbe. Bản mô phỏng đầu của tôi dùng 10^9 byte, sai 7%; đã sửa.
- Dòng "cbe" chạy **chính lớp `Arena`** của engine.

| Kho | Bộ | Đo trên nguyên mẫu (@0.6 / 0.9 / 1.2 / 1.5) | Mô hình LMCache | cbe ô 512 (bản cũ) | **cbe Arena (hiện tại)** |
|---|---|---|---|---|---|
| RAM 24 GiB | MuSiQue | 23.6 / 25.1 / 22.5 / 26.2 | 23.7 / 25.2 / 22.6 / 26.4 | 20.7 / 22.2 / 20.0 / 23.2 | **23.6 / 25.1 / 22.6 / 26.2** |
| RAM 24 GiB | 2Wiki | 61.6 (một số chung) | 61.8 / 61.6 / 62.0 / 61.8 | 54.6 / 53.8 / 54.3 / 54.7 | **61.8 / 61.5 / 61.8 / 61.5** |
| RAM 16 + đĩa 200 GiB | cả hai | 84.0–98.8 | trùng số đo | trùng | **trùng** |

**Đọc bảng:**
- Mô hình LMCache khớp số đo trong khoảng 0.2 điểm %, nên mô phỏng đáng tin.
- cbe Arena bằng LMCache trong khoảng ≤ 0.3 điểm %.
- Cái giá: trung bình 2.3–3.1 extent mỗi chunk. Chi phí này không còn đáng kể, vì cả lô extent chỉ cần một lời gọi
  `swap_blocks_batch` (D8).
- Ở kho đĩa, phần trúng nằm sẵn trong RAM (không phải đọc đĩa): cbe MuSiQue 16.7–20.0%, 2Wiki 54.6–59.9%, gần như
  bằng mô hình LMCache (16.8–20.0%, 54.8–60.0%); bản ô 512 thấp hơn 2–8 điểm %.

## 3. Bỏ qua blend khi nạp ít (offline, `bench/analysis/skip_threshold.py` → `results/skip_threshold_2026-10-22.txt`)

**Dữ liệu:** các request được phục vụ một mình ở cả hai lần chạy (request trước đã có token đầu khi request này đến),
so blend 2a với full trên **cùng request**.

**Kết quả:** blend chậm hơn full ở 96–100% request nạp dưới 1000 token, ở 68–100% request nạp 1000–1200 token, và
nhanh hơn ở 66–76% request nạp từ 2000 token trở lên. Điểm hòa vốn nằm ở 1200–2000 token, khớp với công thức:
- T ≈ chi phí cố định của blend / ((1 − r) × chi phí full mỗi token) ≈ 0.2 s / (0.84 × 170 µs) ≈ 1400.
- 0.2 s: chi phí cố định của blend, `p2a.md` §10. 170 µs/token: chi phí full prefill mỗi token, cùng nguồn.

Chính sách "chỉ blend khi nạp ≥ T", tính offline trên dữ liệu của nguyên mẫu **[ước tính]**:

| Kho / bộ | Thời gian phục vụ p50 (s): blend 2a → T = 1500 → full | F1 (mọi cặp): blend 2a → T = 1500 → full |
|---|---|---|
| RAM 24 GiB, MuSiQue | 0.673 → **0.469** → 0.483 | 0.317 → 0.315 → 0.316 |
| RAM 16 + đĩa 200, MuSiQue | 0.421 → **0.399** → 0.483 | 0.305 → 0.305 → 0.316 |
| RAM 24 GiB, 2Wiki | 0.394 → **0.287** → 0.295 | 0.408 → **0.431** → 0.437 |
| RAM 16 + đĩa 200, 2Wiki | 0.330 → **0.278** → 0.296 | 0.398 → **0.411** → 0.433 |

**Đọc bảng:**
- Với chính sách này, p50 không còn chậm hơn full ở cấu hình nào.
- Chất lượng trên 2Wiki tăng: request bị bỏ qua blend nhận đúng output của full.

**Hạn chế:**
- T chọn từ chính dữ liệu này. Tuy vậy, mọi T trong khoảng 1200–2000 cho kết quả gần nhau.
- Tập "phục vụ một mình" là tập con của các request.
- Ngưỡng phải đặt lại theo chi phí cố định của cbe. Chi phí đó chưa đo, và sẽ giảm sau 2b, kéo T xuống theo.

**Đuôi dài của nguyên mẫu (chưa rõ nguyên nhân):**
- Ngay cả khi được phục vụ một mình, 10–15% request blend mất ~0.6–1.3 s, trong khi full không có đuôi. Ví dụ MuSiQue
  kho đĩa: p90 0.98 s so với full 0.54 s.
- Những gì đã loại trừ (đều đã kiểm): cửa sổ blend (`blend_host` 0.12 s ở cả hai nhóm), đọc đĩa, khoảng cách tới
  request trước, JIT theo kích thước mới.
- *Giả thuyết:* lookup bất đồng bộ của LMCache trả `None` (D6). cbe không có cơ chế này. Chỉ kiểm được bằng phép đo
  phục vụ (C4).

## 4. Kết quả chuyển sang cbe

| Kết quả | Nhãn | Căn cứ / điều kiện |
|---|---|---|
| Full, `full_sep`, prefix (APC), chẩn đoán model nhỏ, Mistral/Gemma, P1, kernel model trong nsys | [chuyển] | Không đi qua LMCache |
| Chất lượng Fig. 12 (4 bộ), trúng một phần, chất lượng khi phục vụ + giám khảo | [chuyển: D1, D2, D3, D9] | Phép tính như nhau, số học RoPE như nhau; kiểm lại bằng C2 (nằm trong CI) |
| Tỉ lệ trúng Fig. 14 (cả kho 24 GiB lẫn kho đĩa) | [chuyển: §2] | Mô phỏng chạy chính `Arena` của cbe |
| Thời gian phục vụ và F1 với chính sách bỏ qua blend | [ước tính, §3] | Từ số đo của nguyên mẫu |
| TTFT một request, Fig. 15c, Fig. 14 (TTFT dưới tải) | [nguyên mẫu] → **cận trên cho cbe** sau C1 + C4 | Chờ thời gian hàng đợi W(n+1) = max(0, W(n) + S(n) − A(n+1)) không giảm khi thời gian phục vụ S tăng (Lindley). Nếu cbe phục vụ mỗi request không chậm hơn, số của nguyên mẫu là cận trên |
| Bảng nút thắt nsys | [nguyên mẫu] | Đầu vào 2b phải lấy từ cbe (C3) |
| Lỗi riêng của LMCache gốc (A14, B12, B6, A12/A13) | Không chuyển | Là lý do phải tự viết engine |

## 5. Những gì **thật sự phải đo** (đã tối ưu hết mức làm được trên laptop)

Script: `scripts/jobs/run_cbe_cal.sh`. Dừng ở lỗi đầu tiên; mã thoát 3 là invariant vỡ; chạy lại được từ chỗ dừng.

| Bước | Vì sao không tránh được | Nội dung | Thời gian (ước tính) |
|---|---|---|---|
| C0 | cbe **chưa từng chạy trong engine vLLM thật**. Laptop không chạy được engine (§1) | Smoke: trúng hết, trúng một phần, batch 6, phục vụ có đĩa; kiểm op vLLM thực sự được dùng | 0.3 h setup + 0.2 h + **gỡ lỗi không biết trước** (2a G2 tốn 5 lần dừng-vá) |
| C1 | Thời gian là thứ duy nhất không suy được từ code | TTFT một request, 2Wiki 60 request, r = 0.16 / 0.8, A/B xen kẽ cbe / nguyên mẫu / `full_sep` cùng host | ~0.5 h |
| C2 | Xác nhận phần chuyển chất lượng (D3 đổi cách làm tròn) | MuSiQue 150, r = 0.16 | ~0.15 h |
| C3 | Đầu vào của 2b phải là nút thắt của cbe | nsys một request | ~0.15 h |
| C4 | Kiểm cận trên Lindley dưới continuous batching + đuôi dài (§3) | Fig. 14 MuSiQue 0.9 req/s, kho 16 + 200 GiB, không bỏ qua blend; cùng request với nguyên mẫu | ~0.6 h (làm nóng 2000 + 1000 request) |

**Tổng:** ~1.9 h cộng thời gian gỡ lỗi; ở mức $0.30–0.38/h là ≈ $0.6–0.7, chưa tính gỡ lỗi.
- Credit $1.20; guard hủy máy ở $0.75 ⇒ chỉ dùng được ~$0.45 ⇒ **chưa đủ** cho C0–C4.
- Cần người dùng chọn: nạp thêm credit, hoặc hạ ngưỡng guard, hoặc chỉ chạy C0–C3 (khi đó Fig. 14 giữ nhãn
  [nguyên mẫu] và chưa có cận trên).
- **Không cần đo lại:** chất lượng của 4 bộ, Fig. 15c, các mức tải khác của Fig. 14 (nếu C1 và C4 cho thấy cbe ≤
  nguyên mẫu), full / prefix.

## 6. Chỗ cbe có thể vượt nguyên mẫu: chờ ngân sách để đo (mỗi mục là giả thuyết + cách đo)

| # | Giả thuyết (cơ chế) | Căn cứ | Cách đo | Chi phí ước tính |
|---|---|---|---|---|
| V1 | TTFT một request thấp hơn nguyên mẫu (0.245 s): ít lệnh hơn trong cửa sổ blend (D3, D8), không chờ lưu (D5) | Đếm lệnh theo code (§1); nguyên mẫu GPU bận 39–52% (`bottlenecks.md` §5) | Có trong C1; đo thêm r = 0.3 / 0.5 nếu C1 cho thấy chênh lệch thay đổi theo r | ~0.2 h |
| V2 | Fig. 14 nhanh hơn ở mọi mức tải (p50 lẫn p90) | Cận Lindley (§4); D5–D8 | Lặp C4 cho 0.9 / 1.2 / 1.5 req/s, cả MuSiQue lẫn 2Wiki, kho đĩa 200 GiB | ~2.7 h + đĩa 300 GB |
| V3 | Hết đuôi dài khi phục vụ (nguyên mẫu p90 ~2× full khi request được phục vụ một mình) | Giả thuyết: lookup bất đồng bộ của LMCache (D6), §3 | Đọc p90 của C4 so với nguyên mẫu; nếu còn đuôi thì nsys dưới tải | Có trong C4 (+0.3 h nsys) |
| V4 | Bỏ qua blend khi nạp ít làm p50 ≤ full ở mọi cấu hình, đồng thời tăng F1 2Wiki | Ước tính offline §3 | Fig. 14 với `CBE_MIN_LOAD` = T đặt lại từ chi phí cố định đo ở C1 / C4 | ~1.4 h mỗi bộ |
| V5 | Đọc đĩa chồng lên lúc tính: bớt 0.04–0.07 s/request so với nguyên mẫu | D7; nguyên mẫu đọc đồng bộ (`p2a.md` §10b) | `disk_s` và TTFT trong C4 trên đĩa ≥ 2 GB/s | Có trong C4 |
| V6 | Fig. 15c (batch 2 / 6 / 10) nhanh hơn | D8 bớt lệnh, tỉ lệ thuận với số request gộp | Lặp G5 batch của 2a với `--system cbe` | ~0.4 h |
| V7 | 2b.2 (CUDA graph) đưa cửa sổ blend về gần tổng thời gian kernel (~93 ms + glue) | `bottlenecks.md` §1, §5 | PLAN §2b.2 | theo PLAN §2b |

## 7. Trạng thái chuyển giao sau job cal (2026-10-23 00:15) và phần cần đo thêm

**Đã chuyển được, không đo lại:**

| Kết quả | Căn cứ |
|---|---|
| TTFT một request theo r | Đo trực tiếp trên cbe ở r = 0.16 và 0.8. Chênh cbe − nguyên mẫu không đổi theo r: −0.010 [−0.013, −0.008] và −0.012 [−0.013, −0.011] ⇒ r = 0.3 / 0.5 = số nguyên mẫu − 0.011 s |
| Chất lượng Fig. 12 (4 bộ), trúng một phần, chất lượng khi phục vụ, giám khảo | Điểm cbe − nguyên mẫu: CI chứa 0 ở cả hai r. Output trùng 53/60 và 55/60, bằng mức không tất định của chính nguyên mẫu (53/60). Smoke MuSiQue trùng 16/16. C2 đang chạy |
| Tỉ lệ trúng kho | Mô phỏng `Arena`; smoke phục vụ đo 19.8% so với mô phỏng 18.8% |
| Full, prefix, chẩn đoán model, P1 | Không đi qua engine KV |

**Chưa chuyển được, cần đo:**
- Fig. 14 (TTFT dưới tải, 2 bộ × 4 mức).
- Fig. 15c (batch).

Lý do không chuyển được:
- Dưới tải, đường lookup / lưu / đọc đĩa của cbe khác nguyên mẫu.
- Nguyên mẫu có đuôi dài chưa rõ nguyên nhân.
- C4 trên máy này đọc đĩa chậm hơn máy nguyên mẫu: 1 luồng 0.79 GB/s, so với 5.6 GB/s ở máy Brazil.

Kế hoạch đo thêm: xem câu trả lời cho người dùng ngày 2026-10-23 (E1a, E1b, E2).

## 8. Lỗi đo trong mọi số Fig. 14 trước 2026-10-23 (phát hiện 2026-10-23 04:30)

**Lỗi:**
- `LLM.generate` đặt `output_kind = FINAL_ONLY` thẳng trên đối tượng `SamplingParams` được truyền vào
  (`vllm/entrypoints/offline_utils.py:569`).
- `bench/serving/serve2a.py` dùng chung `sp` cho bước làm nóng (`llm.generate`) và bước đo (`add_request`).

**Hệ quả:**
- Mọi lần chạy có làm nóng (blend nguyên mẫu, cbe, prefix) chỉ nhận output khi request xong, nên "TTFT" ghi lại là
  **thời điểm token cuối**: done − first = 0.0 ms ở 100% request, kiểm trên `results/serve2a`.
- Full không làm nóng, nên đo đúng TTFT (decode p50 76–284 ms).
- Vì vậy mọi so sánh Fig. 14 cũ (GĐ1, 2a, 2d, C4) **thiên vị chống lại blend** một khoảng cỡ thời gian decode.
- Các kết luận kiểu "blend chậm hơn full dưới tải" cần coi là cận dưới cho blend.
- Không ảnh hưởng: TTFT một request (C1, `quality.py` dùng `metrics.first_token_ts`), chất lượng, tỉ lệ trúng.

**Sửa:** `sp_warm` riêng, kèm assert `CUMULATIVE` (`bench/serving/serve2a.py`).

**Số thay thế:** thông lượng dưới SLO (job `slo`, tìm nhị phân) đo lại toàn bộ, nên số Fig. 14 cũ không chuyển sang được.
