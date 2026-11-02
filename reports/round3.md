# Vòng 3: profile và kernel riêng cho cấu hình 1.1 (nhật ký, cập nhật ngay khi có số)

Quyết định: `docs/decisions.md` (2026-11-02): thứ tự cờ chưa quét → op vLLM → CUDA graph → kernel riêng; giai đoạn
không cần quyền host (ncu bị chặn trên vast, `docs/environment.md`); làm liền sau vòng 2 (`reports/tune_c11.md`).

## 0. Điểm xuất phát (từ vòng 2)

- 1.1 (TQ 4-bit + W4A8 FP8) với cấu hình cuối vòng 0 đạt 0.229 req/s, trượt 0.25; full đạt 0.354 (`reports/tune_c11.md` §2).
- Bước chỉ-decode (log scheduler, *ước tính*): độ dốc ≈ 7.8 ms/request so với 3.2 của full; 16 request ≈ 145 ms.
- Nghi phạm từ mã nguồn (chưa đo): kernel decode TurboQuant của vLLM v0.31.0 trên CUDA chạy lưới (B, Hq, splits),
  BLOCK_KV = 4, num_warps = 1 (`vllm/v1/attention/ops/triton_turboquant_decode.py:552-588`) ⇒ mỗi KV head giải nén 8 lần
  (32 Q / 4 KV head). vLLM đã có bản gom nhóm GQA cho ROCm (FlyDSL, `turboquant_attn.py:1129-1166`), CUDA thì chưa.

## 1. Chuẩn bị trên laptop (2026-11-02 ~01:00–01:40, không dùng GPU thuê)

- `src/tqgqa/decode.py`: stage 1 gom nhóm GQA (lưới B × Hk × splits, một chương trình giải nén mỗi ô KV một lần rồi nhân với
  cả nhóm 8 Q head bằng `tl.dot`; tùy chọn ieee / tf32 / fp16), cùng bố cục `mid_o` để dùng lại stage 2 của vLLM.
- `tests/tqgqa/test_decode.py`: so với `triton_turboquant_decode_attention` của vLLM 0.31 trên cache TQ thật (ghi bằng
  `triton_turboquant_store` của vLLM), 3 kiểu (4bit_nc, k3v4_nc, 3bit_nc) × 4 bộ độ dài (1; 33; 17/3001/64/950; 16 × 2900).
  Trên laptop chạy qua shim chỉ chứa các file kernel v0.31.0 (vLLM bản cài trên laptop đòi CUDA 13, không import được):
  **12/12 qua**, sai số tuyệt đối tối đa ≤ 1.5e-3 (fp16), ≤ 5e-4 (ieee).
- Đo sơ bộ trên **GTX 1650 (sm_75) của laptop, KHÔNG phải L4**, 1 layer, ngữ cảnh 2 900 token:

| B | vLLM | GQA ieee ô 16 | GQA fp16 tốt nhất |
|---|---|---|---|
| 1 | 0.41–0.49 ms | 0.46 ms | 0.46–0.48 ms |
| 8 | 3.01 ms | 3.29 ms | 2.61 ms |
| 16 | 4.74–6.09 ms | 5.20 ms | 4.2–5.1 ms |

  Băng thông hiệu dụng (KV nén đọc / thời gian) chỉ ~3–6 GB/s ở cả hai, rất xa đỉnh ⇒ trên GPU này giả thuyết "giải nén 8
  lần là nút thắt" **chưa được ủng hộ**; *giả thuyết* thay thế: kernel bị giới hạn độ trễ (load byte rời + gather centroid
  phụ thuộc nhau, vòng lặp tuần tự). Chỉ kết luận được trên L4.
- Script cho L4: `src/tqgqa/bench_decode.py` (microbench 1 layer, batch 1–16), `bench/profiling/profile_decode.py` (thời gian GPU mỗi
  bước decode theo nhóm kernel, torch.profiler/CUPTI, full vs 1.1 vs chỉ TQ, có và không CUDA graph),
  `scripts/jobs/run_round3.sh` (job `r3`, chạy sau t11 trên cùng máy).

## 2. Cờ chưa quét ở vòng 2 (bậc 1 của thứ tự vòng 3), tìm từ mã nguồn v0.31.0 (2026-11-02 ~03:10)

- **`attention_config.tq_max_kv_splits_for_cuda_graph`** (mặc định 32, `vllm/config/attention.py:64`): số lần chia KV
  `NUM_KV_SPLITS` của kernel decode TurboQuant, cố định để CUDA graph có lưới không đổi
  (`v1/attention/backends/turboquant_attn.py:354-358`). Lưới stage 1 = (B, Hq = 32, NUM_KV_SPLITS), `num_warps=1`,
  `BLOCK_KV=4` (`v1/attention/ops/triton_turboquant_decode.py:552-588`); stage 2 gộp các split. Truyền được qua
  `LLM(attention_config={...})` (`entrypoints/llm.py:217,281`) ⇒ thử bằng `--engine` của `serve2a`/`tune.py` (tag tên
  file đã sửa để làm phẳng giá trị dict, `bench/serving/serve2a.py:193-194`; tag cũ không đổi).
- `src/tqgqa/bench_decode.py` thêm `--splits 4,8,16,32,64`: đo kernel vLLM ở mỗi số split (cùng cache, sai số so với 32).
  *Giả thuyết* (chưa đo): ở B = 16, ngữ cảnh ~2 900 token, 32 split × BLOCK_KV 4 cho mỗi chương trình ~23 vòng lặp; ít
  split hơn giảm ghi `mid_o` + stage 2 nhưng giảm song song; nhiều hơn thì ngược lại. Chỉ thử end-to-end (thách đấu j = 8)
  nếu microbench thấy giá trị khác 32 nhanh rõ.
- `performance_mode interactivity` (đổi `cudagraph_capture_sizes` thành 1–32 dày đặc) đã quét ở vòng 2: hòa
  (`reports/tune_c11.md` §3) ⇒ không cần quét `cudagraph_capture_sizes` riêng.

## 3. Kết quả trên L4 (job r3, instance 58622084, máy 139089; 2026-11-02 03:31–03:33)

**Kiểm tính đúng** `tests/tqgqa/test_decode.py` trên vLLM 0.31 thật: **12/12 qua** (`logs/r3/test.log` trên máy).

**Microbench 1 layer** (`src/tqgqa/bench_decode.py`, `results/round3/bench_decode_turboquant_4bit_nc.json`; GPU "NVIDIA L4";
KV `turboquant_4bit_nc`, ngữ cảnh 2 900 token mỗi request, 32 Q / 4 KV head, D 128, block 32; trung vị 50 lần, CUDA
event). Băng thông hiệu dụng = byte KV nén đọc (B × 2 900 × 4 head × 134 B/slot) / thời gian.

| B | vLLM (32 split) | GQA fp16 ô 16, 4 warp | GQA tf32 | GQA ieee | Nhanh hơn (fp16) | Băng thông vLLM → GQA fp16 |
|---|---|---|---|---|---|---|
| 1 | 0.189 ms | 0.126 ms | 0.247 | 0.162 | 1.5× | 8.2 → 12.3 GB/s |
| 4 | 0.353 | 0.168 | 0.179 | 0.285 | 2.1× | 17.6 → 37.0 |
| 8 | 0.597 | 0.213 | 0.237 | 0.553 | 2.8× | 20.8 → 58.5 |
| 12 | 0.843 | 0.245 (0.231 ở 2 warp) | 0.300 | 0.725 | 3.4× | 22.1 → 80.6 |
| 16 | 1.149 | **0.291** | 0.379 | 0.920 | **3.9×** | 21.7 → 85.4 |

- Sai số tuyệt đối tối đa so với kernel vLLM: GQA fp16 ≤ 1.5e-3, tf32 ≤ 3.9e-3, ieee ≤ 2.4e-4; chính kernel vLLM khi
  đổi số split lệch ≤ 2.4e-4 (chỉ do thứ tự cộng). Mô hình chạy BF16 (độ phân giải tương đối 2^-8 ≈ 3.9e-3), nên sai số
  fp16 *có thể* nhỏ hơn làm tròn đầu ra; phải kiểm end-to-end (greedy 16 câu, như `serve2a`) trước khi dùng.
- **Kernel vLLM chỉ đạt ~22 GB/s** khi B ≥ 8, tức ~7 % đỉnh băng thông L4 (300 GB/s, datasheet NVIDIA L4) và ~9 % băng
  thông copy VRAM đo được (231 GB/s, `docs/environment.md`) ⇒ **không bị giới hạn băng thông**; thời gian tăng gần tuyến
  tính theo B (≈ 0.065 ms/request/layer). Bản gom nhóm GQA đạt 85 GB/s ở B = 16, khớp giả thuyết "giải nén mỗi KV head 8
  lần" (§0): trên GTX 1650 (§1) chưa thấy, trên L4 thấy rõ.
- **Cờ `tq_max_kv_splits_for_cuda_graph` (bậc 1): không giúp.** Kernel vLLM ở 4 / 8 / 16 / 32 / 64 split, B = 16: 1.26 /
  1.25 / 1.25 / 1.24 / 1.29 ms ⇒ 32 (mặc định) đã tốt nhất trong nhiễu đo (~8 %: cùng cấu hình 32 split đo 1.149 và 1.239
  ms trong cùng job). Không thách đấu end-to-end.
- **Bậc 2 (op có sẵn của vLLM): không có.** Trên CUDA, backend TURBOQUANT chỉ có `triton_turboquant_decode_attention`;
  bản gom nhóm GQA của vLLM (FlyDSL) chỉ chạy trên ROCm gfx950 (`turboquant_attn.py:1129-1166`). Bậc 3 (CUDA graph):
  đã bật sẵn (FULL_AND_PIECEWISE, log engine vòng 2).
- *Ước tính* lợi ích ở bước decode (công thức: 48 layer × (t_vLLM − t_GQA), 48 layer: `docs/config.md`; t ở B = 16,
  ngữ cảnh 2 900 từ bảng trên): 48 × (1.149 − 0.291) ≈ **41 ms/bước** ở 16 request, so với bước đo được ≈ 145 ms
  (`reports/tune_c11.md` §2) ⇒ còn ~104 ms, vẫn cao hơn full (~58 ms ở 15 request). Ngữ cảnh thật trung bình ~3.8 K
  token (`reports/tune_full.md` §6) nên phần tiết kiệm thật có thể lớn hơn. Phần còn lại (W4A8 FP8? store TQ?) chờ profile.

## 4. Profile bước decode trên L4 (job r3, `bench/profiling/profile_decode.py`, CUDA graph bật; 2026-11-02 ~03:35–03:45)

Batch 16 request × ngữ cảnh 2 900 token văn bản thật (MuSiQue r15), 128 bước decode; thời gian kernel mỗi bước = (lần
chạy prefill + 128 token − lần chạy chỉ prefill) / 128, torch.profiler (CUPTI) ⇒ *ước tính* (bước đầu trộn với prefill
còn dở do chunked prefill). Nguồn: `logs/r3/pfull.log`, `logs/r3/pc11.log` (máy), `results/round3/profile_{full,c11}.json`.

| Nhóm kernel (ms/bước) | full (BF16 KV, W4A16) | 1.1 (TQ 4-bit + W4A8 FP8) | chênh |
|---|---|---|---|
| attention decode | 22.6 (FlashAttention split-KV) | **59.5** (`_tq_decode_stage1` 58.8 + stage 2 0.7) | **+36.9** |
| MoE Marlin | 25.2 (W4A16) | 27.1 (W4A8 FP8) | +1.9 |
| GEMM Marlin (dense) | 3.4 | 3.5 | |
| GEMM khác (cuBLAS/cutlass) | 2.5 | 3.4 (thêm `q @ Pi^T` của TQ, sgemm 0.65) | +0.9 |
| lượng tử activation FP8 + khác | 0.5 | 2.7 (triton `..._abs_clamp_max_mul_reciprocal` 0.84 + 0.29, copy DtoD 0.48) | +2.2 |
| **tổng kernel / wall** | **55.1 / 55.1** | **99.7 / 103.1** | **+44.6 / +48.0** |

- **Nút thắt của 1.1 là kernel attention decode TurboQuant: ~83 % phần chậm thêm** (36.9 / 44.6 ms). Khớp microbench
  (§3): 1.149 ms/layer × 48 layer = 55 ms.
- **W4A8 FP8 không giúp decode:** MoE chậm hơn W4A16 ~8 % (27.1 so với 25.2 ms) và thêm ~1–2 ms lượng tử activation.
  Ở decode, Marlin W4A8 vẫn đọc trọng số 4-bit như W4A16 (`reports/tune_full.md` §6), nên không kỳ vọng nhanh hơn; lợi
  ích (nếu có) chỉ ở prefill — chưa đo ở đây.
- Băng thông (*ước tính*, công thức: byte KV đọc mỗi bước / thời gian attention): full đọc 16 × 2 900 × 96 KiB
  (`docs/config.md`) = 4.56 GB trong 22.6 ms ≈ **202 GB/s** (~87 % băng thông copy đo được 231 GB/s,
  `docs/environment.md`); 1.1 đọc 16 × 2 900 × 4 head × 134 B × 48 layer = 1.19 GB trong 59.5 ms ≈ **20 GB/s**. TQ đọc ít
  hơn 3.8× nhưng chậm hơn 2.6×.
- *Ước tính* với kernel gom nhóm GQA (§3: 0.291 thay 1.149 ms/layer): attention 59.5 × 0.291 / 1.149 ≈ 15 ms ⇒ bước ≈
  103 − 44.4 ≈ **59 ms ≈ full (55 ms)** ở cùng batch, mà KV vẫn nhỏ hơn ~3.1× (dung lượng). Trần nếu đạt băng thông của
  full (202 GB/s): 1.19 GB / 202 GB/s ≈ 5.9 ms.
- **Chỉ TQ 4-bit, không W4A8** (`logs/r3/pc11tq.log`, cùng job): 101.6 ms/bước wall (kernel 98.6): attention TQ 60.1,
  MoE Marlin W4A16 26.4. ⇒ W4A8 FP8 chỉ thêm ~1.5 ms/bước ở decode (103.1 so với 101.6); MoE W4A16 đo 25.2 (full) và
  26.4 (chỉ TQ) cho cùng kernel ⇒ nhiễu phép đo nhóm MoE ~1 ms. **Toàn bộ phần chậm của 1.1 ở decode là do kernel
  attention TQ**, không phải W4A8.
- **Không CUDA graph (eager), full** (`logs/r3/pfulle.log`): wall 124.1 ms/bước, kernel 54.7 ⇒ ~69 ms là chi phí
  launch/CPU; với CUDA graph wall = kernel (55.1 / 55.1) ⇒ **bậc 3 (CUDA graph) đã gỡ hết chi phí launch**, không còn gì
  để lấy ở bậc này.
- **Không CUDA graph, 1.1** (`results/round3/profile_c11_eager.json`): wall 176.0 ms, kernel 87.3 (attention TQ 49.0,
  MoE 26.7). Attention TQ ở eager thấp hơn ở CUDA graph (49.0 so với 59.5 ms/bước) — **chưa giải thích được** (*giả
  thuyết*: đệm batch tới kích thước graph hoặc khác metadata ở các bước đầu còn trộn prefill; chưa kiểm). Kết luận nút
  thắt không đổi.
- Bậc tiếp: kiểm tính đúng end-to-end của kernel gom nhóm (job r3b: `src/tqgqa/e2e_check.py`), profile 1.1 với kernel đó, rồi
  thách đấu thông lượng ở j = 8 cùng máy.

## 5. Kiểm end-to-end kernel gom nhóm (job r3b, 2026-11-02 từ 03:59)

- Cắm vào vLLM: `src/tqgqa/plugin.py` (`register()` → `register_backend(AttentionBackendEnum.TURBOQUANT,
  "tqgqa.backend.TQGQAAttentionBackend")`, `vllm/v1/attention/backends/registry.py:273-307`) + `src/tqgqa/backend.py` (lớp
  con của `TurboQuantAttentionBackend/Impl`, chỉ thay `_decode_attention`; store, prefill, metadata, buffer CUDA graph,
  stage 2 vẫn của vLLM). Bật bằng biến môi trường `TQGQA=fp16` (hook trong `bench/common.py` `make_llm`, `bench/serving/serve2a.py`).
- `e2e_base` (kernel vLLM, 200 câu MuSiQue): F1 0.3792.
- **`e2e_gqa` LỖI lần 1** (04:04): `ModuleNotFoundError: No module named 'tqgqa.plugin._classes'` — vLLM resolve backend
  theo `__module__` + `__qualname__` (`vllm/v1/attention/backend.py:97`), mà bản đầu dựng lớp bên trong một hàm. Đã sửa:
  lớp chuyển ra module cấp cao nhất `src/tqgqa/backend.py`; chạy lại sau khi r3b xong (job không chạy song song trên GPU).
- **Chạy lại (job r3b2, 04:11–04:18): QUA.** Override thật sự chạy: `_decode_attention` của tqgqa được gọi 1 804 lần
  phía Python (bắt CUDA graph + bước eager), có kernel `_tq_decode_stage1_gqa` trong profile.

**Tính đúng end-to-end** (`results/round3/e2e_{base,base_b4,gqa,compare}.json`; 1.1 cuối vòng 2, prefix cache tắt, greedy;
200 câu MuSiQue r15 trả lời ngắn + 16 prompt sinh 256 token bỏ EOS):

| Biến thể | F1 (200 câu) | Câu trả lời ngắn trùng base | Token lệch đầu tiên so với base (trung vị / 256) |
|---|---|---|---|
| base (kernel vLLM) | 0.3792 | — | — |
| base_b4 (kernel vLLM, max_num_seqs 4: chỉ đổi cách gộp batch) | 0.3889 | 72.5 % | 17 |
| gqa (TQGQA=fp16) | 0.3821 | 67.5 % | 16 |

- Lệch của kernel gom nhóm so với base **cùng cỡ với lệch do chỉ đổi cách gộp batch** (nhiễu số học mà mọi đổi cấu hình
  đều có, `reports/tune_full.md` §2): F1 nằm giữa hai lần chạy kernel vLLM; tỉ lệ trùng 67.5 % so với 72.5 % (200 câu: sai
  số chuẩn ≈ √(0.7 × 0.3 / 200) ≈ 3.2 điểm ⇒ chênh ~1.5 sai số chuẩn); chuỗi dài lệch ở cùng vị trí (16 so với 17). ⇒ Không
  thấy dấu hiệu sai; *chưa* đo chất lượng trên bộ 5 000 câu + giám khảo (vòng 1) cho biến thể này.

**Profile bước decode với kernel gom nhóm** (`results/round3/profile_c11_gqa.json`, cùng cách đo §4, batch 16 × 2 900):

| ms/bước | full | 1.1 kernel vLLM | **1.1 kernel gom nhóm** |
|---|---|---|---|
| attention decode | 22.6 | 59.5 | **12.6** (`_tq_decode_stage1_gqa` 11.3) |
| MoE Marlin | 25.1 | 27.1 | 26.3 |
| **wall** | **55.1** | **103.1** | **51.7** |

- Bước decode của 1.1 giảm **2.0×** (103.1 → 51.7 ms), giờ **nhanh hơn full ~6 %** ở cùng batch, trong khi KV nhỏ hơn
  ~3.1× (dung lượng). Attention đạt 1.19 GB / 12.6 ms ≈ **94 GB/s** (*ước tính*, công thức §4) — vẫn ~½ băng thông của
  FlashAttention BF16 ở full (202 GB/s) ⇒ còn dư địa nhưng phần lớn thời gian bước giờ là MoE (26.3 ms, ~51 %).
- Bước tiếp: thách đấu thông lượng (job r3c, từ 04:20): mốc 1.1 kernel vLLM đo lại ở j = 7/8 rồi 1.1 + TQGQA ở j = 7/8
  và dò tăng dần, cùng job (`scripts/jobs/run_round3c.sh`, exp `r3_tqgqa`).

## 6. Thách đấu thông lượng (job r3c, exp `r3_tqgqa`, cùng máy 139089, từ 04:20; quy trình vòng 2)

| Cấu hình (1.1 cuối vòng 2) | Kết quả ở j = 8 (0.25 req/s) | Ghi chú |
|---|---|---|
| kernel vLLM (mốc, đo lại trong job này) | TRƯỢT, n = 54 | 4 trượt decode (q01 0.28), TTFT q99 9.2 s; lặp lại đúng n = 54 của vòng 2 (`logs/tune/r3c_base.log`) |
| **kernel gom nhóm (TQGQA=fp16)** | **ĐẠT**, n = 300 | TTFT q99 3.34 s, 0 trượt decode (fluidity q01 0.995), kiểm 16 câu F1 0.328; đang dò tăng dần (`logs/tune/r3c_chal.log`) |
| kernel gom nhóm, j = 9 (0.273 req/s) | **ĐẠT**, n = 300 | TTFT q99 3.06 s, 0 trượt decode (q01 1.00); dò tiếp j = 10 |
| kernel gom nhóm, j = 11 (0.324 req/s) | **ĐẠT**, n = 300 | TTFT q99 4.30 s, 0 trượt decode (q01 0.985); dò tiếp |
| kernel gom nhóm, j = 15 (0.459 req/s) | **ĐẠT**, n = 300 | TTFT q99 5.02 s, 0 trượt decode (q01 0.985) |
| kernel gom nhóm, j = 16 (0.500 req/s) | TRƯỢT, n = 74 | TTFT q99 11.2 s (4 request > 10 s); hạn decode đạt (q01 0.987) |
| kernel gom nhóm, j = 17 / 19 / 23 | TRƯỢT, n = 49 / 48 / 49 | TTFT q99 12.4 / 19.7 / 26.5 s; hạn decode đạt |

Job r3c ALL DONE 2026-11-02 05:42 (rc 0). Nguồn: `logs/tune/r3c_chal.log`, `results/r3_tqgqa/combo_final.json`
(`why: win`, lo 15, hi 16), `results/r3_tqgqa/cfg/`.

**Kết quả: 1.1 + kernel gom nhóm GQA đạt 0.459 req/s, trượt 0.500** (bậc 15/16), so với:
- 1.1 kernel vLLM (cùng job): trượt 0.25 ⇒ **+8 bậc lưới, 0.459 / 0.229 ≈ 2.0×** thông lượng dưới SLO;
- full cuối vòng 0 (đạt 0.354, trượt 0.386; kiểm lại trên cùng lần thuê, job t11, §1 `reports/tune_c11.md`) ⇒ **+3 bậc,
  0.459 / 0.354 ≈ +30 %**.
- Ở điểm gãy mới, mọi lần trượt là do **TTFT** (xếp hàng/prefill), hạn decode đạt hết ⇒ nút thắt chuyển từ decode sang
  prefill + dung lượng xếp hàng.

Giới hạn của phép so (*chưa kiểm*): (1) full không chạy trong cùng job r3c (cùng máy, cùng lần thuê); (2) lượt dò bỏ qua
j = 10, 12, 13, 14 (tìm nhị phân giả định đạt/trượt đơn điệu theo tốc độ, như mọi vòng); j = 13 có một đợt request dồn đã
làm full trượt (`reports/tune_full.md` §3). (3) Chất lượng của biến thể này mới kiểm 200 câu (§5), chưa đo trên bộ 5 000 câu.


## 7. Kiểm cùng job (job r3d, exp `r3_ab`, từ 05:45; một probe mỗi dòng: `--grid J --challenge J-1,J --max-probes 1`)

| Cấu hình | j (req/s) | Kết quả | Ghi chú |
|---|---|---|---|
| full cuối vòng 0 | 15 (0.459) | **TRƯỢT**, n = 61 | TTFT q99 15.6 s (4 request > 10 s), 1 trượt decode; ở đây 1.1 + TQGQA đạt (r3c) |
| 1.1 + TQGQA | 13 (0.386) | **ĐẠT**, n = 300 | TTFT q99 3.35 s, 0 trượt decode (q01 0.994); kiểm 16 câu F1 0.267; ở đây full trượt (vòng 0, t11) |
| 1.1 + TQGQA | 14 (0.420), 12 (0.354) | **KHÔNG ĐO ĐƯỢC** | lỗi script của mình: `serve2a` trả lại kết quả tìm đã cache của cùng cấu hình trong exp `r3_ab` (`results/r3_ab/gqa_j14.json`, `gqa_j12.json` = bản sao kết quả j = 13, `probes: 1`, chỉ có probe 13). Sẽ đo lại bằng exp riêng sau r3d |

- Kiểm 16 câu ở probe j = 13 cho F1 0.267 (r3c: 0.328, base 1.1: 0.324–0.411 qua các lần trong vòng 2). 16 câu dao động
  rộng giữa các lần (vòng 0: 0.345–0.441); chất lượng thật của biến thể này đang đo trên 5 000 câu (bước `quality`).

## 8. Chất lượng 1.1 + TQGQA trên bộ 5 000 câu (job r3d bước `quality`, 06:07–06:50; F1, giám khảo CHƯA chấm)

`scripts/jobs/run_greedy.sh G_PARTS=q` (tag `full_sep-sA-kvturboquant_4bit_nc-a8fp8-tqgqafp16`, ledger `results/quality_r15/`,
batch 1, cùng máy 139089 với mọi cấu hình vòng 1; log xác nhận `[tqgqa] TURBOQUANT backend overridden`). F1 trung bình,
mức tụt tương đối ghép cặp, khoảng 95 % bootstrap (2 000 lần, seed 0) trên 5 000 câu chung:

| Cấu hình | F1 | Tụt so với full b1 | Câu trả lời trùng từng chữ |
|---|---|---|---|
| full b1 (mốc) | 0.4523 | — | — |
| full b4 xáo 1 / b8 xáo 2 (nhiễu) | 0.4537 / 0.4557 | — | b4 so với b1: **89.9 %** |
| 1.1, kernel vLLM (vòng 1) | 0.4573 | −1.12 % [−2.16, −0.08] | — |
| **1.1 + TQGQA** | **0.4524** | **−0.03 % [−1.15, 1.07]** | so với 1.1 kernel vLLM: **76.0 %** |

- So với full: 1.1 + TQGQA **không tụt F1 đo được** (khoảng tin cậy chứa 0).
- So với 1.1 dùng kernel vLLM: F1 thấp hơn 1.07 % [−0.02, 2.19] — sát biên có ý nghĩa; và chỉ 76 % câu trả lời trùng từng
  chữ, thấp hơn mức trùng giữa hai lần full chỉ khác cách gộp batch (89.9 %). ⇒ kernel fp16 **có đổi đầu ra nhiều hơn nhiễu
  gộp batch của full**. Chưa có mốc nhiễu tương ứng cho cấu hình TQ (hai lần TQ cùng kernel khác batch) nên chưa biết phần
  nào do số học fp16 của tl.dot, phần nào do TQ khuếch đại nhiễu (§5: 200 câu, đổi batch với kernel vLLM chỉ trùng 72.5 %).
- Chỉ số chính của dự án là giám khảo LLM (mất/được, `682f7f0:reports/quality_accept.md`); **chưa chấm** (chấm tốn giới hạn 5 h
  của người dùng — memory judge-batch-cost) ⇒ để người dùng quyết. Nếu cần giảm lệch: biến thể `tf32` (sai số 3.4e-3 thay
  vì ~1e-3 của fp16 nhưng toán hạng fp32, chậm hơn 30 % ở B = 16: 0.379 so với 0.291 ms/layer, §3) hoặc `ieee`.

### 8b. Mốc nhiễu TQ (job r3e, 08:34–09:20): phát hiện chất lượng TQ phụ thuộc cách chạy prefill/batch

1.1 với kernel vLLM, **batch 4 + xáo 1** (như mốc nhiễu của full `full_sep-sA-b4-shuf1`), 5 000 câu, tag
`full_sep-sA-b4-kvturboquant_4bit_nc-a8fp8-shuf1`; engine `max_num_batched_tokens` 8192 (log engine: "Chunked prefill is
enabled with max_num_batched_tokens=8192"), nên mỗi lô 4 prompt × ~2.6–3.2 K token ≈ 11–13 K token **bị chia khúc**.

| So sánh (5 000 câu) | F1 | Trùng từng chữ |
|---|---|---|
| full b1 → full b4 xáo 1 | 0.4523 → 0.4537 (không tụt) | 89.9 % |
| **1.1 b1 → 1.1 b4 xáo 1** | 0.4573 → **0.3995: tụt 12.65 % [11.08, 14.15]** | **65.6 %** |
| 1.1 b1 → 1.1 + TQGQA b1 | 0.4573 → 0.4524 (tụt 1.07 % [−0.11, 2.19]) | 76.0 % |

- **Câu hỏi của §8 được trả lời:** 76 % trùng của TQGQA nằm trên mức nhiễu gộp batch của chính TQ (65.6 %) ⇒ kernel gom
  nhóm không làm lệch hơn nhiễu vốn có của TQ.
- **Nhưng lộ ra vấn đề lớn hơn:** F1 của 1.1 tụt 12.65 % chỉ vì chạy batch 4 (full thì không). Trên 200 câu MuSiQue đầu
  (cùng câu với `src/tqgqa/e2e_check.py`): 1.1 b1 0.4039, 1.1 b4 0.3645, e2e base (max_num_batched_tokens 2048 ⇒ mọi prompt bị
  chia khúc, decode cùng lúc tới 16 request) 0.3792; full b1 0.4088, full b4 0.4115.
- **Giả thuyết** (đã nêu 2026-11-01 22:03, `reports/greedy.md` §2d; chưa kiểm riêng): backend TURBOQUANT prefill khúc đầu
  bằng K/V chính xác, còn các khúc sau (chunked prefill) đọc lại KV đã lượng tử của khúc trước ⇒ prompt bị chia khúc thấy
  KV 4-bit ngay trong prefill. Bộ chất lượng vòng 1 chạy batch 1 với token budget 8192 ≥ mọi prompt (~3 K) ⇒ **không
  prompt nào bị chia khúc ⇒ số chất lượng vòng 1 của mọi cấu hình TQ có thể lạc quan so với phục vụ thật**, nơi
  max_num_batched_tokens 2048 chia khúc gần như mọi prompt RAG. Giả thuyết thay thế: decode nhiều request cùng lúc
  (B > 1) có lỗi số học trong kernel TQ.
- **Cách kiểm (job r3h, sau r3g):** 1.1 kernel vLLM, batch 1, max_num_batched_tokens 2048 (chỉ chia khúc, decode B = 1) so
  với batch 1 token budget 8192 (ledger có sẵn), cộng đối chứng full cùng chế độ; ~1 000 câu.

## 9. Cờ ở điểm gãy mới (job r3d, exp `r3_tune`; mốc 1.1 + TQGQA: trượt ở j = 16 sau 74 request, r3c; mỗi giá trị thách đấu riêng từ mốc)

| Cờ | Giá trị | Kết quả ở j = 16 (0.5 req/s) | Luật hòa |
|---|---|---|---|
| max_num_seqs | 24 | TRƯỢT, n = **202**, TTFT q99 10.2 s (4 > 10 s), 1 trượt decode | 202 > 74 ⇒ tốt hơn (hòa nhưng trụ lâu hơn nhiều) |
| max_num_seqs | 32 | **ĐẠT** j = 16 (0.500, TTFT q99 8.3 s) và j = 17 (0.545, TTFT q99 3.8 s, 1 trượt decode, pass_prob 0.978); TRƯỢT j = 19 (0.648, n = 127, **4 trượt decode**, q01 0.74); j = 18 (0.595) **ĐẠT nhưng KHÔNG CHẮC** (n = 357, 3 trượt decode, q01 0.91, pass_prob 0.64, `uncertain: [18]`) | **thắng** (vượt bậc): lo 18 / hi 19 (`logs/tune/r3d_flag_max_num_seqs_32.log`) |
| max_num_batched_tokens | 3072 (mốc max_num_seqs 16) | TRƯỢT j = 16, n = 74, TTFT q99 11.2 s | 74 = 74: không giữ |
| max_num_batched_tokens | 4096 (mốc max_num_seqs 16) | TRƯỢT j = 16, n = 74, TTFT q99 11.0 s | 74 = 74: không giữ |
| max_num_batched_tokens | 1536 (mốc max_num_seqs 16) | TRƯỢT j = 16, n = 74, TTFT q99 11.8 s | 74 = 74: không giữ |
| long_prefill_token_threshold | 1024 (mốc max_num_seqs 16) | TRƯỢT j = 16, n = 57, TTFT q99 12.2 s | 57 < 74: không giữ |

- **max_num_seqs 32 trên 1.1 + TQGQA: đạt chắc 0.545 req/s (j = 17), j = 18 (0.595) đạt sát biên (pass_prob 0.64)**,
  trượt 0.648. So với full cuối vòng 0 (đạt 0.354): **+54 %** ở mức đạt chắc. Ở vòng 2 (kernel vLLM) max_num_seqs 32 chỉ
  làm tệ hơn (n 41 < 54, `reports/tune_c11.md` §3) vì mỗi request thêm ~7.8 ms/bước; với kernel gom nhóm bước decode rẻ
  hơn nên cho thêm request chạy cùng lúc lại có lợi. Ở mức trượt mới, lý do lại là **hạn decode** (4 request < 90 % token
  đúng hạn) ⇒ nút thắt quay về decode khi batch lớn (MoE + attention theo số request).
- Các giá trị sau (mnbt 3072 / 4096 / 1536, lptt 1024) vẫn thách đấu từ mốc max_num_seqs 16 (script r3d); gộp với 32 là
  việc của job sau.
- Job r3d ALL DONE 2026-11-02 07:52 (rc 0). Trên mốc max_num_seqs 16 chỉ max_num_seqs đổi được kết quả (24: trụ 202;
  32: vượt bậc); max_num_batched_tokens 1536 / 3072 / 4096 trụ đúng 74 như mốc, lptt 1024 tệ hơn (57).
- Job r3f (từ 07:54): các cờ thách đấu mốc mới **1.1 + TQGQA + max_num_seqs 32** ở j 18/19 (exp `r3_tune32`):
  max_num_seqs 48 / 40 / 24, max_num_batched_tokens 3072 / 1536, lptt 1024.


### 9b. Cờ trên mốc 1.1 + TQGQA + max_num_seqs 32 (job r3f, exp `r3_tune32`; mốc: trượt j = 19 sau 127 request, hạn decode)

| Cờ | Giá trị | Kết quả ở j = 19 (0.648 req/s) | Luật hòa |
|---|---|---|---|
| max_num_seqs | 48 | TRƯỢT, n = 127, 4 trượt decode (q01 0.69), TTFT q99 5.2 s | 127 = 127: không giữ |
| max_num_seqs | 40 | TRƯỢT, n = 124, 4 trượt decode (q01 0.68), TTFT q99 5.1 s | 124 < 127: không giữ |
| max_num_seqs | 24 | TRƯỢT, n = 55, TTFT q99 15.8 s (4 > 10 s), decode đạt | 55 < 127: không giữ |
| max_num_batched_tokens | 3072 | TRƯỢT, n = 124, 4 trượt decode (q01 0.74), TTFT q99 7.2 s | 124 < 127: không giữ |
| max_num_batched_tokens | 1536 | TRƯỢT, n = 124, 4 trượt decode (q01 0.68), TTFT q99 7.5 s | 124 < 127: không giữ |
| long_prefill_token_threshold | 1024 | TRƯỢT, n = 124, 4 trượt decode (q01 0.64), TTFT q99 8.2 s | 124 < 127: không giữ |

Job r3f ALL DONE 2026-11-02 08:32 (rc 0). **Không giá trị nào hơn mốc** ⇒ max_num_seqs 32 là tốt nhất quanh điểm gãy mới:
24 thì xếp hàng (trượt TTFT), 40 / 48 thì batch decode quá lớn (trượt hạn decode), max_num_batched_tokens 1536 / 3072 và
lptt 1024 không giúp.

## 10. Kết luận vòng 3 (giai đoạn không cần host, 2026-11-02 08:35)

**Cấu hình cuối:** 1.1 (KV TurboQuant 4-bit + W4A8 FP8) + kernel decode TQ gom nhóm GQA (`src/tqgqa/`, `TQGQA=fp16`, cắm qua
`register_backend`) + `max_num_seqs` **32**; các cờ khác như cuối vòng 0 (`max_num_batched_tokens` 2048, prefix cache
bật, `gpu_memory_utilization` 0.98, `long_prefill_token_threshold` 1536). Cùng máy 139089, trace RAGPulse, SLO mức 10 s:

| Cấu hình | Đạt (req/s) | Trượt (req/s) | So với full |
|---|---|---|---|
| full cuối vòng 0 | 0.354 | 0.386 | — |
| 1.1 cuối vòng 2 (kernel vLLM) | 0.229 | 0.250 | −35 % |
| 1.1 + TQGQA (max_num_seqs 16) | 0.459 | 0.500 | +30 % |
| **1.1 + TQGQA + max_num_seqs 32** | **0.545** (0.595 đạt sát biên, pass_prob 0.64) | 0.648 | **+54 %** (+68 % nếu tính 0.595) |

- Theo thứ tự đã duyệt: bậc 1 (cờ `tq_max_kv_splits`) không giúp; bậc 2 (op có sẵn) không có cho CUDA; bậc 3 (CUDA graph)
  đã bật và gỡ hết chi phí launch; **bậc 4 (kernel riêng, gom nhóm GQA) gỡ được nút thắt**: attention 59.5 → 12.6 ms/bước;
  sau đó cờ `max_num_seqs` (bậc 1 lần hai, trên nút thắt mới) thêm một bậc lưới.
- Chất lượng (§8): F1 trên 5 000 câu = full; so với 1.1 kernel vLLM thấp hơn 1.07 % [−0.02, 2.19], 76 % câu trả lời trùng
  từng chữ (full đổi batch: 89.9 %). Giám khảo chưa chấm; mốc nhiễu TQ đang đo (job r3e).
- **Phần còn lại cần gì:** ở điểm gãy mới, bước decode bị giới hạn bởi MoE Marlin (~26 ms, ~51 % bước ở batch 16) và
  attention TQ (12.6 ms, ~94 GB/s ≈ 41 % băng thông copy đo được). ~~Marlin MoE nằm ngoài phạm vi sửa (memory
  stand-on-shoulders).~~ **Đính chính 2026-11-02 ~16:00:** câu này dựa trên số đo chế độ prefill CacheBlend (~86 % trần),
  không áp dụng cho decode; với MoE thang mới đi tới bậc 1 (`moe_backend`), bậc 2 (tile của op Marlin, vLLM không truyền:
  `vllm/_custom_ops.py:2455-2457`) chưa thử. Theo quyết định mới (`docs/decisions.md` "Rẻ nhất trước"): quét tile + đo bằng
  ncu + tìm PR / issue; chỉ sửa kernel nếu chỉ ra được điểm chưa tối ưu cụ thể. Tối ưu tiếp kernel attention (số warp/ô, độ chiếm dụng, truy cập bộ nhớ) cần số đo phần cứng
  (ncu: occupancy, băng thông DRAM, stall), **bị chặn trên vast** (`docs/environment.md`) ⇒ **điều kiện dừng "cần máy có
  quyền host để dùng ncu" đã đạt** (`docs/decisions.md` 2026-11-02).
- Giới hạn: một lượt tìm trên lưới ~9 %/bậc cho mỗi cấu hình, chưa đo chính thức kèm sai số (mẫu lớn, cả mức TTFT 2 s);
  j = 18 không chắc; full ở j ≥ 15 chỉ đo một probe (j = 15, trượt) trong cùng lần thuê.

## 11. Tối ưu tiếp trên vast, không ncu (người dùng 2026-11-02 ~09:15: "tối ưu cực hạn"; job r3g, `scripts/jobs/run_round3g.sh`)

- **Kernel:** `src/tqgqa/decode.py` thêm đường đọc khóa 4-bit một lần load (nibble không vắt qua hai byte ⇒ cùng bit với đường
  tổng quát hai byte; chỉ bớt lệnh) và tham số `num_stages`; `src/tqgqa/plugin.py` đọc `TQGQA_KV / _WARPS / _STAGES / _SPLITS`
  (mặc định = cấu hình đang dùng kv16 / w4 / st1 / 32 split). Kiểm lại `tests/tqgqa/test_decode.py` trên L4 trước mọi đo.
- **Quét** (`src/tqgqa/bench_decode.py --sweep`): BLOCK_KV {8, 16, 32} × warp {2, 4, 8} × stage {1, 2, 3} × split {8, 16, 32}
  ở B 8 / 16 / 24 / 32. Thách đấu bộ tốt nhất (tổng ms ở B 16 / 24 / 32, sai số ≤ 2e-3) chỉ khi nhanh hơn mặc định ≥ 10 %
  (nhiễu đo hai lần cùng kernel ~8 %, §3).
- **W4A8 FP8:** A/B cùng job có / không W4A8 trên mốc 1.1 + TQGQA + max_num_seqs 32; theo quy tắc mới
  (`docs/decisions.md` 2026-11-02 ~09:15), không có W4A8 mà không thua thì bỏ W4A8.
- **performance_mode interactivity** (CUDA graph cho mọi batch 1–32) trên mốc.
- Mốc đo lại trong cùng job (`r3_g_base`); mỗi thách đấu một exp riêng (§7).

### 11a. Kết quả quét tham số chạy kernel (job r3g, 09:23–09:25; `results/round3/sweep_turboquant_4bit_nc.json`)

- `tests/tqgqa/test_decode.py` trên L4 với đường đọc khóa 4-bit một lần load: **12/12 qua**.
- 81 tổ hợp × B 8 / 16 / 24 / 32, ngữ cảnh 2 900, fp16. 108 / 324 lần lỗi biên dịch: mọi tổ hợp BLOCK_KV 8 (`tl.dot`
  cần chiều ≥ 16) — đúng dự kiến, loại.
- Mặc định `kv16_w4_st1_s32` nhanh nhất ở B 8 và 16 (0.196 / 0.296 ms; vLLM 0.575 / 1.116). Ở B 24 / 32 ít split hơn
  nhanh hơn chút (`kv16_w4_st1_s8`: 0.410 / 0.593 so với 0.482 / 0.637 ms). Tính tổng B 16 + 24 + 32: tốt nhất
  `kv16_w4_st1_s8` chỉ **nhanh hơn 7.1 %** (< ngưỡng 10 % đặt trước, nhiễu đo ~8 %) ⇒ **không thách đấu**, giữ mặc định.
  **Đính chính (2026-11-02 ~09:38): ngưỡng 10 % là mình tự đặt, không có căn cứ** ("nhiễu ~8 %" chỉ từ một cặp số đo, §3)
  và trái với luật của dự án (thách đấu end-to-end + luật hòa, không ngưỡng). Lỗi của mình. Quyết định của người dùng:
  việc tranh từng ms (số split theo batch: 32 split ở B ≤ 16, 8 split ở B ≥ 24 theo bảng quét; `s8` ở B 24 nhanh hơn 15 %)
  **hoãn đến cuối vòng 3**, sau khi chốt kernel bằng ncu, và khi đó thách đấu end-to-end mọi biến thể nhanh hơn
  (`docs/decisions.md` "Thứ tự cuối vòng 3").
- `num_stages` 2 / 3 và `num_warps` 8 không giúp ở bất kỳ B nào. Đường đọc khóa một lần load không đổi tốc độ (B 16: 0.296
  so với 0.291 ms ở r3 — trong nhiễu) ⇒ số lệnh giải nén khóa không phải nút thắt.
- Băng thông hiệu dụng dừng ở **64–84 GB/s** dù đổi mọi tham số chạy (≈ 28–36 % băng thông copy 231 GB/s đo được) ⇒
  *giả thuyết*: giới hạn bởi độ trễ của các load gom (gather) theo block table + bảng centroid, không bởi cấu hình chạy.
  Phân biệt được chỉ bằng số đo phần cứng (stall reason, độ chiếm dụng, sector/request) ⇒ cần ncu.

### 11b. A/B trong job r3g (mốc đo lại cùng job, exp riêng mỗi cấu hình)

| Cấu hình | j = 19 (0.648 req/s) | Ghi chú |
|---|---|---|
| mốc: 1.1 + TQGQA + max_num_seqs 32 (exp `r3_g_base`) | TRƯỢT, n = **127**, 4 trượt decode (q01 0.70), TTFT q99 6.8 s | lặp lại đúng n = 127 của r3d/r3f ⇒ mốc ổn định |
| **bỏ W4A8**: TQ 4-bit + TQGQA + max_num_seqs 32 (exp `r3_g_noa8`) | TRƯỢT, n = **126**, 4 trượt decode (q01 0.77), TTFT q99 10.2 s (2 > 10 s); kiểm 16 câu F1 0.357 | 126 so với 127: **hòa** (cách biệt ≤ 5 = nhiễu giữa hai lần thuê, `reports/tune_c11.md` §1) |

| performance_mode interactivity (CUDA graph mọi batch 1–32) trên mốc có W4A8 (exp `r3_g_pmode`) | TRƯỢT, n = 125, 4 trượt decode (q01 0.70), TTFT q99 6.9 s | 125 so với 127: hòa ⇒ không giữ (đệm batch tới kích thước graph không đáng kể, như vòng 2) |

Job r3g ALL DONE 2026-11-02 09:45 (rc 0).

**Quyết định: BỎ W4A8 FP8** (quy tắc người dùng 2026-11-02 ~09:15, `docs/decisions.md`): ở cấu hình tốt nhất, W4A8 không
mua thêm thông lượng (127 so với 126 request ở cùng bậc trượt, cùng job; profile decode: +1.5 ms/bước, §4) trong khi tốn
chất lượng theo câu lật (vòng 1, giám khảo lượt đầu: lật 5.26 % = 2.1× nhiễu so với 3.76 % = 1.5× của #1 TQ 4-bit một
mình; độ đúng so với #1 không khác đo được, +0.04 % [−1.15, 1.23], PLAN.md). Kỹ thuật lossy không đổi được gì ⇒ bỏ.
**Mốc mới: TQ 4-bit + TQGQA + max_num_seqs 32** (đạt chắc 0.545 với W4A8; bản không W4A8 chưa dò bậc đạt riêng — j = 19
trượt như nhau, giả định bậc đạt như nhau, kiểm ở đo chính thức). Chất lượng 5 000 câu của "#1 + TQGQA" chưa đo (đã có
#1 không TQGQA ở vòng 1).

## 12. Việc còn lại của vòng 3, dồn sang giai đoạn ncu (người dùng 2026-11-02 ~09:54, `docs/decisions.md`)

- Gộp kernel nhỏ quanh attention (*ước tính* từ §4, B 16): xoay `q @ Pi^T` (cuBLAS sgemm ~0.65 ms/bước), stage 2 (~0.7 ms),
  copy DtoD (~0.5 ms, chưa rõ nguồn) ⇒ tổng ~2 ms / ~52 ms ≈ 4 %.
- Vòng lặp chính của `_tq_decode_stage1_gqa`: kẹt ở 64–84 GB/s (§11a); cần biết giới hạn thật (băng thông / độ trễ gather /
  occupancy / stall) trước khi viết lại.
- Số split theo batch (§11a đính chính) và refine cờ liên tục: sau khi chốt kernel (`docs/decisions.md` "Thứ tự cuối vòng 3").


### 8c. Kiểm nguyên nhân (job r3h, từ 09:47; 500 MuSiQue + 500 2Wiki đầu, batch 1 trừ khi ghi khác)

| Biến thể | F1 (1 000 câu) | So với TQ 4-bit b1 không chia khúc (vòng 1, 0.4564) | Trùng từng chữ |
|---|---|---|---|
| full b1 (vòng 1, mốc) | 0.4615 | — | — |
| **chunk**: TQ 4-bit, max_num_batched_tokens 2048 (mọi prompt bị chia khúc), decode B = 1 | **0.4617** | **−1.17 % [−3.99, 1.47]: không tụt** | 76.8 % |
| **bdec**: TQ 4-bit, batch 4, max_num_batched_tokens 16384 (4 prompt prefill chung một bước, rồi decode B = 4, không trộn) | **0.4550** | **0.30 % [−1.28, 1.88]: không tụt** | 83.4 % |
| **chunkg**: TQ 4-bit + TQGQA (cấu hình đang tối ưu), batch 1, max_num_batched_tokens 2048 | **0.4559** | **0.12 % [−2.65, 2.82]: không tụt**; so với chunk (cùng chia khúc, kernel vLLM): 1.27 % [−1.08, 3.58] | 78.6 % (82.2 % so với chunk) |
| **mix** (r3i): TQ 4-bit, batch 4, max_num_batched_tokens 2048 (trộn prefill chia khúc với decode liên tục, như khi phục vụ) | **0.4621** | **−1.26 % [−4.18, 1.46]: không tụt** | 75.9 % |
| mixf (r3i): full, batch 4, max_num_batched_tokens 2048 (đối chứng của mix) | 0.4603 | so với full b1: 0.28 % [−1.69, 2.35], không tụt | 88.5 % |
| **mixg** (r3i): TQ 4-bit + TQGQA, batch 4, max_num_batched_tokens 2048 (cấu hình đang tối ưu, chạy như khi phục vụ) | **0.4609** | **−0.98 % [−3.73, 1.72]: không tụt**; so với mix (kernel vLLM): 0.27 % [−1.91, 2.42] | 77.8 % (81.2 % so với mix) |
| bdeca8 (r3i): 1.1 (TQ + W4A8), batch 4, max_num_batched_tokens 16384 (không chia khúc/trộn) | 0.4565 | so với 1.1 b1 (0.4643 trên 1 000 câu này): 1.67 % [−0.83, 4.17], không tụt có ý nghĩa | 78.7 % |
| chunkf: full, max_num_batched_tokens 2048 (đối chứng) | 0.4580 | so với full b1 (0.4615): 0.76 % [−1.33, 2.88], không tụt | 89.3 % |

- **Giả thuyết (a) "chia khúc prefill làm TQ mất chất lượng" BỊ BÁC BỎ** (F1). Giả thuyết ở `reports/greedy.md` §2d (khúc sau
  đọc KV đã lượng tử) hoặc sai, hoặc không gây hại đo được. Nguồn: ledger `results/quality_r15/` tag
  `full_sep-sA-kvturboquant_4bit_nc-mnbt2048`.
- Còn lại: (b) decode nhiều request cùng lúc (B > 1) — bước `bdec` (batch 4, token budget 16384, không chia khúc).
- **Giả thuyết (b) "decode B > 1 sai số học" BỊ BÁC BỎ** (bdec). Trên đúng 1 000 câu này, 1.1 b4 xáo 1 (r3e) vẫn tụt
  0.4643 → 0.3970 ⇒ hiện tượng có thật trên tập con. Còn lại: (d) bước **trộn** prefill (chia khúc) của request này với
  decode của request khác (có ở r3e: budget 8192 < 4 prompt), hoặc tương tác W4A8 × batch (r3e có W4A8, bdec không).
  Kiểm bằng job r3i (`scripts/jobs/run_round3i.sh`).
- **Giả thuyết (d) "bước trộn prefill/decode làm TQ mất chất lượng" BỊ BÁC BỎ** (mix). ⇒ TQ 4-bit một mình giữ F1 ở mọi
  chế độ chạy đã thử (chia khúc, batch, trộn). Hiện tượng tụt 12.65 % ở r3e chỉ còn gắn với **W4A8 × batch** (bước bdeca8).
- Giả thuyết (c) "W4A8 FP8 tính scale activation chung cho cả lô ⇒ request trong cùng batch làm nhiễu nhau" **bị mã nguồn
  bác bỏ**: Marlin lượng tử input theo từng token, `QuantFP8(False, GroupShape.PER_TOKEN)`
  (`vllm/model_executor/layers/quantization/utils/marlin_utils.py:713-716`, v0.31.0).

### 8d. Câu trả lời hỏng ở r3e (phân tích trên laptop, 2026-11-02 ~11:25)

- **508 / 5 000 câu trả lời của r3e (1.1, batch 4 xáo 1, budget 8192) bắt đầu bằng "assistant\n" và trả lời một câu hỏi
  khác** (vd. đáp án "Martin Marietta" → "Martin Lee Ka-shing is a Hong Kong property developer…"; "1912" → "…Keller Plan
  … University of Brasília"). Số token prompt khớp đúng từng câu với lần b1 ⇒ prompt đưa vào giống nhau; mô hình hành xử như
  không thấy phần cuối prompt (câu hỏi + nhãn assistant).
- Đếm trên **mọi** lần chạy 5 000 / 1 000 câu (`results/quality_r15/`): chỉ r3e có (508); mọi lần khác 0 — kể cả TQ một mình
  có chia khúc (chunk), có trộn (mix, mixg), W4A8 batch 4 không chia khúc (bdeca8), full b4/b8.
- ⇒ Mức tụt 12.65 % của r3e **không phải tính chất của TurboQuant** mà là một lỗi đầu ra chỉ xuất hiện khi có **W4A8 FP8 +
  prefill chia khúc (/trộn) ở batch > 1**. *Giả thuyết*: đường Marlin W4A8 FP8 sai khi số token mỗi bước lẻ/khác (khúc
  prefill + decode cùng bước). Kiểm bằng job r3j.
- Hệ quả cho cấu hình đang tối ưu: không (W4A8 đã bỏ, 3ae2b2d). Hệ quả cho vòng 1: số chất lượng các cấu hình có W4A8
  (#1.1, #1.2, #4, #5, #6) đo ở batch 1 không chia khúc ⇒ **có thể lạc quan so với phục vụ thật**.


| Job r3j (1 000 câu) | F1 | So với 1.1 b1 (0.4643) | Câu "assistant…" hỏng |
|---|---|---|---|
| a8chunk: 1.1, batch 1, max_num_batched_tokens 2048 (W4A8 + chia khúc, không batch) | 0.4571 | 1.54 % [−1.11, 4.10], không tụt có ý nghĩa | **0** |
| a8mix: 1.1, batch 4, max_num_batched_tokens 2048 (W4A8 + chia khúc + trộn) | 0.4525 | 2.54 % [−0.44, 5.53], chưa có ý nghĩa | **0** |
| a8full: full + W4A8 (không TQ), batch 1, max_num_batched_tokens 2048 | 0.4556 | so với full b1 (0.4615): 1.28 % [−1.30, 3.83] | **0** |

Job r3j ALL DONE 2026-11-02 11:56. Không biến thể nào tái hiện câu trả lời hỏng của r3e. Job r3k (từ 11:57) chạy lại đúng
điều kiện r3e (1.1, batch 4, xáo 1, budget 8192) trên 1 000 câu, exp riêng `quality_r3k`.

**r3k (2026-11-02 11:57–12:08, exp `quality_r3k`): TÁI HIỆN ĐƯỢC.** 1.1, batch 4, xáo 1, budget mặc định 8192, 1 000 câu:
F1 0.4643 → **0.4067, tụt 12.39 % [8.72, 16.02]**, **100 câu trả lời hỏng** "assistant…" (r3e trên cùng câu: 109). ⇒ lỗi ổn
định, cần (so với a8mix sạch) **budget 8192** (nhiều đoạn prefill trong một bước) và/hoặc **xáo** (batch trộn MuSiQue +
2Wiki). Chưa biết TQ một mình có dính không ⇒ job r3l.

### 8e. Nguyên nhân câu trả lời hỏng: lỗi đường nhanh prefill của backend TURBOQUANT (phân tích trên laptop, 2026-11-02 12:20–12:25)

**r3l bước `tqs` (TQ 4-bit MỘT MÌNH, không W4A8, batch 4, xáo 1, budget 8192) cũng hỏng** (xong 12:2x, 1 000 câu): F1 so với TQ
b1 0.4564 → **0.4039, tụt 11.50 % [8.49, 14.60]**, **102 câu "assistant…"**, trùng từng chữ 72.7 %. ⇒ W4A8 không phải điều kiện;
cấu hình đang tối ưu (TQ) bị ảnh hưởng khi gặp điều kiện kích hoạt.

**Mã nguồn (v0.31.0):** `_prefill_attention` đi đường nhanh — flash-attn chỉ trên K/V của bước hiện tại, coi như "khúc đầu"
— khi `attn_metadata.max_query_len == attn_metadata.max_seq_len` (`vllm/v1/attention/backends/turboquant_attn.py:740`).
Điều kiện so **giá trị lớn nhất** trên các request prefill, không so từng request. Nhánh lô trộn decode/prefill dựng
metadata prefill với `max_query_len` của cả lô và `max_seq_len` lớn nhất trên các request prefill (`:644-645`). ⇒ Một bước
có khúc tiếp theo của request C (seq_len = |C| > q_len) cùng một prompt mới D xếp nguyên/khúc đầu (q_len = seq_len ≥ |C|)
⇒ hai giá trị lớn nhất bằng nhau ⇒ khúc của C chỉ attend chính nó, **bỏ mất toàn bộ phần prompt đã cache phía trước**
(tài liệu + đầu prompt) ở mọi layer. Đường chậm (từng request, `:793-904`) thì đúng. Backend FlashAttention của full không
có điều kiện này.

**Kiểm bằng mô phỏng lịch scheduler** (`bench/quality/r3_sched_sim.py`: lô 4 câu liên tiếp trong từng dataset như `bench/quality/quality.py`,
không APC, FCFS, budget mỗi bước; câu "dự đoán hỏng" = có một bước khúc-tiếp-theo mà hai giá trị lớn nhất bằng nhau):

| Lần chạy | Gặp điều kiện | Trong đó hỏng "assistant…" | Hỏng mà không gặp điều kiện |
|---|---|---|---|
| r3e: 1.1 b4 xáo 1, budget 8192 (5 000 câu) | 611 | 508 (103 còn lại: F1 0.4457 → **0.0213**, cũng hỏng) | **0** |
| r3k: như r3e, 1 000 câu | 122 | 100 | **0** |
| r3l tqs: TQ một mình, như r3e (1 000 câu) | 122 | 102 (122 câu gặp điều kiện: F1 0.4193 → **0.0071**; 878 không gặp: 0.4615 → 0.4590) | **0** |
| r3l gqas: TQ + TQGQA chưa vá (cấu hình đang tối ưu), như r3e; log "[tqgqa] TURBOQUANT backend overridden" | 122 | 105 | **0** |
| mix / mixg: TQ (± TQGQA) b4, budget 2048 | 0 | 0 | 0 |
| bdec: TQ b4, budget 16384 | 0 | 0 | 0 |
| **full b4 xáo 1, budget 8192 (backend FlashAttention)** | 611 | **0** | 0 |

- r3e: 4 389 câu không gặp điều kiện: F1 (so với 1.1 b1 trên cùng câu) 0.4604 → 0.4546 (cỡ nhiễu); 611 câu gặp điều kiện:
  ~0.44 → ~0.00. ⇒ **toàn bộ mức tụt 12.65 % của r3e là lỗi này**, không phải tính chất số học của TurboQuant.
- Vì sao các lần chạy khác sạch: budget 2048 + prompt RAG ~2.6–3.2 K token ⇒ không prompt mới nào vừa nguyên một bước cùng
  khúc tiếp theo của prompt khác dài hơn; budget 16384 ⇒ không chia khúc; batch 1 ⇒ mỗi bước một request.
- **Hệ quả cho phục vụ thật (serve2a: budget 2048, long_prefill_token_threshold 1536):** điều kiện xảy ra được khi có prompt
  ngắn (khúc đầu D ≥ |C| với C ngắn bị cắt cuối bước trước). *Chưa đo* tần suất trên RAGPulse; đường lỗi bỏ phần giải nén
  KV ⇒ nếu có thì thông lượng TQ đo được có thể hơi lạc quan. Cần sửa trước khi đo tiếp (bước sau: vá qua plugin `src/tqgqa/`,
  kiểm lại tqs có vá ⇒ kỳ vọng 0 câu hỏng).

**Upstream:** điều kiện y hệt còn trên `main` (đọc 2026-11-02). PR vLLM **#46461** "[Bugfix][TurboQuant] Add continuation guard
to fast-path to prevent prefix K/V loss under prefix caching" (mở 2026-06-23, **chưa merge**) mô tả đúng lỗi này (qua prefix
caching thay vì chia khúc) và sửa bằng một kiểm tra trên CPU: có request nào q_len ≠ seq_len (`query_start_loc_cpu`,
`seq_lens_cpu`) thì bỏ đường nhanh. https://github.com/vllm-project/vllm/pull/46461

**Bản vá (theo #46461, không tự nghĩ):** `src/tqgqa/backend.py` `TQGQAAttentionImpl._prefill_attention` — khi hai giá trị lớn
nhất bằng nhau mà có request tiếp nối thì đặt `max_query_len = 0` để vLLM chạy vòng từng request (`:793-904`); đếm số lần
kích hoạt (`GUARD`, in lúc thoát). Áp cho mọi chế độ `TQGQA`; thêm `TQGQA=vllm` = chỉ bản vá, giữ kernel decode của vLLM.
Test: `tests/tqgqa/test_guard.py` (chạy trên máy có vLLM).

**Dự đoán đăng ký trước cho các bước còn lại của r3l** (`bench/quality/r3_sched_sim.py`, tập câu gặp điều kiện:
`results/round3/r3l_predicted_flagged.json`; phát lại từ `data/quality/` khớp đúng 122 câu của r3k):
- `a8ns` (1.1, không xáo): **123 câu gặp điều kiện** ⇒ dự kiến ~100 câu "assistant…", 0 câu hỏng ngoài tập ⇒ xáo không phải
  điều kiện, chỉ đổi lô nào có độ dài thuận lợi.
  **Kết quả (12:45): đúng dự đoán.** F1 0.4643 → 0.4058, tụt 12.60 % [9.10, 16.17]; **99 câu hỏng, cả 99 trong 123 câu dự
  đoán, 0 ngoài**; 123 câu gặp điều kiện F1 0.4233 → 0.0029, 877 câu không gặp 0.4700 → 0.4623.
- `fulla8s` (full + W4A8, không TQ): **0 câu hỏng** (backend FlashAttention). **Kết quả (12:53): đúng dự đoán**: 122 câu gặp điều kiện,
  **0 câu hỏng**; F1 so với full b1 0.4615 → 0.4549, tụt 1.44 % [−0.97, 3.79] (không có ý nghĩa), trùng từng chữ 84.9 %.
- `gqas` (TQ + TQGQA chưa vá; plugin chỉ thay decode): như `tqs`. **Kết quả (12:36): F1 0.4564 → 0.4044, tụt 11.40 % [8.10, 14.71], 105 câu hỏng, cả 105 trong 122 câu dự đoán ⇒ đúng dự đoán.**
- **Kết luận r3l (ALL DONE 12:53):** cả 4 dự đoán đúng. Câu trả lời hỏng cần **backend TURBOQUANT + điều kiện đường nhanh**
  (khúc tiếp theo cùng bước với prompt mới dài ≥ nó); W4A8 và xáo đều không cần. Cấu hình đang tối ưu (TQ + TQGQA) dính.
- Sau khi vá (job r3m, exp riêng `quality_r3m`, chạy từ 12:55): TQ ± TQGQA ở đúng điều kiện r3e ⇒ dự kiến 0 câu hỏng, F1 không tụt có ý nghĩa
  so với TQ b1.

**r3m (job từ 12:55, máy 139089):** test 20 passed trên L4 (`tests/tqgqa/test_guard.py` 8, `tests/tqgqa/test_decode.py` 12).

| Bước (1 000 câu, b4 xáo 1, budget 8192) | F1 (so với TQ b1 0.4564) | Câu hỏng | 122 câu gặp điều kiện |
|---|---|---|---|
| tqs (r3l, KHÔNG vá) | 0.4039: tụt 11.50 % [8.49, 14.60] | 102 | 0.4193 → 0.0071 |
| **tqfix: TQ + bản vá** (`TQGQA=vllm`, log "[tqgqa] TURBOQUANT backend overridden (TQGQA=vllm)") | **0.4613: −1.07 % [−3.22, 1.00], không tụt** | **0** | 0.4193 → **0.4351** |

| **gqafix: TQ + TQGQA fp16 + bản vá (cấu hình đang tối ưu)** | **0.4557: 0.15 % [−2.01, 2.34], không tụt** | **0** | (gqas không vá: 105 hỏng, tụt 11.40 %) |

- ⇒ **Bản vá #46461 sửa được lỗi**: cùng điều kiện, 0 câu hỏng, F1 về mức batch 1. Cả TQ một mình lẫn cấu hình đang tối ưu.

**Thông lượng (bước goff, exp `r3_m_goff`, 13:16–13:19):** cấu hình đang tối ưu KHÔNG vá (`TQGQA_GUARD=0` = hành vi vLLM), j = 19
(0.648 req/s): **TRƯỢT sau 38 request** (TTFT q99 5.5 s, 4 lần trượt hạn decode, 1 586 bước, bước có prefill 9.5 %).
- **Lỗi thiết kế của tôi:** `tune.py --combo` KHÔNG đo lại mốc trong exp mới (mốc lấy từ `tune_final.json`, `inc.surv: null`)
  ⇒ bước này không có nhánh "có vá" để so. (r3g "base" đo được mốc vì combo `{}` = chính cấu hình đó.)
- **Bản vá hầu như không chạm khi phục vụ:** bộ đếm (bản vá tắt, chỉ đếm) dừng ở 32–63 lần (bước × 48 layer) ⇒ ~1 bước
  trên 1 586 có điều kiện lỗi ⇒ ảnh hưởng của lỗi lên số thông lượng vòng 3 *ước tính* không đáng kể (một bước đi đường
  nhanh sai thay vì đường chậm đúng).
- **Câu hỏi mới:** cùng hành vi (không vá) trên cùng máy, r3g noa8 trụ **126** request ở j = 19 (`logs/tune/r3g_noa8.log`),
  nay **38**. Cả hai trượt vì hạn decode (4 lần). Nếu đây là dao động lặp lại thật thì luật hòa "lệch ≤ 5 request"
  (`reports/tune_c11.md` §1) quá chặt. *Giả thuyết*, chưa kiểm: (a) dao động lớn khi điểm trượt do sự kiện hiếm (lần trượt
  hạn decode thứ 4); (b) máy chậm đi (nhiệt/xung). Kiểm bằng job r3n: đo lại cùng cấu hình có vá và không vá, mỗi cái một
  exp, cùng job.

**r3n (13:23–13:35, cùng job, xen kẽ, j = 19; GPU 2 040 MHz, không throttle trước mỗi lần):**

| Lần | Bản vá | Trụ được (request) | TTFT q99 | Số bước | Sanity F1 (16 câu) |
|---|---|---|---|---|---|
| r3m goff | tắt | 38 | 5.51 s | 1 586 | 0.294 |
| r3n gon | bật | 38 | 5.53 s | 1 594 | 0.338 |
| r3n goff2 | tắt | 38 | 5.57 s | 1 573 | 0.355 |
| **r3n gon2** | bật | **126** | 10.20 s | 2 714 | 0.317 |
| (r3g noa8, 09:40, code trước vá) | — | 126 | 10.23 s | 2 713 | 0.357 |

- **Bản vá không tốn thông lượng đo được:** có vá và không vá cho cùng các giá trị (38 / 38, rồi 126 ở lần có vá).
- **Số request trụ được ở bậc trượt dao động hai mốc ~38 / ~126 giữa các lần lặp cùng cấu hình, cùng code, cùng máy,
  cùng job** (KV 185 120 token, peak activation 0.28 GiB như nhau). Sanity F1 khác nhau mỗi lần ⇒ số học GPU không tất định
  giữa các lần chạy ⇒ thời điểm lần trượt hạn decode thứ 4 (điều kiện dừng) rơi vào một trong hai đợt dồn của trace.
- **Hệ quả cho luật hòa:** luật "lệch ≤ 5 request = hòa" (`reports/tune_c11.md` §1) dựa trên lặp ở một chế độ; số đo này cho thấy
  lặp lại cùng cấu hình có thể lệch 88 request. Các quyết định vòng 2–3 dựa vào số trụ được ở bậc trượt (vd. max_num_seqs 24:
  202 so với 74, §9) có thể chỉ là nhiễu. *Không tự đổi luật* (luật của người dùng, `docs/decisions.md` 2026-10-31); báo
  người dùng. Bậc đạt/trượt (19 trượt ở mọi lần) không đổi. Đo chính thức cuối vòng 3 có ± sai số sẽ thay các so sánh này.
- Job r3o (từ 13:39): `oldcode` (code trước vá, nguyên văn) ở j = 19 = thêm một mẫu; `gon18` = bậc 18 có còn đạt với code hiện tại.
- **r3o oldcode (13:40–13:44):** `src/tqgqa/backend_r3g.py` = nguyên văn code r3f/r3g (log không có dòng nào của bản vá ⇒ đúng module
  cũ), j = 19: **trụ 38** (TTFT q99 5.48 s, 4 lần trượt hạn decode). ⇒ code trước vá giờ cũng cho 38 ⇒ khẳng định chênh 38 / 126
  không do bản vá. Mẫu ở j = 19 tới giờ: buổi sáng r3f/r3g 124–127 (7 lần), buổi chiều 38, 38, 38, 126, 38. *Giả thuyết* chưa
  kiểm: có yếu tố thay đổi theo thời gian trên máy (không phải nhiệt: gon2 126 khi GPU 66 °C); không đào thêm — luật so sánh mới
  không dựa vào số này.
- **r3o gon18 (13:44–13:52):** cấu hình đang tối ưu + bản vá, j = 18 (0.595 req/s): **TRƯỢT sau 260 request** (TTFT q99 5.43 s,
  4 lần trượt hạn decode; bản vá kích hoạt 32–63 lần). r3d cùng bậc (trước vá): ĐẠT nhưng không chắc (n = 357, 3 lần trượt
  hạn decode, pass_prob 0.64). ⇒ bậc 18 nằm ở mép (lúc đạt lúc trượt), đúng như đã ghi "đạt sát biên"; bậc đạt chắc vẫn là
  j = 17 (0.545 req/s, pass_prob 0.978, r3d). Một lần đo không đủ để kết luận bậc 18 theo luật mới (≥ 3 lần) ⇒ để đo chính thức.

**Kết luận §8b–§8e (2026-11-02 13:55):**
1. Câu trả lời hỏng là **lỗi của vLLM 0.31** (backend TURBOQUANT, đường nhanh prefill so giá trị lớn nhất, `turboquant_attn.py:740`;
   còn trên main; PR #46461 mở, chưa merge), không phải tính chất số học của TurboQuant, không cần W4A8 hay xáo.
2. **Đã vá** qua lớp con backend đăng ký sẵn (`src/tqgqa/backend.py`, theo PR #46461): TQ một mình và cấu hình đang tối ưu ở đúng
   điều kiện gây lỗi ⇒ 0 câu hỏng, F1 không tụt có ý nghĩa so với batch 1.
3. **Thông lượng không đổi do bản vá:** A/B cùng job có/không vá cho cùng kết quả; khi phục vụ điều kiện lỗi chỉ ~1 bước / ~1 600.
4. **Số chất lượng vòng 1** (batch 1, budget ≥ prompt) không chạm lỗi ⇒ vẫn dùng được. Các số thông lượng TurboQuant vòng 2–3
   đo trước vá: lỗi chạm ~1 bước mỗi lần đo ⇒ ảnh hưởng *ước tính* không đáng kể.
5. **Phát hiện phụ:** số request trụ được ở bậc trượt dao động 38 / 126 giữa các lần lặp ⇒ luật hòa cũ hết hiệu lực, thay bằng
   đạt/trượt có lặp (`docs/decisions.md` 13:45).
- Ghi chú công cụ: `bench/quality/quality.py` và `bench/serving/serve2a.py` kết thúc bằng `os._exit` ⇒ dòng đếm `GUARD` đăng ký bằng
  `atexit` không in ra ở tqfix. Đã đổi sang in khi bộ đếm chạm lũy thừa của 2; chép riêng `src/tqgqa/backend.py` lên máy lúc
  gqafix đang chạy (gqafix đã import bản cũ, không đổi hành vi; chỉ phần in log khác) để bước goff có số lần kích hoạt.

## 13. Đối chiếu upstream vLLM (GitHub API, đọc 2026-11-02 ~16:30)

- `main`: `triton_turboquant_decode.py` vẫn lưới `(B, Hq, NUM_KV_SPLITS)` (dòng 553), chưa có kernel gom nhóm GQA.
- **Ý tưởng gom nhóm GQA đã có trong 3 PR mở, chưa merge:**
  - #40792 (2026-04-24, chỉ `turboquant_k8v4`, khóa FP8): A100/H100 +16.5 % đến +27.2 % thông lượng; xác nhận độc lập trên SM86.
  - #48235 (2026-07-10, MSE-key + value 4-bit, **chỉ GQA = 4**; layout mới; H20, TPOT −5 % đến −12 %); `needs-rebase`.
  - #53060 (2026-08-20, K4V4-NC, MHA + GQA, layout "page-local" mới, +3 205 dòng; thử Ampere / Hopper / Blackwell,
    **chưa có Ada sm_89**); `needs-rebase`.
  - Cấu hình của ta (`turboquant_4bit_nc`, GQA = 8) thuộc phạm vi #53060, ngoài cổng của #48235.
- Theo `AGENTS.md` của vLLM: "If an open PR already addresses the same fix, do not open another" ⇒ kernel TQGQA của ta
  **không mở PR riêng** được (trùng ý tưởng; không phải phát minh của ta).
- Lỗi "câu trả lời hỏng" (§8e): PR #46461 (2026-06-23) vẫn mở, chưa review, bị gắn `stale` 2026-10-21 (tự đóng sau 30 ngày
  không hoạt động). Ta có tái hiện qua đường khác (chia khúc + batch, không cần prefix cache), mức ảnh hưởng (F1 −11.5 % đến
  −12.6 %, ~100 / 1 000 câu hỏng) và kiểm bản vá (0 câu hỏng).
