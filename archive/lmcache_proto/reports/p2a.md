# Giai đoạn 2a: vá LMCache + đo lại làm mốc cho 2b (2026-10-18)

Kế hoạch: `PLAN.md` §2a. Bàn giao: `reports/handoff_2a.md`. Nhật ký quyết định: `reports/status.md` (2026-10-18).
Code: `blend/fix2a.py` (bật bằng `BLEND_2A=1`, tắt từng phần bằng `BLEND_2A_OFF`), `bench/guard.py`, `bench/serve2a.py`,
`bench/run_2a.sh`, `bench/analyze2a.py`. Bảng số sinh lại được bằng `python3 bench/analyze2a.py quality|serve`.

**Số của paper và số của ta tách bạch.** Mọi số dưới đây là của ta, trừ khi ghi [P …].

## 0. Tóm tắt

- Mọi lỗi trong danh mục 2a.1 đã vá (trừ A21, không cần vì kho chỉ dùng CPU). Mọi invariant I1–I5 qua trên mọi lần
  chạy cuối cùng; 5 lần dừng-vá trên GPU, liệt kê ở §2.
- Chất lượng không đổi so với GĐ1 khi mọi chunk trúng (MuSiQue 0.273 vs 0.278, 2Wiki 0.341 vs 0.341, SAMSum 0.194 vs
  0.194; 87–91% output trùng hệt — bằng mức dao động giữa hai lần chạy cùng cấu hình). MultiNews (A10b) lần đầu có số
  blend hợp lệ: −0.002 ROUGE-L so với full_sep.
- TTFT một request (host không throttle): r = 0.16 **0.245 s so với full_sep 0.545 s (2.2×)**; GĐ1 1.6× (khác host).
  Fig. 15c: blend nhanh hơn full ở mọi batch 2/6/10 (GĐ1 thua ở batch 10).
- **Phát hiện: host Utah (máy vast 109523) throttle nhiệt** khi tải kéo dài (SM 270–600 MHz, 88–91 °C, cờ 0x20).
  Fig. 14 của GĐ1 đo trên chính host này cũng bị ⇒ số tuyệt đối Fig. 14 GĐ1 bị kéo thấp. Mọi số thời gian 2a lấy trên
  host Brazil (máy 151023, không throttle, ≤ 70 °C).
- Fig. 14 (kho 24 GB, host Brazil, không hệ nào bão hòa tới 1.2 req/s, blend tới 1.5): **blend vẫn chậm hơn full ở mọi
  mức tải** trên cả hai bộ. Bản cuối (thêm đường lưu không sync + bỏ 96 sync/request, G8): MuSiQue p50 0.70 / 0.96 /
  1.57 s so với full 0.52 / 0.54 / 0.74 s (trúng 24% chunk); 2Wiki 0.40 / 0.46 / 0.52 s so với full 0.31 / 0.34 / 0.37
  s (trúng 62%), ngang prefix (0.39 / 0.43 / 0.50 s). Chi phí cố định của đường blend (vòng layer eager + lưu KV trong
  forward) là đầu vào số 1 cho 2b (§9, `bottlenecks.md` §5).
- Chất lượng khi phục vụ: F1 blend thấp hơn full 0.036 trên 2Wiki (cùng request); MuSiQue giám khảo: blend mất ròng
  4/300 câu (p 0.45), prefix (giống full về toán học) lệch 5/300 ⇒ ngang mức nhiễu.
- GPU: ~$3.46 tổng (credit $6.92 → $3.46), hai host + một host hủy ngay vì thiếu RAM.

## 1. Lỗi đã vá và cách kiểm

| # | Lỗi (căn cứ: `reports/weaknesses.md`) | Vá (`blend/fix2a.py`) | Kiểm trên CPU (`blend/test_fix2a.py`) | Kiểm trên GPU |
|---|---|---|---|---|
| A14 | lookup và retrieve dừng ở segment miss đầu tiên | lookup/nạp từng segment độc lập | `test_lookup_per_segment_and_partial_unpin` (cả hành vi gốc lẫn bản vá) | G2/G3 trúng một phần: 3/6 chunk lưu ⇒ nạp 61% token, ép 39% |
| A5 | segment miss ở giữa điền KV = 0 | token của segment miss luôn được tính lại (ngoài ngân sách r), layer 0 ghi KV mới | `test_blend_rows_matches_reference[miss=…]` so với `ref/cacheblend.blend` | G3 partial: MuSiQue 0.321 / 2Wiki 0.367 (cao hơn all-hit vì tính lại nhiều hơn) |
| A16, A17 | segment miss / segment vắt qua bước prefill không được lưu | lưu một lần ở bước prefill cuối, mọi segment chưa có đủ 48 layer | `test_store_skips_query_and_stored_segments`, `test_req_meta_saves_once_at_last_prefill` | I5: trúng chunk đo được ≥ mô phỏng ở mọi lần (§5) |
| A18 | retrieve unpin pin của lookup ⇒ "Double unpin" | nạp lấy tham chiếu (ref), không đụng pin; mỗi pin chỉ `lookup_unpin` gỡ | `test_shared_chunk_pins_balanced` | I4: 0 dòng "Double unpin" ở mọi bước |
| A19 | pin rò khi chunk trúng một phần layer | gỡ ngay các pin vừa lấy | `test_lookup_per_segment_and_partial_unpin` | — (đính chính: "Failed to batched allocate" không phải triệu chứng, §3) |
| A20 | KeyError khi layer khác bị evict | lấy đủ 48 object trước khi chép; thiếu ⇒ miss | `test_plan_forces_missed_and_survives_evicted_layer` | g2_evict: kho 2 GB, 2 req/s, 130 request, không lỗi |
| A10b, A22 | segment câu hỏi được tra (server) và được lưu | cắt ở client trước khi gửi; store cắt trước separator cuối | `test_store_skips_query…`, `test_context_end` | MultiNews 60/60 hợp lệ, TTFT nhỏ nhất 0.17 s (GĐ1: hỏng từ request 16) |
| B12 | bảng RoPE 64 MiB upload mỗi layer | luôn bật bản sửa | — | H2D 306 MB/request = KV thật (nsys G6) |
| B6 | blend tuần tự từng request | blend mọi request cần nạp của một bước cùng nhau (≤ 8192 hàng mỗi lượt) | `test_batch_equals_one_by_one` (gộp = tuần tự, 3 cỡ nhóm) | Fig. 15c §4 |
| B1/B2 | `synchronize()` mỗi layer, nạp và tính tuần tự | nạp layer l+1 trên stream phụ + event | — | §4: không đổi TTFT trên host PCIe 26.8 GB/s |
| B13s | ~146 điểm đồng bộ host mỗi request | mọi chỉ số dựng trên host, một lần chép | — | §6: còn `cudaStreamSynchronize` ngoài code 2a |
| M1–M4, I1 | đo đạc / hạ tầng | `serve2a.py`, `guard.py`, `run_2a.sh`, `job.sh` (mã 3 không retry), `credit_guard` chạy được | — | — |

Không thuộc 2a (giữ nguyên như LMCache, để so với GĐ1): mask dưới-phải (A4), K deviation sau RoPE ở check layer 1,
separator điền 0 và không ép. A23 (KV chunk lưu trong ngữ cảnh request đầu tiên) giữ theo lựa chọn.

## 2. Dừng-vá trên GPU (theo thứ tự)

1. G2 basic: tensor KV thô của vLLM 0.31 là view logic `[NB, NH, BS, C]`; LMCache permute theo stride trước khi dùng
   (LMC `gpu_connectors.py:137-145`) ⇒ `PagedLoader` dùng cùng hàm. ~5 phút.
2. G2 evict: "illegal memory access", hết khi `CUDA_LAUNCH_BLOCKING=1` ⇒ race: stream phụ (B1) đọc chỉ số mà stream chính
   còn đang chép ⇒ `wait_stream`. Chạy lại không blocking: qua.
3. Hai lỗi script (`--tag -smoke` bị argparse hiểu là tùy chọn; `nsys_win.py` chia 0 với profile full) và một lỗi gọi
   (`remote.py` cần tùy chọn trước tên job, bẫy đã biết). Không ảnh hưởng số đo.
4. Host Utah throttle nhiệt ⇒ chuyển mọi bước đo thời gian sang host khác (§3).

## 3. Host và các đính chính

- **Throttle nhiệt (đo, `logs/gpu/*.csv`):** host Utah 56432932 (máy 109523): G3 MuSiQue SM p50 405 MHz, 89 °C, cờ
  0x20 ở 92% mẫu; TTFT tăng 0.24 → 0.6 s trong cùng lần chạy. Log GĐ1 cùng máy (56133769): serve rate 0.6/0.9
  SM p50 270–615 MHz, 89–91 °C, 0x20 ⇒ **Fig. 14 GĐ1 (capacity full ≥ 0.90, blend 0.80, prefix 0.70) đo dưới throttle**.
  Host Brazil 56438516 (máy 151023): ≤ 70 °C, chỉ cờ power-cap 0x4 (giống các host GĐ1 khác).
  Số chất lượng không phụ thuộc xung nhịp: G3 giữ trên Utah; TTFT của G3 không dùng.
- **Kho Fig. 14 = 24 GB, không phải 40 GB:** host không throttle duy nhất có PCIe ≥ 20 GB/s lúc thuê có cgroup 31.9 GiB.
  Quy tắc 12 GiB dư của handoff được nới thành 7 GiB theo số đo: tiến trình với kho 20 GB có RSS 24.0 GB = shmem
  20.0 GiB + anon 2.3 GiB + file 0.5 GiB (+ worker 0.7 GB). Mô phỏng 24 GB: MuSiQue 20.7%, 2Wiki 54.6% (40 GB: 32% / 65%).
- **"Failed to batched allocate" không phải lỗi:** LMCache in nó ở mọi lần cấp phát khi kho đầy, ngay trước khi evict
  (LMC `memory_management.py:1540-1550` → `tensor_memory_allocator.py:155-160` → `local_cpu_backend.py:795-840`).
  I4 chỉ đếm nó; dừng khi kho bỏ lưu ("CPU store under pressure"), không lần nào xảy ra.
- **Độ nhiễu không tất định:** hai lần chạy cùng cấu hình (B1 bật, hai host) trùng 53/60 output; GĐ1 vs 2a 87–91%. Mọi
  so sánh chất lượng dùng trung bình + CI, không dùng "trùng output".

## 4. Một request và batch (Brazil 56438516, PCIe H2D 26.8 GB/s, 2Wiki top-6 60 request, `results/ttft2a`)

| Hệ | TTFT p50 | p90 | Điểm (n = 60) | GĐ1 (host dev 56083610) |
|---|---|---|---|---|
| full_sep | 0.545 | 0.551 | 0.423 | 0.52 |
| blend r = 0.16 | **0.245 (2.2×)** | 0.346 | 0.447 | 0.32 (1.6×) |
| blend r = 0.3 | 0.321 | 0.419 | 0.407 | — |
| blend r = 0.5 | 0.440 | 0.447 | 0.418 | 0.47–0.49 |
| blend r = 0.8 | 0.637 | 0.657 | 0.419 | 0.66 |
| blend r = 0.16, tắt B1 | 0.245 | 0.351 | 0.405 | — |

Fig. 15c (60 request đến cùng lúc theo nhóm, TTFT p50 s):

| batch | full_sep | blend r = 0.16 (B6) | blend tắt B6 | GĐ1 full / blend-rg (host dev) |
|---|---|---|---|---|
| 2 | 1.053 | **0.424** | — | 1.01 / 0.56 |
| 6 | 2.598 | **1.094** | 1.261 (p90 1.672) | 2.49 / 1.59 |
| 10 | 2.716 | **1.873** | — | 2.59 / 2.83 |

Đọc: B12 + B13s + đường nạp mới hạ TTFT một request ~0.08 s so với GĐ1; B1 không đổi TTFT trên host PCIe 26.8 GB/s
(H2D chỉ 12.5 ms/request, nsys §6). B6 làm blend thắng full ở mọi batch. Ở r = 0.8 (giữ chất lượng) blend vẫn chậm hơn full.

## 5. Fig. 14 (MuSiQue extended, Brazil, kho CPU 24 GB, r = 0.16, `results/serve2a`, `bench/analyze2a.py serve`)

1000 request mỗi mức, Poisson. TTFT tính từ lúc request đến (gồm xếp hàng). "trúng" = chunk ngữ cảnh trúng lúc lookup.

| Hệ | mức (req/s) | TTFT p50 | p90 | p99 | phục vụ (req/s) | F1 | trúng chunk |
|---|---|---|---|---|---|---|---|
| full | 0.6 / 0.9 / 1.2 | 0.52 / 0.54 / 0.74 | 0.89 / 1.20 / 1.98 | 1.40 / 1.94 / 3.68 | 0.59 / 0.89 / 1.29 | 0.309 / 0.316 / 0.297 | — |
| prefix (APC) | 0.6 / 0.9 / 1.2 | 0.61 / 0.89 / 1.35 | 1.43 / 2.15 / 4.17 | 2.16 / 4.35 / 8.30 | 0.59 / 0.89 / 1.29 | 0.299 / 0.312 / 0.297 | — |
| blend 2a | 0.6 / 0.9 / 1.2 / 1.5 | 0.76 / 1.11 / 1.92 / 3.06 | 1.67 / 2.85 / 6.27 / 7.08 | 3.31 / 5.65 / 13.2 / 12.0 | 0.59 / 0.89 / 1.29 / 1.48 | 0.309 / 0.299 / 0.325 / 0.317 | 23.6 / 25.1 / 22.5 / 26.2% |

So với GĐ1 (`reports/bottlenecks.md` §2, host Utah bị throttle): khi đó full bão hòa ở ~0.9, blend 0.80, prefix 0.70.
Lần này **không hệ nào bão hòa** tới 1.2 req/s (blend tới 1.5) — phần lớn khác biệt là do host (§3), không phải bản vá.

**Blend vẫn chậm hơn full ở mọi mức tải.** Phân rã ở mức 0.6 theo tỉ lệ token nạp được:

| token nạp / prompt | n | blend p50 | full p50 (cùng request) | ép tính lại / prompt |
|---|---|---|---|---|
| < 10% (thường chỉ segment chỉ dẫn) | 524 | 0.79 | 0.54 | 0.12 |
| 10–30% | 194 | 0.86 | 0.53 | 0.46 |
| 30–50% | 129 | 0.65 | 0.54 | 0.40 |
| 50–70% | 85 | 0.60 | 0.54 | 0.28 |
| ≥ 70% | 68 | **0.43** | 0.54 | 0.11 |

Nguyên nhân (đo, §5b, §6): ngoài phần blend (cửa sổ `start_load_kv` ~249 ms dưới tải), mỗi request blend còn
phải **lưu KV các segment mới** trong chính forward của nó, mà full không phải làm. Đường lưu theo layer của LMCache
dùng shim A7 (boolean index ⇒ 17 136 lần `DeviceSelect::Flagged` trong profile) và `synchronize()` mỗi layer.
(Đính chính: con số "~366 ms/request" của dải NVTX `save_kv_layer` mà tôi ghi trong `status.md` gồm cả thời gian host
chờ GPU tính forward, nên không phải chi phí riêng của bước lưu. Chi phí thật đo bằng chênh lệch TTFT ở §5b.)
Kho 24 GB chỉ trúng ~24% chunk (mô phỏng 20.7%), nên đa số request vừa phải tính gần đủ vừa phải lưu.

Hạn chế: trên MuSiQue mỗi hệ bắt đầu đo ở chỉ số khác nhau (full 0, prefix 100, blend 1000; cùng phân phối, khác
request) — thiếu sót của tôi trong `serve2a.py`, đã thêm `--start` cho 2Wiki. Không chạy lại MuSiQue (handoff §1).

**Vì sao prefix thua full (bổ sung 2026-10-18, sau câu hỏi của người dùng; số đọc lại từ `results/serve2a`, `logs/2a`):**
- **Baseline lệch kế hoạch (lỗi của tôi):** PLAN.md P1.3 ghi prefix = "vLLM APC + LMCache offload", nhưng `serve2a.py`
  (và GĐ1) chỉ bật APC (`enable_prefix_caching=True`). Kho APC nằm trong pool KV GPU, chỉ 38 480 token ≈ 6 request.
- **Hệ quả: APC gần như không trúng.** Mỗi request chỉ trúng phần chỉ dẫn chung ở đầu prompt: token lấy từ cache là 1.3%
  (MuSiQue) và 2.2% (2Wiki), theo `cached_tokens` từng request và log vLLM "Prefix cache hit rate". Mô phỏng trên
  `extended.jsonl`: chunk đầu xuất hiện lại trong 6 request gần nhất chỉ 0.3% / 1.8%. Với kho không giới hạn
  (mức trần của baseline đúng kế hoạch), phần dùng lại được là 0.64 / 0.83 trên 6 chunk, tức khoảng 11% / 14% token.
- **Bất thường chưa giải thích:** prefix chậm hơn full cả khi không có hàng đợi. TTFT p10 cao hơn 50–90 ms (2Wiki
  cùng request: 0.212 vs 0.163 s ở mức 0.6). Xung nhịp như nhau: SM p50 1185–1245 MHz, cờ 0x4 ở cả hai
  (`logs/gpu/serve2a-{full,prefix}-*.csv`). APC chỉ bớt được ≤ 2% token nên không bù nổi khoản này.
  *Giả thuyết:* chi phí CPU của APC trong vLLM 0.31 khi chạy in-process (băm block, quản lý block); chưa kiểm.
  Cách kiểm: A/B cùng 100 request liên tiếp, APC bật/tắt, kèm nsys (vài phút GPU).
- **Kết luận cho Fig. 14:** cột prefix hiện tại chỉ là "APC trong GPU", không phải baseline prefix của kế hoạch.
  Kể cả baseline đúng cũng chỉ dùng lại được tối đa khoảng 11–14% token trên workload này, nên khó thắng full nhiều.

**Fig. 14 của ta khác điều kiện paper ở đâu (bổ sung 2026-10-18; trích `third_party/paper/cb.txt` §7.1):**

| Điều kiện | Paper | Ta |
|---|---|---|
| Baseline prefix | Kiểu SGLang, KV lưu ở RAM và SSD, giả định nạp không tốn thời gian ("idealized assumption in favor of prefix caching", nên không thể chậm hơn full) | APC trong GPU (~6 request), có chi phí thật |
| Kho KV | RAM 128 GB + NVMe 1 TB | RAM 24 GB (giới hạn cgroup máy Brazil 31.9 GiB) |
| Tỉ lệ trúng chunk | Không nêu | 24% MuSiQue / 62% 2Wiki. Mô phỏng với kho đủ mọi chunk: 84% / 90% (PLAN §2a.4) |
| Model | Dense 7B / 34B / 70B trên A40 | MoE, 3B tham số hoạt động, INT4, trên L4. Tính lại toàn bộ chỉ ~0.5 s cho 6K token |

Hệ quả: thứ tự full < prefix < blend của paper dựa trên kho đủ lớn và baseline prefix lý tưởng. Lỗi của tôi là
không đưa điều kiện kho vào kết luận, và đã đề xuất 2b (CUDA) trước khi kiểm blend ở kho đủ lớn.
*Giả thuyết, chưa kiểm:* với kho đủ lớn, blend thắng full trên MuSiQue (request nạp ≥ 70% token: 0.43 vs 0.54 s);
trên 2Wiki thì không chắc (trúng 62% mà vẫn chậm hơn full, 0.40 vs 0.31 s).

### 5b. Đường lưu mới (phần `st`) + bỏ 96 lần đồng bộ (G8, tag `-st`)

Hai sửa thêm sau khi đo G7 (không cần kernel, đúng phạm vi 2a; `blend/fix2a.py`):
- `st`: chép KV các segment mới về host trên stream phụ, không qua shim A7, không `synchronize()` mỗi layer; host chờ
  một lần ở `wait_for_save` (bật bằng `BLEND_2A_ST=1`; test `test_store_skips_query_and_stored_segments[st]`).
- B13s còn sót: `BLEND_SYNC_DEBUG=1` (`torch.cuda.set_sync_debug_mode`) chỉ ra `K[gaps] = 0` và `d[forced] = inf`
  (gán số Python qua chỉ số tensor ⇒ chép scalar host → device, đồng bộ; 2 lần/layer = 96 lần/request) ⇒ `index_fill_`.

MuSiQue, cùng request, cùng kho 24 GB, TTFT p50 / p90 (s):

| mức | blend G7 (trước) | blend G8 `-st` (sau) | full |
|---|---|---|---|
| 0.6 | 0.76 / 1.67 | **0.70 / 1.48** | 0.52 / 0.89 |
| 0.9 | 1.11 / 2.85 | **0.96 / 2.46** | 0.54 / 1.20 |
| 1.2 | 1.92 / 6.27 | **1.57 / 5.30** | 0.74 / 1.98 |
| 1.5 | 3.06 / 7.08 | **1.96 / 5.74** | — |

nsys dưới tải (60 request @1.2, `results/nsys/g8_sync_56438516.txt` vs `g6_ranges_56438516.txt`): cửa sổ
`start_load_kv` 249 → 180 ms, `cudaStreamSynchronize` trong cửa sổ 0 lần. F1 không đổi (0.314 / 0.303 / 0.326 / 0.326).
Blend vẫn chậm hơn full ở kho 24 GB: phần còn lại là việc của 2b (§9).

### 5c. 2WikiMQA (cùng chỉ số request 1000–3999 cho mọi hệ, `--start 1000`)

| Hệ | mức | TTFT p50 | p90 | p99 | F1 | trúng chunk |
|---|---|---|---|---|---|---|
| full | 0.6 / 0.9 / 1.2 | 0.31 / 0.34 / 0.37 | 0.49 / 0.63 / 0.76 | 0.83 / 1.01 / 1.30 | 0.448 / 0.436 / 0.427 | — |
| prefix | 0.6 / 0.9 / 1.2 | 0.39 / 0.43 / 0.50 | 0.74 / 0.99 / 1.23 | 1.20 / 1.67 / 2.11 | 0.448 / 0.432 / 0.429 | — |
| blend (G7) | 0.6 / 0.9 / 1.2 / 1.5 | 0.49 / 0.51 / 0.63 / 0.68 | 0.94 / 1.18 / 1.61 / 1.89 | 1.98 / 2.09 / 2.45 / 4.63 | 0.413 / 0.407 / 0.403 / 0.392 | 61.7% (mô phỏng 54.6%) |
| blend `-st` (G8) | 0.6 / 0.9 / 1.2 / 1.5 | 0.40 / 0.46 / 0.52 / 0.59 | 0.76 / 1.01 / 1.28 / 1.64 | 1.20 / 1.69 / 2.05 / 3.94 | 0.412 / 0.417 / 0.396 / 0.384 | 61.6% |

Prompt 2Wiki ngắn hơn MuSiQue nên full nhanh hơn (0.31 s). Dù trúng 62% chunk, blend vẫn chậm hơn full. F1 blend
thấp hơn full −0.035 trên cùng request (GĐ1 bộ chất lượng: −0.040). Prefix @0.6 bị ngắt một lần (máy interruptible
dừng, tiếp từ request 1409 với hàng đợi rỗng) nên "phục vụ 1.07 req/s" của nó không có nghĩa.

## 6. nsys (G6, `results/nsys/g6_*_56438516*`)

- Một request (MuSiQue top-6, r = 0.16): cửa sổ `start_load_kv` 306–325 ms dưới nsys (4 cửa sổ hợp lệ), GPU bận 39%;
  kernel ~ như GĐ1 (Marlin MoE 57.2 ms, flash-attn 18.2, Marlin dense 17.8), H2D 12.5 ms / 306 MB. Phía CPU:
  `cudaLaunchKernel` 61 ms, `cudaStreamSynchronize` 22.6 ms ⇒ vẫn còn đồng bộ ngoài code 2a (§ nguồn: `nsys_sync`).
- Dưới tải (1.2 req/s, kho 24 GB, 74 cửa sổ): trung bình 253 ms, GPU bận 52%, `cudaStreamSynchronize` 64 ms/cửa sổ.
- Bảng nút thắt viết lại: `reports/bottlenecks.md` §5 (2a).

## 7. Chất lượng (G3 trên Utah, chất lượng không phụ thuộc xung nhịp; `results/quality2a`)

| Bộ | n | Điểm 2a | Δ vs full_sep [95% CI] | Điểm GĐ1 cùng cấu hình |
|---|---|---|---|---|
| MuSiQue top-6 (F1) | 150 | 0.273 | −0.072 [−0.125, −0.024] | 0.278 |
| 2Wiki top-6 (F1) | 200 | 0.341 | −0.040 [−0.085, +0.002] | 0.341 |
| SAMSum (ROUGE-L) | 200 | 0.194 | −0.055 [−0.074, −0.037] | 0.194 |
| MultiNews (ROUGE-L) | 60 | 0.181 | −0.002 [−0.008, +0.004] | không có (A10b) |
| MuSiQue, 3/6 chunk lưu | 150 | 0.321 | −0.024 [−0.069, +0.019] | — |
| 2Wiki, 3/6 chunk lưu | 200 | 0.367 | −0.013 [−0.055, +0.025] | — |

Giám khảo LLM: xem §8.

## 8. Giám khảo + chất lượng khi phục vụ

Giám khảo LLM (Claude subagent, mù tên hệ, rubric `results/judge/RUBRIC.md`, trọng tài chấm lại cùng lúc mọi cặp của
các request có kết quả khác nhau giữa các hệ). Mẫu (lựa chọn thu nhỏ): MuSiQue request 1000–1299 của cả ba hệ
(câu trả lời không phụ thuộc mức tải). `results/judge/serve_musique_1000_300_2026-10-18.txt`.

| Hệ | n | F1 | Đúng theo giám khảo | Mất / được so với full | McNemar p |
|---|---|---|---|---|---|
| full | 300 | 0.320 | 0.290 | — | — |
| prefix | 300 | 0.310 | 0.273 | 6 / 1 | 0.125 |
| blend r = 0.16 | 300 | 0.313 | 0.277 | 10 / 6 | 0.454 |

Prefix về toán học cho cùng KV với full, nên 6/1 của nó là mức nhiễu không tất định. Blend mất ròng 4/300 (1.3%),
không có ý nghĩa thống kê — phù hợp với GĐ1 (MuSiQue mất ~7% câu ở bộ chất lượng có chunk tính riêng; khi phục vụ,
KV chunk được lưu trong ngữ cảnh request đầu tiên, A23, và chỉ ~30% token được nạp).

G3/G5: 21 cặp mới (đa số output 2a trùng cặp đã chấm ở GĐ1); bảng lật GĐ1 vẫn áp dụng (`p2_diagnosis.md` §14–15).

## 9. Chưa làm và vì sao

- **Kho 40 GB:** không thuê được host vừa không throttle vừa đủ RAM (Utah 54 GiB nhưng throttle; Brazil 31.9 GiB). Đo ở
  24 GB; mô phỏng: 40 GB trúng 32% (MuSiQue) / 65% (2Wiki).
- **A21** (trộn CPU + disk): không cần vì chỉ dùng kho CPU.
- **Giám khảo cho 2Wiki khi phục vụ:** chưa chấm (chỉ có F1); MuSiQue đã chấm (§8).
- **Fig. 14 MuSiQue chạy lại với cùng chỉ số request cho mọi hệ:** không làm (handoff §1: không chạy lại thứ đã xong).
- **Đầu vào cho 2b (đo được, xếp theo ước tính lợi ích):**
  1. Chi phí cố định của đường blend: ngay cả khi nạp < 10% prompt, blend chậm hơn full 0.25 s (§5). Phần lớn là
     vòng layer eager (`cudaLaunchKernel` 41–61 ms CPU/cửa sổ, GPU bận 39–52%) và bước lưu.
  2. CUDA graph / kernel gộp cho vòng blend (B13 phần còn lại), kernel gộp nạp + RoPE + ghi paged (A7/B3/B4).
  3. Bước lưu: đã bỏ sync và shim, nhưng vẫn là D2H đồng bộ với request (chờ ở `wait_for_save`); đưa ra ngoài
     đường TTFT cần thay đổi kiến trúc lưu (LMCache lưu trong forward).
- **Một lựa chọn không phải kernel mà LMCache đã có sẵn chỗ:** bỏ qua blend khi phần trúng quá ngắn
  (`blend_min_tokens`, mặc định 256, LMC `v1/config.py:157`, chưa được dùng; TODO "skipping blending if hit too short" ở `compute/blend/blender.py:46`). Số đo §5 cho
  thấy 52% request MuSiQue chỉ trúng segment chỉ dẫn. Chưa làm: là thay đổi chính sách, chờ người dùng quyết.

## 10. Ước tính Fig. 14 với kho đủ lớn (laptop, 2026-10-18; `bench/est_store.py` → `results/est_store_2026-10-18.txt`)

**Đây là ước tính, chưa đo.** Cách làm:
- Thời gian phục vụ đo thật của từng request blend-st (bản 2a cuối), chia theo số chunk trúng h.
- Số chunk trúng mỗi request với kho C GiB lấy từ mô phỏng LRU.
- Đọc đĩa cộng nối tiếp, không chồng với tính toán: tải = token nạp × 96 KiB / băng thông.
- Prefix là bản lý tưởng theo paper (nạp không tốn thời gian), khớp prefix đúng nghĩa: KV của chunk k chỉ dùng lại khi chunk 0..k trùng.
- Hàng đợi FIFO một máy chủ, dùng cùng seed Poisson với `serve2a.py`.

**Kiểm mô hình trên kho 24 GB đã đo:**
- full khớp trong khoảng 5%;
- blend 2Wiki lệch khoảng 10%;
- blend MuSiQue: p50 dự đoán **nhanh hơn thực tế 25–40%** ở 0.6–1.2 req/s, nên số MuSiQue dưới đây là lạc quan.

TTFT p50 (s) ở 0.6 / 0.9 / 1.2 / 1.5 req/s:

| | MuSiQue | 2Wiki |
|---|---|---|
| full (đo) | 0.52 / 0.54 / 0.74 / — | 0.31 / 0.33 / 0.37 / — |
| prefix lý tưởng, kho 200 GiB (trúng 4.9% / 9.6% chunk) | 0.50 / 0.54 / 0.62 / 0.84 | 0.30 / 0.32 / 0.34 / 0.34 |
| blend kho 200 GiB, NVMe 4.8 GB/s (trúng 91% / 95%) | 0.34 / 0.34 / 0.33 / 0.36 | 0.27 / 0.28 / 0.27 / 0.27 |
| blend kho 200 GiB, đĩa 2.0 GB/s | 0.40 / 0.41 / 0.46 / 0.52 | 0.31 / 0.31 / 0.32 / 0.32 |

Đọc kết quả:
- Với kho đủ lớn, blend có thể nhanh hơn full ở p50, khoảng 1.3–1.6× trên MuSiQue (trước khi trừ sai số lạc quan) và 1.0–1.4× trên 2Wiki, chênh rõ hơn khi tải cao.
- p90 của blend vẫn cao hơn full ở tải thấp.
- Prefix lý tưởng ≈ full, vì workload ít prefix chung (tối đa 11–14% chunk kể cả kho vô hạn).
- Mức lợi xa dưới 2.8–5× của paper vì hai lý do:
  - full trên MoE 3B tham số hoạt động rẻ (~170 µs/token);
  - blend có chi phí cố định ~0.22 s/request ngay cả khi trúng hết (2Wiki h = 6). Đây mới là chỗ 2b nhắm tới.
- Đính chính tin nhắn trước: prompt extended dài 2.7K (MuSiQue) / 1.7K (2Wiki) token, không phải ~6K. Phần nạp mỗi request ≤ ~2.8K token ≈ 0.26 GiB.

### 10b. Đo thật: kho CPU 16 GB + đĩa 200 GiB (job 2d, vast 56524703 = máy Brazil 151023, 2026-10-18)

Cấu hình: bản 2a cuối (`-st`) cộng phần đĩa của `blend/fix2a.py`.
- `get_objects`: đọc nguyên chunk từ đĩa bằng 16 luồng, ghi ngược vào CPU.
- `disk_submit_put_task`: bỏ lần quét O(N) của LMCache.

Kết quả lấy từ `results/serve2a` (`bench/analyze2a.py serve`). Mỗi mức tải 1000 request, sau 1000 request làm nóng kho.

**Đĩa** (`results/disk_bench`): đọc 5.61 GB/s với 16 luồng, 0.77 GB/s với 1 luồng (cách đọc mặc định của LMCache); ghi 2.19 GB/s.
- Trong lúc phục vụ:
  - MuSiQue: 98% request có đọc đĩa, trung vị 212 MB mất 0.068 s (p90 0.099 s).
  - 2Wiki: 92% request có đọc đĩa, trung vị 101 MB mất 0.040 s.
- Phần đọc này nằm trên đường găng: đọc đồng bộ trong `start_load_kv`, chưa chồng với lúc tính.

TTFT p50 / p90 (s). Full đo trên **cùng request**: MuSiQue `full-s1000` (bước d4), 2Wiki `full` của 2a.

| MuSiQue | 0.6 | 0.9 | 1.2 | 1.5 |
|---|---|---|---|---|
| full (cùng request) | 0.51 / 0.82 | 0.54 / 1.21 | 0.72 / 1.99 | 0.92 / 2.36 |
| **blend, CPU 16 + đĩa 200 GiB** | **0.47 / 1.00** | **0.48 / 1.15** | **0.57 / 1.39** | **0.61 / 1.46** |
| blend, CPU 24 GB (§5) | 0.70 / 1.48 | 0.96 / 2.46 | 1.57 / 5.30 | 1.96 / 5.74 |
| chunk trúng (kho đĩa) / mô phỏng | 84.0% / 84.0% | 92.3% | 95.2% | 97.1% |
| F1 blend đĩa / full | 0.314 / 0.310 | 0.288 / 0.300 | 0.313 / 0.322 | 0.305 / 0.330 |

| 2Wiki | 0.6 | 0.9 | 1.2 | 1.5 |
|---|---|---|---|---|
| full (cùng request) | 0.31 / 0.49 | 0.34 / 0.63 | 0.37 / 0.76 | 0.38 / 0.80 |
| **blend, CPU 16 + đĩa 200 GiB** | **0.35 / 0.68** | **0.36 / 0.77** | **0.40 / 0.83** | **0.42 / 0.89** |
| blend, CPU 24 GB (§5) | 0.40 / 0.76 | 0.46 / 1.02 | 0.53 / 1.28 | 0.59 / 1.64 |
| chunk trúng / mô phỏng | 90.1% / 90.1% | 95.3% | 97.6% | 98.8% |
| F1 blend đĩa / full | 0.423 / 0.448 | 0.404 / 0.436 | 0.392 / 0.427 | 0.373 / 0.421 |

Mức 1.2 của full MuSiQue bị máy dừng cắt đôi; phần sau chạy lại với lịch đến khởi động lại, nên TTFT từng request vẫn đúng, còn "phục vụ/s" của mức này (1.598) không có nghĩa.

**Đọc kết quả:**
- **MuSiQue:** khi kho đủ lớn, blend nhanh hơn full ở p50 ở mọi mức (0.47/0.48/0.57/0.61 so với 0.51/0.54/0.72/0.92 s, tức 1.09/1.13/1.26/1.51×). p90 thắng từ 0.9 trở lên (1.15/1.39/1.46 so với 1.21/1.99/2.36). p90 thua ở 0.6 (1.00 vs 0.82). F1: ngang ở 0.6, thấp hơn 0.009–0.025 ở 0.9–1.5.
- **2Wiki:** blend vẫn chậm hơn full khoảng 10% ở p50 dù trúng 90–99% (ở 1.5: 0.42 vs 0.38). F1 thấp hơn 0.025–0.035, càng trúng nhiều càng tụt. Prompt ngắn (~1.7K token) nên chi phí cố định của đường blend lớn hơn phần tính tiết kiệm được.
- Thứ tự full < prefix < blend của paper **chỉ đúng một phần trên MuSiQue**, và mức lợi nhỏ (≤ 1.5× p50, ở tải cao nhất) so với 2.8–5× của paper.
- Ước tính §10 lạc quan hơn đo thật 38–70% (MuSiQue) và 28–55% (2Wiki), quá mức sai số 25–40% tôi đã cảnh báo. Mô hình hàng đợi FIFO + thời gian phục vụ lấy mẫu chưa nắm được phần đọc đĩa đồng bộ và các request dồn lô.
- **Đầu vào cho bước sau** (có căn cứ: loading controller, paper §5): đọc đĩa 0.04–0.07 s/request đang nằm trên đường găng. Nạp trước từ lúc lookup, chồng với lúc tính, là cách bỏ phần này. Chi phí cố định khi trúng hết (2Wiki h = 6: ~0.22 s so với full 0.30 s, §10) là mục tiêu của 2b.

Sự cố trong lúc chạy (chi tiết `status.md`):
1. Bước thử lần 1: LMCache quét O(N) mỗi lần ghi khi đĩa đầy, TTFT 78 s. Đã vá.
2. Bước thử lần 2: lỗi của tôi, cấp phát từng layer làm sinh chunk thiếu layer trong CPU nên không đuổi được. Đã sửa bằng cách đọc nguyên chunk.
3. Máy bị dừng 2 lần (interruptible). Lần 1 tự chạy tiếp được. Lần 2 GPU bị thuê, lệnh khởi động nằm trong hàng đợi.

### 10c. Thử đọc đĩa chồng với tính (2e, 2026-10-19): dừng sau bước thử

- **Cách làm:** `blend/fix2a.py` part `lazy`. Mỗi layer chỉ chờ file của nó; lệnh đọc xếp theo layer qua mọi request của bước; 16 luồng Python.
- **Bước thử** (MuSiQue, 100 request @0.9, kho CPU 12 + đĩa 20 GB, cùng máy Brazil):
  - thời gian luồng chính chờ đĩa giảm từ 19 ms xuống **0.7 ms**;
  - nhưng **TTFT p50 tăng** từ 1.44 lên 2.17 s, và cửa sổ blend tăng gấp đôi, kể cả ở request không đọc đĩa.
- **Nguyên nhân (đo trên laptop, `bench/lazy_bench.py --launch-ops 300`):** khi luồng chính phát kernel liên tục (H4: GPU bận 42%), các luồng đọc tranh GIL với nó.
  - Với 16 luồng mất khoảng 56 ms cho mỗi 151 MB đọc; với 2–4 luồng mất khoảng 17 ms.
  - Đĩa L4 nhanh (5.6 GB/s) nên phần đọc đồng bộ vốn chỉ chặn 19–68 ms. Phần lợi nhỏ hơn cái giá.
- **Quyết định:** dừng trước lượt dài (đỡ khoảng $0.5), hủy máy. Đọc chồng phải làm ngoài GIL: để kernel đọc trước bằng `posix_fadvise(WILLNEED)`, rồi một luồng chép từ page cache với số lời gọi hệ thống ít nhất (một lời gọi cho mỗi layer của mỗi entry); hoặc dùng bộ đọc native. Phần này làm trong engine `cbe/`, test trên laptop trước khi thuê GPU.
