# Lịch sử trạng thái dự án (các mốc chính)

Mỗi dòng là một mốc đã hoàn tất kèm nơi lưu chi tiết. Nhật ký chi tiết theo giờ: `reports/status.md`.
Danh sách dưới đây là bản tóm tắt; mục "Trạng thái" của CLAUDE.md cũ được giữ nguyên văn ở phụ lục cuối file
(chuyển ngày 2026-10-23).

- **2026-10-15 (P0):** chốt hướng, cấu hình, plan và cơ chế resume; G0 nhánh (a) (`reports/g0.md`); `src/ref/` 18 test;
  dataset 4 bộ + top-6; workload extended (`bench/serving/workload.py`).
- **2026-10-15 (rà soát căn cứ):** workload theo §7.1 (bỏ Zipf), sweep theo Fig. 15–16, `file:line` cho mọi sự thật.
- **2026-10-16 (giai đoạn 1, đêm):** 2 máy (dev 56083610, pcie 56133769). Chi tiết
  `archive/lmcache_proto/reports/phase1_summary.md`. Kết quả chính:
  - **Chất lượng:** Qwen3-30B-A3B và Qwen3-4B dense mất 0.05–0.08 ở r = 0.16. **Mistral-7B (model của paper) giữ
    ≤ 0.02** cùng harness ⇒ vấn đề đặc thù Qwen3, không phải lỗi đường blend. Cơ chế **chưa rõ**: hồ sơ độ lệch KV của
    Mistral cũng không thưa (`reports/p2_diagnosis.md` §7).
  - **B12:** LMCache upload bảng RoPE 64 MiB mỗi layer; sửa xong TTFT blend 1.10 → 0.32 s (full 0.52 s, host dev).
  - **A12:** engine chết dưới tải (assert `token_database.py:538`); vá ở `archive/lmcache_proto/blend/patch.py` mục 10.
  - **Bẫy:** `remote.py pull` từ máy này có thể ghi đè file mới hơn của máy kia ⇒ đã thêm `--update`.
  - **Fig. 14 tối thiểu** (host pcie): capacity full ≥ 0.90 > blend sửa B12 0.80 (kho 24 GB: 0.88) > prefix 0.70 >
    blend gốc 0.55 req/s. A14: lookup LMCache khớp theo prefix ⇒ tỉ lệ trúng chỉ 3.8–8.4%. P3:
    `archive/lmcache_proto/reports/bottlenecks.md`. *(Số Fig. 14 cũ sau này bị loại do lỗi đo, xem mốc 2026-10-23.)*
- **2026-10-16 (quyết định người dùng):** giai đoạn 2 bắt đầu bằng chẩn đoán vì sao Qwen3 mất chất lượng.
- **2026-10-16 18:40:** chẩn đoán trên model nhỏ xong (`reports/p2_diagnosis.md` §8–12):
  - không do chọn token, không do sparsity;
  - sink giả đầu chunk có thật nhưng HKVD r ≥ 0.16 tự sửa;
  - mask dưới-phải là ~37% KL của Qwen3-0.6B ở r = 0.16;
  - phần còn lại phù hợp giả thuyết "Qwen3 nhạy với sai lệch K".
- **2026-10-16 19:54:** 30B mask exact r = 0.3 / 0.5 (§13): exact − dưới-phải ≈ +0.02 F1.
- **2026-10-16 20:15 (quyết định người dùng):** chốt cái giá ở `reports/p2_cost.md`.
- **2026-10-16 21:10 (quyết định người dùng):** khảo sát phương pháp mới và các dòng model (`reports/model_survey.md`).
- **2026-10-17 01:55:** engine thử nghiệm `archive/lmcache_proto/blend/engine.py` + giám khảo LLM; §14 p2_diagnosis.
- **2026-10-17 (quyết định người dùng):** fine-tune kiểu Attuner lưu làm phương án tiềm năng (`reports/model_survey.md` §4).
- **2026-10-17 03:30:** vòng 3–5 xong (`p2_diagnosis.md` §15): ProphetKV r = 0.5 gần như không mất nhưng hết lợi tốc
  độ; APE không tác dụng.
- **2026-10-17 21:51:** Gemma 4 26B-A4B full thua Qwen3 ⇒ bỏ (`model_survey.md` §2).
- **2026-10-18:** giai đoạn 2a (vá + đo mốc). Kết quả `archive/lmcache_proto/reports/p2a.md`.
- **2026-10-19 (2d, kho CPU 16 GB + đĩa 200 GiB, máy Brazil):** trúng 84–99% chunk (`p2a.md` §10).
- **2026-10-19:** 2e dừng; viết engine riêng `src/cbe/`.
- **2026-10-22:** 2b "đứng trên vai vLLM"; cbe bằng hoặc hơn nguyên mẫu (`reports/cbe_mapping.md` §1).
- **2026-10-22/23 (đêm, máy 94602):** job cal xong: cbe chạy trong vLLM thật; C2 chất lượng = nguyên mẫu.
- **2026-10-23 04:23:** phát hiện lỗi đo ở `serve2a` (TTFT của hệ có làm nóng bị ghi bằng thời điểm token cuối) ⇒ mọi
  số Fig. 14 cũ bị loại; đã sửa.
- **2026-10-23 05:16:** đo SLO cũ (2 s / 200 ms) trên MuSiQue top-12: cả cbe lẫn full trượt ngay ở 0.25 req/s.
- **2026-10-23:** chốt SLO mới (`reports/slo_sources.md`).
- **2026-10-23:** lượng tử hóa KV, 6 kiểu, chạy full recompute trên máy 94602 (`scripts/jobs/run_kvq.sh`, `results/quality_kvq`).
- **2026-10-23:** chốt ngưỡng chất lượng; CacheBlend trượt mọi r; chỉ TurboQuant 4-bit và K8V4 đạt
  (`reports/quality_accept.md`, `results/judge/accept_table_2026-10-23.txt`).
- **2026-10-23:** báo cáo `report.html` + 7 hình (`bench/analysis/make_figures.py`). Máy chuẩn đổi sang 151023. Chốt 3 vòng.
- **2026-10-23 chiều:** đợt A vòng 1 xong (`reports/quality_accept.md` §3b): đạt W4A8 FP8, TurboQuant K3V4, 3-bit; trượt top-k 6/7; W4A8 INT8 lỗi chạy.
- **2026-10-23 tối:** đợt B (tổ hợp) + chẩn đoán INT8 = lỗi kernel Marlin + smoke serve2a SLO (`reports/quality_accept.md` §3b–3c). Vòng 1 xong: 7 ứng viên.
- **2026-10-23 22:20–23:40:** đo lại nhiễu của full cùng máy (5 lần, batch 1/4/8 + xáo). Máy bid 151023 bị chiếm GPU 3
  lần ⇒ chuyển on-demand Czechia 109442 (người dùng). m_full = 2.53 % ⇒ ngưỡng 3.53 %: còn 4 ứng viên; K3V4 / 3-bit chờ
  đo lại cùng máy (`reports/quality_accept.md` §3d). Kiểm phụ: full không tất định giữa hai lần chạy cùng máy, batch 1
  (34/350 đầu ra khác, lật 3/3).
- **2026-10-24 00:30:** đo lại TurboQuant K3V4 / 3-bit cùng máy với full (r1c, Czechia 108582): cận trên 8.1 % ⇒ loại.
  Máy 108582 và 109442 cùng hệ quy chiếu (full khác máy nằm trong dải nhiễu cùng máy). Vòng 1 xong: 4 ứng viên.
- **2026-10-24 01:30:** chấm lại mù 1 590 câu trả lời quyết định mất/được (3 hội đồng, đa số): đổi 5 câu ⇒ m_full 2.13 %,
  ngưỡng 3.13 %; W4A8 FP8 riêng trượt sát (3.20 %). Còn 3 ứng viên (`reports/quality_accept.md` §3e).

## Phụ lục: mục "Trạng thái" của CLAUDE.md, nguyên văn tới 2026-10-23

- **2026-10-15 (P0):** chốt hướng/cấu hình/plan, cơ chế resume; G0 nhánh (a) (`reports/g0.md`); `src/ref/` 18 test; dataset 4 bộ + top-6; workload extended (`bench/serving/workload.py`).
- **2026-10-15 (rà soát căn cứ):** workload theo §7.1 (bỏ Zipf), sweep theo Fig. 15–16, `file:line` cho mọi sự thật.
- **2026-10-16 (giai đoạn 1, đêm):** 2 máy (dev 56083610, pcie 56133769). Kết quả chính (chi tiết `archive/lmcache_proto/reports/phase1_summary.md`):
  - Chất lượng: Qwen3-30B-A3B và Qwen3-4B dense mất 0.05–0.08 ở r=0.16; **Mistral-7B (model của paper) giữ ≤ 0.02**
    cùng harness ⇒ vấn đề đặc thù Qwen3, không phải lỗi đường blend. Cơ chế **chưa rõ**: hồ sơ độ lệch KV
    của Mistral cũng không thưa (`reports/p2_diagnosis.md` §7).
  - B12: LMCache upload bảng RoPE 64 MiB mỗi layer; sửa ⇒ TTFT blend 1.10 → 0.32 s (full 0.52 s, host dev).
  - A12: engine chết dưới tải (assert `token_database.py:538`), vá `archive/lmcache_proto/blend/patch.py` mục 10.
  - Bẫy: `remote.py pull` từ máy này có thể ghi đè file mới hơn của máy kia ⇒ đã thêm `--update`.
  - Fig. 14 tối thiểu (host pcie): capacity full ≥ 0.90 > blend sửa B12 0.80 (kho 24 GB: 0.88) > prefix 0.70 > blend gốc 0.55 req/s.
    A14: lookup LMCache khớp prefix ⇒ tỉ lệ trúng chỉ 3.8–8.4%. P3: `archive/lmcache_proto/reports/bottlenecks.md`.
- **2026-10-16 (quyết định người dùng):** giai đoạn 2 bắt đầu bằng **chẩn đoán** vì sao Qwen3 mất chất lượng (chưa thuê GPU
  cho tới khi người dùng cho phép). Không cải thiện được thì báo cáo mức tụt so với chuẩn (full recompute) như cái giá
  của CacheBlend trên Qwen3. Người dùng: Qwen có thể kém Mistral về tiếng Anh/tốc độ nhưng suy luận tốt hơn.
- **2026-10-16 18:40:** chẩn đoán model nhỏ xong (laptop, `reports/p2_diagnosis.md` §8–12): không do chọn token,
  không do sparsity; sink giả đầu chunk có thật nhưng HKVD r ≥ 0.16 tự sửa; mask dưới-phải (A4) là ~37% KL của
  Qwen3-0.6B ở r = 0.16; phần còn lại phù hợp "Qwen3 nhạy với sai lệch K".
- **2026-10-16 19:54:** 30B mask exact r = 0.3/0.5 (vast 56240910, $0.45, §13): exact − dưới-phải ≈ +0.02 F1 (CI chạm 0);
  exact r = 0.5: MuSiQue −0.039, 2Wiki −0.006 ⇒ giúp ít, MuSiQue chưa đạt G2 ở r ≤ 0.5. Đã hủy máy, credit $4.02.
- **2026-10-16 20:15 (quyết định người dùng):** chốt cái giá ở `reports/p2_cost.md` (r = 0.16: 1.6× nhanh, −0.04…−0.07;
  r = 0.8 giữ chất lượng nhưng chậm hơn full). **Dừng ở đây; chưa vào giai đoạn 2 (tối ưu hiệu năng) cho tới khi người
  dùng cho phép.** Không có máy vast, credit $4.02.
- **2026-10-16 21:10 (quyết định người dùng):** khảo sát phương pháp mới (`reports/p2_cost.md`, ProphetKV/EPIC/APE…) và dòng
  model (`reports/model_survey.md`: Gemma 4 26B-A4B là ứng viên để sau, các dòng khác bị loại kèm lý do). Thử **phương
  pháp khác trên Qwen3 trước**; hướng đổi model tạm lưu.
- **2026-10-17 01:55:** engine riêng `archive/lmcache_proto/blend/engine.py` (HKVD/grad/EPIC/ProphetKV/APE) + giám khảo LLM (subagent, `results/judge/`);
  kết quả §14 p2_diagnosis (2Wiki blend 0.16 ≈ không mất câu đúng; MuSiQue mất ~7%; không phương pháp nào hơn HKVD exact).
  Máy 56264537 chạy vòng 4–5 rồi tự hủy. Bàn giao: `archive/lmcache_proto/reports/handoff.md` (HANDOFF #2). Credit $7.61.
- **2026-10-17 (quyết định người dùng):** fine-tune kiểu Attuner (arXiv 2609.36722, LoRA q_proj cho token ngoài cache, Qwen3-8B
  MuSiQue mất 5.2 → 2.1 F1) **lưu làm phương án tiềm năng**, chưa làm. Bằng chứng + ước tính ~7–27 h L4 (~$3–11; bản 1 024
  mẫu ~$2–3) và rủi ro (backward qua INT4 MoE): `reports/model_survey.md` §4. Bước đầu nếu làm: thử khả thi ~1 h.
- **2026-10-17 03:30:** vòng 3–5 xong (`p2_diagnosis.md` §15, `results/judge/sig_table_2026-10-17.txt`): ProphetKV r = 0.5
  gần như không mất (−0.015/−0.001 F1, mất ròng +2.7%/+0.5% câu, 79%/82% trùng full) nhưng ở r = 0.5 blend gần hết lợi
  tốc độ; APE không tác dụng (vòng 5 dừng vì OOM `archive/lmcache_proto/blend/engine.py:409`, thiếu 2Wiki). Máy 56264537 đã hủy, không còn máy,
  không tiến trình nền; credit $7.16. Báo cáo tổng kết: `archive/lmcache_proto/reports/phase1_report.html` (sinh bằng `archive/lmcache_proto/reports/build_phase1_report.py`; trang riêng tư https://claude.ai/artifact/PLaiRFEBxRTtm4qtkUsraR). Chờ người dùng chọn hướng.
- **2026-10-17 21:51:** phép thử tối thiểu Gemma 4 26B-A4B (full recompute, vast 56405647, ~$0.20, `model_survey.md` §2):
  F1 0.312/0.318 vs Qwen3 0.345/0.381 (2Wiki CI không chứa 0), TTFT ×1.27–1.34 (TRITON_ATTN) ⇒ **bỏ Gemma** theo quy tắc.
  Đã hủy máy, credit $6.94. Từ nay: tự hủy máy ngay khi job xong (`finish_and_destroy.sh`), không hỏi lại.
- **2026-10-18:** giai đoạn 2 tách **2a** (vá + đo mốc, PLAN.md §2a) / **2b** (CUDA). 2a làm qua đêm (người dùng giao toàn
  quyền, `archive/lmcache_proto/reports/handoff_2a.md`): `archive/lmcache_proto/blend/fix2a.py` vá A14, A5, A16–A20, A10b, A22, B12, B6, B1/B2, B13s + đường lưu
  không sync (`st`); 76 test CPU; mọi invariant qua. Kết quả `archive/lmcache_proto/reports/p2a.md`: chất lượng = GĐ1, MultiNews hợp lệ;
  TTFT một request 0.245 s vs full 0.545 s (2.2×); Fig. 15c blend thắng mọi batch; **Fig. 14 (kho 24 GB) blend vẫn
  chậm hơn full** (MuSiQue p50 0.70 vs 0.52 s, trúng 24% chunk) ⇒ đầu vào 2b: `archive/lmcache_proto/reports/bottlenecks.md` §5.
  Xong 2026-10-18 13:50: 0 máy, 0 báo thức, 0 tiến trình nền; credit $3.46. Chờ người dùng duyệt 2b.
- **2026-10-19 (2d, kho CPU 16 GB + đĩa 200 GiB như paper §7.1, máy Brazil):** trúng 84–99% chunk. MuSiQue: blend p50 nhanh hơn full
  1.09–1.51× (tăng theo tải), p90 thắng từ 0.9 req/s; 2Wiki (prompt ~1.7K) vẫn chậm hơn full ~10%, F1 −0.03. LMCache đĩa: quét O(N)
  mỗi put + đọc 1 luồng (0.77 vs 5.6 GB/s) ⇒ vá ở `archive/lmcache_proto/blend/fix2a.py`. Đọc đĩa 0.04–0.07 s/request còn nằm trên đường găng
  (chưa chồng với tính). Baseline prefix GĐ1/2a chỉ là APC GPU (lệch PLAN). `archive/lmcache_proto/reports/p2a.md` §10. 0 máy; credit $1.45.
- **2026-10-19:** 2e (đọc đĩa chồng, luồng Python) dừng sau smoke: tranh GIL làm chậm hơn đọc đồng bộ (`p2a.md` §10c). Viết engine
  riêng `src/cbe/` (không LMCache, ~1240 dòng, 12 test + bench đĩa laptop); chưa chạy với vLLM thật. 0 máy; credit $1.20.
- **2026-10-22:** 2b = "đứng trên vai vLLM" (PLAN.md §2b). cbe là engine chính và đã bằng hoặc hơn nguyên mẫu LMCache ở
  mọi điểm (`reports/cbe_mapping.md` §1). Gồm: kho `Arena` nhiều extent (trúng = LMCache ±0.3 điểm %); op vLLM
  `swap_blocks_batch` / `reshape_and_cache_flash` / `rotary_embedding` (K lưu trước RoPE); bỏ qua blend khi nạp < 1500
  token (ước tính: p50 không còn chậm hơn full). Phải đo: chỉ C0–C4 (`scripts/jobs/run_cbe_cal.sh`, ~1.9 h + gỡ lỗi), chờ
  duyệt + credit ($1.20).
- **2026-10-22/23 (đêm, máy 57241050 = máy 94602):** job cal xong: cbe chạy trong vLLM thật; C1 cbe nhanh hơn nguyên mẫu
  ~0.011 s mọi r; C2 chất lượng = nguyên mẫu (trong nhiễu). C4: đĩa máy này (0.79–2.79 GB/s) làm mỗi chunk đọc đĩa +30–50 ms
  ⇒ kho loại trừ (RAM 47 + đĩa 157 = 200 GiB) + đọc 2 luồng × 8 layer. Đang chạy fig14a (full + Fig. 15c) → fig14b (Fig. 14
  cbe 2 bộ + MuSiQue top-12 `extended_top12` src/cbe/full). Guard $0.70 (chi ≤ $5 từ $5.70).

- 2026-10-30 — Luật nhất quán giám khảo (`reports/quality_accept.md` §3g, chốt trước): 1 nhóm mâu thuẫn ("National Cycle Network"), 3 hội đồng 1/1/1 ⇒ 0 → 1. m_full giữ 2.13 %. W4A8 FP8 (3.20 → 2.3 %) và CacheBlend r = 0.8 (3.3 → 2.4 %) chuyển trượt → đạt; 5 ứng viên. `serve2a`: cờ chọn ứng viên + `--harness async`.
- **2026-11-01:** dãy tìm nhị phân trên bộ 5 000 câu: #6 (TQ 3-bit + W4A8 FP8 + top-k 6) tụt 9.11 %, #3 (TQ 3-bit) tụt 3.46 %; nhiễu 3 lần full m_full 0.48 %, lật 2.51 % (`reports/greedy.md`). Bỏ CacheBlend. Người dùng ~13:20: tài liệu viết lại theo bốn vòng 0–3 (tune full; dãy lossy; tune một cấu hình thắng; CUDA riêng), bỏ nội dung 350 câu khỏi tài liệu chính; bản cũ PLAN.md + report.html + hình ở `archive/2026-11-01_r350/`.
- **2026-11-02 15:10:** sắp xếp lại thư mục (người dùng 14:51, khi chưa thuê được L4): `src/{cbe,tqgqa,ref}`, `bench/{serving,quality,analysis,profiling}`, `tests/`, `scripts/jobs/`, `pyproject.toml` (`pip install -e .`); `git mv` giữ lịch sử; 117/117 test qua trước và sau. Bảng đổi tên: `docs/repo.md`.
- **2026-11-02 15:20:** xóa toàn bộ LMCache (người dùng: "đã có cbe rất tốt"): nguyên mẫu, source, system blend/reuse, bước cài trên vast. Số đo cũ vẫn ở `results/`; code cũ ở commit `682f7f0`.
