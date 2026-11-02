# Bàn giao phiên (§00 cập nhật 2026-11-01 ~18:55)

Đọc file này trước, sau đó đọc các file liệt kê ở §1. Trả lời người dùng bằng tiếng Việt.

## 00. TRẠNG THÁI 2026-10-31 ~22:30 (đọc trước) — mọi mục §0a/§0 bên dưới là lịch sử

**Máy (cũ, 2026-10-31; ĐÃ HỦY 2026-11-01 03:16, xem mục ~03:35):** vast instance **58530306** (máy 139089, Hong Kong, on-demand $0.177/h kể cả đĩa) đang **STOPPED** (tự stop sau
job), đĩa còn **model đã tải sẵn** + venv. Start lại: `vastai start instance 58530306` (không phải tải lại model; tải mới
mất ~50 phút kể cả có token HF). Credit **$8.19**. Không có job nào chạy; không có script nền nào trên laptop.

**Đã xong hôm nay (chi tiết + nguồn trong các file được trỏ):**
- SLO mới, workload RAGPulse (chữ tiếng Anh ghép), mẫu phân tầng ≥ 600 s/probe, luật thách đấu + dò tăng dần, luật hòa
  (không ngưỡng), luật dừng, nhiễu là tính chất bài toán: `docs/decisions.md`.
- Tune full xong: cấu hình cuối mnbt 2048, mns 16, APC, **gmu 0.98, long_prefill_token_threshold 1536**; đạt 0.354,
  trượt 0.386 req/s (như khởi điểm), trụ 45 → 58 request ở 0.386. `reports/tune_full.md` (§1–5), `report.html`.
- Nút thắt (`reports/tune_full.md` §6, `bench/profiling/sched_breakdown.py`): ~75 % thời gian decode (băng thông: trọng số + đọc
  KV, +3.2 ms/request/bước), ~20–25 % prefill, KV đầy chỉ trong đợt dồn.

**[2026-11-02 15:20] ĐÃ XÓA LMCACHE (người dùng 15:13).** Không còn system `blend`/`reuse`, không cài lmcache trên vast, không còn `archive/lmcache_proto/` (chi tiết + những gì giữ lại: `docs/decisions.md` mục đầu Hướng dự án). Code cũ: `git show 682f7f0:<đường dẫn>`. Lần thuê tới: so `results/env/<id>.json` (phiên bản torch/vLLM) với lần trước, vì bước cài đã đổi.

**[2026-11-02 15:10] THƯ MỤC ĐÃ SẮP XẾP LẠI (người dùng 14:51: chưa thuê được L4 ⇒ dọn ngay).** Không máy, không job. Cấu trúc mới + bảng đổi tên + cách cài: `docs/repo.md` (`bench/{serving,quality,analysis,profiling}`, `src/{cbe,tqgqa,ref}`, `tests/`, `scripts/jobs/run_*.sh`, `pyproject.toml`). **Mỗi venv phải `pip install --no-deps -e .` một lần** (laptop: đã làm cho `.venv`, `.venv-vllm`; vast: bước `project` của `infra/setup_remote.sh`). Lệnh job giờ là `bash scripts/jobs/run_X.sh`. Chưa chạy trên GPU sau khi sắp xếp: lần thuê tới nên chạy smoke (setup + `pytest tests/tqgqa` + một probe serve2a ngắn) trước job chính. Việc tiếp theo không đổi (mục 13:58).

**[2026-11-02 13:58] TRẠNG THÁI (phiên serving-rag-fc). MÁY 58622084 ĐÃ HỦY (13:57, `vastai show instances` rỗng), credit $2.43. Không job nào chạy; lớp nền còn: credit_guard (pid 1350336, vô hại khi không có máy).** Lỗi "câu trả lời hỏng" xong (`reports/round3.md` §8e): lỗi vLLM 0.31 (đường nhanh prefill TURBOQUANT, `turboquant_attn.py:740`; PR #46461 mở), đã vá qua `src/tqgqa/backend.py` (mặc định bật; `TQGQA_GUARD=0` tắt), 0 câu hỏng, không tốn thông lượng. Luật so sánh mới (đạt/trượt có lặp ≥ 3, `docs/decisions.md` 13:45); sắp xếp thư mục để sau đo chính thức (`docs/decisions.md`). **Việc tiếp theo cần người dùng:** giai đoạn ncu trên máy có quyền host (`docs/environment.md`, đề xuất GCP g2-standard-4: tạo tài khoản + xin quota GPU), rồi thứ tự cuối vòng 3. Chuẩn bị không tốn GPU: script dựng VM + script ncu cho `_tq_decode_stage1_gqa` (prompt cũ `docs/prompt_2026-11-02_r3l.md` §4). Watcher: `remote.py status` chậm > 120 s khi nhiều job ⇒ watcher phải đọc marker `jobs/<J>.done` qua ssh (bài học 13:45).

**[2026-11-02 12:15] BÀN GIAO SANG PHIÊN MỚI — prompt đầy đủ: `docs/prompt_2026-11-02_r3l.md`.** Phiên serving-rag-d7 gần đầy context, đã tắt báo thức + Monitor. Máy 58622084 đang chạy job r3l (tách yếu tố lỗi "câu trả lời hỏng": TQ một mình có dính không?). Lớp nền: credit_guard (1350336), pull_only_job r3l (2410180, không hủy). Credit ~$2.74. Phiên mới tự hành, xong thì tự hủy máy.

**[2026-11-02 11:25] TRẠNG THÁI (phiên serving-rag-d7, tự hành trên vast theo người dùng ~10:20).** Cấu hình đang tối ưu: **TQ 4-bit + TQGQA (fp16) + max_num_seqs 32** (W4A8 đã bỏ 09:40, `docs/decisions.md`). Vòng 3 trên vast: quét tham số kernel (mặc định gần tối ưu), A/B W4A8, pmode, kiểm chất lượng khi phục vụ (r3h, r3i: TQ một mình và TQ + TQGQA giữ F1 khi chia khúc / batch / trộn). Đang chạy job r3j (W4A8 + prefill chia khúc gây 508 câu trả lời hỏng ở r3e?). Xong r3j ⇒ ghi kết luận, hủy máy 58622084 (không cần hỏi). Kế tiếp: giai đoạn ncu trên máy có quyền host (đề xuất GCP g2-standard-4, cần quota GPU; `docs/environment.md`), rồi thứ tự cuối vòng 3 (`docs/decisions.md`). Git: mọi bước commit + push (memory commit-each-moment).

**[2026-11-02 08:40] VÒNG 3 (KHÔNG HOST) XONG (phiên serving-rag-d7).** Cấu hình cuối: 1.1 + `TQGQA=fp16` + `max_num_seqs` 32 ⇒ đạt 0.545 (0.595 sát biên) / trượt 0.648 req/s = +54 % so với full (`reports/round3.md` §10, report.html §6 Hình 14). F1 5 000 câu = full (giám khảo chưa chấm, §8). Tối ưu tiếp cần ncu ⇒ điều kiện dừng đạt; 10:00 hỏi người dùng. Job r3e (mốc nhiễu TQ 5 000 câu) chạy từ 08:34 trên 58622084.

**[2026-11-02 05:50] VÒNG 3: KERNEL GOM NHÓM GQA THẮNG (phiên serving-rag-d7).** `src/tqgqa/` cắm qua `register_backend(TURBOQUANT)` (bật bằng `TQGQA=fp16`): e2e 200 câu cỡ nhiễu đổi batch; bước decode 1.1 103 → 52 ms; thông lượng **đạt 0.459 / trượt 0.5 req/s** (1.1 vòng 2: 0.229; full: 0.354). `reports/round3.md` §3–6, report.html §6. Đang chạy job r3d trên 58622084 (A/B cùng job với full ở j 15 + j 12–14; chất lượng 5 000 câu G_PARTS=q; cờ ở điểm gãy mới); lớp nền: credit_guard, pull_only_job r3d (không hủy).

**[2026-11-02 03:40] VÒNG 2 XONG, VÒNG 3 ĐANG CHẠY (phiên serving-rag-d7).** t11 ALL DONE 03:28: cấu hình cuối của 1.1 = cấu hình xuất phát, đạt 0.229 / trượt 0.25 req/s (full 0.354 / 0.386), `reports/tune_c11.md` §5, report.html §5, PLAN.md. Job r3 trên 58622084 (từ 03:30): test 12/12, microbench xong (bản gom nhóm GQA nhanh 3.9× ở B 16; cờ kv_splits không giúp, `reports/round3.md` §3); đang profile. Lớp nền: credit_guard, pull_only_r3 (pid 2050560, không hủy).

**[2026-11-02 01:26] Phiên serving-rag-d7 đã tiếp quản** (Monitor + báo thức 20 phút mới; làm theo `docs/prompt_2026-11-02_r2r3.md`).

**[2026-11-02 ~01:25] BÀN GIAO SANG PHIÊN MỚI — prompt đầy đủ: `docs/prompt_2026-11-02_r2r3.md`** (phiên serving-rag-80 dừng vì gần đầy context, đã tắt báo thức + Monitor; lớp nền còn: credit_guard, pull_only_t11 không hủy).

**[2026-11-02 ~01:00] ĐANG CHẠY vòng 2 = tune cấu hình 1.1 (TQ 4-bit + W4A8 FP8), job t11 trên instance 58622084 (máy 139089), do phiên serving-rag-80 điều khiển; xong thì làm luôn vòng 3 (tự hành qua đêm, điều kiện dừng + luật hỏi: `docs/decisions.md` mục đầu). Sổ: `reports/tune_c11.md`. #7–#10 tạm hoãn (số #7 không dùng được, `reports/greedy.md` §2d).**

**[2026-11-01 ~18:55] BÀN GIAO SANG PHIÊN MỚI — prompt đầy đủ: `docs/prompt_2026-11-01_cb.md`.** Máy 58622084 (139089) đang chạy gx (#1.2), sau đó phiên mới chạy job gcb = cấu hình 7–10 (#6 + CacheBlend r 0.8/0.5/0.16/0, `G_PARTS=c`), dùng lại 2 177 câu g1 cho #9; **xong #10 thì HỦY máy** (người dùng ~18:50). Đã đo + chấm: #1, #1.1, #2–#6 (`reports/greedy.md`). Phiên cũ 73 (pid 1476500) đã tắt báo thức + Monitor. Credit ~$5.8.

**[2026-11-01 ~14:00] ĐANG CHẠY job g24 (#2 TQ K3V4 rồi #4 TQ 3-bit + W4A8 FP8) trên instance 58622084 (máy 139089), do phiên Claude "serving-rag-7e" điều khiển** (canh, hủy máy, chấm, ghi `reports/greedy.md` + `reports/status.md`; mỗi lúc chỉ một phiên điều khiển vast). Tự hủy không cần Claude: finish_and_destroy + fallback_destroy g24, hạn chót ~17:40, hủy cứng ~18:40, credit_guard. **Tài liệu viết lại theo bốn vòng 0–3** (người dùng ~13:20): PLAN.md, report.html (10 hình mới, `bench/analysis/make_figures.py` tự thêm cấu hình mới khi đã đo + chấm đủ), CLAUDE.md, `docs/decisions.md`; bản cũ 350 câu ở `archive/2026-11-01_r350/`. Khi #2, #4 chấm xong: chạy `.venv/bin/python bench/analysis/make_figures.py`, điền dòng #2/#4 vào bảng PLAN.md (Dãy tìm nhị phân) và bảng vòng 1 của report.html (§4), sửa tóm tắt; rồi người dùng chọn cấu hình vòng 2 trong #2/#3/#4.

**[2026-11-01 ~12:45] KHÔNG CÓ MÁY, KHÔNG CÓ JOB.** Đo nhiễu full xong (job gn, instance 58607850 trên máy 139089, đã HỦY 12:27). Credit **$6.93**. m_full (5 000 câu) = **0.48 %**, lật nhiễu 2.51 %; #3 TQ 3-bit xấu nhất 4.13 %, lật 2.1× nhiễu; #6 xấu nhất 10.30 %, lật 4.8× nhiễu (`reports/greedy.md` §2b, `bench/quality/noise_calib.py`). Ngưỡng + bước sau: chờ người dùng.

**[2026-11-01 ~03:35] KHÔNG CÓ MÁY, KHÔNG CÓ JOB.** Máy 58530306 đã **HỦY** (03:16, sau job g3; đĩa + model mất ⇒ lần thuê sau phải tải lại model và đo lại full trên máy mới để so). Credit **$7.41**. **#3 (TQ 3-bit một mình) đã đo:** tụt **3.46 %** [2.30, 4.61] so với full, mất/được 172/93, F1 tụt 0.05 % (giám khảo lượt đầu; `reports/greedy.md`). Chờ người dùng quyết bước sau theo dãy nhị phân (PLAN.md đầu file). Chấm: `bench/quality/judge_batch_build.py` (mới) dựng lô chỉ cho câu trả lời chưa có điểm; luật giới hạn 5 h: memory judge-batch-cost. Lớp tự hủy dự phòng mới: `infra/fallback_destroy.sh`.

**[2026-11-01 ~01:55] KHÔNG CÓ JOB.** Máy 58530306 **STOPPED** (đĩa còn model; start lại: `vastai start instance 58530306`),
credit $7.61. Kết quả: super trừ CacheBlend tụt 9.11 % [7.40, 10.78] so với full (giám khảo lượt đầu; `reports/greedy.md`).
Người dùng **bỏ CacheBlend**, g1 đã hủy (2 157/5 000 câu, không dùng). Bước tiếp (CHƯA LÀM, chờ người dùng bảo chạy): #3 = TQ 3-bit
một mình, theo dãy nhị phân ở đầu PLAN.md; bước sau #3 chưa định. Chấm: lô ~240 mục (memory judge-batch-cost).

**[2026-11-01 ~00:00] ĐANG CHẠY trên 58530306:** `g0` (super trừ CacheBlend, rồi full b1) và `g1` (xếp sau g0: super
đầy đủ trên cbe + TurboQuant, smoke 20 câu trước, smoke hỏng ⇒ exit 3 không thử lại), cả hai `scripts/jobs/run_greedy.sh`, ledger
`results/quality_r15/`. Canh: `infra/finish_and_destroy.sh 58530306 g1 --rc0` (nền; bản chờ g0 đã dừng), credit_guard,
Monitor + cron 20 phút (chỉ sống trong phiên). Sổ kết quả: `reports/greedy.md`. Code mới: `src/cbe/tq.py` (+ `tests/cbe/test_tq.py`,
`src/cbe/model.py` `tq_attn_kwargs`, `src/cbe/connector.py` đăng ký layer trộn BF16/TQ và lưu từ layer TQ); `PUSH_R15` giờ gửi cả
`src/cbe/`. Cách làm = **từ trên xuống** (`docs/decisions.md`). Xong super: báo người dùng mức mất chất lượng (chấm giám khảo
theo `reports/quality_accept.md` §3i).

**[2026-10-31 ~23:30] KẾ HOẠCH ĐỔI: bỏ đo hàng loạt r15 + top-1; thay bằng cách làm tham lam (`docs/decisions.md`, Hướng dự án; PLAN.md đầu file). Thứ tự phương pháp + các điểm chưa chốt: chờ người dùng. Phần dưới (r15) là lịch sử; code `PUSH_R15`, phần B mới vẫn giữ.**

~~Việc tiếp theo~~ (cũ): vòng 1.5 thành **vòng 1 mới**: chấm chất
lượng 5 000 câu cho MỌI phương pháp (không loại gì trước, trừ W4A8 INT8 = rác), rồi người dùng quyết.
1. ~~Sửa `scripts/jobs/run_r15.sh` phần B~~ **XONG 2026-10-31 ~23:00:** thêm `cb_r0` (`--system reuse --rope-gpu`, tag
   `reuse-r0.0-cl0-sA-rg`), `cb_r016`, `cb_r03` (`bench/quality/accept_table.py:25-26`), đặt cuối phần B ⇒ phần B có 8 cấu hình.
2. ~~Push~~ **XONG:** `PUSH_R15=1` trong `infra/remote.py` (`push_filters()`): lean + `data/quality/{musique,wikimqa}_r15.jsonl`
   + `r15_meta.json`, `blend/` lấy từ `archive/lmcache_proto/blend/` (thư mục `blend/` ở gốc KHÔNG còn: đã cất
   2026-10-22), không đẩy `results/`. Kiểm trên bản sao local: không có `results/ logs/ archive/`; import `common metrics
   guard blend.patch blend.engine blend.fix2a` OK (không có vllm/lmcache trên laptop); dựng prompt 5 000 câu: 8 khúc, đúng
   7 dấu phân cách, 2 656–3 208 token. **Lỗi trong lệnh cũ:** `remote.py run` chỉ chuyển AUTOSTOP/AUTOSTOP_MIN/JOB_TRIES
   sang máy, nên `R15_PARTS=AB` đặt trên laptop bị mất ⇒ chỉ chạy phần A. Lệnh đúng:
   `PUSH_R15=1 python3 infra/remote.py --id 58530306 --tries 3 run r15 -- env R15_PARTS=AB bash scripts/jobs/run_r15.sh`.
   Code `blend/` mới hơn code đã đo 350 câu (patch.py sửa 10-18, đo 10-15/16); các mục thêm sau đều bị chặn bằng cờ
   (mục 11 `BLEND_ENGINE`, 12 `BLEND_2A`) hoặc chỉ chạy khi mask toàn False (mục 10) ⇒ *suy luận* là không đổi kết quả.
3. **Chi phí (sửa 2026-10-31 ~23:00, ước tính cũ ~18 h / $3.2 SAI):** tính từ thời gian/câu thật của các lần đo 350 câu
   (`_t` trong ledger `results/quality*`, máy L4 khác nhau) × 5 000 + nạp model trung vị 63 s/lần: phần A 18 lần ≈ 16.8 h,
   phần B 8 lần ≈ 24.4 h, **tổng ≈ 41 h ≈ $7.3** ở $0.177/h (+20 % dự phòng ≈ 49.5 h ≈ $8.8). Credit $8.17 ⇒ sát / có thể
   thiếu. Chờ người dùng quyết rồi mới start máy.
4. Canh: `infra/finish_and_destroy.sh 58530306 r15 --rc0`, `infra/credit_guard.py` (tự thoát khi không còn máy ⇒
   chạy lại khi có máy), Monitor + báo thức 20 phút (CronCreate, chỉ sống trong phiên). Mỗi kết quả ghi ngay vào
   `reports/` + `report.html`.
5. Sau đó: chấm bằng giám khảo theo `reports/quality_accept.md` §3i (chấm, chấm lại mù 3 hội đồng, luật nhất quán),
   `bench/quality/r15_table.py`; người dùng quyết ứng viên → tune ứng viên (`bench/serving/tune.py`, cùng quy trình) → đo chính thức
   full + ứng viên cùng job (async, mẫu lớn, hai mức TTFT gộp một lần tìm).

**Bài học hôm nay (đừng lặp lại):**
- Câu của người dùng có dấu hỏi / có thể là câu hỏi ⇒ chỉ trả lời, KHÔNG hành động (đã tự chạy refine, tự dừng job).
- Dừng script nền phải giết cả nhóm tiến trình (chain_next sót đã chạy job song song làm hỏng 3 phép đo và hủy máy).
- Tìm máy vast: thêm `verified=any` (máy rẻ HK/MY là unverified). Sửa code giữa chừng không ảnh hưởng `tune.py` đang chạy.
- Dòng log "sanity" in TRƯỚC probe của chính cấu hình đó; dựng bảng từ ledger, không ghép dòng log bằng mắt.
- Kiểm phân phối mẫu / tốc độ chữ TRƯỚC khi thuê (đã bỏ 2 lượt tune vì không làm).

## 0a. Vòng 1.5: SẴN SÀNG, CHƯA CHẠY (2026-10-30 ~19:45), 0 máy, credit $10.28

- Lần thuê đầu: máy Malaysia 136725 offline khi còn setup, rồi online lại; người dùng bảo tạm dừng, sau đó hủy hết để
  thảo luận tiếp. Chưa đo câu nào.
- Sẵn sàng: `scripts/jobs/run_r15.sh` (R15_PARTS=A / AB), `data/quality/{musique,wikimqa}_r15.jsonl`, `bench/quality/r15_table.py`,
  quy trình `reports/quality_accept.md` §3i.
- **Luật chọn vòng 2 đổi (người dùng 2026-10-30, trước khi đo): chỉ top-1** theo thiệt hại xấu nhất, không ngưỡng
  loại; full tune y hệt top-1; tune tối đa mọi cờ (`docs/decisions.md`, PLAN.md đầu file). `bench/quality/r15_table.py`
  `select` đã sửa, test 3/3 qua. Chưa chốt: làm gì nếu top-1 đã tune không nhanh hơn full. Người dùng dặn: **chưa
  thuê GPU**.
- **2026-10-31: đã chạy thí nghiệm tối thiểu (bước A rút gọn), 0 máy, credit $9.819.** Báo cáo tạm
  `reports/diag_a.md`: full 2048 token/bước < 0.125 req/s (trượt hạn decode); 512: [0.5, 0.75) req/s TTFT 2 s,
  [1.5, 2.0) TTFT 10 s; sau khi sửa token budget nút nghẽn là prefill, KV ≤ 40 % mọi nơi. Chờ người dùng đọc và chốt
  kế hoạch tune.
- **Đề xuất chưa duyệt (2026-10-30, người dùng: "tạm nhớ"):** chẩn đoán full theo SLO mới trước (bước A, ~3.5–4.5 h ≈
  $1.3–1.7), rồi mới quyết workload, độ sâu tune và phạm vi vòng 1.5. Chi tiết trong memory *pending-plan-full-diagnosis*.
  Chưa ghi vào PLAN.md / decisions.md.
- Máy rẻ $0.10/h (Malaysia/HK, chủ host 549582, unverified) chặn cổng SSH trực tiếp; `rent.ssh_cmd` tự dùng proxy.
  Lưu ý: `vastai destroy` cần `-y`; máy dừng vẫn tính phí đĩa (~$0.08/h với đĩa 60 GB ở các máy này).

## 0. Trạng thái (2026-10-24 00:35): không có máy nào đang thuê

- **Vòng 1 xong.** Ngưỡng 3.13 % = 1 % + m_full 2.13 % sau chấm lại mù (`reports/quality_accept.md` §3e).
  **Cập nhật 2026-10-30, luật nhất quán giám khảo (§3g):** đổi 1 câu trả lời ("National Cycle Network" 0 → 1), m_full
  giữ nguyên. Còn **5 ứng viên**: TurboQuant 4-bit (0.8 %), TurboQuant K8V4 (1.6 %), W4A8 FP8 + TurboQuant 4-bit
  (2.1 %), **W4A8 FP8 (2.3 %, trước trượt 3.20 %)**, **CacheBlend r = 0.8 (2.4 %, trước trượt 3.3 %)**. Hai ứng viên
  mới chưa được người dùng xác nhận đưa vào vòng 2 (chi phí). TQ K3V4 / 3-bit vẫn loại (cùng máy 7.0 / 8.1 %).
- Số thô: `results/judge/accept_table_2026-10-24_rejudge.txt`, `results/judge/xref_check_2026-10-24_rejudge.txt`;
  điểm chấm lại: `results/judge/out/zzz_rejudge_majority.jsonl` (đọc sau cùng, đè điểm cũ của 1 590 câu trả lời).
- **Credit $0.38** (kiểm 2026-10-30, 0 máy). Người dùng chưa nạp được tiền. Không có tiến trình vast nền nào (credit_guard đã dừng).
- **Bỏ hẳn** lọc bằng đường cong decode / quan hệ trội (người dùng 2026-10-24, `docs/decisions.md`). Vòng 2 vào thẳng
  với các ứng viên đạt + mốc full BF16. `bench/profiling/decode_curve.py` giữ lại nhưng không dùng (chưa chạy trên GPU).
- Cờ vòng 2 đã duyệt 2026-10-24 (cố định / tune, `docs/decisions.md`); `serve2a` có `--apc` (mặc định on) và `--engine`.
  Đã rà toàn bộ 247 trường `EngineArgs` (bổ sung cố định / tune / loại, `docs/decisions.md`).
  **2026-10-30:** `serve2a` có cờ chọn ứng viên (`--kv-dtype`, `--marlin-input`) và `--harness async` (AsyncLLM, engine
  core tiến trình riêng). Test engine giả 5/5 + SLO 6/6 qua; **chưa chạy GPU**. Bước đầu vòng 2: smoke từng ứng viên +
  A/B step vs async trên full (cùng máy). Vòng 2 cần thêm credit.
  Mâu thuẫn giám khảo "National Cycle Network" (hoa/thường khác điểm, chấm lại mù không gỡ; là 1 câu mất của TQ4,
  TQ K8V4, W4A8 FP8): chờ người dùng quyết, xem `reports/quality_accept.md` §3d.
- **Chỉ một phiên Claude được điều khiển máy** (2026-10-23 có hai phiên chạy song song, tranh nhau thuê/hủy máy).

## 1. Đọc để lấy lại bối cảnh (theo thứ tự)

1. `CLAUDE.md`: quy tắc bắt buộc + bảng chỉ đường. Chỉ ghi quy tắc, không ghi kết quả.
2. Memory `MEMORY.md`: nạp tự động. Đặc biệt các mục: *quality-acceptance-rule*, *throughput-slo-goal*,
   *standard-machine*, *vast-bandwidth-cost*, *claude-md-rules-only*, *eval-correctness-flips*, *auto-destroy-when-done*,
   *rented-gpu-alarm*, *provenance-private*.
3. `docs/decisions.md`: mọi quyết định của người dùng, kể cả các quyết định đã hết hiệu lực.
4. `PLAN.md`, đầu file: kế hoạch ba vòng và quy trình tune của vòng 2.
5. `reports/quality_accept.md`: quy tắc chất lượng (§1, §1b), kết quả §3, §3b (đợt A + chẩn đoán INT8), §3c (đợt B).
6. `reports/slo_sources.md`: SLO và nguồn.
7. `docs/environment.md`, `docs/repo.md`, `docs/history.md`, `reports/status.md` (đọc các dòng cuối).
8. `report.html`: báo cáo kiểu paper cho người ngoài cuộc. Hình sinh bằng `bench/analysis/make_figures.py`, không tự vẽ bằng HTML.

## 2. Trạng thái dự án tóm tắt

- **Mục tiêu:** thông lượng tối đa dưới SLO cho RAG trên Qwen3-30B-A3B W4A16, 1 GPU L4, vLLM 0.31.
- **SLO:** TTFT p99 2 s và 10 s (hai lượt tìm riêng); hạn decode 150 ms/token tính có tích lũy kiểu Etalon; p99 request
  có ≥ 90 % token đạt hạn.
- **Ba vòng:** (1) lọc chất lượng; (2) tune lossless tới hội tụ, chọn 1 ứng viên; (3) custom CUDA cho ứng viên thắng.
- **Phạm vi:** chỉ kỹ thuật thay đổi cách engine tính hoặc lưu trữ cho cùng một prompt. Nén hoặc tỉa prompt là ngoài
  phạm vi (tầng ứng dụng).
- **Vòng 1 đã xong:**
  - CacheBlend trượt mọi r.
  - Ngưỡng hiện hành 3.13 % (§0). Đạt: TurboQuant 4-bit, K8V4; W4A8 FP8 + TQ 4-bit.
  - Trượt: W4A8 FP8 (sát), KV FP8, các kiểu per-token-head, TQ K3V4/3-bit (đo lại cùng máy), top-k 6/7, W4A8 + TQ K8V4/K3V4/3-bit.
  - W4A8 **INT8**: lỗi kernel Marlin. Kết luận có căn cứ: giả lập INT8 với kernel BF16 trên 30B thì đầu ra mạch lạc.
- **Đã xong 23:40:** đo lại nhiễu cùng máy, m_full = 2.53 %, sau chấm lại mù còn 2.13 % (§0; sửa 2026-10-30). Đường cong decode tạm bỏ. Mục đích của cả hai: giảm
  số ứng viên, vì vòng 2 tốn ~5.5 giờ GPU mỗi cấu hình nếu tune đầy đủ.
- **Quy tắc nhiễu đã chốt trước khi đo** (§1b): m_full = trung bình cận trên 95 % qua các cặp full **cùng máy**. Người
  dùng bác việc tính cặp khác máy. Người dùng **kỳ vọng m_full < 3.2 %** để loại thêm ứng viên. Báo trung thực dù kết
  quả thế nào.
  - Lưu ý: TQ K3V4 / TQ 3-bit được so với full ở **khác máy** (Texas với Czechia). Nếu ngưỡng chặt lại, phải đo lại hai
    cấu hình này cùng máy với full trước khi loại.
- **Phát hiện cho vòng 2** (smoke `serve2a`): cấu hình mặc định prefill cả prompt ~3K token trong một bước, làm decode
  khựng ~0.38 s và vi phạm hạn 150 ms ngay ở tải thấp. Cờ đầu tiên phải chỉnh: `max_num_batched_tokens`.
- **Việc còn mở:**
  - Danh sách cờ lossless kèm `file:line` vLLM 0.31 và miền giá trị, đưa người dùng duyệt.
  - Vòng 2 (cần thêm credit).
  - Đánh giá lại ứng viên thắng trên bộ lớn ~2–3K câu nếu cần khẳng định chặt hơn (đã bàn với người dùng).

## 3. Cách làm việc người dùng muốn (rút từ phiên này)

- **Căn cứ cho mọi thứ:** paper/URL, `file:line`, hoặc file trong `results/`. Giả thuyết ghi rõ là giả thuyết. Báo lỗi
  của chính mình thẳng thắn, kèm chi phí đã tốn.
- **Người dùng chất vấn kỹ lập luận thống kê.** Giải thích bằng ví dụ cụ thể, có số. Không đổi ngưỡng sau khi đã thấy
  kết quả. Quy tắc nào cũng chốt trước khi đo.
- **Thận trọng khi loại ứng viên:** không được loại nhầm ứng viên mạnh. Quan hệ trội phải vượt sai số đo.
- **Chi phí:**
  - Vòng 1 (chất lượng) chọn máy rẻ nhất tính **cả GPU lẫn băng thông** (`rent.py up cheap`, lọc `inet_down_cost`).
  - Thông lượng thì đo trên máy chuẩn 151023, dự phòng 94602, và không trộn số giữa các máy.
  - Gộp nhiều thí nghiệm vào một lần thuê.
  - Báo người dùng trước khi thuê; tự hủy máy khi xong.
- **Chấm chất lượng:** giám khảo AI (subagent, rubric v2) là chính, F1 giữ kèm.
- **Báo cáo:** `report.html` viết kiểu paper; phần chưa có số ghi "sắp có"; hình bằng Python (matplotlib, `.venv`).
- **CLAUDE.md:** chỉ quy tắc và chỉ đường. Kết quả và trạng thái ghi vào `docs/` hoặc `reports/`.

## 4. Bẫy đã gặp

- `pkill -f "<chuỗi>"` tự giết chính shell nếu chuỗi đó có trong lệnh. Dùng `ps -eo pid,args | grep "[x]..."` rồi `kill`.
- `setsid nohup ... &` in "[1]+ Done" ngay (tiến trình cha thoát); kiểm bằng `ps` xem tiến trình con còn chạy không.
- Máy Texas 154371 tính băng thông $0.02/GB (~$0.42 mỗi lần thuê). Máy Czechia 100181 khởi động lại container liên tục.
- File đánh dấu bước xong `jobs/*.ok` không được push sang máy mới; Ledger vẫn bỏ qua phần đã xong (chỉ tốn công nạp model).
- Tag có `/` làm hỏng đường dẫn log GPU (đã sửa thành `__`). HF `device_map` cần `accelerate`, mà venv trên vast không có.
- Các checkpoint Qwen3 nhỏ của RedHatAI không phải `uint4b8`, nên Marlin W4A8 không nhận.
- `serve2a --slo` 3 giá trị: mỗi tiêu chí cho phép int((1−q)·n) request vi phạm. Probe nhỏ (60 request) thì 0 vi phạm được phép.
