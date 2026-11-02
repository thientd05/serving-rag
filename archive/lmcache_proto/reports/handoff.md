# HANDOFF #2: serving-rag, giữa giai đoạn 2 — thử phương pháp (viết 2026-10-17 01:55 giờ VN, UTC+7)

Bạn là Claude Code tiếp quản. Trả lời người dùng bằng **tiếng Việt**, nói dễ hiểu, giải thích thuật ngữ (người dùng
từng phàn nàn về thuật ngữ khó hiểu: CI, sink, HKVD, PSR…). Đọc file này, rồi `CLAUDE.md`, `reports/p2_diagnosis.md`
§8–14, `reports/p2_cost.md`, `reports/model_survey.md`, `reports/status.md` (dòng cuối mới nhất), `results/judge/RUBRIC.md`.
Phần "HANDOFF #1" phía dưới là lịch sử (15:20 hôm trước), §4–§7 của nó vẫn đúng (quy tắc, bản đồ code, bẫy).

## 0. Trạng thái lúc bàn giao (đã kiểm 01:50)

- **Máy vast 56264537 đang chạy** (L4 Utah, on-demand $0.41/h, PCIe 25.8 GB/s). Credit **$7.61**.
  - Job `p2methods4` (`bench/run_p2methods4.sh`: một process, engine specs `hkvd:r=0.3` (xong), `prophet:r=0.5`
    (đang chạy), `hkvd:r=0.5`), dự kiến xong ~02:05.
  - Sau đó **launcher r5** (laptop, PID 314092, `scratchpad/launch_r5.sh`, log `logs/launch_r5.log`) tự chạy
    `p2methods5` (`bench/run_p2methods5.sh`: dò APE T/S trên 50 câu musique đầu với `--chunk-ctx prefix` + HKVD 0.16,
    `bench/ape_select.py` chọn cấu hình, rồi chạy cấu hình tốt nhất + APE r=0 trên 350 câu), dự kiến xong ~03:20.
  - **`infra/finish_and_destroy.sh 56264537 p2methods5`** (PID 314981, log `logs/finish.log`) chờ p2methods5 xong →
    pull → kiểm đủ file → **hủy máy**. Người dùng đã duyệt: "hết vòng 3,4,5 thì hủy thuê máy và chấm nốt".
  - `infra/credit_guard.py` (PID 232087) pull 10 phút/lần, hủy máy nếu credit ≤ $0.75.
- **Chết theo session cũ, phải đặt lại ngay:** báo thức 20 phút (CronCreate, phút 13,33,53) và Monitor
  (`WATCH_ID=56264537 bash infra/watch_events.sh p2methods4 120` / `p2methods5`, cộng `tail -F logs/launch_r5.log logs/finish.log`).
- Test: `.venv/bin/python -m pytest -q ref/ blend/` → 58 passed (CPU; dùng `CUDA_VISIBLE_DEVICES=""`).

## 1. Quyết định/quy tắc của người dùng trong session này (bắt buộc)

- "Không thuật toán mới" = không bịa ngoài các paper đã công bố; **được** nâng cấp bằng paper khác (đã ghi CLAUDE.md).
- **Chưa vào giai đoạn 2 (tối ưu hiệu năng)** cho tới khi người dùng cho phép.
- **Không thuê GPU mới** khi chưa được phép (lô hiện tại đã duyệt; xong vòng 5 thì hủy, không xếp thêm việc).
- Đánh giá chất lượng: **báo cả F1 lẫn giám khảo LLM** cạnh nhau; **không xóa/thay thế** file kết quả hay file chấm
  nào, kể cả file đầu vào sinh lại được (người dùng trình bày trước hội đồng). Memory: `eval-correctness-flips`.
- Báo thức 20 phút mỗi khi có máy thuê chạy (memory `rented-gpu-alarm`).
- Hướng đổi model: tạm lưu, Gemma 4 26B-A4B là ứng viên để sau (`reports/model_survey.md`), thử phương pháp trên Qwen trước.

## 2. Đã làm trong session (2026-10-16 15:20 → 2026-10-17 01:55)

- Chẩn đoán model nhỏ (laptop) xong: `p2_diagnosis.md` §8–12. Mask exact trên 30B: §13. Cái giá v1: `reports/p2_cost.md`.
- Khảo sát paper (ProphetKV 2602.02579, EPIC 2410.15332, APE 2502.05431, PSR trong 2603.20218, đánh giá 2609.31415,
  FusionRAG, Attuner…) và dòng model: `reports/model_survey.md`.
- **Engine riêng** `blend/engine.py` (+ `blend/patch.py` mục 11, `bench/quality.py --engine "<spec>[;<spec>...]"`):
  LMCache chỉ nạp KV cũ vào bộ nhớ paged, engine tính lại token được chọn trên layer vLLM. Specs: `hkvd`, `grad`,
  `epic`, `prophet`, `full`; khóa `mask=exact|br`, APE `T=,S=` hoặc `gen=1` (engine tự sinh câu trả lời greedy).
  Kiểm đúng: 58 test CPU so với `ref/`; smoke L4: `full` trùng full_sep 5/5; `full:gen=1` trùng vLLM 5/5.
  Engine chạy eager nên **chậm** (TTFT 0.5–1.5 s) — chỉ dùng đo chất lượng, không so tốc độ.
- **Giám khảo LLM**: 2787 cặp (câu hỏi, câu trả lời) khử trùng, giấu tên hệ, 8 subagent chấm (`results/judge/out/batch*.jsonl`)
  + 3 trọng tài cho 1110 ca ranh giới theo rubric v2 (`zz_adj*.jsonl`, đổi 4.2%). Phân tích:
  `python3 bench/analyze.py flips quality judge <tags...>` (cũng `cover`, `f1`); `methods` (F1 ghép cặp, loại dòng
  trúng cache một phần); `judge_todo quality` (tạo lô cặp chưa chấm).
- Kết quả vòng 1–4 (F1 + giám khảo): `p2_diagnosis.md` §14 (bảng). Tóm tắt: 2Wiki blend r=0.16 ≈ không mất câu đúng
  (ròng +2/200), MuSiQue mất ~10/150 (7%) ở mọi phương pháp chọn token r=0.16; không phương pháp nào hơn HKVD exact ở
  cùng r (ProphetKV 0.3 vs HKVD 0.3 ghép cặp F1: +0.029 / −0.017, CI chứa 0); khử sink (prefix) không giúp HKVD;
  Qwen3 + blend ≥ Mistral-7B full.

## 3. Việc còn lại (theo thứ tự)

1. Đặt lại báo thức 20 phút + Monitor (mục 0). Mỗi lần báo thức: `python3 infra/rent.py status`, tail
   `logs/credit_guard.log logs/finish.log logs/launch_r5.log`, `python3 bench/analyze.py methods | grep -- -E`, ghi 1 dòng
   `reports/status.md`.
2. Khi p2methods4 xong: ghi kết quả HKVD 0.5 / ProphetKV 0.5 (ghép cặp với nhau và với full).
3. Khi p2methods5 xong và **máy đã hủy** (`logs/finish.log` có "destroying"; kiểm `rent.py status` không còn máy):
   xóa báo thức (CronDelete), dừng Monitor. Nếu `finish.log` báo "MISSING ... NOT destroying": pull lại, kiểm, rồi hủy
   bằng `vastai destroy instance 56264537 -y`. Kiểm `logs/p2methods5_select.log` (cấu hình APE được chọn).
4. **Chấm nốt**: `python3 bench/analyze.py judge_todo quality` → `results/judge/batches/new_<n>.jsonl`; chia thành lô
   ≤ 350 dòng; chạy subagent song song (prompt mẫu: đọc `results/judge/RUBRIC.md` gồm Clarifications v2, chấm từng dòng,
   ghi `results/judge/out/new_<n>_<b>.jsonl` dạng {"k","v","note"}, kiểm số dòng/khóa bằng Bash). Không cần vòng trọng tài
   riêng nếu dùng rubric v2 ngay từ đầu; nếu có nhiều ca ranh giới thì làm thêm như lần trước (file `zz_*` ghi đè khi phân tích).
5. Phân tích cuối: `flips quality judge` cho mọi tag mới (vòng 3–5: `-cprefix-rg-E...`, `-T..S..`, `hkvd0.3/0.5`,
   `prophet0.5`), `methods` cho F1. Lưu ý phần dò APE: 50 câu musique đầu là tập chỉnh ⇒ báo riêng kết quả trên 100 câu
   musique còn lại + 200 câu 2Wiki (held-out).
6. Viết `p2_diagnosis.md` §15 (vòng 3–5), cập nhật `reports/p2_cost.md` thêm số giám khảo cạnh F1 (giữ nguyên số F1 cũ),
   cập nhật CLAUDE.md (dòng trạng thái kèm ngày, < 200 dòng), `reports/status.md`.
7. Báo người dùng bằng bảng ngắn dễ hiểu: mỗi cách mất bao nhiêu câu đúng (giám khảo) và F1, so full; trả lời 4 câu hỏi:
   (1) có cách nào ≤ 0.02 / không mất câu đúng ở r mà blend còn nhanh hơn full? (2) điểm đánh đổi tốt nhất?
   (3) phần mất còn lại do đâu (tính chất Qwen3)? (4) người dùng chọn: chốt cái giá + sang giai đoạn 2 / thử Gemma 4
   full 1 giờ / dừng. **Không tự làm bước tiếp theo**.

## 4. Bẫy mới gặp (bổ sung §7 của HANDOFF #1)

- Waiter `setsid nohup bash -c 'while pgrep ...'` có thể không hiện trong `ps|grep` mà vẫn sống ⇒ 2 job GPU laptop song
  song, OOM. Job GPU laptop luôn qua script có `flock`.
- vast machine 109442 (Czechia) không tạo được container ("No such container"); `rent.py up ... --exclude-machine 109442`;
  `rent.py` giờ thoát sớm khi máy tự chuyển `stopped` lúc đang `loading`.
- LMCache 0.5.6 có bug pin-count ("Double unpin occurred") ⇒ đôi khi một request không được nạp KV; `quality.py` giờ bỏ
  qua request đó (không ghi, Ledger chạy lại sau) thay vì dừng. Với `--chunk-ctx prefix`, ~10/350 request trúng cache một
  phần (A14) ⇒ `analyze.py methods/flips` loại dòng có `prompt_tokens − lmc_hit_tokens > 200`.
- Lọc B0 (chỉ câu full đúng) luôn ra số âm (hồi quy về trung bình): dùng `flips` (đếm cả mất lẫn được + McNemar).
- `sleep` trong Bash bị chặn: chờ bằng Monitor/until-loop hoặc `run_in_background`.
- Kill tiến trình từ xa theo PID với `pgrep -af "^/root/venv/bin/python bench/quality.py"` (neo đầu), không `pkill -f`.

---

# HANDOFF #1 (lịch sử): serving-rag, đầu giai đoạn 2 (viết 2026-10-16 15:20 giờ VN, UTC+7)

> **Cập nhật 2026-10-16 20:15:** chẩn đoán chất lượng đã xong và cái giá đã chốt ở `reports/p2_cost.md`
> (chẩn đoán: `reports/p2_diagnosis.md` §8–13). Người dùng: **dừng, chưa vào giai đoạn 2** (tối ưu hiệu năng) cho tới
> khi họ cho phép. Không có máy vast, không tiến trình nền, không báo thức; credit $4.02. Mục §0–§3 dưới đây là trạng
> thái lúc 15:20 (đã lỗi thời phần "việc đang dở").

Bạn là Claude Code tiếp quản dự án. Trả lời người dùng bằng **tiếng Việt**. Đọc hết file này, rồi theo thứ tự:
`CLAUDE.md` (quy tắc bắt buộc + trạng thái), `reports/phase1_summary.md` (tổng kết giai đoạn 1),
`reports/p2_diagnosis.md` (chất lượng; §8 là việc đang dở), `reports/bottlenecks.md` (P3, đầu vào tối ưu),
`reports/weaknesses.md` (A1–A14, B1–B13 kèm căn cứ), `reports/status.md` (nhật ký; dòng cuối là mới nhất), `PLAN.md`.

## 0. Trạng thái ngay lúc bàn giao (đã kiểm 15:18)

- **Không có máy vast nào đang chạy**; credit **$4.47** (`python3 infra/rent.py status`). Không có tiến trình nền nào
  (credit_guard, launcher, watcher, ref.diag đều đã dừng). Không có cron/báo thức nào cần khôi phục.
- **Không được thuê GPU cho tới khi người dùng cho phép** (quyết định 2026-10-16). Trước khi thuê phải báo người dùng.
- GPU laptop (GTX 1650 4 GB) đang **trống nhưng người dùng vừa cần dùng gấp** (12:04 họ bảo dừng). **Hỏi người dùng
  trước khi chạy lại bất cứ thứ gì trên GPU laptop.**
- Test: `.venv/bin/python -m pytest -q ref/ blend/` → 22 passed.
- Thư mục không phải git repo.

## 1. Dự án trong 10 dòng

- Engineering, **không thuật toán mới**: mang CacheBlend (arXiv 2405.16444, EuroSys'25; ghép KV theo chunk + tính lại
  chọn lọc HKVD) lên cấu hình cố định Qwen3-30B-A3B-Instruct-2507 W4A16 (`RedHatAI/...-quantized.w4a16`) + 1×L4 +
  vLLM 0.31.0 + LMCache 0.5.6 (in-process blend, vá bằng `blend/patch.py`), đo, chỉ ra điểm yếu, rồi custom CUDA.
- **Giai đoạn 1 (bản tối thiểu) đã xong 2026-10-16 10:20.** Kết luận:
  - Harness đúng: trên Mistral-7B (model của paper), r = 0.16 mất −0.009/+0.016 (≤ 0.02 như paper), TTFT 2.6× nhanh hơn full.
  - **Qwen3 (cả 30B-A3B MoE lẫn 4B dense) mất 0.04–0.08 F1 ở r 0.05–0.5**; r = 0.8 mới giữ chất lượng (+0.011/+0.000)
    nhưng lúc đó blend chậm hơn full (0.66 so với 0.52 s). Cơ chế chưa rõ ("độ lệch KV không thưa" bị bác bỏ vì Mistral cũng vậy).
  - Hiệu năng: B12 (bảng RoPE 64 MiB upload mỗi layer) sửa 1 dòng ⇒ blend 1.10 → 0.32 s (full 0.52 s). Dưới tải
    (Fig. 14 tối thiểu, host Utah): capacity full ≥ 0.90 > blend-sửa-B12 0.80 (kho 24 GB 0.88) > prefix 0.70 > blend gốc
    0.55 req/s. Nguyên nhân: B6 (blend tuần tự trong `start_load_kv`), B13 (GPU rảnh ~55% cửa sổ blend), A14 (lookup
    LMCache khớp prefix ⇒ tỉ lệ trúng chỉ 3.8–8.4%).
- **Quyết định người dùng cho giai đoạn 2 (2026-10-16):** bắt đầu bằng **chẩn đoán** vì sao Qwen3 mất chất lượng, xem
  có cải thiện được không (chỉ trong phạm vi tri thức paper/code có sẵn, ví dụ gradual filtering §4.3). **Nếu không cải
  thiện được thì báo cáo mức tụt so với chuẩn (full recompute) và coi đó là cái giá** của CacheBlend trên Qwen3. Người dùng
  lưu ý: Qwen có thể kém Mistral về tiếng Anh/tốc độ nhưng suy luận tốt hơn ⇒ đừng loại Qwen chỉ vì con số này.
- Chi phí đến nay: credit $12.3 (2026-10-15) → $4.47. Người dùng muốn khi đã thuê thì máy chạy tới gần hết credit
  (có `infra/credit_guard.py` bảo vệ), nhưng **hiện tại chưa cho phép thuê**.

## 2. Việc đang dở: chẩn đoán trên model nhỏ (laptop), `ref/diag.py`

- Mục tiêu: tách "chọn sai token" với "model nhạy với sai lệch KV"; thử giả thuyết QK-norm (Qwen3 có RMSNorm theo head
  trên q/k trước RoPE, transformers 5.19.0 `models/qwen3/modeling_qwen3.py:229-230`; Qwen2.5/Mistral không có).
- Cặp so sánh: `Qwen/Qwen3-0.6B` (QK-norm, checkpoint hybrid-thinking ⇒ script thêm khối `<think>\n\n</think>\n\n` rỗng)
  với `Qwen/Qwen2.5-0.5B-Instruct` (không QK-norm). Cả hai đã tải trong `~/.cache/huggingface/hub`.
- Tiến độ: Qwen3-0.6B **50/50 xong**; Qwen2.5-0.5B **10/50** (dừng 12:04 theo yêu cầu người dùng). Resume (chỉ làm phần
  thiếu nhờ Ledger, ~25 s/request, ~17 phút): `.venv/bin/python -m ref.diag --model Qwen/Qwen2.5-0.5B-Instruct --limit 50`.
- Phân tích: `python3 bench/analyze.py diag diag_Qwen3-0_6B diag_Qwen2_5-0_5B-Instruct`. Số tạm và nhận xét:
  `reports/p2_diagnosis.md` §8 (oracle không giúp ⇒ có vẻ không phải lỗi chọn token; Qwen3-0.6B đổi đầu ra nhiều hơn
  dù hidden ở token câu hỏi lệch ít hơn ⇒ ủng hộ "nhạy hơn"; NLL đáp án vô dụng ở model 0.5B, dùng top1/KL).
- Thiết kế `ref/diag.py`: prompt *_paper6 không separator; mỗi chunk trừ câu hỏi tính riêng rồi sửa RoPE; câu hỏi + đáp
  án chuẩn luôn tính lại; biến thể `blend_r<r>` (HKVD check layer 1, độ lệch V, mask dưới-phải), `oracle_r<r>` (cùng số
  token, chọn theo độ lệch V thật trung bình các layer sau check layer — chỉ để chẩn đoán), `reuse` (r = 0); đo d_nll,
  top1, KL ở token đầu ra, độ lệch hidden từng layer ở token câu hỏi, hồ sơ độ lệch KV. Kết quả `results/diag_<model>/`.
- `ref/cacheblend.py` đã tổng quát: chạy mọi decoder kiểu Llama (QK-norm tùy chọn, `head_dim` suy ra nếu thiếu),
  attention theo từng KV head (vừa 4 GB), `prefill(trace=, logits_pos=)`, `blend(select=, trace=, keep_kv=)`.
  Test mới `test_dense_models_match_hf_and_full[qwen2|qwen3]`.

## 3. Bước tiếp theo đề xuất (chưa ai duyệt chi tiết; hỏi người dùng nếu cần GPU)

1. (laptop, khi người dùng cho dùng GPU laptop) Chạy nốt Qwen2.5-0.5B 50/50; cập nhật p2_diagnosis §8 bằng số cuối.
2. Phép thử tách QK-norm, ưu tiên không cần GPU thuê, ghi rõ là chẩn đoán:
   - Đo độ nhạy: cùng một nhiễu tương đối thêm vào KV các token ngữ cảnh, so KL đầu ra giữa hai model (nếu Qwen3 nhạy hơn
     ở cùng mức nhiễu ⇒ do model, không do HKVD).
   - Đo phân phối attention của token câu hỏi lên token ngữ cảnh (độ "sắc"/entropy) ở hai model.
   - Gradual filtering nhiều layer (paper §4.3, Fig. 9) trong `ref/` — là tri thức của paper nên được phép; xem có giảm
     KL trên Qwen3 không.
3. Nếu có kết quả hứa hẹn ở model nhỏ: viết script cho model thật (Qwen3-30B-A3B trên L4) theo kiểu `bench/quality.py`,
   chạy thử local trên model thu nhỏ, rồi **xin phép người dùng** thuê `dev` (rẻ nhất), chạy lô tối thiểu.
4. Nếu không cải thiện được: viết mục "cái giá" trong `reports/phase1_summary.md`/báo cáo riêng: Δ chất lượng của
   Qwen3-30B-A3B theo r so với full (bảng đã có trong p2_diagnosis §1, §6 và summary §2) kèm TTFT tương ứng.
5. Song song (không GPU): chuẩn bị giai đoạn 2 hiệu năng theo `reports/bottlenecks.md` §3 (batch hóa blend B6, bỏ
   overhead CPU/CUDA graph B13, kernel gộp A7/B3/B4, loading controller B1/B2, lookup không-prefix A14). Kernel CUDA biên
   dịch `-arch=sm_89` trên laptop, test tính đúng trên laptop (sm_75) nếu được, đo hiệu năng chỉ trên L4.

## 4. Quy tắc làm việc (bắt buộc, chi tiết trong CLAUDE.md và memory)

- Mọi con số/quyết định có căn cứ: paper §/Fig; `file:line` + phiên bản (LMCache v0.5.6 @ 3e11e10, vLLM v0.31.0,
  CacheBlend @ 55ad026, transformers 5.19.0); file trong `results/` + metadata máy; URL. Giả thuyết ghi rõ là giả thuyết.
  Số paper và số ta tách bạch. Báo cáo trung thực (lỗi, bước bỏ qua, đính chính số sai ngay — đã từng đính chính 2 lần).
- **Tối thiểu trước** (memory `minimal-first`): bản nhỏ nhất trả lời được câu hỏi; chỉ mở rộng khi chưa đủ kết luận; ghi
  rõ là lựa chọn thu nhỏ, không phải setup của paper.
- Kết quả qua `infra/ckpt.py` Ledger (key từ config ⇒ resume); dòng sai vô hiệu bằng `results/<exp>/_invalid.jsonl`
  (`_key`, `_t`, `reason`), không xóa.
- Giữ CLAUDE.md < 200 dòng (hiện ~151), cập nhật ngay khi có sự thật mới, kèm ngày. Ghi `reports/status.md` (append, kèm giờ).
- Khi thuê GPU (sau khi được phép): báo người dùng trước; job chạy bằng `infra/remote.py --id <id> run NAME -- CMD`;
  bật `setsid nohup python3 infra/credit_guard.py --min 0.75 --every 600 >> logs/credit_guard.log 2>&1 &`; dùng
  cron báo thức 20 phút + Monitor `WATCH_ID=<id> bash infra/watch_events.sh <job> 90` (timeout 1800000, hết hạn thì
  re-arm); job xong thì giao việc kế tiếp ngay hoặc `infra/finish_and_destroy.sh <id> <job>` (pull, kiểm đủ file, hủy).

## 5. Bản đồ code

- `infra/`: `rent.py` (search/up/status/down; profile dev/pcie/proxy), `remote.py` (push/run/pull/status/watch; ≥ 2 máy
  phải `--id`; pull có `--update`), `ckpt.py`, `setup_remote.sh` (idempotent: venv /root/venv, vllm 0.31.0 + lmcache
  0.5.6, model /root/models/w4a16, nsys, probe), `watch_events.sh`, `credit_guard.py`, `finish_and_destroy.sh`, `probe.cu`.
- `ref/`: `cacheblend.py` (reference), `test_cacheblend.py` (20 test), `diag.py` (chẩn đoán §2).
- `blend/patch.py` (+ `test_patch.py`): 1 đăng ký Qwen3-MoE/Mistral, 2 separator không BOS, 3 VLLMModelTracker,
  4 shim KV 4-D, 5 `is_padding`, 6 lookup bỏ segment query (**có thể không hiệu lực ở đường blend**, xem A10b),
  7 biến thể chẩn đoán, 8 `BLEND_DEBUG_KV`, 9 `BLEND_ROPE_GPU` (sửa B12), 10 bỏ qua blend khi 0 token (A12).
- `bench/`: `quality.py` (cờ `--system full|full_sep|prefix|blend|reuse --r --check-layer --gaps --dev --mask
  --chunk-ctx --rope-gpu --mistral --batch --store --cpu-gb --exp --limit`), `serve_sim.py` (Fig. 14; `--rope-gpu`; tag
  `-cpu<N>`; mới thêm ghi `cached_tokens` mỗi request — **chưa kiểm trên GPU**), `analyze.py` (`p1`, `quality [exp]`,
  `serve`, `kvdebug <file>`, `diag <exp...>`), `nsys_win.py`, `data.py`, `workload.py`, `metrics.py`, các `run_*.sh`.
- Tag kết quả: `-sA` = separator `"# #"` (baseline của blend là `full_sep-sA`); `-rg` = sửa B12; `-cpu<N>` = kho LMCache N GB.
- Dữ liệu: `data/quality/*.jsonl` (musique, wikimqa, samsum, multinews, *_paper6), `data/workload/{musique,wikimqa}/`.
- Kết quả: `results/quality*` (Qwen3-30B-A3B, `_dense4b`, `_mistral7b`, `_pcie`), `results/serve` (Fig. 14),
  `results/nsys` (cả 2 host, có `.sqlite`), `results/kvdebug*`, `results/diag_*`, `results/p1_layers`, `results/env`.
- `.venv` local: torch 2.11 cu128, transformers 5.19.0; nsys có trên laptop (`/usr/bin/nsys`).

## 6. Lỗi/điểm yếu còn mở (chi tiết weaknesses.md)

- A10b: MultiNews blend hỏng âm thầm từ request thứ 16 (không do kho đầy, không do separator); manh mối: ở chế độ blend
  lookup client gửi raw token sang server (LMC `v1/lookup_client/lmcache_lookup_client.py:102-135`) nên bản vá mục 6 không
  chạm tới. MultiNews chưa có số blend hợp lệ.
- A12 (0 token khi nạp) / A13 (evict giữa lookup và retrieve, crash dưới tải): đã vá A12, A13 mở.
- A14: lookup khớp prefix (LMC `v1/cache_engine.py:1219-1243`) ⇒ Fig. 14 chưa đo được lợi ích non-prefix thật.
- Fig. 15 trục số chunk/độ dài chunk và quét r 0.10/0.15/0.18 chưa chạy (giá trị thấp).

## 7. Bẫy đã gặp

- `pkill -f`/`ps | grep "[x]yz"` khớp chính shell nếu dòng lệnh chứa chuỗi đó (exit 144, gặp 2 lần). Dùng PID, hoặc
  `pgrep -af "^bash ..."` có neo đầu. `setsid nohup ... & echo $!` trả PID của setsid, không phải tiến trình thật.
- Không sửa/push script bash đang chạy (bash đọc từng phần). Bỏ một bước của script đang chạy: kill python của bước đó theo
  PID, kill con `nvidia-smi` (gpu_log) trước bằng `pkill -P <pid>`.
- Trước khi hủy máy: pull và kiểm không thiếu file (`finish_and_destroy.sh` làm sẵn). `rent.py down` hủy **tất cả**.
- nsys: cửa sổ cuối hay mất GPU trace (process `os._exit`) ⇒ `nsys_win.py` bỏ cửa sổ rỗng (từng làm số "GPU bận" sai).
- Gần điểm bão hòa, một lần chạy serve rất nhạy (prefix @0.9: 142 s); đừng kết luận từ một điểm.
- LMCache in-process cần `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `PATH=/root/venv/bin:$PATH`; sau exception có thể treo ⇒ script dùng `os._exit`.
- `hf download --include` lặp cho từng pattern. Không có ncu trên vast.
- Trên laptop: RAM 7 GB (còn ~2 GB trống), GPU 4 GB ⇒ chỉ model ≤ ~0.6B fp16; logits trên toàn bộ prompt với từ vựng 150K
  không vừa (dùng `logits_pos`).
- Có lúc hai session Claude cùng chạy (session cũ chưa thoát): nếu thấy file bị sửa bất thường, dùng `ListAgents` và nhắn
  phiên kia dừng thao tác máy/file.
- (2026-10-16 16:35) Waiter `setsid nohup bash -c 'while pgrep ...; do sleep; done; ...'` có thể không hiện trong
  `ps | grep` mà vẫn sống ⇒ chạy waiter thứ hai ⇒ 2 job GPU song song, OOM. Job GPU laptop luôn qua script có
  `flock` (mẫu: `run_mask.sh` trong scratchpad của session: `exec 9>gpu.lock; flock 9`).
