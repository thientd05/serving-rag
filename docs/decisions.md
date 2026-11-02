# Quyết định của người dùng đang có hiệu lực

Mỗi mục ghi quyết định, ngày chốt, và nơi lưu chi tiết hoặc nguồn. Chỉ giữ quyết định còn hiệu lực (người dùng
2026-11-02: bỏ mọi kế hoạch cũ, lỗi thời); quyết định đã thay thế và lý do cũ: `git show 682f7f0:docs/decisions.md`.

## Hướng dự án

- **Engineering, không phải research. Không nghĩ ra thuật toán mới** (2026-10-15; làm rõ 2026-10-16): chỉ dùng tri thức
  của các paper đã công bố, có nguồn.
- **Đứng trên vai vLLM** (2026-10-22): không viết lại model hay thư viện. vLLM là nền; chỉ viết lại phần còn nghẽn, đăng
  ký qua điểm cắm chính thức (KV connector, `CustomOp.register_oot`, plugin, `torch.library`, `register_backend`). Thứ
  tự: cấu hình → op có sẵn của vLLM → CUDA graph → kernel riêng.
- **Rẻ nhất trước; chỉ viết lại / sửa kernel khi đã chỉ ra được điểm chưa tối ưu cụ thể** (người dùng 2026-11-02
  ~16:10; thay quy tắc "không viết lại kernel siêu tối ưu của tầng thấp" ~16:00 cùng ngày):
  1. Mỗi nút thắt làm bậc rẻ nhất trước (cờ → op có sẵn, kể cả tham số không lộ ra → CUDA graph → sửa kernel).
  2. Chỉ sửa / viết lại khi **biết chắc** chỗ chưa tối ưu và vì sao sửa sẽ nhanh hơn: thấy khi đọc mã nguồn, hoặc
     đọc chưa thấy thì đo hiệu năng (profile, ncu) chỉ ra được. Ví dụ đúng: TQGQA (đọc source thấy mỗi KV head giải
     nén 8 lần, `reports/round3.md` §0, §3).
  3. Đã đọc, đã đo mà chậm nhưng không chỉ ra được cách sửa ⇒ **không sửa mù** (rủi ro mất thời gian, mất tiền).
  4. Bí thì **tìm xem đã có ai sửa chưa** (PR / issue vLLM, repo kernel gốc, paper) trước khi bỏ hoặc tự nghĩ.
  Không phải để e dè: có căn cứ thì sửa, kể cả kernel của chuyên gia tầng thấp. Áp dụng cho **Marlin MoE**: quét tile
  `thread_k / thread_n / blocks_per_sm` của op có sẵn (`vllm/_custom_ops.py:2455-2457`, v0.31.0; vLLM không truyền),
  đo bằng ncu ở shape decode, tìm PR / issue về Marlin MoE batch nhỏ; chỉ sửa nếu chỉ ra được điểm chưa tối ưu. Câu cũ
  "Marlin MoE ngoài phạm vi" dựa trên số đo chế độ prefill CacheBlend (~86 % trần,
  `git show 3917470:archive/lmcache_proto/reports/bottlenecks.md` §1), không áp dụng cho decode: đã gỡ.
- **Phạm vi: chỉ kỹ thuật thay đổi cách engine tính hoặc lưu trữ cho cùng một prompt** (2026-10-23): lượng tử hóa KV
  hoặc activation, giảm top-k expert, tái dùng KV. Ngoài phạm vi: nén / tỉa prompt, chọn ít chunk hơn (việc của tầng
  ứng dụng RAG).
- **Kế hoạch bốn vòng** (người dùng 2026-11-01 ~13:20, nhắc lại 2026-11-02): (0) tune full tối đa; (1) đo dãy cấu hình
  có tổn hao #1–#10 và nhánh #1.1, #1.2 trên bộ 5 000 câu; (2) tune tối đa #1.1; (3) gỡ phần còn nghẽn của #1.1 bằng
  kernel riêng. Chi tiết và trạng thái: `PLAN.md`.
- **Phần mở rộng: CacheBlend trên Qwen3** (người dùng 2026-11-02): giữ kết quả "đã cứu chất lượng CacheBlend cho model
  này nhưng không thành, do bản thân model; paper chỉ báo cáo model không có QK-norm" làm phần mở rộng
  (`reports/cacheblend.md`). Mọi phần khác của bộ 350 câu bỏ.

## Vòng 1: cấu hình có tổn hao

- **Dãy cấu hình** (người dùng 2026-11-01 ~02:10, mở rộng ~15:10 / ~16:55 / ~17:55 / ~17:45): 0 full, 1 TQ 4-bit,
  1.1 TQ 4-bit + W4A8 FP8, 1.2 + top-k 7, 2 TQ K3V4, 3 TQ 3-bit, 4 TQ 3-bit + W4A8 FP8, 5 + top-k 7, 6 + top-k 6,
  7–10 = #6 + CacheBlend (cbe) r = 0.8 / 0.5 / 0.16 / 0. Đo **mọi** cấu hình (~15:10), từng lần một.
- **Tạm hoãn #7–#10** (người dùng 2026-11-01 ~22:05): số #7 không dùng được do lỗi cài đặt cbe + TurboQuant
  (`reports/greedy.md` §2d).
- **Bộ đo chất lượng: 5 000 câu** (`data/quality/{musique,wikimqa}_r15.jsonl`, 2026-10-31), batch 1, so ghép cặp với
  full b1 cùng máy. Ngưỡng chấp nhận: **chưa chốt** (người dùng xem số rồi quyết). Báo mức tụt, cận 95 % một phía,
  thiệt hại xấu nhất = cận trên − m_full (m_full = 0.48 %, `reports/greedy.md` §2b), số câu lật so với nhiễu, F1.
- **W4A8 INT8 bị loại** (người dùng 2026-10-31): kernel Marlin INT8 sinh đầu ra rác (đo 2026-10-23/24 trên bộ 350 câu;
  `git show 682f7f0:reports/quality_accept.md` §3b). Không đo lại.
- **Giám khảo LLM là thước đo chính**, kèm số câu mất/được so với full; F1 luôn ghi kèm (2026-10-17). Prompt chuẩn
  `results/judge/PROMPT.md`, rubric `results/judge/RUBRIC.md`. Tôi không chấm, không phân xử, không nêu điểm (tôi
  không mù); sửa điểm chỉ bằng chấm lại mù đồng đều cho mọi cấu hình (2026-10-24). Câu trả lời giống nhau sau
  `normalize_answer` phải cùng điểm; nhóm mâu thuẫn chấm lại mù, 3 hội đồng, đa số (2026-10-30).

## Vòng 2–3

- **Vòng 2: tune tối đa #1.1** (người dùng 2026-11-01 ~22:15): cùng quy trình vòng 0, xuất phát từ cấu hình cuối của
  full vòng 0; quét mọi cờ trừ attention_backend (TQ chỉ chạy trên backend TURBOQUANT). Xong 2026-11-02
  (`reports/tune_c11.md`).
- **Vòng 3: thứ tự khi profile thấy chưa tận dụng hết** (người dùng 2026-11-01 ~22:35): cờ chưa quét → op/backend có
  sẵn của vLLM → CUDA graph → kernel riêng; chọn theo băng thông đạt được của kernel decode so với đỉnh L4.
- **Bỏ kỹ thuật lossy làm giảm cả chất lượng lẫn thông lượng, không cần hỏi** (người dùng 2026-11-02 ~09:15). Áp dụng:
  **bỏ W4A8 FP8** (A/B r3g cùng job: không mua thông lượng, câu lật 5.26 % so với 3.76 % của #1). Cấu hình đang tối ưu:
  **TQ 4-bit + TQGQA + max_num_seqs 32** (`reports/round3.md` §11b).
- **Mọi thay đổi cấu trúc kernel dồn sang giai đoạn ncu** (người dùng 2026-11-02 ~09:54): gộp kernel nhỏ quanh attention,
  số split, cấu trúc vòng lặp. Không có ncu chỉ đo được nhanh/chậm, không biết vì sao kernel chưa tới trần.
- **Thứ tự cuối vòng 3** (người dùng 2026-11-02 ~09:38): (1) chốt kernel (ncu, cần máy có quyền host, đang hoãn vì chưa
  thuê được; `docs/environment.md`); (2) quét lại tham số chạy kernel, thách đấu end-to-end mọi biến thể nhanh hơn trên
  microbench, không ngưỡng loại trước; (3) `bench/serving/tune.py --refine` các cờ liên tục tới giới hạn nhiễu đo;
  (4) đo chính thức + chấm giám khảo một lần.
- **Đo chính thức chỉ một lần, sau khi xong hết vòng 3** (người dùng 2026-11-02 ~09:05): thông lượng dưới SLO kèm ±
  sai số cho full và cấu hình cuối, cùng máy, cùng job, cả TTFT 2 s và 10 s. Các điểm gãy trong vòng 2–3 chỉ để so và
  chọn. Chất lượng cấu hình cuối chấm giám khảo một lần ở cuối (~09:10); trong lúc tối ưu dùng F1 + câu trùng từng chữ.
  Ngoại lệ: nếu giai đoạn ncu không làm được, cấu hình hiện tại là cấu hình cuối thì đo chính thức ngay.

## Thông lượng: mục tiêu, workload, cách so

- **Chỉ số chính: thông lượng tối đa dưới SLO** (2026-10-23), tốc độ đến Poisson, kèm ± sai số (`reports/slo_sources.md`).
  - TTFT p99 ≤ 2 s (kỳ vọng) và ≤ 10 s (chịu đựng), hai lượt tìm riêng; p99 request phải có ≥ 90 % token đạt hạn
    decode; không dùng TPOT trung bình. Chọn theo mức 10 s, báo kèm mức 2 s (2026-10-31).
  - **Hạn decode** (người dùng 2026-10-31, dựng trên Etalon §4.1): token đầu t < 2 s: hạn tính từ lúc đến + 2 s, mỗi
    token 150 ms, phần dư để dành; t ≥ 2 s: tính từ token đầu, hạn mỗi token tăng tuyến tính 150 → 200 ms (t ≥ 10 s;
    MLPerf Llama2-70B TPOT 200 ms; Brysbaert 238 wpm × 1.27 token/từ ≈ 198 ms). Token sớm để dành, trễ thì đặt lại mốc.
    Cài đặt: `bench/serving/serve2a.py` `decode_deadline`, `fluidity`; test `tests/bench/test_serve2a_slo.py`.
- **Workload: trace RAGPulse** (người dùng 2026-10-31; `reports/workload_mix.md`): phát lại theo thứ tự trace (repo
  `flashserve/RAGPulse` @ `7da286b`), độ dài prompt / câu trả lời theo trace (`ignore_eos`), **chữ tiếng Anh thật** thay
  token ngẫu nhiên (decode trên token ngẫu nhiên nhanh hơn ~24 %, `bench/serving/text_ab.py`, `results/text_ab*`). Giữ
  cả request không tra tài liệu (26 %). Không spec decode kiểu ngram. Mỗi cấu hình trả lời 16 câu MuSiQue thật trước khi
  đo (F1 < 0.1 thì dừng). Cài đặt: `bench/serving/ragpulse.py`, `serve2a --ds ragpulse`.
- **Mẫu request** (người dùng 2026-10-31): mọi mức tốc độ dùng chung phần đầu của một thứ tự trace cố định, phân tầng
  theo độ dài prompt × câu trả lời; n = max(300, 600 s × tốc độ) (MLPerf `min_duration`); xóa prefix cache trước mỗi
  lượt (`results/ragpulse_sample_2026-10-31.txt`).
- **Cách tune** (2026-10-31): `bench/serving/tune.py`, coordinate descent; ứng viên thách đấu cấu hình dẫn đầu trên lưới
  0.125 × 2^(j/8) req/s, thắng khi đạt ở bậc mà cấu hình dẫn đầu trượt; trượt thì dừng ngay; đạt thì dò tăng dần (HI+1,
  +3, +7, …; Bentley & Yao 1976) rồi chia đôi tới 1 bậc. Chỉ thắng thật (vượt một bậc) mới mở lượt quét mới, tối đa 3
  lượt; gộp các giá trị gần thắng một lần ở cuối (`--combo auto`), rồi `--refine`. Miền giá trị: `tune.py` `stages`;
  danh sách cờ cố định / tune: `git show 682f7f0:docs/decisions.md` mục "Cờ vòng 2" (rà 247 trường `EngineArgs`).
  Harness step (log scheduler); step và async cho cùng điểm gãy trên cấu hình khởi điểm (`logs/tune/async.log`).
- **Luật so sánh thông lượng** (người dùng 2026-11-02 13:45, thay luật hòa "số request trụ được" mà vòng 0 và 2 đã
  dùng): số request trụ được ở bậc trượt không phân thắng thua (r3n: cùng cấu hình, cùng job, trụ 38 / 38 / 126,
  `reports/round3.md` §8e). Thay bằng đạt/trượt ở một bậc, **mỗi cấu hình ≥ 3 lần**, xen kẽ trong cùng job; thắng chỉ
  khi số lần đạt hơn rõ (vd. 3/3 so với 0/3); còn lại hòa, giữ cấu hình đơn giản hơn / ít lossy hơn. Các quyết định cũ
  dựa vào số trụ được xét lại ở bước refine. Không dùng chế độ tất định của vLLM.
- **Nhiễu đo là tính chất của bài toán** (người dùng 2026-10-31): các cấu hình đấu nhau trong môi trường có nhiễu như
  khi phục vụ thật; số báo cáo là số đo chính thức, không phải số lúc tune.

## Đo đạc, máy, báo cáo

- **Máy: L4 rẻ nhất đáp ứng yêu cầu lúc chạy** (người dùng 2026-10-31): ưu tiên HK / Malaysia đã dùng (139089, 139347);
  tối đa $0.35/h. Mọi số của một phép so trên cùng một máy, A/B cùng job. Số giữa các máy chỉ so sau khi chạy lại một
  cấu hình mốc trên từng máy (chi tiết hiệu chỉnh: người dùng chốt sau). Nền tảng khác chỉ để đo kernel.
- **Thí nghiệm tối thiểu trước** (memory *minimal-first*). **Báo trước khi thuê; tự kéo kết quả và hủy máy khi job
  xong**, không hỏi lại (2026-10-17).
- **Báo cáo HTML ở root:** `report.html`, kiểu paper cho người ngoài cuộc; hình bằng Python
  (`bench/analysis/make_figures.py`), không vẽ bằng HTML (2026-10-23). Mọi kết quả mới vào `reports/` và `report.html`
  ngay.

## Dọn dẹp repo (2026-11-02)

- **Sắp xếp thư mục** (người dùng 14:51): `src/`, `bench/{serving,quality,analysis,profiling}`, `tests/`,
  `scripts/jobs/`, `pyproject.toml` (`docs/repo.md`).
- **Xóa LMCache** (người dùng 15:13): nguyên mẫu, source, system blend/reuse, bước cài trên vast. *Giả thuyết chưa kiểm:*
  bỏ lmcache khỏi bước cài không đổi phiên bản torch / vLLM (so `results/env/<id>.json` lần thuê tới).
- **Xóa mọi thứ không còn dùng** (người dùng 15:26, duyệt danh sách 15:39): kết quả, log, code, báo cáo, kế hoạch của bộ 350
  câu (trừ phần mở rộng CacheBlend) và các pha cũ (P1, phase 2a / Fig. 14, chẩn đoán A, tune_full / tune_full2). Danh
  sách đầy đủ: commit message; bản cũ: `git show 682f7f0:<đường dẫn>`.
