# Quyết định của người dùng đang có hiệu lực

Mỗi mục ghi quyết định, ngày chốt, và nơi lưu chi tiết hoặc nguồn. Quyết định mới thay thế quyết định cũ thì ghi rõ.
Quyết định đã hết hiệu lực chuyển xuống mục cuối.

## Hướng dự án

- **Engineering, không phải research. Không nghĩ ra thuật toán mới** (2026-10-15).
  - Làm rõ ngày 2026-10-16: "không thuật toán mới" nghĩa là không bịa ra ngoài phạm vi các paper đã công bố. Được
    dùng tri thức của CacheBlend và các paper khác (vd. ProphetKV, EPIC), miễn có nguồn.
  - Đổi model là phương án được cân nhắc nếu có căn cứ.
- **Đứng trên vai vLLM** (2026-10-22): không viết lại model hay thư viện bằng CUDA. vLLM là nền; chỉ viết lại phần
  chưa tối ưu và đăng ký qua điểm cắm chính thức (KV connector, `CustomOp.register_oot`, plugin, `torch.library`).
  Thứ tự ưu tiên: cấu hình → op có sẵn của vLLM → CUDA graph → kernel riêng.
- **Phạm vi: chỉ các kỹ thuật thay đổi cách engine tính hoặc lưu trữ cho cùng một prompt** (2026-10-23).
  - Thuộc phạm vi: lượng tử hóa KV hoặc activation, giảm top-k hoặc tỉa expert, nén KV trong engine, tái dùng KV.
  - Ngoài phạm vi: nén hoặc tỉa prompt (LLMLingua-2, Provence), chọn ít chunk hơn, rút gọn câu hỏi. Đây là việc của tầng
    ứng dụng RAG: chúng đổi đề bài, và ứng dụng nào cũng tự làm được trước mọi hệ serving.
- **Vòng 2: chọn cấu hình 1.1 = TQ 4-bit + W4A8 FP8, tune tối đa** (người dùng 2026-11-01 ~22:15). Cùng quy trình vòng 0, cùng máy 139089 (instance 58622084); **xuất phát từ cấu hình cuối của full vòng 0** + TQ 4-bit + W4A8 FP8 (người dùng ~22:30 giữ); quét đủ mọi cờ (trừ attention_backend: TQ chỉ chạy trên backend TURBOQUANT), rồi combo + refine; đo lại mốc full cuối vòng 0 một lần ở j = 13 trên lần thuê này. Job t11, `scripts/jobs/run_tune_c11.sh`, exp `tune_c11`. Máy chưa hủy (người dùng ~22:10 'chưa hủy').
- **Chạy liền vòng 2 → vòng 3, tự hành qua đêm** (người dùng 2026-11-02 ~01:00, đi ngủ tới ~10:00): xong vòng 2 thì làm luôn vòng 3. **Điều kiện dừng:** sắp hết credit, hoặc cần thuê máy có quyền host để dùng ncu. **Trước 10:00 không hỏi gì**; trước 10:00 được hủy máy nếu đã xong vòng 2 + vòng 3 (giai đoạn chưa cần host), hoặc hết credit. **Từ 10:00:** trước khi dừng hỏi người dùng có muốn dừng không, chờ 15 phút, không trả lời thì dừng ngay.
- **Vòng 2 chỉ tune cờ; phân tích kernel để sang vòng 3** (người dùng 2026-11-02 ~00:50): nghi phạm decode chậm của 1.1 (kernel `_tq_decode_stage1` lưới (B, Hq, splits) giải nén mỗi KV head 8 lần cho 8 Q head, BLOCK_KV = 4: `vllm/v1/attention/ops/triton_turboquant_decode.py:552-553` v0.31.0; và W4A8 FP8 ở decode) chỉ được profile (`nsys -t cuda`) và xử lý ở vòng 3.
- **Tối ưu cực hạn vòng 3 trên vast trước khi cần ncu** (người dùng 2026-11-02 ~09:15): dò tham số kernel gom nhóm (microbench), cờ CUDA graph, v.v. **Quy tắc bỏ kỹ thuật lossy, không cần hỏi:** kỹ thuật nào vừa làm giảm chất lượng vừa làm giảm thông lượng (đo được) thì bỏ khỏi cấu hình. Áp dụng ngay cho W4A8 FP8: profile decode +1.5 ms/bước (`reports/round3.md` §4), nhiều câu lật hơn #1 (5.26 % so với 3.76 %, PLAN.md); kiểm thông lượng end-to-end (A/B cùng job: có/không W4A8 trên 1.1 + TQGQA + max_num_seqs 32), không thua thì bỏ.
- **Bỏ W4A8 FP8 khỏi cấu hình** (theo quy tắc trên, 2026-11-02 ~09:40, không hỏi): A/B cùng job r3g trên 1.1 + TQGQA + max_num_seqs 32: có W4A8 trụ 127, không W4A8 trụ 126 request ở j = 19 (hòa, ≤ 5) ⇒ không mua thông lượng; câu lật nhiều hơn (5.26 % so với 3.76 % của #1). Cấu hình đang tối ưu từ đây: **TQ 4-bit + TQGQA + max_num_seqs 32** (`reports/round3.md` §11b).
- **Luật so sánh thông lượng mới: không dùng "số request trụ được ở bậc trượt" để phân thắng thua** (người dùng 2026-11-02 13:45: "cứ đưa ra quyết định tốt nhất", sau khi tôi đề xuất). Căn cứ: r3n, cùng cấu hình + code + máy + job, j = 19 trụ 38 / 38 / 126 (`reports/round3.md` §8e) ⇒ số này là "thời điểm lần trượt đầu tiên", nhảy giữa các đợt dồn của trace do số học GPU không tất định; luật hòa "lệch ≤ 5" (`reports/tune_c11.md` §1) không còn hiệu lực. Thay bằng: (1) so bằng **đạt/trượt ở một bậc, có lặp**: mỗi cấu hình ≥ 3 lần ở bậc quyết định, xen kẽ trong cùng job, mỗi lần một exp; thắng chỉ khi số lần đạt hơn rõ ở bậc đó (vd. 3/3 so với 0/3); còn lại = hòa, giữ cấu hình đang dùng (đơn giản hơn / ít lossy hơn). (2) Các quyết định vòng 2–3 dựa vào số trụ được (vd. `max_num_seqs` 24 thua 32: 202 so với 74) **không đo lại ngay**; xét lại trong bước refine sau giai đoạn ncu (thứ tự cuối vòng 3). (3) Số cuối vẫn là đo chính thức kèm ± sai số. (4) Không dùng chế độ tính tất định của vLLM để giảm nhiễu (đổi kernel, không còn đo cấu hình thật).
- **Xóa toàn bộ LMCache khỏi repo** (người dùng 2026-11-02 15:13: "hãy xóa toàn bộ những gì thuộc về thư viện LMCache đi, vì chúng ta đã có cbe rất tốt"; làm xong 15:20). Xóa: `archive/lmcache_proto/` (nguyên mẫu + source LMCache v0.5.6 @ `3e11e10`), system `blend`/`reuse` và các cờ chỉ của LMCache trong `quality.py`/`serve2a.py` (`--store --gaps --dev --mask --chunk-ctx --rope-gpu --engine --b2a`), `lmcache_env`, LogGuard trên logger lmcache, `lmcache==0.5.6` trong setup_remote.sh, bản copy `blend/` của PUSH_R15, `run_cbe_cal.sh`, phần B của `run_r15.sh`, `analyze_cal.py`, `disk_bench.py`, bản cài lmcache (hỏng) trong `.venv`. Giữ: `results/` + `logs/` (số đo thô, quy tắc 1), tài liệu lịch sử, comment ghi nguồn, tên trường `lmc_hit_tokens`/`lmc_cpu_gb` (các bảng đọc chúng), `third_party/CacheBlend` (code của paper). Kiểm: 117/117 test, tag kết quả của full/full_sep/prefix/cbe y hệt trước (14 cấu hình). Code cũ: `git show 682f7f0:<đường dẫn>`. *Giả thuyết chưa kiểm:* bỏ lmcache khỏi bước cài không đổi phiên bản torch/vLLM trên máy mới (kiểm bằng `results/env/<id>.json` lần thuê tới).
- **Sắp xếp lại thư mục dự án: ĐÃ LÀM 2026-11-02 15:10** (người dùng 14:51: "tạm thời chưa thể thuê VM L4, hãy dọn dẹp lại thư mục dự án như đã đề ra" ⇒ làm ngay, không đợi sau đo chính thức; không job nào chạy). Theo đúng phương án dưới, chốt khi làm: `bench/` chia serving / quality / analysis / profiling, `common` `metrics` `guard` ở `bench/`; gói cài bằng `pip install -e .` (pyproject.toml; trên vast là bước `project` của setup_remote.sh); `infra/` giữ là script thường; `src/` luôn được push (bỏ `ref` `cbe` khỏi PUSH_LEAN). Kiểm: 117/117 test qua trước và sau, kiểm tĩnh 134 import nội bộ, import thật 33 module thư viện. Chi tiết + bảng đổi tên: `docs/repo.md`.
  ~~**Sắp xếp lại thư mục dự án: để sau vòng 3** (người dùng 2026-11-02 13:28): muốn cấu trúc chuyên nghiệp hơn (đang phẳng, `bench/` ~95 file); chọn làm **một lần sau đo chính thức cuối vòng 3**, khi không còn job nào chạy. Phương án đã đề xuất (chưa chốt): `src/` (cbe, tqgqa, ref) + `bench/` tách theo chức năng (serving / quality / analysis / profiling) + `scripts/jobs/` (run_*.sh) + `tests/` + `pyproject.toml`; giữ `infra/`, `results/`, `logs/`, `jobs/`; `git mv` giữ lịch sử; cập nhật ~450 đường dẫn cứng trong code + ~360 trong tài liệu; test + `bash -n` trước commit. Lưu ý: chuỗi `tqgqa.backend.TQGQAAttentionBackend` trong `register_backend` đổi theo tên gói.~~
- **Tự hành trên vast tới khi xong thật, tự hủy không hỏi** (người dùng 2026-11-02 ~10:20, bận ~1 giờ): việc nào chưa được số đo ủng hộ thì tiếp tục làm (vd. nguyên nhân F1 của TQ tụt 12.65 % ở batch 4 xáo 1, r3e), tự chọn phương án tốt nhất, không hỏi; khi mọi việc trên vast xong thì tự kéo kết quả và hủy máy. Thay hai mục dưới (lớp tự hủy sau r3h đã tắt lúc 10:20).
- **Ngoại lệ của mục dưới** (người dùng 2026-11-02 ~10:10): nếu bước `bdec` của r3h (TQ 4-bit, batch 4, không chia khúc) cho F1 tụt rõ so với batch 1 (khoảng tin cậy 95 % không chứa 0) thì **tắt lớp tự hủy, giữ máy** để điều tra lỗi decode B > 1 (không cần ncu); không tụt thì hủy như đã định.
- **Hủy máy 58622084 sau job r3h, không cần hỏi** (người dùng 2026-11-02 ~09:56; thay luật "từ 10:00 hỏi trước khi dừng" cho lần này): `infra/finish_and_destroy.sh 58622084 r3h` kéo kết quả rồi hủy. Đồng thời tìm máy L4 có quyền host (ncu) trên vast hoặc nền tảng khác, so giá.
- **Mọi thay đổi cấu trúc kernel dồn sang giai đoạn ncu** (người dùng 2026-11-02 ~09:54): gộp kernel nhỏ quanh attention (xoay `q @ Pi^T` ~0.65 ms, stage 2 ~0.7 ms, copy DtoD ~0.5 ms/bước ở B 16, `reports/round3.md` §4), số split, cấu trúc vòng lặp chính. Lý do: không có ncu chỉ đo được nhanh/chậm (CUDA event), không biết *vì sao* kernel chưa tới trần (băng thông, độ trễ gather, thanh ghi/occupancy, stall) nên không biết gộp ở đâu là tối đa; gộp mò bây giờ có thể phải làm lại khi ncu đổi cấu trúc. ⇒ Sau job r3h, giai đoạn trên vast của vòng 3 xong.
- **Thứ tự cuối vòng 3** (người dùng 2026-11-02 ~09:38): (1) chốt kernel (giai đoạn ncu); (2) quét lại tham số chạy kernel, kể cả số split theo batch (mỗi CUDA graph một B cố định), rồi **thách đấu end-to-end mọi biến thể nhanh hơn trên microbench — không ngưỡng loại trước**; (3) `bench/serving/tune.py --refine` cho các cờ liên tục, xuống tới bước nhỏ nhất phép đo còn phân biệt được (các giá trị kề nhau hòa nhau = chìm vào nhiễu, vd. số request trụ lệch ≤ 5 giữa hai lần thuê — đính chính 13:45: lặp cùng job lệch tới 88, r3n, `reports/tune_c11.md` §1); (4) đo chính thức + chấm giám khảo một lần. Lý do: điểm tối ưu của cờ dịch khi kernel đổi (max_num_seqs 32 thua với kernel vLLM, thắng với kernel gom nhóm), nên tranh từng ms trước khi chốt kernel phần lớn phải làm lại. Độ chính xác "từng đơn vị" của cờ liên tục không đo được: giới hạn bởi nhiễu đo, không bởi số lần đo.
- **Đo chính thức chỉ một lần, sau khi xong hết vòng 3** (người dùng 2026-11-02 ~09:05): tối ưu hết cỡ trước (kể cả giai đoạn cần ncu/host), rồi mới đo chính thức thông lượng dưới SLO kèm ± sai số cho full và cấu hình cuối, cùng máy, cùng job, cả mức TTFT 2 s và 10 s. Các điểm gãy trong vòng 2–3 (một lượt tìm trên lưới) chỉ dùng để so sánh và chọn, không phải số chính thức. **Chấm giám khảo cũng vậy** (người dùng ~09:10): chất lượng của cấu hình cuối chấm bằng giám khảo một lần ở cuối vòng 3, sau khi xong hết; trong lúc tối ưu chỉ dùng F1 + câu trùng từng chữ (không tốn giới hạn 5 h). Ngoại lệ: nếu giai đoạn ncu không làm được (không có máy có quyền host), cấu hình hiện tại là cấu hình cuối thì đo chính thức ngay.
- **Vòng 3: thứ tự khi profile thấy chưa tận dụng hết** (người dùng đồng ý 2026-11-01 ~22:35): (1) cờ cấu hình vLLM chưa quét ở vòng 2 (vd. kích thước CUDA graph capture, compilation_config) → (2) op/backend có sẵn của vLLM → (3) CUDA graph → (4) kernel riêng chỉ khi ba bước trên không gỡ được; chọn ứng viên bằng băng thông đạt được của từng kernel decode so với đỉnh L4 (CLAUDE.md quy tắc 8).
- **Tạm hoãn cấu hình 7–10** (người dùng 2026-11-01 ~22:05) sau khi phát hiện số #7 không dùng được (`reports/greedy.md` §2d).
- **Thêm cấu hình 1.2 = TQ 4-bit + W4A8 FP8 + top-k 7** (người dùng 2026-11-01 ~17:55): chạy ngay sau #1.1 (job gx); máy vẫn giữ.
- **Duyệt đo cấu hình 7–10** (người dùng 2026-11-01 ~18:45): phiên sau tiếp quản và chạy luôn (job gcb, `G_PARTS=c`); **xong #10 thì hủy máy luôn, không giữ** (~18:50). Mở lại nhánh CacheBlend để đo.
- **Cấu hình 7–10 = #6 + CacheBlend r = 0.8 / 0.5 / 0.16 / 0** (người dùng 2026-11-01 ~17:45): **chỉ ghi vào kế hoạch, CHƯA đo, chưa duyệt chạy** (người dùng đang quyết TQ 4-bit + W4A8 trước). Nếu chạy thì đây là mở lại nhánh CacheBlend đã bỏ lúc ~01:50. Ước tính chi phí: PLAN.md.
- **Thêm cấu hình 1.1 = TQ 4-bit + W4A8 FP8** (người dùng 2026-11-01 ~16:55): đo sau #5 (job gw); xong vẫn **chưa hủy máy**, chờ người dùng xem kết quả.
- **Đo mọi cấu hình của dãy** (người dùng 2026-11-01 ~15:10): thêm #1 (TQ 4-bit) và #5 (TQ 3-bit + W4A8 FP8 + top-k 7) ngay sau #4 trên cùng máy 58622084 (job gtk, `scripts/jobs/run_greedy.sh` `G_PARTS=tk`); xong #4, #1, #5 vẫn **giữ máy** (tự STOP, giữ đĩa) chờ người dùng quyết bước tiếp. Không hủy máy cho tới khi người dùng chốt cấu hình vòng 2 (2026-11-01 ~13:45).
- **Kế hoạch bốn vòng 0–3** (người dùng 2026-11-01 ~13:20, thay "ba vòng lọc" 2026-10-23 và mọi nội dung đo trên 350 câu trong tài liệu chính): (0) tune full tối đa (đã xong 2026-10-31, `reports/tune_full.md`); (1) chọn kỹ thuật có tổn hao bằng dãy tìm nhị phân trên bộ 5 000 câu, cập nhật dần; (2) chỉ tune **một** cấu hình thắng, người dùng chọn trong #2, #3, #4 của dãy; (3) kernel CUDA riêng để vắt kiệt (mở rộng/nâng cấp vLLM qua điểm cắm chính thức). Tài liệu mới phải có đầy đủ biểu đồ chi tiết, nhất là `report.html` (`bench/analysis/make_figures.py`). Bản cũ: `archive/2026-11-01_r350/`. Chi tiết: PLAN.md.
- **Tìm nhị phân trên dãy cấu hình** (người dùng 2026-11-01 ~02:00, tinh chỉnh cách làm từ trên xuống): xếp các cấu hình
  thành dãy mạnh dần, đo ở giữa; tụt quá ngưỡng ⇒ bỏ cả nửa mạnh hơn (vd. super trừ CacheBlend quá ngưỡng ⇒ không cần đo
  super có CacheBlend), tụt dễ chịu ⇒ mới đo nửa mạnh hơn. Giả định: thêm kỹ thuật lossy không làm chất lượng tốt lên
  (đơn điệu); gần ngưỡng thì nhiễu có thể làm sai bước, nên báo kèm khoảng tin cậy.
- **Dãy nhị phân hiện hành** (người dùng 2026-11-01 ~02:10): 0 full, 1 TQ 4-bit, 2 TQ K3V4, 3 TQ 3-bit, 4 TQ 3-bit +
  W4A8 FP8, 5 + top-k 7, 6 + top-k 6 (đã đo 9.11 %). Loại nào không đạt thì bỏ cả loại. #3 đo rồi 2026-11-01 (tụt 3.46 %,
  `reports/greedy.md`). Đo từng lần một; bước sau #3 chưa định (người dùng quyết). Chi tiết: PLAN.md đầu file.
- **Bỏ CacheBlend** (người dùng 2026-11-01 ~01:50): super trừ CacheBlend (TQ 3-bit + top-k 6 + W4A8 FP8) đã tụt 9.11 %
  (giám khảo, lượt đầu, `reports/greedy.md`) — "quá lớn, không cần CacheBlend nữa". Job g1 (super + CacheBlend r = 0.16
  trên cbe) hủy giữa chừng ở 2 157/5 000 câu; số dở dang giữ trong `results/quality_r15/`, không dùng. Các bước tiếp theo
  của cách làm từ trên xuống chỉ còn quant KV, top-k, W4A8.
- **Cách làm hiện hành: từ trên xuống** (người dùng 2026-10-31, thay cách tham lam từ dưới lên ngay bên dưới, cùng tối):
  xuất phát từ cấu hình **super** = biến thể mạnh nhất của mỗi loại (TQ 3-bit + top-k 6 + W4A8 FP8 + CacheBlend r = 0.16
  trên cbe), đo chất lượng (bộ 5 000 câu); mất quá nhiều thì bớt dần. Luật bớt: **thay thế trước, bỏ hẳn sau**; **thay thằng
  gây tổn thất lớn nhất trước** (vd. CacheBlend r 0.16 → 0.5 → 0.8, gặp r đạt ngưỡng thì dừng; r = 0.8 vẫn không đạt thì bỏ
  CacheBlend), rồi tới các loại còn lại. Ngưỡng: người dùng tự xem dần, chưa có sẵn. Các mục con về biến thể, tune ở cuối,
  bộ 5 000 câu bên dưới vẫn áp dụng.
- **[thay bằng mục trên cùng ngày] Cách làm: tham lam kiểu kỹ sư, thay "đo hàng loạt rồi chọn top-1"** (người dùng 2026-10-31 ~23:30):
  - Xuất phát từ cấu hình full đã tune (`reports/tune_full.md`). Áp **lần lượt từng** phương pháp lossy, theo thứ tự
    phương pháp được nghi là khắc phục nhược điểm lớn nhất của cấu hình hiện tại trước (nút thắt: `reports/tune_full.md` §6).
  - Mỗi bước: đo thông lượng (mức cải thiện) và ghi mức tụt chất lượng của cấu hình cộng dồn. Chất lượng còn chấp nhận
    được thì áp tiếp phương pháp kế; dừng sau bước đầu tiên vượt ngưỡng.
  - Chưa chốt ngưỡng chấp nhận: đo trước, xét sau.
  - Hai phương pháp ngang ưu tiên: tìm thêm dữ kiện, bắt buộc xếp một cái trước.
  - Mỗi loại chỉ một phương pháp: phương pháp kế cùng loại với cái đã áp (vd. quant KV khác, phá quant vừa áp) thì bỏ,
    sang loại khác (vd. quant KV → W4A8 → CacheBlend).
  - Lý do của người dùng: đo mọi cấu hình rồi chọn top-1 theo chất lượng tốn quá nhiều (còn biến thể lai), và không hợp
    lý vì top-2/3 có thể cho thông lượng cao hơn mà chất lượng chỉ kém top-1 trong vùng chấp nhận được hoặc nhiễu.
  - **Không tune lại cờ lossless sau mỗi bước**: giữ cờ của full đã tune, chỉ tìm lại mức req/s tối đa; tune đầy đủ một
    lần cho cấu hình cuối (người dùng 2026-10-31).
  - **Chất lượng mỗi bước đo trên bộ 5 000 câu** (`data/quality/{musique,wikimqa}_r15.jsonl`, `reports/quality_accept.md`
    §3i), cộng full một lần để so (người dùng 2026-10-31).
  - **Biến thể trong một loại** (người dùng 2026-10-31, cách (a)): thử từ biến thể mạnh nhất xuống; biến thể nào chất
    lượng chấp nhận được thì giữ rồi sang loại kế. **Cả loại không còn biến thể nào được thì bỏ loại đó, giữ cấu hình
    đã chấp nhận trước nó, và vẫn sang loại kế** (vd. top-k hỏng hết ⇒ quant KV đã giữ + W4A8); không dừng chuỗi; đi hết
    mọi loại (người dùng 2026-10-31, thay luật "dừng sau bước đầu tiên vượt ngưỡng"). Chỉ thử:
    - quant KV: TurboQuant 3-bit → K3V4 → 4-bit (theo mức nén thật, `docs/facts.md`; bỏ K8V4, FP8, per-token-head, ...);
    - CacheBlend (trên cbe): r = 0.16 → 0.5 → 0.8 (bỏ r = 0.3: chất lượng ở 350 câu sát r = 0.16, tụt 16.3 vs 13.8 %;
      bỏ r = 0: tụt 25.2 %, `reports/quality_accept.md` §3).
  - Chưa chốt: thứ tự giữa các loại.
- **Ba vòng lọc** (2026-10-23; vòng 1 + chọn top-1 **hết hiệu lực** 2026-10-31, thay bằng cách làm tham lam ở trên).
  Vòng 3 (custom CUDA cho cấu hình cuối) giữ nguyên. Chi tiết cũ ở đầu PLAN.md.

## Mục tiêu và tiêu chí

- **Chỉ số chính: thông lượng tối đa dưới SLO** (2026-10-23).
  - Tìm nhị phân trên tốc độ đến Poisson, kèm ± sai số. TTFT của request lẻ chỉ để tham khảo.
  - SLO áp cho mọi request: TTFT p99 ≤ 2 s (kỳ vọng) và ≤ 10 s (chịu đựng); hạn decode 150 ms/token, tính có tích
    lũy; p99 request phải có ≥ 90 % token đạt hạn; không dùng TPOT trung bình.
  - **Hạn decode theo thời điểm token đầu t (người dùng 2026-10-31; quy ước của ta, dựng trên Etalon §4.1):**
    - t < 2 s: hạn tính từ mốc lúc đến + 2 s, phần dư dành cho các token sau; hạn mỗi token 150 ms.
    - t ≥ 2 s: hạn tính từ token đầu thực tế, không có phần dư; hạn mỗi token tăng tuyến tính từ 150 ms (t = 2 s) tới
      **200 ms (t ≥ 10 s)**. Căn cứ 200 ms: MLPerf Llama2-70B TPOT 200 ms; Brysbaert 238 wpm × 1.27 token/từ ≈ 198 ms.
    - Trong phần decode vẫn giữ luật Etalon: token sớm để dành cho token sau, trễ thì đặt lại mốc.
    - Lý do: output QA ~6 token làm một lần khựng 250 ms thành request trượt (`reports/diag_a.md` §8); ở mức 10 s vẫn
      chặn decode khựng quá dài. Hai mức TTFT 2 s / 10 s giữ nguyên.
    - Cài đặt: `bench/serving/serve2a.py` `decode_deadline`, `fluidity(tok_t, deadline, arrive)`; test
      `tests/bench/test_serve2a_slo.py`. Thay cho phương án "mốc = hạn TTFT của từng mức" cùng ngày.
  - **Chọn ứng viên thắng vòng 2 theo thông lượng ở mức TTFT 10 s** (người dùng 2026-10-31: "sức chịu đựng tối
    đa"); số ở mức 2 s vẫn báo kèm.
- **Workload thông lượng = trace RAGPulse** (người dùng 2026-10-31; nguồn và số đếm: `reports/workload_mix.md`):
  - Phát lại trace thật (Findings of EMNLP 2026; repo `flashserve/RAGPulse` @ `7da286b`, MIT), theo thứ tự trace; mỗi
    hash id thay bằng token ngẫu nhiên đúng độ dài (cách của chính paper, §4.3); độ dài câu trả lời ép theo trace
    (`ignore_eos`); tốc độ đến do ta tìm (Poisson). Cài đặt: `bench/serving/ragpulse.py`, `serve2a --ds ragpulse`.
  - Chất lượng vẫn chấm trên MuSiQue + 2Wiki (vòng 1). Không ghép chữ giữa các bộ (người dùng: ghép gây nhiều vấn đề
    hơn). Không có bộ công khai nào vừa có tải thật vừa có chữ thật cho RAG (hai lượt tìm 2026-10-31).
  - Hệ quả: **bỏ speculative decoding kiểu ngram** khỏi danh sách tune (đoán trúng vô nghĩa trên chữ ngẫu nhiên). Kiểm
    giả thuyết "MoE chạy khác trên chữ ngẫu nhiên" bằng `bench/serving/text_ab.py`. Mỗi cấu hình trả lời 16 câu MuSiQue thật
    trước khi đo (`serve2a` sanity, F1 < 0.1 thì dừng).
  - Giữ cả request không tra tài liệu (26 %): là tải thật của chính hệ RAG đó.
- **Cách tune (2026-10-31, chạy theo yêu cầu "tune đi"):** `bench/serving/tune.py`, coordinate descent; mỗi ứng viên "thách
  đấu" cấu hình dẫn đầu trên lưới tốc độ ~9 %/bước (probe j luôn dùng cùng 300 request và cùng thời điểm đến), thắng
  khi đạt ở mức mà cấu hình dẫn đầu trượt; hòa giữ cấu hình cũ. Miền giá trị từng cờ: `bench/serving/tune.py` `stages`.
  Ứng viên trượt ở mức đó thì dừng ngay, không thử thêm mức thấp hơn để phân biệt hòa / thua (người dùng 2026-10-31:
  bước đó không đổi quyết định nào, chỉ tốn tiền).
  Ứng viên đạt thì tìm điểm gãy mới bằng dò tăng dần (HI+1, HI+3, HI+7, …; Bentley & Yao 1976) rồi chia đôi, tới độ
  mịn 1 bậc (người dùng 2026-10-31; trước đó nhảy gấp đôi rồi chia đôi, tốn 4 lượt cho thắng 1 bậc).
- **Luật hòa, không ngưỡng** (người dùng 2026-10-31): ứng viên trượt ở mức mà cấu hình dẫn đầu trượt nhưng hoàn thành
  NHIỀU request hơn của đúng lượt đo đó (cùng request, cùng thời điểm đến) trước khi trượt thì vẫn được giữ: không kém
  trên lưới, tốt hơn ở chỉ số mịn. Sau lượt quét: gộp mọi giá trị "hòa nhưng trụ lâu hơn" vào một cấu hình (lượt 1:
  gpu_memory_utilization 0.98 [58 vs 45 request] + long_prefill_token_threshold 1024 [46]), thách đấu một lần, rồi tinh
  chỉnh các cờ liên tục trên cấu hình đó, cũng theo luật hòa. [Luật hòa theo số request trụ được hết hiệu lực 2026-11-02 13:45, xem mục đầu file.] Cài đặt: `bench/serving/tune.py` `adopt`, `combo`, `refine`.
- **Luật dừng** (người dùng 2026-10-31): chỉ **thắng thật** (vượt một bậc lưới) mới mở lượt quét mới; tối đa 3 lượt.
  Các giá trị hòa-nhưng-trụ-lâu-hơn được gom và gộp **một lần ở cuối** (`tune.py --combo auto`), rồi tinh chỉnh các cờ
  liên tục trên cấu hình đó, rồi dừng. Không quét lại sau khi gộp.
- **Harness:** tune bằng harness step (có log scheduler: KV, preemption); so step vs async trên cấu hình khởi điểm
  NGAY ĐẦU job (trước khi quét cờ). Lệch thì báo người dùng trước khi tin thứ hạng của tune; đo chính thức dùng async.
  Kết quả 2026-10-31 (RAGPulse, cấu hình khởi điểm, máy 139089): step và async cùng đạt 0.354, cùng trượt 0.386 req/s
  ở cả 5 probe (`logs/tune/async.log`, `logs/tune/tune.log`) ⇒ tune bằng step.
- **Mẫu request cho mỗi lượt đo** (người dùng 2026-10-31): mọi mức tốc độ dùng **chung phần đầu** của một thứ tự trace
  cố định (tải cao = cùng request đến nhanh hơn + request mới), n = max(300, 600 s × tốc độ) (MLPerf Server
  `min_duration` 600 s); xóa prefix cache trước mỗi lượt. Thứ tự: phân tầng theo độ dài prompt × câu trả lời (lựa chọn
  của ta, vì xáo trộn thường lệch câu trả lời −11 % ở n = 300; `bench/serving/ragpulse.py`, `results/ragpulse_sample_2026-10-31.txt`).
  Thay cách cũ (cửa sổ 300 dòng liên tiếp theo thứ tự trace, mỗi tốc độ một cửa sổ: lệch phân phối; exp `tune_full`
  bỏ, đo lại ở `tune_full2`).
- **Nhiễu đo** (người dùng 2026-10-31): nhiễu là tính chất của bài toán, không phải lỗi cần khử; các cấu hình đấu nhau
  trong môi trường có nhiễu như khi phục vụ thật, thắng trong môi trường đó là thắng. Không đo nhiễu riêng trước khi
  tune; bậc lưới ~9 % giữ nguyên; một cấu hình thắng nhờ may vẫn phải trụ qua các lần thách đấu sau. Bù "lời nguyền người thắng": số báo cáo là số đo chính thức
  (mẫu lớn, cấu hình cuối cùng lúc với cấu hình khởi điểm), không dùng số lúc tune.
- **Chữ điền vào trace RAGPulse: chữ tiếng Anh thật thay token ngẫu nhiên** (người dùng 2026-10-31), sau khi
  `bench/serving/text_ab.py` cho thấy decode trên token ngẫu nhiên nhanh hơn chữ thật ~24 % (`reports/workload_mix.md`). Chữ
  vẫn vô nghĩa khi ghép (người dùng chấp nhận: cần thống kê ngôn ngữ, không cần nghĩa).
- **Chấm chất lượng lại cấu hình thắng của vòng 2** (người dùng duyệt 2026-10-31): sau tune, chạy bộ chấm vòng 1
  (MuSiQue 150 + 2Wiki 200, giám khảo LLM + F1) trên cấu hình thắng so với full mặc định, vì các cờ đổi kernel chỉ được
  kiểm bằng 16 câu (F1 < 0.1 thì loại). Chưa làm.
- **Vòng 1.5 thành vòng 1 mới, không loại phương pháp nào trước** (người dùng 2026-10-31 tối): vòng 1 cũ (350 câu) không
  đủ tin cậy; mọi phương pháp, kể cả CacheBlend, vào bộ lọc chất lượng 5 000 câu trước; người dùng quyết tiếp sau khi có
  kết quả. Phân tích trần lợi ích theo nút thắt (CacheBlend ≤ (1 − r) × 0.46 × 0.26; W4A8 FP8 ≤ ~13 %) chỉ để tham khảo,
  không dùng để loại (`reports/tune_full.md` §6).
  Ngoại lệ duy nhất: **W4A8 INT8 bị loại** (người dùng 2026-10-31): kernel Marlin INT8 sinh đầu ra rác
  (`reports/quality_accept.md` §3b), kết luận là rác, không đo lại.
- **Hiệu chỉnh số giữa các máy:** người dùng chốt sau (2026-10-31).
  - Nguồn và lập luận: `reports/slo_sources.md`. Cài đặt: `bench/serving/serve2a.py --slo 2,0.15,0.9` và `--slo 10,0.15,0.9`
    (hai lượt tìm), mỗi tiêu chí cho phép int((1 − q)·n) request vi phạm; ± sai số = khoảng [rate đạt cao nhất, rate
    trượt thấp nhất] + các probe có xác suất đạt (bootstrap) trong (0.1, 0.9) (2026-10-23).
- **Ngưỡng chất lượng trên bộ 5 000 câu: chưa chốt** (người dùng xem số rồi quyết; m_full của bộ này = 0.48 %, `reports/greedy.md` §2b, 2026-11-01). Mục ngay dưới là ngưỡng của bộ 350 câu, **hết hiệu lực** cho vòng 1 hiện hành.
- **[350 câu, hết hiệu lực 2026-11-01] Ngưỡng chất lượng** (2026-10-23, thay cho quyết định ngày 2026-10-16 "chấp nhận mức tụt của r = 0.16"):
  - Cận trên 95 % (bootstrap ghép cặp, một phía) của mức tụt độ đúng theo giám khảo AI, gộp MuSiQue 150 + 2Wiki 200,
    ≤ 1 % + m_full. **m_full = 2.13 % ⇒ ngưỡng 3.13 %** (2026-10-24, sau khi chấm lại mù 1 590 câu trả lời quyết định
    mất/được, người dùng duyệt; `reports/quality_accept.md` §1b, §3e). Trước đó 2.53 % / 3.53 % (2026-10-23 23:40) và
    "1 % + N1 (3.2 %) = 4.2 %" (N1 = một cặp khác máy).
  - **Cách trình bày (người dùng 2026-10-24):** báo cáo dùng ngưỡng 1 % và cột **"thiệt hại xấu nhất" = cận trên 95 % −
    m_full**; tương đương toán học với "cận trên ≤ 1 % + m_full", không đổi kết luận nào. "Thiệt hại xấu nhất" không phải
    mức tụt ước lượng (đó là cột "Tụt").
  - Giám khảo: tôi không chấm, không phân xử, không nêu điểm (tôi không mù); sửa điểm chỉ bằng chấm lại mù đồng đều
    cho mọi cấu hình (2026-10-24).
  - Quy tắc và nguồn: `reports/quality_accept.md`. Công cụ: `bench/quality/accept_table.py`.
  - Nhiễu m_full (§1b): đo cùng một máy, 5 lần full (batch 1/4/8, xáo thứ tự); máy đo là **Czechia 109442** thay cho
    151023 (không thuê được), người dùng quyết 2026-10-23 trước khi có số. Đường cong decode tạm bỏ (chỉ cần nếu còn
    nhiều ứng viên sau ngưỡng mới).
- **Bỏ hẳn bước lọc bằng đường cong decode / quan hệ trội** (người dùng 2026-10-24; `bench/profiling/decode_curve.py`,
  `bench/analysis/decode_dominance.py`): người dùng không tin bước này vì nó giả định mọi thành phần (decode, prefill, pool KV)
  đồng biến với thông lượng dưới SLO.
- **Cờ vòng 2: cờ không có đánh đổi thì cố định, cờ nghi ngờ hoặc có đánh đổi thì tune** (người dùng 2026-10-24).
  **2026-10-30 (người dùng):** vì chỉ còn top-1 + full, tune **tối đa mọi cờ** trong danh sách tune dưới đây, kể cả
  các cờ "ưu tiên thấp"; cờ có điều kiện (`gpu_memory_utilization`, `watermark`) vẫn chỉ khi có preemption.
  Mặc định đọc từ vLLM v0.31.0 (`third_party/vllm`, tag v0.31.0).
  - Cố định cho mọi cấu hình (mặc định vLLM, ta không ghi đè):
    - async scheduling (`vllm/config/vllm.py:1576-1635`);
    - torch.compile `VLLM_COMPILE` + CUDA graph `FULL_AND_PIECEWISE` (`enforce_eager=False`, `config/model.py:244`);
    - chunked prefill bật (`config/scheduler.py:135`);
    - `stream_interval` 1: hạn decode cần thời điểm từng token.
  - Tune:
    - `max_num_batched_tokens`: điểm đầu 2048, là mặc định của vLLM cho API server trên GPU < 70 GiB
      (`engine/arg_utils.py:2878-2886`); lớp `LLM` mặc định 8192 nên smoke bị khựng decode;
    - `long_prefill_token_threshold` (`config/scheduler.py:80`);
    - `max_num_seqs`;
    - prefix caching: mặc định vLLM là bật (`engine/arg_utils.py:2956`), ta từng tắt cho mốc CacheBlend. Vòng 2 mặc
      định bật; A/B bật/tắt trên full; chỉ tune cho từng cấu hình nếu bật thua quá sai số;
    - attention backend (chỉ cho full BF16; TurboQuant bắt buộc dùng backend TURBOQUANT);
    - speculative decoding (cuối danh sách: output ~4 token, trần lợi ích ước tính vài %).
  - `gpu_memory_utilization` 0.92 (`config/cache.py:103`): chỉ tune nếu log có preemption ở nghiệm tìm nhị phân
    (`v1/metrics/loggers.py:295`, in kèm dòng thống kê định kỳ).
  - **Bổ sung sau khi rà toàn bộ 247 trường `EngineArgs`** (biến môi trường `VLLM_*` mới lọc theo từ khóa) (người
    dùng duyệt 2026-10-24):
    - Tune thêm:
      - `max_num_active_seqs` (`config/scheduler.py:70`), tune chung với `max_num_seqs`;
      - `long_prefill_token_threshold_adaptive` (`:87`), tune chung với `long_prefill_token_threshold`;
      - `moe_backend` auto / triton (`config/kernel.py:241`);
      - `performance_mode=interactivity` (CUDA graph mọi cỡ 1–32, `config/vllm.py:2563`), ưu tiên thấp;
      - spec decode kiểu ngram, ưu tiên thấp (cuối);
      - `block_size` (`config/cache.py:73`), ưu tiên thấp;
      - `VLLM_MARLIN_USE_ATOMIC_ADD` (`envs.py:1541`, experimental), ưu tiên thấp;
      - `watermark` (`config/scheduler.py:197`), chỉ khi có preemption.
    - Cố định (giữ mặc định):
      - `optimization_level` O2, vì O3 hiện bằng O2 (`config/vllm.py:140-141`);
      - các pass fusion của compile: vLLM tự tắt `fuse_attn_quant` cho model lượng tử (`config/vllm.py:146-153`,
        issue 25689);
      - `disable_cascade_attn` True (`config/model.py:284`): tiền tố chung chỉ 31–43 token;
      - `scheduler_reserve_full_isl` True (`config/scheduler.py:191`);
      - `linear_backend` auto, `VLLM_MOE_SKIP_PADDING` 1, `policy` fcfs.
    - Loại khỏi vòng 2:
      - `max_num_queued_reqs/tokens` (`config/scheduler.py:93-106`): từ chối request làm sai chỉ số, và chỉ có hiệu
        lực ở API server;
      - `dtype`, `kv_cache_dtype`, `quantization`: thuộc vòng 1;
      - `kv_offloading_size`, `cpu_offload_gb`: RAM host của máy đo 8 GiB;
      - song song TP/PP/DP/EP/DBO, LoRA, đa phương thức, mamba: không áp dụng.
    - **Để sau (người dùng 2026-10-24: việc nào cần sửa code thì làm sau):** harness `serve2a` chạy `VLLM_ENABLE_V1_MULTIPROCESSING=0` và tự gọi `eng.step()`,
      trong khi mặc định vLLM là 1 (`envs.py:1428-1431`). Giả thuyết: CPU không chồng lên GPU nên thông lượng đo thấp
      hơn khi phục vụ thật, và có thể thiên vị giữa các ứng viên. Kiểm bằng A/B với harness đa tiến trình (`AsyncLLM`).
      **2026-10-30 (người dùng: "làm hết mục 2"):** đã viết `serve2a --harness async` (AsyncLLM, `usage_context`
      LLM_CLASS để giá trị mặc định giống harness step) và cờ chọn ứng viên `--kv-dtype` / `--marlin-input`. Chỉ test
      bằng engine giả trên laptop; **chưa chạy trên GPU**, A/B step vs async chưa đo. Chọn harness nào cho vòng 2: chờ
      số A/B.
- **[HẾT HIỆU LỰC 2026-10-31: thay bằng cách làm tham lam, mục Hướng dự án] Chọn ứng viên vào vòng 2: chỉ top-1** (người dùng 2026-10-30, thay luật k = 3 cùng ngày; chốt trước vòng 1.5):
  - Trên bộ vòng 1.5 (5 000 câu, `reports/quality_accept.md` §3i), lấy **một** cấu hình có thiệt hại xấu nhất nhỏ nhất
    (cận trên 95 % − m_full; hòa thì mức tụt nhỏ hơn). Không ngưỡng loại: top-1 vào dù đạt hay không đạt 1 %; nếu không
    đạt thì gắn nhãn "dưới ngưỡng mong muốn" kèm mức thiệt hại. Cài đặt: `bench/quality/r15_table.py` `select`.
  - Tập con chứa cái tốt nhất (Gupta 1965; Hsu 1984) vẫn được in, **chỉ để báo cáo** top-1 có tách bạch thống kê với
    các cấu hình khác hay không; không dùng để chọn.
  - Full BF16 luôn vào vòng 2 và được **tune y hệt top-1**: cùng danh sách cờ, cùng ngân sách, cùng máy (người dùng
    2026-10-30), để phép so không là "đã tune so với chưa tune".
  - Lý do của người dùng: tune nhiều ứng viên tốn thời gian; dồn sức tune tối đa một ứng viên rồi mang sang custom CUDA.
  - Rủi ro đã nêu với người dùng (giả thuyết, chưa đo): chọn theo chất lượng không xét thông lượng; nếu pool KV không
    ràng buộc ở tải này thì ứng viên chỉ hơn full về pool có thể không nhanh hơn full. Kiểm ở bước 0 của vòng 2 (KV
    usage + preemption trên full; `reports/quality_accept.md:381`).
- **Luật nhất quán giám khảo (người dùng 2026-10-30):** câu trả lời giống nhau sau `normalize_answer` phải cùng điểm; nhóm mâu thuẫn chấm lại mù một mục/nhóm (dạng chuẩn hóa), 3 hội đồng, đa số. Quy trình: `reports/quality_accept.md` §3g.
- **Đánh giá chất lượng bằng giám khảo LLM**, kèm số câu mất/được so với full; F1 vẫn giữ trong mọi bảng (2026-10-17).
  - Rubric: `results/judge/RUBRIC.md`.
  - Giải thích CI và bootstrap bằng ví dụ cụ thể khi báo người dùng.

## Đo đạc và máy

- **Máy: thuê máy rẻ nhất đáp ứng yêu cầu lúc chạy** (người dùng 2026-10-31, thay "máy chuẩn"): ưu tiên các máy
  HK / Malaysia rẻ đã dùng (139089, 139347, $0.10/h + đĩa); máy khác tối đa $0.35/h. Lý do: L4 hiếm. Hệ quả: phải tự
  hiệu chỉnh sai số giữa các máy (cách làm: chạy lại một cấu hình mốc trên mỗi máy mới; chưa chốt chi tiết).
  - ~~Máy chuẩn: vast 151023 (Brazil), dự phòng 94602 (Utah)~~ (2026-10-23 → hết hiệu lực 2026-10-31).
  - Mọi số đầu-cuối của một phép so nằm trên cùng một máy. A/B luôn cùng máy, cùng job.
  - Nền tảng khác chỉ dùng để đo kernel. Tối ưu xong phải đo lại trên máy chuẩn.
- **Thí nghiệm tối thiểu trước, mở rộng khi chưa đủ kết luận** (memory *minimal-first*).
- **Tự hủy máy ngay khi job xong**, không hỏi lại (2026-10-17). Vẫn phải báo người dùng **trước khi thuê**.
- **Báo cáo chính:** những số đã kiểm chứng tương đương (cbe ↔ nguyên mẫu LMCache) được trình bày là số của cbe,
  không kèm dòng nguồn gốc (2026-10-22). Nguồn gốc chỉ ghi ở `reports/cbe_mapping.md` (sổ nội bộ).
- **Báo cáo HTML ở root:** `report.html`, viết kiểu paper cho người ngoài cuộc. Hình vẽ bằng Python
  (`bench/analysis/make_figures.py`), không tự vẽ bằng HTML (2026-10-23).

## Hết hiệu lực

- 2026-10-30/31: vòng 1 mới = chấm 5 000 câu mọi phương pháp (`scripts/jobs/run_r15.sh`, A + B) rồi chọn top-1 theo
  chất lượng. Thay bằng cách làm tham lam (2026-10-31 ~23:30); chưa đo câu nào trên bộ 5 000 câu.
- 2026-10-24: "Vòng 2 vào thẳng với mọi ứng viên đạt + full". Thay bằng luật k = 3 (2026-10-30), rồi bằng top-1.
- 2026-10-30 (trước vòng 1.5): chọn vào vòng 2 = mọi cấu hình đạt 1 % + m_full; nếu ít hơn k = 3 thì bổ sung theo thiệt
  hại xấu nhất, chỉ từ tập con chứa cái tốt nhất (Gupta 1965; Hsu 1984); full không tính vào k. Thay bằng top-1 cùng
  ngày.

- 2026-10-16: "Chất lượng chấp nhận mức tụt của r = 0.16". Thay bằng ngưỡng chất lượng ngày 2026-10-23.
- 2026-10-23 sáng: máy chuẩn 94602. Thay bằng 151023 vào chiều cùng ngày.
- 2026-10-23: ngưỡng chất lượng 1 % + N1 (3.2 %) = 4.2 %. Thay bằng 1 % + m_full = 3.53 % (đo lại nhiễu cùng máy).
- 2026-10-23 sáng: SLO MLPerf 2 s / 200 ms. Thay bằng SLO ở trên.
- 2026-10-22: custom #1 = `src/cbe/`, custom #2 = op CUDA cho phần glue của CacheBlend (PLAN.md §2b). CacheBlend trượt
  vòng 1 nên dừng.
