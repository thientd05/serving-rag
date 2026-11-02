# SLO cho đo thông lượng: giá trị đã chốt và nguồn

Chốt ngày 2026-10-23 (người dùng duyệt đề xuất; hạn decode sửa 200 → 150 ms cùng ngày, §2). File này giữ nguồn để viết báo cáo; trích dẫn nguyên văn có ghi vị trí.
Các trích dẫn được đọc ngày 2026-10-23.

## 0. Định nghĩa đã chốt

Áp dụng chung cho mọi request (prompt dài và ngắn). TTFT tính từ thời điểm request đến theo lịch Poisson tới token đầu,
gồm cả thời gian xếp hàng (`bench/serving/serve2a.py`, docstring).

| Tiêu chí | Giá trị | Nguồn chính |
|---|---|---|
| TTFT kỳ vọng | p99 ≤ **2 s** | MLPerf Llama2-70B Server (§1.1) |
| TTFT chịu đựng (n) | p99 ≤ **10 s** | Nielsen 1993 / Miller 1968 (§1.2), CHI'26 (§1.3) |
| Hạn decode | **150 ms/token** | Cận trên tốc độ đọc của Brysbaert 2019 × token/từ đo trên Qwen3; Andes; luật thời gian đáp ứng (§2) |
| Tỉ lệ token đạt hạn (x) | p99 request có ≥ **90 %** token decode đạt hạn | Etalon (§3) |

Kết quả báo **hai** thông lượng tối đa (req/s, tìm nhị phân): (TTFT 2 s + decode) và (TTFT 10 s + decode), mỗi số kèm
± sai số. Cách tính sai số: chưa chốt.

**Cách tính "token đạt hạn" (theo Etalon §4.1, đã chốt):**
- Token decode thứ i có hạn `t_first + i·150 ms`.
- Token về sớm thì phần dư được giữ cho token sau.
- Token trễ thì đặt lại mọi hạn sau tính từ token đó, để một lần khựng chỉ tính là một lần trễ.
- Fluidity của request = số token đạt hạn / số token decode.

**Lựa chọn của ta (không lấy từ Etalon):**
- ~~Mốc tính hạn là `t_first` thực tế~~ (hết hiệu lực 2026-10-31). **Từ 2026-10-31 (người dùng, quy ước của ta):**
  token đầu ra lúc t < 2 s thì mốc là lúc đến + 2 s (giống D_p của Etalon với D_p = 2 s), phần dư dành cho token
  sau; t ≥ 2 s thì mốc là token đầu thực tế, không dư, hạn mỗi token tăng tuyến tính 150 → 200 ms khi t đi 2 → 10 s.
  200 ms = MLPerf Llama2-70B TPOT (§1.1) ≈ người đọc trung bình (§2.2, 198 ms). Lý do: output QA ~6 token biến một lần
  khựng 250 ms thành request trượt dù cả câu về trước 2 s (`682f7f0:reports/diag_a.md` §8). Căn cứ cho việc dùng phần dư:
  Andes §3.1 (token sớm hơn lịch không cải thiện trải nghiệm), §5 (token pacer).
- Phương án bị loại: xét từng khoảng giữa hai token ≤ 150 ms. Wang et al. (§3.2) cho rằng cách này quá chặt.

## 1. TTFT

### 1.1 MLPerf Inference (MLCommons): chính thức

Repo `mlcommons/inference` @ `3fbc329939999c13d0a7b5e67fb2092287e06047` (2026-09-02), `loadgen/mlperf.conf`:

```
117 llama2-70b.Server.ttft_latency = 2000
118 llama2-70b.Server.tpot_latency = 200
121 llama2-70b-interactive.Server.ttft_latency = 450
122 llama2-70b-interactive.Server.tpot_latency = 40
130 llama3_1-405b.Server.ttft_latency = 6000
131 llama3_1-405b.Server.tpot_latency = 175
135 llama3_1-405b-interactive.Server.ttft_latency = 4500
136 llama3_1-405b-interactive.Server.tpot_latency = 80
 83 *.Server.target_latency_percentile = 99
```

Repo `mlcommons/inference_policies` (nhánh master, đọc 2026-10-23), `inference_rules.adoc`:
- Dòng 267, Llama2-70b, OpenOrca: "Conversational category: TTFT/TPOT: 2000 ms/200 ms. Interactive category: TTFT/TPOT: 450 ms/40 ms."
- Dòng 268, Llama3.1-405B, "Subset of LongBench, LongDataCollections, Ruler, GovReport": "Server: TTFT/TPOT: 6000 ms/175 ms. Interactive: TTFT/TPOT: 4500 ms/80 ms."
- Chú thích ở dòng 270: TPOT "measures the average interval between all the tokens generated". Nghĩa là MLPerf
  lấy TPOT trung bình của từng request rồi mới lấy p99 trên các request. Ta làm khác ở §3.

Blog MLCommons:
- *Llama 2 70B: An MLPerf Inference Benchmark for Large Language Models* (2024-03):
  - "Using the typical human reading speed as a logical anchor, these latency constraints were set as" TTFT ≤ 2 s, TPOT ≤ 200 ms.
  - "A TPOT of 200 ms translates to a maximum allowed generation latency that maps to ~240 words per minute", "often cited as the average human reading speed".
- *MLPerf Inference v5.0 Advances Language Model Capabilities for GenAI* (2025-04):
  - Llama 3.1 405B: "a 99th percentile TTFT of 6 seconds" và TPOT p99 175 ms.
  - Lý do: "balance the demands of long-context processing with real-world usability"; "these thresholds reflect the computational challenges of deploying large models with long context".
  - Độ dài: "mean input/output context lengths of 9,400 and 680 tokens respectively".
  - Llama 2 70B ban đầu: "Server latencies were set, according to the usage models and hardware capabilities of the time".

**Nhận xét:** 6 s của MLPerf là ràng buộc benchmark có tính tới chi phí phần cứng, không phải giới hạn chịu đựng của
người dùng. Vì vậy ta không dùng nó cho n, chỉ giữ để đối chiếu: prompt của ta ~6K token, ngắn hơn mức 9.4K của MLPerf.

### 1.2 Nielsen 1993 (giới hạn 10 s): nguồn cho n

J. Nielsen, *Usability Engineering*, ch. 5 (1993); trang NN/g "Response Times: The 3 Important Limits":
- "10 seconds is about the limit for keeping the user's attention focused on the dialogue."
- Câu tiếp theo (diễn ý, chưa chép nguyên văn): chờ lâu hơn thì người dùng chuyển sang việc khác, nên hệ thống cần báo
  khi nào xong.
- Ngoài ra có hai mốc 0.1 s (cảm giác tức thì) và 1 s (không đứt mạch suy nghĩ).
- Nguồn gốc:
  - R. B. Miller, "Response time in man-computer conversational transactions", AFIPS Fall Joint Computer Conf., vol. 33, pp. 267–277, 1968.
  - S. K. Card, G. G. Robertson, J. D. Mackinlay, "The information visualizer: An information workspace", CHI '91, pp. 181–188.

### 1.3 Tan & Nov, CHI 2026: chatbot LLM, hỗ trợ n = 10 s

F. F.-Y. Tan, O. Nov (NYU Tandon), CHI '26, DOI 10.1145/3772318.3790716.
- Thiết kế: 240 người dùng nhận cùng câu trả lời sau 2, 9 hoặc 20 s.
- Kết quả, theo tin của NYU Tandon:
  - Hành vi (số lần hỏi, copy-paste) gần như không đổi giữa 2 s và 20 s.
  - Nhóm 2 s chấm câu trả lời kém chu đáo và kém hữu ích hơn.
  - Theo các bản tin thứ cấp, độ hữu ích cảm nhận đỉnh quanh 9 s; ở 20 s có người nghi mạng rớt.
- **Mới đọc qua tin của NYU và báo chí, chưa đọc bản ACM.** Phải đọc bản gốc trước khi trích chi tiết vào báo cáo.

### 1.4 Nguồn phụ (đối chiếu, không làm căn cứ chính)

- **Andes** (Liu, Chung, Wu, Lai, Lee, Chowdhury; arXiv 2404.16283 v2, 2024-12; preprint):
  - §2.2: TTFT trung bình 10.4 s "likely beyond the patience limit of most users".
  - Fig. 4: "TTFT target is set to 1.3 s, as recommended by Google for web page loading".
  - §6.1: TTFT mục tiêu = max(1 s, input/5000 token/s).
- **DistServe** (Zhong et al., OSDI '24; arXiv 2401.09670), Table 1:
  - Summarization OPT-66B LongBench: TTFT 15 s / TPOT 0.15 s.
  - Chatbot OPT-13B: 0.25 s / 0.1 s; OPT-175B: 4.0 s / 0.2 s.
  - Mức đạt SLO chính là 90 %. SLO do tác giả đặt "empirically".
  - Chatbot: TPOT 0.1 s là "above normal human reading speed".
- **Mooncake** (Qin et al., FAST '25; arXiv 2407.00079) §8.1.3: "the upper limit for the TTFT is set at 30 seconds,
  while the TBT threshold is capped at 0.1 seconds per token" (tải thật, prompt 16K–128K, P90).

## 2. Hạn decode 150 ms: bằng tốc độ đọc của người đọc nhanh

### 2.1 Tốc độ đọc

- **Brysbaert 2019:** M. Brysbaert, "How many words do we read per minute? A review and meta-analysis of reading
  rate", *Journal of Memory and Language* 109, 104047 (2019-12; DOI kiểm qua Crossref). Abstract (preprint, đọc
  nguyên văn):
  - "the average silent reading rate for adults in English is 238 words per minute (wpm) for non-fiction and 260 wpm
    for fiction" (190 nghiên cứu, 18 573 người).
  - "For silent reading of English non-fiction most adults fall in the range of 175 to 300 wpm; for fiction the range
    is 200 to 320 wpm."
  - Bài không cho biết 300/320 wpm ứng với phân vị nào; chỉ ghi "most adults".
- **MLCommons** (§1.1): 200 ms ≈ ~240 wpm, tức đặt theo người đọc **trung bình**. Các bài MLPerf mới đã chặt hơn:
  `mlperf.conf` @ `3fbc329`, Llama3.1-8B Server TPOT 100 ms, DeepSeek-R1 Server 80 ms, GPT-OSS-120B Server 80 ms.
- **Etalon §2.2:** "the average English reading speed is 250 words per minute", quy ra ~6 token/s.
- **Andes Fig. 2:** quy đổi "one word as 1.3 tokens on average", dẫn bài help của OpenAI về tokenization.

### 2.2 Token/từ của Qwen3: số đo của ta

`results/slo_tok_per_word/` (laptop, CPU, script `bench/serving/tok_per_word.py`, 2026-10-23). Từ = tách theo khoảng trắng.
Đếm trên đáp án tham chiếu:

| Bộ | Đáp án | Từ | Token | Token/từ |
|---|---|---|---|---|
| MuSiQue | 150 | 400 | 693 | 1.732 |
| 2WikiMQA | 200 | 454 | 848 | 1.868 |
| SAMSum | 200 | 4 167 | 5 286 | 1.268 |
| MultiNews | 60 | 13 091 | 16 695 | 1.275 |

**Quy đổi:** TPOT = 60 / (wpm × token/từ).

| wpm (Brysbaert) | Văn xuôi (1.27) | Đáp án QA ngắn (1.73–1.87) |
|---|---|---|
| 238 (trung bình) | 198 ms | 135–146 ms |
| 300 (cận trên, phi hư cấu) | 157 ms | 107–115 ms |
| 320 (cận trên, hư cấu) | 148 ms | 100–108 ms |

### 2.3 Vì sao đặt hạn bằng tốc độ đọc, không nhanh hơn

**Sinh nhanh hơn tốc độ đọc không có ích cho người dùng.** Andes (arXiv 2404.16283 v2, đọc nguyên văn):
- §2.1: "a TDS faster than the user's consumption speed does not improve user experience".
- §3.1: "Delivering tokens earlier than the ideal timeline does not improve user experience, as users cannot consume
  text faster".
- §5: client có "token pacer" để "temporarily buffers excess tokens".

**Mô hình closed-loop (định tính).** E. D. Lazowska, J. Zahorjan, G. S. Graham, K. C. Sevcik, *Quantitative System
Performance* (Prentice-Hall, 1984), ch. 3 "Fundamental Laws", §3.3: từ Little's law có "N = X(R + Z)", tức "The
Response Time Law: R = N/X − Z" (N người dùng, X thông lượng, R thời gian đáp ứng, Z thời gian nghĩ).
- Một chu kỳ của mỗi người dùng ≈ TTFT + max(thời gian sinh, thời gian đọc) + thời gian nghĩ.
- Hạn nhanh hơn tốc độ đọc: chu kỳ không ngắn lại, nên người dùng không gửi request sau sớm hơn, còn GPU phải giữ dư
  công suất.
- Hạn chậm hơn tốc độ đọc: chu kỳ dài thêm đúng bằng thời gian chờ chữ. Hệ có vẻ phục vụ được nhiều người hơn, nhưng
  là nhờ bắt người dùng chờ.
- ⇒ Điểm cân bằng là hạn bằng tốc độ đọc.
- Phép đo của ta là open-loop (Poisson, `bench/serving/serve2a.py`; MLPerf Server cũng vậy), nên thông lượng đo được luôn tăng
  khi nới hạn. Hạn vì vậy phải đặt theo trải nghiệm người dùng như trên, không đặt bằng cách tối ưu thông lượng.
- Không mô hình thời gian đọc trong tải: người dùng quyết định 2026-10-23, vì khó đo và nhiễu cao.

### 2.4 Chọn người đọc nào

- TTFT và tỉ lệ token đạt hạn đều lấy p99, tức bảo vệ phần đuôi, nên hạn decode cũng phủ người đọc nhanh: cận trên
  300–320 wpm × 1.27 token/từ = 148–157 ms ⇒ **150 ms** (6.7 token/s).
- Phương án bị loại:
  - 200 ms (người đọc trung bình): người đọc nhanh hơn trung bình sẽ đuổi kịp dòng chữ.
  - 100 ms (phủ cả đáp án QA ở 300–320 wpm): chưa có nguồn về tốc độ đọc tên riêng.
- **Giới hạn đã biết:**
  - Với đáp án QA toàn tên riêng (1.7–1.9 token/từ), 150 ms ≈ 2.4–2.6 từ/s ≈ 140–155 wpm.
  - Brysbaert đo trên văn xuôi; tốc độ đọc tên riêng/số chưa có nguồn.
  - Phân vị của 300–320 wpm cũng chưa có nguồn.

## 3. x = 90 %: tỉ lệ token đạt hạn

- **Etalon:** A. Agrawal, A. Agarwal, N. Kedia, J. Mohan, S. Kundu, N. Kwatra, R. Ramjee, A. Tumanov, "Etalon:
  Holistic Performance Evaluation Framework for LLM Inference Systems", arXiv 2407.07000 v2 (2024-08-30), Microsoft
  Research India + Georgia Tech. **Preprint; chưa tìm thấy bản đã qua bình duyệt.**
  - §1: "setting token-level deadlines and measuring the fraction of deadlines met within a request".
  - Fig. 3: "we enforce that 99% of the requests meet deadlines at least 90% of the time".
  - §4.2: "99% of the requests have their fluidity-index of at-least 0.9".
  - §5.2: "99% of requests should have less than 10% deadline miss rate with 25ms target TBT".
  - §4.1: sau khi trễ "we reset the deadlines for all subsequent tokens"; Fig. 4: "If a token is produced before the
    set deadline, the slack is carried forward".
  - §3.1, phê phán TPOT trung bình: "This normalization can mask the jitters that occur as intermittent stalls";
    Fig. 3: "Naively normalizing total decode latency in TPOT, hides these latency spikes".
  - §4.1: hạn TBT tùy ứng dụng: 25 ms (chat, nghiêm), 50 ms, 100 ms (nới).
- **Wang et al.**, "Revisiting SLO and Goodput Metrics in LLM Serving" (v2: "Revisiting Service Level Objectives and
  System Level Metrics in Large Language Model Serving"), arXiv 2410.14257, Nanjing Univ. + Alibaba; preprint.
  - TPOT trung bình quá lỏng vì che được lần khựng giữa chừng.
  - Xét từng TBT thì quá chặt vì người dùng còn chữ trong bộ đệm.
  - Đây là căn cứ chọn hạn có tích lũy thay vì xét từng khoảng.
  - **Mới đọc abstract/tóm tắt, chưa đọc toàn văn.**

**Giới hạn đã biết:** QA có max_tokens 32 (`data/quality/musique.jsonl`, trường `max_tokens`), tức ≤ 31 token decode.
Với x = 90 %, mỗi request chỉ được trễ tối đa 3 token, nên tiêu chí khá thô.

## 4. Chưa làm

- Sửa `bench/serving/serve2a.py --slo` theo hai ngưỡng TTFT và fluidity (hiện đang dùng TTFT/TPOT trung bình p99 kiểu MLPerf).
- Cách tính ± sai số cho nghiệm tìm nhị phân.
- Đọc toàn văn CHI'26 (§1.3) và Wang et al. (§3) trước khi trích vào báo cáo chính.

## Liên kết

- MLPerf: https://github.com/mlcommons/inference/blob/3fbc329939999c13d0a7b5e67fb2092287e06047/loadgen/mlperf.conf ·
  https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc
- MLCommons: https://mlcommons.org/2024/03/mlperf-llama2-70b/ · https://mlcommons.org/2025/04/llm-inference-v5/
- Nielsen: https://www.nngroup.com/articles/response-times-3-important-limits/
- Brysbaert 2019: https://doi.org/10.1016/j.jml.2019.104047 (bản PDF: https://reader.ku.edu/sites/reader/files/2024-01/How%20many%20words%20do%20we%20read%20per%20minute%20(1).pdf)
- CHI'26: https://dl.acm.org/doi/full/10.1145/3772318.3790716 · https://engineering.nyu.edu/news/why-faster-ai-isnt-always-better
- Etalon: https://arxiv.org/abs/2407.07000 · Andes: https://arxiv.org/abs/2404.16283 · Wang et al.: https://arxiv.org/abs/2410.14257
- Lazowska et al. 1984, ch. 3 (bản tác giả công bố): https://homes.cs.washington.edu/~lazowska/qsp/Images/Chap_03.pdf
- DistServe: https://arxiv.org/abs/2401.09670 · Mooncake: https://arxiv.org/abs/2407.00079
