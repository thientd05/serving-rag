# Khảo sát dòng model thay Qwen3-30B-A3B cho CacheBlend trên 1×L4 (2026-10-16, TẠM LƯU)

**Quyết định của người dùng (2026-10-16 21:10):** thử các phương pháp khác trên Qwen3 trước. Hướng đổi model tạm lưu ở
đây; Gemma 4 26B-A4B là ứng viên duy nhất đáng thử trong tương lai. Mọi số dưới đây là số tác giả/bên thứ ba công bố hoặc
ước tính bằng công thức (ghi rõ), **chưa đo trên máy của ta**.

## 1. Vì sao đổi model không phải đòn bẩy đầu tiên

CacheBlend làm tụt chất lượng ở mọi dòng model đã được công bố, không riêng Qwen3:
- [2603.20218] (Hình 2, r = 15%): Llama3.1-8B, Qwen3-8B, Mistral-7B-v0.3 đều kém full prefill 7–18%.
- [ProphetKV 2602.02579] (Bảng 1, LongBench TB, r = 20%): Llama-3.1-8B 50.2 → 39.8; Qwen2.5-14B 54.9 → 35.4;
  Qwen3-14B 61.1 → 50.2. ProphetKV đưa cả ba về 96–101% full.
- [2609.31415]: phương pháp tốt nhất đổi theo model; không có chiến lược nào bền vững qua mọi model.
- Số của ta: Mistral-7B-v0.2 đạt ≤ 0.02 ở r = 0.16 nhưng F1 nền thấp (0.300 / 0.235 so với Qwen3 0.345 / 0.381) —
  có thể là ngoại lệ (`reports/p2_diagnosis.md` §6).

⇒ Đổi model nâng chất lượng tuyệt đối, không xóa cái giá của CacheBlend; nâng cấp phương pháp tác động lên mọi model.

## 2. Gemma 4 26B-A4B: ứng viên để thử sau

**Vì sao đáng thử (chất lượng RAG, bên thứ ba):**
- Artificial Analysis, chế độ non-reasoning [AA]: AA-LCR (suy luận ngữ cảnh dài) 42% so với Qwen3-30B-A3B-2507 26%;
  AA-Omniscience −62 so với −66.
- FACTS Grounding 80.9%, dẫn nhóm open-weight (snapshot Kaggle do kết quả tìm kiếm trích, chưa tự mở leaderboard; Qwen3
  không có trên bảng) [FACTS].
- Một nghiên cứu RAG (7/2026) thấy Gemma 31B là generator trung thực nhất trong số họ thử (5.6% hallucination) [2607.24663].

**Triển khai được không (kiểm từ source/HF, 2026-10-16):**

| Thành phần | Trạng thái | Căn cứ |
|---|---|---|
| vLLM 0.31 | có `Gemma4ForCausalLM` | vLLM v0.31.0 `model_executor/models/gemma4.py`, `registry.py:111,418` |
| INT4 W4A16 | `amd/gemma-4-26B-A4B-it-w4a16-llmcompressor` (compressed-tensors, g64, 15.66 GB); AWQ `cyankiwi/...-AWQ-4bit` 17.19 GB; Google QAT q4_0 | HF API |
| LMCache lưu/nạp KV có sliding window | có | LMC v0.5.6 `integration/vllm/kv_cache_groups.py:74-130`, `lmcache_mp_metadata.py:278` |
| LMCache CacheBlend | **không**, phải tự viết model layerwise | LMC `v1/compute/models/` chỉ có `llama.py`, `qwen3.py` |
| Attention head 512 (layer global) trên sm_89 | FlashAttention chỉ qua FA4 (không có trên L4) ⇒ FlashInfer/Triton | vLLM `v1/attention/backends/flash_attn.py:421-427`, `flashinfer.py:511` |

Phải tự viết cho CacheBlend: QK-norm + V-norm, `scaling = 1.0` (`gemma4.py:398-447`); hai kiểu RoPE (sliding θ = 1e4
xoay đủ; global θ = 1e6, partial 0.25, "proportional") nên bước sửa RoPE khi ghép chunk phải xử lý cả hai; mask sliding
window 1024 trong attention của blend; K = V ở layer global (head 512, 2 KV head); MLP dense + MoE song song mỗi layer;
softcap logit 30; layout KV hai nhóm head_dim (nối A7).

**Ước tính từ `config.json` chính thức** (`results/model_survey/gemma-4-26B-A4B-it.config.json`; Qwen theo PLAN.md H1/H2):

| Tiêu chí | Gemma 4 26B-A4B | Qwen3-30B-A3B |
|---|---|---|
| Layer | 30 (25 sliding 1024 + 5 global) | 48 full |
| Tham số active không embedding | ≈ 3.08B | 2.73B |
| FLOP prefill/token ở N = 3.1K (2·active + attention) | ≈ 6.8 GFLOP | ≈ 6.7 GFLOP |
| Byte expert INT4 đọc mỗi lượt | ≈ 12.1 GB | ≈ 14.9 GB |
| KV/token lưu đủ để dùng lại | ≈ 220 KiB | 96 KiB |
| KV trên GPU mỗi request 3.1K (vLLM giữ 1024 cho sliding) | ≈ 260 MiB | ≈ 300 MiB |
| Trọng số INT4 | 15.66 GB (có vision tower) | 16.67 GB |
| Từ vựng | 262K | 151K |

- Thông lượng full recompute theo lý thuyết: ngang nhau ở prompt 3K (FLOP/token chênh ~1–2%), Gemma lợi khi prompt dài
  (sliding window). Decode ngang (đọc trọng số tương đương).
- Blend: Gemma lợi ở byte expert (−19%) và số layer (overhead B13 theo layer); thiệt ở KV 2.3× (kho CPU chứa ít chunk
  hơn 2.3×; nạp vẫn rẻ hơn tính lại 5–18×).
- Rủi ro (giả thuyết): Gemma 4 cũng có QK-norm (+ V-norm, scale 1.0), đúng các đặc điểm ta nghi khiến Qwen3 nhạy với sai
  lệch K (`p2_diagnosis.md` §9) ⇒ có thể chịu cái giá CacheBlend tương tự. Hiệu suất kernel trên L4 (head 512 qua
  FlashInfer/Triton; Marlin MoE với intermediate 704, g64) chưa biết. Một paper ghi sliding window (Gemma) là ngoại lệ
  khi ghép/sửa KV, cần giữ đủ KV từng token để mask áp window [2606.17107].

**Phép thử tối thiểu khi quay lại hướng này** (~1 h L4, không cần code CacheBlend): full recompute Gemma 4 trên harness
MuSiQue/2Wiki của ta, so ghép cặp với Qwen3 (F1 0.345 / 0.381), đo cả TTFT đơn lẻ và theo lô (`bench/quality/quality.py --batch`).
Quy tắc quyết định:
- Gemma full < Qwen blend r = 0.16 (0.278 / 0.341) ⇒ bỏ (kể cả blend không mất gì cũng không thắng).
- Ngang Qwen full (CI ghép cặp chứa 0) ⇒ ưu tiên thấp.
- Hơn Qwen full rõ ⇒ port CacheBlend.
- Thông lượng full kém Qwen > ~20% ⇒ bỏ bất kể chất lượng.

**Kết quả phép thử (2026-10-17, vast 56405647, L4 Brazil, PCIe 26.7 GB/s; `results/quality_gemma4/`, job
`scripts/jobs/run_gemma.sh`, ~$0.20 credit):** checkpoint `amd/gemma-4-26B-A4B-it-w4a16-llmcompressor`, vLLM 0.31.0 tự chọn
`TRITON_ATTN` (không có FA4 trên sm_89, `vllm/model_executor/models/config.py:263-268`); Qwen dùng FlashAttention. Prompt
Gemma khớp chat template chính thức ở cả 350 câu (kiểm trên laptop). Qwen = full_sep trên vast 56083610 (không chạy lại:
TTFT full của Qwen lệch ~2% giữa hai host 56083610/56133769 trên cùng 60 request).

| | Gemma 4 full | Qwen3 full | Gemma − Qwen (bootstrap 95% ghép cặp) |
|---|---|---|---|
| F1 MuSiQue (150) | 0.312 | 0.345 | −0.033 [−0.093, +0.025] |
| F1 2Wiki (200) | 0.318 | 0.381 | −0.063 [−0.118, −0.006] |
| TTFT trung vị, batch 1 | 0.66 s | 0.52 s | ×1.27 (p10–p90 1.24–1.30) |
| TTFT trung vị batch 2 / 6 / 10 (2Wiki 60) | 1.28 / 3.33 / 3.33 s | 1.01 / 2.49 / 2.59 s | ×1.27 / 1.34 / 1.28 |

- Gemma trả lời kiểu "Not mentioned in the passages" ở 134/350 câu (Qwen 17/350; regex trên output). Ở các câu Gemma có
  trả lời, F1 Gemma 0.482 / 0.534 so với Qwen 0.432 / 0.509 trên cùng câu. Giả thuyết (chưa kiểm): Gemma bám ngữ cảnh chặt
  hơn với prompt QA của CB; giám khảo LLM **chưa chạy** cho Gemma.
- **Quyết định theo quy tắc:** TTFT/thông lượng full kém Qwen 27–34% (> 20%) ⇒ **bỏ**; 2Wiki Gemma full 0.318 < Qwen blend
  r = 0.16 (0.341) cũng ⇒ bỏ. Hệ quả: không port CacheBlend sang Gemma 4.

**Giám khảo LLM (2026-10-17; 196 cặp mới, 2 subagent, `results/judge/out/new_2_{0,1}.jsonl`, rubric `RUBRIC.md`; còn lại
dùng lại phán quyết cũ cùng khóa).** Từ chối = output gốc dòng đầu khớp regex "not mentioned / do(es) not say / not
provided…" — **không** dùng nhãn `a` của giám khảo, vì `parse_generation` (`bench/metrics.py:13-19` = CB `utils.py:18-24`)
rút "Not mentioned…" thành "No" nên giám khảo thấy "No". Đã kiểm: không lời từ chối nào được tính đúng ở câu yes/no.
Chấm thêm theo CRAG (arXiv 2406.04744 §4.1–4.2: đúng +1, "không biết" 0, sai −1; truthfulness = accuracy − tỉ lệ sai).

| | MuSiQue Qwen | MuSiQue Gemma | 2Wiki Qwen | 2Wiki Gemma |
|---|---|---|---|---|
| F1 | 0.345 | 0.312 | 0.381 | 0.318 |
| Giám khảo: đúng (từ chối = sai) | 0.320 | 0.313 | 0.375 | 0.300 |
| Từ chối | 4.7% | 35.3% | 4.5% | 41.0% |
| Trả lời sai | 63.3% | 33.3% | 58.0% | 29.0% |
| Đúng trong số câu có trả lời | 0.336 | 0.485 | 0.393 | 0.508 |
| CRAG truthfulness | −0.313 | −0.020 | −0.205 | +0.010 |

- Ghép cặp giám khảo (Gemma − Qwen): MuSiQue mất 14 / được 13 (9 trong 14 câu mất là do Gemma từ chối), Δ −0.007
  [−0.073, +0.060], McNemar p = 1.0; 2Wiki mất 29 (20 do từ chối) / được 14, Δ −0.075 [−0.140, −0.010], p = 0.032.
- CRAG truthfulness Gemma − Qwen: +0.293 [+0.160, +0.427] / +0.215 [+0.090, +0.340].
- Đáp án chuẩn có nguyên văn trong 6 chunk chỉ ở 91/150 (MuSiQue) và 91/200 (2Wiki) câu (so chuỗi đã chuẩn hóa: cận dưới,
  lỡ yes/no và ngày viết khác dạng). Trong các lần Gemma từ chối, đáp án có nguyên văn trong chunk ở 30/53 và 25/82 câu
  (có chuỗi chưa chắc đủ chuỗi suy luận nhiều bước).
- Đọc: với tiêu chí của paper (F1, từ chối = sai) Gemma ngang (MuSiQue) hoặc kém (2Wiki); với tiêu chí phạt câu bịa (CRAG)
  Gemma tốt hơn rõ vì Qwen trả lời sai ~60% câu thay vì từ chối. Quy tắc tốc độ (> 20% chậm) vẫn loại Gemma.

## 3. Các dòng bị loại ngay

| Model | Lý do loại | Căn cứ |
|---|---|---|
| Qwen3.5 / Qwen3.6-35B-A3B | Kiến trúc lai, đa số layer `linear_attention`: không có KV theo token | CLAUDE.md (config HF, kiểm 2026-10-15) |
| Nemotron 3 Nano | Phần lớn Mamba-2 | CLAUDE.md |
| Mistral Small 4 | 119B MoE (6.5B active), không vừa 1×L4 24 GB | [Mistral Small 4] |
| Gemma 4 31B | Dense ~31B: INT4 ~17 GB còn ~4 GB cho KV; prefill ~9× FLOP của Qwen3 (ước tính 2·31B/2·3.3B); AA ghi "active 3.3B" mâu thuẫn với dense, cần kiểm | [AA 31B] |
| gpt-oss-20b | Chỉ có chế độ reasoning: thời gian tới token trả lời đầu 9.4 s (high) [AA gpt-oss]; RAG output ngắn nên token suy nghĩ lấn át. Chưa kiểm MXFP4 trên sm_89 và LMCache. (Điểm hay đáng nhớ: sink học sẵn mỗi head [2508.10925], có thể tránh sink giả đầu chunk — giả thuyết) | |
| Ministral 3 14B, Mistral Small 3.2 24B | Dense: prefill ~4–7× FLOP của Qwen3 (ước tính); không có bằng chứng RAG vượt Qwen3; Mistral-7B-v0.3 cũng tụt với CacheBlend [2603.20218] | [Ministral 3] |
| Llama-3.1-8B | Dense 8B (~2.4× FLOP); tụt ~10 điểm LongBench với CacheBlend [ProphetKV] | |
| Họ cần fine-tune để chịu được ghép KV (Attuner, KV Packet, SemPIC, Block-attention+CB) | Cần huấn luyện; fine-tune 30B không khả thi trên L4 với ngân sách hiện tại | [2609.36722], [2604.13226], [2609.09768] |

## 4. Fine-tune để chịu được ghép KV: bằng chứng (đọc bản HTML đầy đủ, 2026-10-17) — PHƯƠNG ÁN TIỀM NĂNG, TẠM LƯU

Số dưới đây là **số của tác giả**, chưa đo trên máy của ta.

| Paper | Huấn luyện gì | Model | Kết quả chính |
|---|---|---|---|
| Attuner [2609.36722] Bảng 2 | LoRA chỉ ở q_proj (< 0.05% tham số), chưng cất từ full prefill; KV cache giữ nguyên, **không tính lại** | Qwen3-4B, Qwen3-8B | MuSiQue F1: 4B full 61.01 / CacheBlend 54.82 / Attuner 58.06; 8B full 63.28 / CacheBlend 58.12 / Attuner 61.22. Ablation 4B: 8 192 mẫu ⇒ 61.15 (≈ full). Ngoài miền (TheoremQA, CHAMP): 4B 68.49 so với full 70.14 |
| KV Packet [2604.13226] §3.2, Bảng 1 | 8+8 vector soft-token, model đóng băng, 256–512 mẫu, 1×A100 | Llama-3.1-8B, Qwen3-4B | Không có bảng so full/CacheBlend (chỉ hình, Fig. 3); Llama MuSiQue 0.01 (không tính lại) → 0.43 |
| Block-attention [2409.15355] Bảng 1 | fine-tune **toàn bộ** model, ~20K mẫu RAG + Tulu-3, 8×H20 | Tulu3-8B | TB 4 bộ: full 71.3, ghép không FT ~50.0, FT 70.0; nhưng HumanEval 65.2 → 59.1, BBH 68.5 → 65.3 (Bảng 2) |
| FT + tính lại [2609.09768] Bảng 3 | Block-attention FT + tính lại 15% kiểu CacheBlend, 4×H200 ~5 h | Llama-3.1-8B | 2Wiki EM: full 79.5, CacheBlend 15% 65.9, FT+15% 70.8 ⇒ vẫn kém full ~9 điểm |

Nhận xét:
- Bằng chứng mạnh nhất cho ta là Attuner: cùng họ Qwen3, cùng bộ MuSiQue, thu hẹp phần lớn khoảng cách (8B: mất 5.2 → 2.1 F1).
  Nhưng MuSiQue là **trong miền** (adapter học trên tập train MuSiQue) và dùng giao thức chỉ đưa tài liệu đúng; ngoài miền
  chỉ lấy lại ~3 điểm. Một paper, chưa thấy bên khác lặp lại.
- Không paper nào thử model MoE 30B, model lượng tử INT4, hay GPU 24 GB. Fine-tune toàn bộ model (Block-attention) làm
  đổi chất lượng ở tác vụ khác và cần GPU lớn.
- Khả thi trên cấu hình của ta: **giả thuyết, chưa kiểm.** Cần (1) lan truyền ngược qua trọng số INT4 MoE (Marlin của vLLM
  chỉ cho suy luận), (2) vLLM 0.31 phục vụ LoRA trên Qwen3-MoE với Marlin MoE, (3) GPU huấn luyện (ít nhất một lần thuê
  GPU lớn hơn L4).

**Ước tính thời gian/tiền cho Attuner trên 1×L4 (ƯỚC TÍNH, chưa đo, 2026-10-17).** Attuner chỉ gắn adapter cho token
không nằm trong cache; cache do model gốc tạo; loss KL trên các vị trí câu trả lời do teacher (full prefill) sinh
[2609.36722 §3, Phụ lục A.2]. Paper không báo GPU-giờ. Dữ liệu: 8 192 mẫu MuSiQue, 1 epoch (ablation Fig. 7); 1 024 mẫu
đã lấy lại ~60% khoảng cách (4B: 48.70 → 56.40, full 61.01).

| Bước | Công thức / căn cứ | Ước tính cho 8 192 mẫu |
|---|---|---|
| Teacher: full prefill + sinh câu trả lời trong vLLM | 8 192 / capacity full ≥ 0.90 req/s (Fig. 14 tối thiểu của ta, chưa bão hòa; `archive/lmcache_proto/reports/phase1_summary.md:70`, `archive/lmcache_proto/reports/bottlenecks.md:42`) | ≤ ~2.5 h |
| Student: KV từng chunk bằng model gốc (không gradient) | ~1 full prefill/mẫu: 0.52 s trong vLLM (`p2_cost.md` §1); framework có backward (HF eager) chậm hơn 2–10× (giả thuyết) | 1.2–12 h |
| Student: forward + backward qua ~100 token câu hỏi/đáp án | MoE ~100 token đọc gần đủ 14.9 GB expert INT4 mỗi lượt (bảng §2) ÷ 231 GB/s (đo, CLAUDE.md) ≈ 65 ms; backward ~2× ⇒ ≥ 0.2 s; HF eager 0.5–3 s (giả thuyết) | 0.5–7 h |
| Viết và gỡ lỗi code huấn luyện trên GPU thật | kinh nghiệm engine của ta (giả thuyết) | 2–5 h |
| Đánh giá 350 câu | như các vòng trước | ~1 h |

Tổng ~7–27 h L4 ⇒ ~$3–11 ở $0.41/h on-demand (máy 56264537), ~$1–8 ở $0.14–0.31/h interruptible
(`results/2026-10-15_vast_search.txt`). Với 1 024 mẫu: khoảng 1/8 phần huấn luyện ⇒ ~4–8 h (phần lớn là gỡ lỗi).
Rủi ro chính (chưa kiểm): (1) backward qua INT4 MoE: Marlin chỉ suy luận; QLoRA NF4 (bitsandbytes) lại khác lượng tử
đang phục vụ; (2) HF eager chạy MoE 128 expert có thể chậm hơn dải trên; (3) không thể lưu KV của 8 192 mẫu
(~300 MB/mẫu = 96 KiB × 3.1K token ⇒ ~2.4 TB), phải tính lại mỗi bước.

## Nguồn

- [2603.20218] An experimental study of KV cache reuse strategies in chunk-level caching systems, https://arxiv.org/pdf/2603.20218
- [ProphetKV 2602.02579] https://arxiv.org/abs/2602.02579v3
- [2609.31415] Evaluating the accuracy of KV cache reuse techniques, https://arxiv.org/html/2609.31415
- [2606.17107] Models Take Notes at Prefill, https://arxiv.org/html/2606.17107v1
- [2607.24663] Corrective agentic hybrid RAG, https://arxiv.org/pdf/2607.24663
- [AA] https://artificialanalysis.ai/models/comparisons/gemma-4-26b-a4b-non-reasoning-vs-qwen3-30b-a3b-2507
- [AA 31B] https://artificialanalysis.ai/models/comparisons/gemma-4-31b-non-reasoning-vs-qwen3-30b-a3b-2507
- [AA gpt-oss] https://artificialanalysis.ai/models/comparisons/gpt-oss-20b-vs-qwen3-30b-a3b-2507
- [FACTS] https://www.kaggle.com/benchmarks/google/facts-grounding
- [2508.10925] gpt-oss model card, https://arxiv.org/pdf/2508.10925
- [Mistral Small 4] https://lucaberton.com/blog/mistral-small-4-119b-moe-2026/
- [Ministral 3] https://charonhub.deeplearning.ai/mistral-uses-cascade-distillation-on-mistral-3-to-build-ministral-family/
- [2609.36722] Attuner, https://arxiv.org/html/2609.36722v1 · [2604.13226] KV Packet, https://arxiv.org/html/2604.13226 · [2609.09768] Fine-tune + recompute, https://arxiv.org/html/2609.09768
- [2409.15355] Block-attention, https://arxiv.org/html/2409.15355v5
- Gemma 4 config (secondary, đã đối chiếu với config chính thức): https://kaitchup.substack.com/p/gemma-4-31b-and-26b-a4b-architecture
