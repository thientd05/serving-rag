# Trộn prompt theo tỉ lệ thực tế: nguồn và số liệu (2026-10-31, đề xuất, chưa chốt)

Người dùng hỏi: thay vì chọn một độ dài prompt, có thể trộn các loại theo tỉ lệ của một hệ RAG thật không.

## Nguồn: RAGPulse

- Z. Wang, Y. Hu, J. Ye, Z. Chang, J. Yu, Y. Deng, K. Li (Tianjin University), "RAGPulse: An Open-Source RAG Workload
  Trace to Optimize RAG Serving Systems", arXiv 2511.12979 v1 (2025-11-17). **Preprint.**
- Trace thật từ hệ hỏi đáp chính sách của một trường đại học (Twen.ai, >40 000 người dùng, từ 2024-04). Model sinh:
  Qwen3-235B-A22B-Instruct-2507; LangChain + Qdrant (§5.1).
- Dữ liệu: github.com/flashserve/RAGPulse @ `7da286b`, `data/0_trace.jsonl` (34 987 request, sáu tuần theo README),
  `data/2_passages.jsonl`; giấy phép MIT. Bản tải: `data/raw/ragpulse/`.
- Paper §3.1: "input token lengths primarily cluster around 3500 tokens, while output token are concentrated around
  500 tokens" (Fig. 2).

## Số đếm của ta

Script `bench/serving/ragpulse_stats.py`, kết quả `results/ragpulse_stats_2026-10-31.txt`. Số đoạn = `len(passages_ids)`.

| Số đoạn tài liệu / request | Tỉ lệ (mọi request) | Tỉ lệ (request có ≥ 1 đoạn) |
|---|---|---|
| 0 (không truy xuất) | 25.9 % | — |
| 6 | 37.4 % | 50.5 % |
| 12 | 30.7 % | 41.4 % |
| 1–5, 7–11, 13 | 6.0 % | 8.1 % |

- Token/đoạn: TB 243, p50 257, tối đa 512. Của ta: chunk 512 token (CacheBlend §7.1), MuSiQue top-6 ≈ 2 780 token
  prompt ⇒ ≈ 450 token/đoạn.
- input_length: TB 3 647, p50 3 336, p90 5 509, p99 11 822.
- **output_length: TB 359, p50 309, p90 674.** Của ta (QA "trả lời trong 5 từ", CacheBlend): TB 6–7 token.

## Giới hạn

- Một hệ duy nhất (đại học Trung Quốc, có lịch sử hội thoại và tìm web); chưa tìm được trace RAG công khai thứ hai
  (một lượt tìm web 2026-10-31).
- Đoạn của RAGPulse ngắn hơn đoạn của ta khoảng 2 lần; khớp theo số đoạn khác với khớp theo số token.

## Tìm bộ "tải thật + chữ thật" (2026-10-31, hai lượt tìm web)

- Không tìm thấy bộ công khai nào có cả tải thật lẫn chữ thật cho RAG. Các trace thật đều bỏ chữ vì quyền riêng tư:
  RAGPulse (hash), Mooncake (hash), Azure 2023 (chỉ độ dài), Chutes (ẩn danh), TraceLab (bỏ chữ). WildChat /
  LMSYS-Chat-1M có chữ và thời điểm nhưng là chat, không phải RAG. FreeInference ghi "planned" cho bộ có chữ.
- RAGPulse đã có bản qua bình duyệt: "RAGPulse: A Real-World RAG Workload Capturing Authentic Temporal Reuse Patterns
  for Efficient Serving", Findings of EMNLP 2026 (aclanthology.org/2026.findings-emnlp.335); trang ACL ghi 134K
  request trong 389 ngày. Repo ta tải (`7da286b`) có 34 987 request.

## Kiểm: chữ ngẫu nhiên có chạy nhanh như chữ thật không (2026-10-31, máy 139089 HK, instance 58495942)

`bench/serving/text_ab.py`, `results/text_ab/20261031T071934-99eaa841fd57-6088.jsonl`, log `logs/tune/textab.log`. 64 prompt
MuSiQue top-6 thật vs 64 prompt token ngẫu nhiên cùng độ dài; batch 8; 3 lần lặp; xen kẽ; APC tắt.

| Pha | Chữ thật (trung vị) | Ngẫu nhiên (trung vị) | Ngẫu nhiên / thật, theo cặp (p10 / trung vị / p90) |
|---|---|---|---|
| Prefill (max_tokens 1) | 3.836 s | 3.812 s | 0.991 / 0.995 / 0.997 |
| Prefill + 256 token decode | 12.283 s | 10.255 s | 0.811 / 0.840 / 0.859 |

- Prefill: như nhau (chênh < 1 %).
- Decode: ngẫu nhiên **nhanh hơn**. Trừ phần prefill (*ước tính*: 12.28 − 3.84 = 8.45 s vs 10.26 − 3.81 = 6.44 s):
  decode chữ ngẫu nhiên mất ~0.76 lần thời gian của chữ thật.
- Giả thuyết cơ chế (chưa kiểm): decode bị giới hạn bởi việc đọc trọng số expert; trên prompt ngẫu nhiên, các token
  sinh ra (có thể lặp lại) dồn vào ít expert khác nhau hơn, nên mỗi bước đọc ít trọng số hơn.
- Hệ quả: đo trên RAGPulse chữ ngẫu nhiên **đánh giá cao thông lượng** ở tải nặng phần decode như RAGPulse.

### Lần 2: thêm chữ tiếng Anh ghép (2026-10-31, cùng máy, exp `text_ab2`, log `logs/tune/textab.log`)

| Pha | Thật (trung vị) | Ngẫu nhiên / thật (p10 / tv / p90) | Tiếng Anh ghép / thật (p10 / tv / p90) |
|---|---|---|---|
| Prefill | 3.795 s | 0.992 / 0.994 / 0.999 | 0.992 / 0.994 / 1.000 |
| Prefill + 256 decode | 12.267 s | 0.810 / 0.844 / 0.862 | 1.012 / 1.041 / 1.073 |

- Kết quả lần 1 về token ngẫu nhiên lặp lại (0.844 so với 0.840).
- Tiếng Anh ghép: decode **chậm hơn** chữ thật một chút. Ước tính phần decode = tổng − prefill: (12.807 − 3.766) /
  (12.267 − 3.795) ≈ 1.07. Tức sai lệch còn ~4–7 % và theo hướng **thận trọng** (đánh giá thấp thông lượng), so với
  token ngẫu nhiên ~16–24 % theo hướng lạc quan. Dùng tiếng Anh ghép cho tune (`tune_full3`).

### Lần 2: thêm chữ tiếng Anh ghép (text_ab2, 2026-10-31, cùng máy)

`results/text_ab2/20261031T075951-99eaa841fd57-8235.jsonl`. "english" = đoạn token cắt từ dòng chữ Wikipedia
(`bench/serving/build_english_stream.py`), cùng độ dài.

| Pha | Thật (trung vị) | Ngẫu nhiên / thật (p10 / trung vị / p90) | Tiếng Anh ghép / thật (p10 / trung vị / p90) |
|---|---|---|---|
| Prefill | 3.795 s | 0.992 / 0.994 / 0.999 | 0.992 / 0.994 / 1.000 |
| Prefill + 256 decode | 12.267 s | 0.810 / 0.844 / 0.862 | 1.012 / 1.041 / 1.073 |

- Lần 1 lặp lại được: ngẫu nhiên vẫn 0.84.
- Tiếng Anh ghép: decode **chậm hơn** chữ có nghĩa một chút (*ước tính* phần decode: (12.807 − 3.766) /
  (12.267 − 3.795) ≈ 1.07). Lệch ~7 % về phía thận trọng (đánh giá thấp thông lượng), so với ~24 % lạc quan của token
  ngẫu nhiên. Dùng chữ tiếng Anh ghép cho tune (đã chạy từ tune_full3).
