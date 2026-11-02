# Bỏ (2026-10-31 ~19:40) — số bị nhiễm, không dùng

- `max_num_seqs` 12: probe j = 13 bị chia hai lần chạy (mình dừng job refine giữa probe lúc 11:52Z, một chain_next sót
  lại chạy lại refine lúc 11:55Z và resume probe) ⇒ 31 + 33 request từ hai lần chạy khác nhau.
- `max_num_seqs` 24 và lần thử gộp (gmu 0.98 + long_prefill_token_threshold 1024): lỗi khởi động "Free memory on
  device … less than desired GPU memory utilization" vì hai job (refine của chain sót + combo) chạy cùng lúc trên GPU;
  mns 24 lần chạy sau bị cắt khi máy bị hủy (14 request).
- combo_final.json / refine_final.json / refine_log.json của lần chạy đó.
Nguyên nhân gốc: `reports/status.md` 2026-10-31 19:20–19:40.
