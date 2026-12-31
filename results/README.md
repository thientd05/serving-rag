# results: raw measurements

Append-only ledgers written by `infra/ckpt.py`: `results/<exp>/<utc>-<host>-<pid>.jsonl`. The first row of every file
is a `_meta` row (host, GPU, driver, argv); each following row is one finished item, keyed by its configuration.
Rows found wrong later are listed in `<exp>/_invalid.jsonl`, never deleted.

| Directory | Content |
|---|---|
| `env/` | per-rental machine record: GPU, driver, package versions, measured PCIe and VRAM bandwidth |
| `tune_full3*/` | round 0: tuning the BF16-KV baseline (`refine_final.json` = final configuration and knee) |
| `quality_r15/`, `judge/` | round 1: 5 000-question runs of each lossy configuration, LLM-judge verdicts, noise calibration |
| `tune_c11/` | flag tuning of TurboQuant 4-bit KV + W4A8 FP8 (config 1.1), kept as raw data; round 2 as published uses TurboQuant 4-bit KV alone (`r4_fin/`) |
| `round3/` | round 3: kernel microbenchmark, decode-step profiles, end-to-end checks, launch-parameter sweep |
| `r3_*/` | round 3: throughput searches with the grouped kernel and re-tuned flags, same-job A/B runs |
| `r4_fin*/` | final measurement session (2026-12-31, no W4A8, one machine): knees of TurboQuant 4-bit KV with the stock and the grouped kernel, baseline vs final configuration 3× interleaved (`scripts/jobs/run_final.sh`) |
| `quality_r3k/`, `quality_r3m/` | round 3: chunked-prefill bug reproduction and fix validation |
| `ragpulse_*.txt`, `slo_tok_per_word/`, `text_ab*/`, `sched_breakdown_*.txt` | workload statistics, SLO calibration, scheduler-log breakdowns |
| `similar/` | similar queries of the MuSiQue / 2WikiMQA workload (`bench/serving/gen_similar.py`) |

Throughput searches store their decisions under `<exp>/cfg/` and the final knee as `*_final.json` (`lo` = highest
passing grid index, `hi` = lowest failing, rate = `0.125 × 2^(j/8)` req/s).
