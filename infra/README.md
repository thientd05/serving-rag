# infra: running experiments on rented GPUs

Plain scripts (not a package) for running batches of experiments on rented cloud L4s and surviving interruptions.

| File | Role |
|---|---|
| `ckpt.py` | crash-safe result ledger: one append-only, fsynced JSONL per process under `results/<exp>/`; keys derived from the config, so a rerun does only the missing items; first row records host, GPU, driver, argv |
| `setup_remote.sh` | idempotent host setup: venv with pinned vLLM 0.31.0, model download, `pip install -e .`, PCIe / VRAM bandwidth probe (`probe.cu`), package versions into `results/env/` |
| `rent.py` | search, rent and destroy vast.ai instances |
| `remote.py` | push code, run a job detached (`run <name> -- <cmd>`), watch status, pull results |
| `job.sh`, `autoresume.sh` | job wrapper with retries; restart after a host reboot |
| `finish_and_destroy.sh`, `fallback_destroy.sh`, `credit_guard.py` | pull results and destroy the instance when the job ends or credit runs low |

Jobs themselves live in `scripts/jobs/run_*.sh`, one script per GPU run:

```bash
python3 infra/remote.py --id <instance> run r3c -- bash scripts/jobs/run_round3c.sh
```
