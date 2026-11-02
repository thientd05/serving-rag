#!/usr/bin/env bash
# Idempotent environment setup on a rented vast L4. Every step skips itself when already done, so
# re-running after a crash/preemption only does what is missing (CLAUDE.md rule 7).
#
#   python3 infra/remote.py run setup -- bash infra/setup_remote.sh
#
# Writes results/env/<vast_id>.json: pinned package versions, driver, probe (PCIe H2D/D2H, VRAM copy BW),
# time spent per step. Every later result file refers to this host's PCIe number.
set -euo pipefail
cd "$(dirname "$0")/.."

VLLM=0.31.0     # PyPI latest on 2026-10-15 (CLAUDE.md)
LMCACHE=0.5.6   # PyPI latest on 2026-10-15; wheel needs cupy-cuda13x -> host driver must support CUDA 13
MODEL=${MODEL_ID:-RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16}  # MODEL_ID/MODEL_DIR as bench/common.py
VENV=/root/venv
MODELS=/root/models
MODEL_DIR=${MODEL_DIR:-$MODELS/w4a16}
export PATH=$HOME/.local/bin:$PATH HF_HUB_ENABLE_HF_TRANSFER=1
declare -A T
log() { echo "[setup $(date -u +%FT%TZ)] $*"; }
step() { local s=$(date +%s); "$@"; T[$1]=$(( $(date +%s) - s )); }

uv_venv() {
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -x $VENV/bin/python ] || uv venv -q -p 3.12 $VENV
}

packages() {
  if $VENV/bin/python -c "import vllm, lmcache, sys; sys.exit(vllm.__version__ != '$VLLM')" 2>/dev/null; then
    log "packages already installed"; return
  fi
  uv pip install -q -p $VENV "vllm==$VLLM" "lmcache==$LMCACHE" hf_transfer "huggingface_hub[cli]" \
    rouge-score sentence-transformers langchain-text-splitters datasets ninja nvtx  # ninja: FlashInfer JIT; nvtx: LMCache ranges (lmcache/utils.py:21)
  # LMCache's CUDA extension is a prebuilt wheel without a torch pin; fail loudly if its ABI does not
  # match the torch that vLLM pulls in, instead of failing later inside a benchmark.
  $VENV/bin/python -c "import torch, vllm, lmcache, lmcache.cuda_ops; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
}

project() {
  # layout of 2026-11-02 (docs/repo.md): bench/, src/{cbe,tqgqa,ref} as packages of the venv (pyproject.toml).
  # push never deletes, so a pre-2026-11-02 copy of cbe/ tqgqa/ ref/ at the root would shadow src/: stop instead
  for d in cbe tqgqa ref; do
    [ -e $d/__init__.py ] && { log "old-layout $d/ at the repo root: remove it (docs/repo.md)"; exit 1; }
  done
  uv pip install -q -p $VENV --no-deps -e .
  $VENV/bin/python -c "import bench.serving, cbe, tqgqa, ref"
}

model() {
  # hf download resumes partial files and skips complete ones
  $VENV/bin/hf download "$MODEL" --local-dir $MODEL_DIR >/dev/null
  du -sh $MODEL_DIR
}

nsys_tool() {
  command -v nsys >/dev/null && return
  apt-get update -qq
  local pkg; pkg=$(apt-cache search --names-only '^nsight-systems-[0-9]' | sort -V | tail -1 | cut -d' ' -f1)
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$pkg" >/dev/null
  ln -sf "$(ls -d /opt/nvidia/nsight-systems/*/bin | tail -1)/nsys" /usr/local/bin/nsys
}

probe() {
  mkdir -p build
  [ -x build/probe ] || nvcc -O2 -arch=sm_89 infra/probe.cu -o build/probe
  build/probe 8 > build/probe.json
}

step uv_venv
step packages
step project
step model
step nsys_tool
step probe

secs=$(for k in "${!T[@]}"; do printf '"%s": %s,' "$k" "${T[$k]}"; done)
$VENV/bin/python - "$secs" <<'EOF'
import json, os, subprocess, sys, importlib.metadata as md
sys.path.insert(0, "infra")
from ckpt import atomic_write, machine_meta
pk = {}
for p in ["vllm", "lmcache", "torch", "transformers", "flashinfer-python", "triton", "cupy-cuda13x"]:
    try:
        pk[p] = md.version(p)
    except md.PackageNotFoundError:
        pk[p] = None
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current,"
                      "power.limit,clocks.max.sm", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
nsys = subprocess.run(["nsys", "--version"], capture_output=True, text=True).stdout.strip()
out = {**machine_meta(), "packages": pk, "nvidia_smi": smi, "nsys": nsys,
       "probe": json.load(open("build/probe.json")), "setup_seconds": json.loads("{" + sys.argv[1].rstrip(",") + "}")}
path = f"results/env/{os.environ.get('CONTAINER_ID') or out['host']}.json"
atomic_write(path, json.dumps(out, indent=1))
print(path, json.dumps(out["probe"]))
EOF
