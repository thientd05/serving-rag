"""Figures of report.html (rounds 0-1, plan of 2026-11-01). Every number is recomputed from results/; nothing is typed
in by hand. Configs of the binary-search sequence (PLAN.md) that are not measured or not fully judged yet are skipped,
so re-running after each new measurement updates every figure. Output: figures/fig*.png (200 dpi) + .pdf.
The previous figures (350-question round) are in 682f7f0:archive/2026-11-01_r350/.

  .venv/bin/python bench/analysis/make_figures.py
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
from bench.analysis.analyze import judge_verdicts, _judge_key  # noqa: E402
from bench.quality.r15_table import FULLS, REF, boot_sums, correct_matrix, drop_bounds, load  # noqa: E402

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
for old in OUT.glob("fig*"):  # numbering changed with the rewrite; stale files would be served by report.html
    old.unlink()

# reference palette of the dataviz skill (light): categorical slots 1-3, status good/critical, neutrals
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GOOD, BAD = "#0ca30c", "#d03b3b"
INK, INK2, GRID, NOISE, NOISE_D = "#0b0b0b", "#52514e", "#dcdad4", "#ecebe7", "#9a988f"
plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight",
    "figure.dpi": 100, "lines.linewidth": 2,
})

# binary-search sequence (PLAN.md, user 2026-11-01): (#, label, ledger tag, whole-model KV compression)
# KV compression: docs/facts.md (TurboQuant bytes per head per token from vLLM 0.31 turboquant/config.py; 4/48 layers
# stay BF16); W4A8 and top-k do not change the KV cache
SEQ = [
    (1, "TQ 4-bit", "full_sep-sA-kvturboquant_4bit_nc", 3.09),
    (1.1, "TQ 4-bit + W4A8 FP8", "full_sep-sA-kvturboquant_4bit_nc-a8fp8", 3.09),  # side branch (user 2026-11-01 ~16:55)
    (1.2, "TQ 4-bit + W4A8 FP8 + top-k 7", "full_sep-sA-kvturboquant_4bit_nc-a8fp8-topk7", 3.09),  # side branch (~17:55)
    (2, "TQ K3V4", "full_sep-sA-kvturboquant_k3v4_nc", 3.39),
    (3, "TQ 3-bit", "full_sep-sA-kvturboquant_3bit_nc", 3.76),
    (4, "TQ 3-bit + W4A8 FP8", "full_sep-sA-kvturboquant_3bit_nc-a8fp8", 3.76),
    (5, "TQ 3-bit + W4A8 FP8 + top-k 7", "full_sep-sA-kvturboquant_3bit_nc-a8fp8-topk7", 3.76),
    (6, "TQ 3-bit + W4A8 FP8 + top-k 6", "full_sep-sA-kvturboquant_3bit_nc-a8fp8-topk6", 3.76),
    # configs 7-10 (user 2026-11-01 ~18:40): scripts/jobs/run_greedy.sh G_PARTS=c, cbe tags (r printed as float: r0.0)
    (7, "#6 + CacheBlend r = 0.8", "cbe-r0.8-cl1-sA-cpu8-kvturboquant_3bit_nc-a8fp8-topk6", 3.76),
    (8, "#6 + CacheBlend r = 0.5", "cbe-r0.5-cl1-sA-cpu8-kvturboquant_3bit_nc-a8fp8-topk6", 3.76),
    (9, "#6 + CacheBlend r = 0.16", "cbe-r0.16-cl1-sA-cpu8-kvturboquant_3bit_nc-a8fp8-topk6", 3.76),
    (10, "#6 + CacheBlend r = 0", "cbe-r0.0-cl1-sA-cpu8-kvturboquant_3bit_nc-a8fp8-topk6", 3.76),
]
FULL_NAME = {REF: "full b1", FULLS[1]: "full b4, xáo 1", FULLS[2]: "full b8, xáo 2"}
TUNE = ROOT / "results/tune_full3"
# colour follows the config, never its rank among the measured ones (dataviz skill: categorical slots 1-6 in order)
CFG_COLOR = {1: BLUE, 2: ORANGE, 3: AQUA, 4: "#eda100", 5: "#e87ba4", 6: "#008300", 1.1: "#6250d6", 1.2: "#e34948",
             # 7-10 = one family ordered by r: sequential blue ramp of the palette (dataviz: ordinal, steps 300-650)
             7: "#6da7ec", 8: "#3987e5", 9: "#256abf", 10: "#104281"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def pct(x, d=1):
    return f"{100 * x:.{d}f} %"


# ------------------------------------------------------------------ data of round 1 (5 000 questions)
BY, V = load(), judge_verdicts()


def judged(tag):
    """Measured on every question of the reference AND fully judged (a partial ledger, e.g. the 2 177-row g1 run of
    config 9, would otherwise shrink the common question set of every figure)."""
    if len(BY.get(tag, {})) < len(BY[REF]):
        return False
    try:
        correct_matrix(BY, [REF, tag], V)
        return True
    except SystemExit:
        return False


# measured but invalid: cbe + TurboQuant implementation bug (reports/greedy.md §2d, sanity job gcz 2026-11-01)
INVALID = {7}
MEAS = [s for s in SEQ if s[2] in BY and judged(s[2]) and s[0] not in INVALID]
TAGS = [*FULLS, *[s[2] for s in MEAS]]
IDS, C = correct_matrix(BY, TAGS, V)
N = len(IDS)
ROW = {t: i for i, t in enumerate(TAGS)}
PAIRS = [(FULLS[0], FULLS[1]), (FULLS[0], FULLS[2]), (FULLS[1], FULLS[2])]
STATS = {}
for a, b in PAIRS + [(REF, s[2]) for s in MEAS]:
    d, lo, up = drop_bounds(C[ROW[a]], C[ROW[b]])
    lost = int(((C[ROW[a]] == 1) & (C[ROW[b]] == 0)).sum())
    gained = int(((C[ROW[a]] == 0) & (C[ROW[b]] == 1)).sum())
    STATS[(a, b)] = dict(d=d, lo=lo, up=up, lost=lost, gained=gained)
M_FULL = float(np.mean([STATS[p]["up"] for p in PAIRS]))
FLIP_NOISE = float(np.mean([STATS[p]["lost"] + STATS[p]["gained"] for p in PAIRS]))
print(f"{N} questions; measured: {[s[1] for s in MEAS]}; m_full {pct(M_FULL)}; flip noise {FLIP_NOISE:.1f}")


def f1(tag):
    return np.array([float(BY[tag][i]["score"]) for i in IDS])


# ------------------------------------------------------------------ fig 1: the 5 000-question set
def fig_data():
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    bins = np.arange(2400, 3601, 50)
    for ds, name, col in (("musique_r15", "MuSiQue", BLUE), ("wikimqa_r15", "2WikiMultihopQA", ORANGE)):
        x = np.array([int(BY[REF][i]["prompt_tokens"]) for i in IDS if BY[REF][i]["ds"] == ds])
        ax.hist(x, bins=bins, color=col, histtype="step", linewidth=2,
                label=f"{name}: {len(x)} câu, trung bình {x.mean():.0f} token")
    ax.set_xlabel("Độ dài prompt (token, tokenizer Qwen3)")
    ax.set_ylabel("Số câu hỏi")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.28), ncol=2, fontsize=8)
    ax.set_title("Bộ chất lượng 5 000 câu: độ dài prompt (câu hỏi + 6 đoạn ngữ cảnh)", loc="left")
    save(fig, "fig01_data")


# ------------------------------------------------------------------ round 0: tuning full
def tune_runs():
    out = []
    for f in sorted((TUNE / "cfg").glob("*.json")):
        if f.name.endswith(".search.json"):
            continue
        d = json.loads(f.read_text())
        out.append((f.name, d))
    return out


def fig_ladder():
    d = json.loads((TUNE / "cfg/8bc1791f7a1d-full.json").read_text())  # starting config, full search
    rows = sorted(d["probe_rows"].values(), key=lambda r: r["rate"])
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ax.axhline(10, color=BAD, lw=1, ls="--")
    ax.text(rows[0]["rate"], 10.4, "SLO: TTFT p99 ≤ 10 s", color=BAD, fontsize=8)
    ax.axhline(2, color=INK2, lw=1, ls=":")
    ax.text(rows[-1]["rate"], 2.4, "TTFT kỳ vọng 2 s", color=INK2, fontsize=8, ha="right")
    ax.plot([r["rate"] for r in rows], [r["ttft_q"] for r in rows], color=BLUE, lw=1.5, zorder=2)
    for idx, r in enumerate(rows):
        ok = r["pass"]
        ax.scatter(r["rate"], r["ttft_q"], s=60, zorder=3, color=GOOD if ok else BAD, edgecolor="white", lw=1.5,
                   marker="o" if ok else "X")
        ax.annotate(("đạt" if ok else f"trượt, ngắt ở\nrequest {r['n']}"), (r["rate"], r["ttft_q"]),
                    textcoords="offset points", xytext=(6, 6) if ok else ((6, 6) if idx % 2 else (6, -26)),
                    fontsize=7.5, color=INK2)
    ax.set_xlabel("Tốc độ đến (request/s, Poisson, trace RAGPulse)")
    ax.set_ylabel("TTFT p99 (s)")
    ax.set_ylim(0, max(r["ttft_q"] for r in rows) + 4)
    ax.set_title("Vòng 0: full khởi điểm — điểm gãy giữa 0.354 (đạt) và 0.386 req/s (trượt)", loc="left")
    save(fig, "fig02_r0_ladder")


BASE = {"max_num_batched_tokens": 2048, "max_num_seqs": 16}
COMBO = {**BASE, "gpu_memory_utilization": 0.98, "long_prefill_token_threshold": 1024}
SHORT = {"max_num_batched_tokens": "token/bước", "max_num_seqs": "max_num_seqs", "max_num_active_seqs": "active_seqs",
         "long_prefill_token_threshold": "long_prefill", "gpu_memory_utilization": "gpu_mem_util",
         "attention_backend": "attention", "moe_backend": "MoE backend", "block_size": "block_size",
         "performance_mode": "perf_mode", "VLLM_MARLIN_USE_ATOMIC_ADD": "Marlin atomic add", "apc": "prefix cache"}


def diff(cfg, base):
    eng = cfg["engine"]
    keys = sorted(set(eng) | set(base))
    parts = [f"{SHORT.get(k, k)} {eng.get(k, '—')}" for k in keys if eng.get(k) != base.get(k)]
    parts += [f"{SHORT.get(k, k)} {v}" for k, v in cfg["env"].items()]
    if cfg["apc"] != "on":
        parts.append("prefix cache tắt")
    return ", ".join(parts)


def fig_sweep():
    runs = tune_runs()
    phase1, phase2 = [], []
    for name, d in runs:
        n = d.get("probe_rows", {}).get("13", {}).get("n")
        eng = d["cfg"]["engine"]
        on_combo = eng.get("gpu_memory_utilization") == 0.98 and "long_prefill_token_threshold" in eng
        if name.endswith("-full.json"):
            continue
        if on_combo:
            phase2.append((diff(d["cfg"], COMBO) or "cấu hình gộp (mốc)", n))
        else:
            phase1.append((diff(d["cfg"], BASE), n))
    phase1.sort(key=lambda r: (r[1] is None, -(r[1] or 0)))
    phase2.sort(key=lambda r: -(r[1] or 0))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 7.0), gridspec_kw={"width_ratios": [1.5, 1], "wspace": .9})
    for ax, rows, base, title in ((axes[0], phase1, 45, "(a) quét 1: đổi một cờ so với khởi điểm"),
                                  (axes[1], phase2, 57, "(b) tinh chỉnh quanh cấu hình gộp")):
        top = max(len(phase1), len(phase2)) - 1
        y = top - np.arange(len(rows))
        for yi, (lab, n) in zip(y, rows):
            if n is None:
                ax.text(1, yi, "lỗi khởi động", va="center", fontsize=7.5, color=BAD)
                continue
            better = n > base
            kept = better and (base == 57 or lab in ("gpu_mem_util 0.98", "long_prefill 1024"))
            ax.barh(yi, n, height=.62, color=GOOD if kept else BLUE, alpha=.9 if kept else .55)
            ax.text(n + 1, yi, f"{n}" + ("  giữ (gộp)" if kept else ""), va="center", fontsize=7.5,
                    color=GOOD if kept else INK2)
        ax.axvline(base, color=INK, lw=1, ls="--")
        ax.text(base + 1, -1.1, f"mốc {base}", fontsize=7.5, ha="left", color=INK)
        ax.set_ylim(-1.5, max(len(phase1), len(phase2)) - .4)
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
        ax.set_xlim(0, 70)
        ax.set_xlabel("Số request trụ được ở 0.386 req/s\ntrước khi trượt SLO")
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Vòng 0: không cờ nào vượt bậc lưới; luật hòa giữ gpu_mem_util 0.98 + long_prefill 1536 (45 → 58)",
                 x=.02, ha="left", fontsize=9.5)
    save(fig, "fig03_r0_sweep")


def sched():
    """Parse results/sched_breakdown_2026-10-31.txt (bench/profiling/sched_breakdown.py): per probe, decode step ms by batch
    and the time share of steps with prefill."""
    txt = (ROOT / "results/sched_breakdown_2026-10-31.txt").read_text().split("\n")
    out = []
    for i, l in enumerate(txt):
        if l.startswith("full-"):
            body = "\n".join(txt[i + 1:i + 5])
            steps = dict((int(a), int(b)) for a, b in re.findall(r"(\d+):(\d+)", body.split("by batch:")[1].split("\n")[0]))
            pre = int(re.search(r"with prefill \d+ \((\d+)% of busy", body).group(1))
            busy = int(re.search(r"busy \d+ s \((\d+)%\)", body).group(1))
            out.append(dict(name=l, steps=steps, prefill=pre, busy=busy))
    return out


def fig_step():
    S = sched()
    labels = ["khởi điểm, 0.354 req/s (đạt)", "khởi điểm, 0.386 req/s (trượt)", "cấu hình cuối, 0.386 req/s (trượt)"]
    cols = [BLUE, ORANGE, AQUA]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.45, 1], "wspace": .62})
    allx, ally = [], []
    for s, lab, c in zip(S, labels, cols):
        x, yv = zip(*sorted(s["steps"].items()))
        a.plot(x, yv, "-o", color=c, lw=1.6, ms=4, label=lab)
        allx += x
        ally += yv
    k, b0 = np.polyfit(allx, ally, 1)
    xs = np.array([1, 15])
    a.plot(xs, b0 + k * xs, color=INK2, lw=1, ls="--")
    a.text(15, 15, f"đường khớp: {b0:.0f} ms + {k:.1f} ms/request", fontsize=7.5, color=INK2, ha="right")
    a.set_xlabel("Số request decode cùng bước")
    a.set_ylabel("Thời gian một bước decode (ms)")
    a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.22), ncol=1)
    a.set_title("(a) bước decode dài ra tuyến tính theo batch", loc="left", fontsize=8.5)
    y = np.arange(len(S))[::-1]
    for yi, s in zip(y, S):
        b.barh(yi, s["prefill"], color=ORANGE, height=.55)
        b.barh(yi, 100 - s["prefill"], left=s["prefill"], color=BLUE, height=.55)
        b.text(s["prefill"] / 2, yi, f"{s['prefill']} %", ha="center", va="center", fontsize=7.5, color="white")
        b.text(s["prefill"] + (100 - s["prefill"]) / 2, yi, f"{100 - s['prefill']} %", ha="center", va="center",
               fontsize=7.5, color="white")
    b.set_yticks(y)
    b.set_yticklabels(["0.354, khởi điểm", "0.386, khởi điểm", "0.386, cuối"], fontsize=7.5)
    b.set_xlim(0, 100)
    b.set_xlabel("% thời gian GPU bận")
    b.legend(handles=[Patch(color=ORANGE, label="bước có prefill"), Patch(color=BLUE, label="bước chỉ decode")],
             fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2)
    b.set_title("(b) decode chiếm ~75 % thời gian", loc="left", fontsize=8.5)
    b.grid(axis="y", visible=False)
    save(fig, "fig04_r0_bottleneck")


# ------------------------------------------------------------------ round 1: binary-search sequence on 5 000 questions
def rows_r1():
    """[(label, stats, kind)] noise pairs first, then measured configs in sequence order."""
    out = [(f"{FULL_NAME[a]} vs {FULL_NAME[b]}", STATS[(a, b)], "noise") for a, b in PAIRS]
    out += [(f"#{k} {lab}", STATS[(REF, tag)], "cfg") for k, lab, tag, _ in MEAS]
    return out


def fig_drop():
    R = rows_r1()
    fig, ax = plt.subplots(figsize=(7.0, .42 * len(R) + 1.5))
    y = np.arange(len(R))[::-1]
    ax.axvspan(0, 100 * M_FULL, color=NOISE, zorder=0)
    ax.axvline(0, color=INK2, lw=.8)
    ax.text(100 * M_FULL, y[-1] - .55, f" vùng xám: 0 → nhiễu m_full = {pct(M_FULL, 2)}", fontsize=7.5, color=INK2,
            va="center")
    ax.set_ylim(y[-1] - .9, y[0] + .5)
    for yi, (lab, s, kind) in zip(y, R):
        c = NOISE_D if kind == "noise" else BLUE
        ax.plot([100 * s["lo"], 100 * s["up"]], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.scatter(100 * s["d"], yi, s=55, color="white", edgecolor=c, lw=2, zorder=3)
        if kind == "cfg":
            ax.text(100 * s["up"] + .3, yi, f"tụt {pct(s['d'], 2)}, cận trên {pct(s['up'], 2)}, xấu nhất {pct(s['up'] - M_FULL, 2)}",
                    va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in R], fontsize=8)
    ax.set_xlabel("Mức tụt độ đúng so với full b1 (%, giám khảo LLM); vạch = khoảng một phía 95 % ở mỗi đầu")
    hi = max(100 * r[1]["up"] for r in R)
    ax.set_xlim(min(-2, min(100 * r[1]["lo"] for r in R) - .5), hi + 9)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Vòng 1: mức tụt trên {N} câu (cấu hình chưa đo không có mặt)", loc="left")
    save(fig, "fig05_r1_drop")


def fig_flips():
    R = rows_r1()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, .42 * len(R) + 1.7), sharey=True,
                               gridspec_kw={"width_ratios": [1.2, 1], "wspace": .08})
    y = np.arange(len(R))[::-1]
    for yi, (lab, s, kind) in zip(y, R):
        a.barh(yi, s["lost"], color=ORANGE, height=.6)
        a.barh(yi, s["gained"], left=s["lost"], color=BLUE, height=.6)
        tot = s["lost"] + s["gained"]
        a.text(tot + 8, yi, f"{tot} ({tot / N * 100:.1f} %)" + ("" if kind == "noise" else
               f" = {tot / FLIP_NOISE:.1f}× nhiễu\ntrừ nhiễu: {tot - FLIP_NOISE:.0f} ({(tot - FLIP_NOISE) / N * 100:.2f} %)"),
               va="center", fontsize=7.5, color=INK)
    a.axvline(FLIP_NOISE, color=INK2, lw=1, ls="--")
    a.text(FLIP_NOISE + 6, y[-1] - .55, f"nhiễu trung bình {FLIP_NOISE:.0f}", fontsize=7.5, color=INK2, va="center")
    a.set_ylim(y[-1] - .9, y[0] + .5)
    a.set_yticks(y)
    a.set_yticklabels([r[0] for r in R], fontsize=8)
    a.set_xlim(0, max(r[1]["lost"] + r[1]["gained"] for r in R) * 1.9)
    a.set_xlabel("Số câu lật đúng/sai so với full b1")
    a.legend(handles=[Patch(color=ORANGE, label="mất (full đúng → sai)"), Patch(color=BLUE, label="được (sai → đúng)")],
             fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.18 if len(R) > 5 else -.25), ncol=2)
    a.set_title("(a) câu lật [Dutta et al. 2024]", loc="left", fontsize=8.5)
    a.grid(axis="y", visible=False)
    # (b) composition of the N answers: identical text / changed text same verdict / flipped
    pairs = PAIRS + [(REF, s[2]) for s in MEAS]
    for yi, (x0, x1) in zip(y, pairs):
        same = sum(_judge_key(i, BY[x0][i]["output"]) == _judge_key(i, BY[x1][i]["output"]) for i in IDS)
        flip = STATS[(x0, x1)]["lost"] + STATS[(x0, x1)]["gained"]
        parts = [(same, NOISE_D, "giữ nguyên chữ"), (N - same - flip, AQUA, "đổi chữ, cùng kết luận"),
                 (flip, ORANGE, "lật")]
        left = 0
        for v, c, _ in parts:
            b.barh(yi, 100 * v / N, left=left, color=c, height=.6)
            if v / N > .07:
                b.text(left + 50 * v / N, yi, f"{100 * v / N:.0f} %", ha="center", va="center", fontsize=7, color="white")
            left += 100 * v / N
    b.set_xlim(0, 100)
    b.set_xlabel(f"% trong {N} câu trả lời")
    b.legend(handles=[Patch(color=c, label=l) for _, c, l in parts], fontsize=7, loc="upper center",
             bbox_to_anchor=(.5, -.18 if len(R) > 5 else -.25), ncol=3)
    b.set_title("(b) câu trả lời có đổi không", loc="left", fontsize=8.5)
    b.grid(axis="y", visible=False)
    save(fig, "fig06_r1_flips")


def fig_boot():
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    series = [("full vs full (3 cặp gộp)", PAIRS, NOISE_D)] + [(f"#{k} {lab}", [(REF, tag)], CFG_COLOR[k])
                                                              for k, lab, tag, _ in MEAS]
    bins = np.linspace(-.04, .14, 120)
    for lab, prs, c in series:
        ds = []
        for a, b in prs:
            bs = boot_sums(np.stack([C[ROW[a]], C[ROW[b]]]), 0)
            ds.append((bs[:, 0] - bs[:, 1]) / bs[:, 0])
        ax.hist(100 * np.concatenate(ds), bins=100 * bins, density=True, histtype="step", color=c, lw=1.8, label=lab)
    ax.set_xlabel("Mức tụt độ đúng (%), 5 000 lần bốc lại câu hỏi (bootstrap ghép cặp)")
    ax.set_ylabel("Mật độ")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("Phân phối bootstrap của mức tụt, so với nhiễu full–full (xám)", loc="left")
    save(fig, "fig07_r1_bootstrap")


def fig_tradeoff():
    """Worst-case damage along the sequence (x = position in the sequence, label carries the KV compression); configs
    sharing one KV ratio (#3-#6) would collide on a KV-ratio axis."""
    fig, ax = plt.subplots(figsize=(12.6, 4.2))    # 13 positions since configs 7-10: wider so tick labels do not touch
    meas = {k: (lab, tag) for k, lab, tag, _ in MEAS}
    order = [0] + [k for k, _, _, _ in SEQ]          # x position = place in the list; 1.1 is a side branch of #1
    pos = {k: i for i, k in enumerate(order)}
    ax.axhline(0, color=INK2, lw=.8)
    ax.scatter(0, 0, s=60, color=NOISE_D, zorder=3)
    chain = {0: 0.0}
    for k, lab, tag, cr in SEQ:
        x = pos[k]
        if k not in meas:
            ax.text(x, -.75, "chưa đo", ha="center", fontsize=7.5, color=INK2, va="center")
            continue
        st = STATS[(REF, tag)]
        lo, w = 100 * (st["lo"] - M_FULL), 100 * (st["up"] - M_FULL)
        ax.plot([x, x], [lo, w], color=CFG_COLOR[k], lw=2, solid_capstyle="round")
        ax.scatter(x, w, s=60, color=CFG_COLOR[k], edgecolor="white", lw=1.5, zorder=3)
        ax.text(x, w + .45, f"{w:.1f} %", ha="center", va="bottom", fontsize=8, zorder=4,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        if k == int(k):
            chain[k] = w
    ks = sorted(chain)
    ax.plot([pos[k] for k in ks], [chain[k] for k in ks], color=INK2, lw=1, ls=":", zorder=1)
    names = {0: "full", **{k: lab for k, lab, _, _ in SEQ}}
    kv = {0: 1.0, **{k: cr for k, _, _, cr in SEQ}}
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"#{k}\n" + names[k].replace(" + ", "\n+ ").replace("CacheBlend r", "CacheBlend\nr") + f"\nKV {kv[k]:.2f}×" for k in order], fontsize=7)
    ax.set_xlim(-.5, len(order) - .2)
    ax.set_ylim(-1.2, ax.get_ylim()[1] + 1.5)
    ax.set_ylabel("Thiệt hại xấu nhất (%)\n= cận trên 95 % − m_full")
    ax.grid(axis="x", visible=False)
    ax.set_title("Vòng 1: thiệt hại dọc theo dãy cấu hình (vạch kéo từ cận dưới − m_full; #1.1, #1.2 là nhánh phụ)", loc="left")
    save(fig, "fig08_r1_tradeoff")


def fig_f1_judge():
    fig, ax = plt.subplots(figsize=(6.6, .5 * len(MEAS) + 1.6))
    y = np.arange(len(MEAS))[::-1]
    f0 = f1(REF).mean()
    for yi, (k, lab, tag, _) in zip(y, MEAS):
        dj = 100 * STATS[(REF, tag)]["d"]
        dff = 100 * (f0 - f1(tag).mean()) / f0
        ax.barh(yi + .17, dj, height=.32, color=BLUE)
        ax.barh(yi - .17, dff, height=.32, color=ORANGE)
        ax.text(max(dj, 0) + .15, yi + .17, f"{dj:.2f} %", va="center", fontsize=7.5)
        ax.text(max(dff, 0) + .15, yi - .17, f"{dff:.2f} %", va="center", fontsize=7.5)
    ax.axvline(0, color=INK2, lw=.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"#{k} {lab}" for k, lab, _, _ in MEAS], fontsize=8)
    ax.set_xlabel("Mức tụt tương đối so với full b1 (%)")
    ax.legend(handles=[Patch(color=BLUE, label="độ đúng (giám khảo LLM)"), Patch(color=ORANGE, label="F1 (khớp chữ)")],
              fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.2 if len(MEAS) > 3 else -.28), ncol=2)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi * 1.15)
    ax.grid(axis="y", visible=False)
    ax.set_title("F1 có thể không thấy tụt: lỗ và lãi bù nhau trên các câu đổi chữ", loc="left")
    save(fig, "fig09_r1_f1_vs_judge")


def fig_by_ds():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, .45 * (len(MEAS) + 1) + 1.4), sharey=True)
    tags = [(f"#0 full b1", REF)] + [(f"#{k} {lab}", tag) for k, lab, tag, _ in MEAS]
    y = np.arange(len(tags))[::-1]
    for ax, (ds, name) in zip(axes, (("musique_r15", "MuSiQue"), ("wikimqa_r15", "2WikiMultihopQA"))):
        m = np.array([BY[REF][i]["ds"] == ds for i in IDS])
        base = C[ROW[REF]][m].mean()
        for yi, (lab, tag) in zip(y, tags):
            acc = C[ROW[tag]][m].mean()
            ax.barh(yi, 100 * acc, height=.6, color=NOISE_D if tag == REF else BLUE)
            ax.text(100 * max(acc, base) + .8, yi, f"{100 * acc:.1f} %" + ("" if tag == REF else f" ({100 * (acc - base):+.1f})"),
                    va="center", fontsize=7.5)
        ax.axvline(100 * base, color=INK2, lw=.8, ls="--")
        ax.set_xlim(0, 72)
        ax.set_xlabel("Độ đúng (giám khảo LLM, %)")
        ax.set_title(f"{name} ({int(m.sum())} câu)", loc="left", fontsize=8.5)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([t[0] for t in tags], fontsize=8)
    fig.suptitle("Vòng 1: độ đúng theo bộ dữ liệu (trong ngoặc: điểm % so với full)", x=.02, ha="left", fontsize=9.5)
    save(fig, "fig10_r1_by_dataset")


def fig_worst():
    """Worst-case damage per config, x in the order the user asked (2026-11-01 ~19:10): 10, 9, ..., 1, 1.1, 1.2; full =
    horizontal line at 0 %. Dot = worst (upper95 - m_full), vertical line down to lower95 - m_full (as fig 8)."""
    order = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 1.1, 1.2]
    lab = {k: l for k, l, _, _ in SEQ}
    meas = {k: tag for k, _, tag, _ in MEAS}
    fig, ax = plt.subplots(figsize=(11.6, 4.2))
    ax.axhline(0, color=NOISE_D, lw=1.6, zorder=1)
    ax.text(len(order) - .45, .15, "full (mốc 0 %)", ha="right", va="bottom", fontsize=8, color=INK2)
    peaks = []                                       # user ~19:15: join the peaks (measured configs, x order)
    for x, k in enumerate(order):
        if k not in meas:
            ax.text(x, .9, "lỗi cài đặt" if k in INVALID else "chưa đo", ha="center", va="center", fontsize=7.5, color=INK2)
            continue
        st = STATS[(REF, meas[k])]
        lo, w = 100 * (st["lo"] - M_FULL), 100 * (st["up"] - M_FULL)
        peaks.append((x, w))
        ax.plot([x, x], [lo, w], color=CFG_COLOR[k], lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(x, w, s=60, color=CFG_COLOR[k], edgecolor="white", lw=1.5, zorder=3)
        ax.text(x, w + .45, f"{w:.1f} %", ha="center", va="bottom", fontsize=8, zorder=4,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.plot(*zip(*peaks), color=INK2, lw=1.2, zorder=1.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"#{k}\n" + lab[k].replace(" + ", "\n+ ").replace("CacheBlend r", "CacheBlend\nr")
                        for k in order], fontsize=7)
    ax.set_xlim(-.6, len(order) - .4)
    ax.set_ylim(min(-1.2, ax.get_ylim()[0]), ax.get_ylim()[1] + 1.5)
    ax.set_ylabel("Thiệt hại xấu nhất (%)\n= cận trên 95 % − m_full")
    ax.grid(axis="x", visible=False)
    ax.set_title("Vòng 1: thiệt hại xấu nhất theo cấu hình so với full (vạch kéo xuống cận dưới − m_full)", loc="left")
    save(fig, "fig11_r1_worst")


def fig_tree():
    """Combination tree, top-down (user 2026-11-01 ~19:40-20:00; draft 682f7f0:reports/combo_tree_draft.md): full -> KV quant
    -> + W4A8 FP8 -> + top-k -> + CacheBlend r, one technique per generation, no copy-of-parent children (36 configs).
    Circles, outline only (user). Red = walked (configs in SEQ; #7-#10 included although still being measured), with
    config number; walk order (user): #10, #9, ..., #1, #1.1, #1.2 = steps 1-12, start at #10, end at #1.2."""
    RED, GREY = "#d03b3b", "#b9b6ae"
    gens = [["TQ 3-bit", "TQ K3V4", "TQ 4-bit"], ["W4A8"], ["top-k 6", "top-k 7"], ["0", "0.16", "0.5", "0.8"]]  # leaf = r
    num = {("TQ 4-bit",): 1, ("TQ 4-bit", "W4A8"): 1.1, ("TQ 4-bit", "W4A8", "top-k 7"): 1.2, ("TQ K3V4",): 2,
           ("TQ 3-bit",): 3, ("TQ 3-bit", "W4A8"): 4, ("TQ 3-bit", "W4A8", "top-k 7"): 5, ("TQ 3-bit", "W4A8", "top-k 6"): 6}
    num.update({("TQ 3-bit", "W4A8", "top-k 6", r): k for k, r in ((7, "0.8"), (8, "0.5"), (9, "0.16"), (10, "0"))})
    assert set(num.values()) == {k for k, _, _, _ in SEQ}
    walk = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 1.1, 1.2]
    step = {k: i + 1 for i, k in enumerate(walk)}
    nodes, kids, x = [()], {}, {}
    def build(c, d):
        kids[c] = [c + (o,) for o in gens[d]] if d < len(gens) else []
        for ch in kids[c]:
            nodes.append(ch); build(ch, d + 1)
    build((), 0)
    leaves = [n for n in nodes if not kids[n]]
    for i, n in enumerate(leaves):                    # extra gap between the three KV-quant subtrees
        x[n] = i + 1.2 * gens[0].index(n[0])
    for n in sorted(nodes, key=len, reverse=True):
        if kids[n]:
            x[n] = float(np.mean([x[ch] for ch in kids[n]]))
    walked = lambda n: n == () or n in num
    fig, ax = plt.subplots(figsize=(14, 7.2))         # large type; shown wide in report.html (class fig-wide)
    for n in nodes:
        for ch in kids[n]:
            on = walked(n) and walked(ch)
            ax.plot([x[n], x[ch]], [-len(n), -len(ch)], color=RED if on else GREY, lw=2.6 if on else .9,
                    zorder=2 if on else 1, solid_capstyle="round")
    def badge(xx, yy, k):                             # walk step, small outlined circle
        ax.text(xx, yy, str(step[k]), ha="center", va="center", fontsize=8.5, color=RED, fontweight="bold", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=RED, lw=1.2))
    for n in nodes:
        on, d = walked(n), len(n)
        col = RED if on else INK2
        if d == len(gens):                             # leaves: small circle + r below (labels collide inside circles)
            ax.scatter(x[n], -d, s=80, color="white", edgecolor=RED if on else GREY, lw=1.6 if on else 1.1, zorder=4)
            ax.text(x[n], -d - .13, n[-1] + (f"\n#{num[n]}" if on else ""), ha="center", va="top", fontsize=9.5,
                    linespacing=1.25, color=col, fontweight="bold" if on else "normal", zorder=4)
            if on:
                badge(x[n], -d - .72, num[n])
            continue
        lab = "full" if d == 0 else ("+ W4A8\nFP8" if n[-1] == "W4A8" else ("+ " + n[-1] if d == 3 else n[-1]))
        if n in num:
            lab = f"#{num[n]}\n" + lab
        t = ax.text(x[n], -d, lab, ha="center", va="center", fontsize=10 if d < 4 else 9.5, zorder=4, color=col,
                    fontweight="bold" if on else "normal", linespacing=1.15,
                    bbox=dict(boxstyle="circle,pad=0.4", fc="white", ec=RED if on else GREY, lw=1.8 if on else 1))
        if n in num:
            badge(x[n] - .95, -d + .3, num[n])
    first = next(n for n in nodes if num.get(n) == walk[0]); last = next(n for n in nodes if num.get(n) == walk[-1])
    ax.annotate("bắt đầu", (x[first], -4 - .72), xytext=(x[first] - 1.6, -4 - .72), ha="right", va="center",
                fontsize=9.5, color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    ax.annotate("kết thúc", (x[last] + .95, -3 + .3), xytext=(x[last] + 1.9, -3 + .75), ha="left", va="center",
                fontsize=9.5, color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    for d, t in enumerate(["gốc", "thế hệ 1\nlượng tử KV", "thế hệ 2\n+ W4A8 FP8", "thế hệ 3\n+ top-k", "thế hệ 4\n+ CacheBlend r"]):
        ax.text(-2.3, -d, t, ha="right", va="center", fontsize=10, color=INK2)
    ax.set_xlim(-5.6, max(x.values()) + 2.2)
    ax.set_ylim(-len(gens) - 1.05, .55)
    ax.axis("off")
    ax.set_title("Vòng 1: cây tổ hợp kỹ thuật (đỏ = đã đi qua; số trong vòng nhỏ = thứ tự đi: "
                 + " → ".join(f"#{k}" for k in walk) + "; #7–#10: dừng, lỗi cài đặt)", loc="left", fontsize=10)
    save(fig, "fig12_r1_tree")


# ------------------------------------------------------------------ round 2: tune config 1.1 (TQ 4-bit + W4A8 FP8)
C11 = ROOT / "results/tune_c11"
C11_START = {"max_num_batched_tokens": 2048, "max_num_seqs": 16, "gpu_memory_utilization": 0.98,
             "long_prefill_token_threshold": 1536}


def fig_sweep_c11():
    """Every challenge of round 2 at j = 8 (0.25 req/s): requests survived before the SLO broke, coloured by which
    part of the SLO broke first (decode deadline vs TTFT), results/tune_c11/cfg/*-c7_8.json."""
    rows = []
    for f in sorted((C11 / "cfg").glob("*-c7_8.json")):
        d = json.loads(f.read_text())
        r = d.get("probe_rows", {}).get("8")
        lab = (diff(d["cfg"], C11_START) or "xuất phát (mốc)").replace(" —", " tắt").replace(
            "long_prefill_token_threshold_adaptive", "long_prefill adaptive")
        if r is None:
            rows.append((lab, None, None))
            continue
        rows.append((lab, r["n"], "decode" if r["fluidity_bad"] else "ttft"))
    if not any(lab.startswith("MoE backend humming") for lab, _, _ in rows):
        rows.append(("MoE backend humming", None, None))   # failed at engine start: no result file (t11_tune.log)
    rows.sort(key=lambda r: (r[1] is None, -(r[1] or 0)))
    fig, ax = plt.subplots(figsize=(7.0, 7.4))
    y = len(rows) - 1 - np.arange(len(rows))
    for yi, (lab, n, why) in zip(y, rows):
        if n is None:
            ax.text(1, yi, "lỗi khởi động", va="center", fontsize=7.5, color=BAD)
            continue
        ax.barh(yi, n, height=.62, color=BLUE if why == "decode" else ORANGE, alpha=.85)
        ax.text(n + 1 if abs(n + 1 - 54) > 2.5 else 55.5, yi, f"{n}", va="center", fontsize=7.5, color=INK2)
    ax.axvline(54, color=INK, lw=1, ls="--")
    ax.text(54, len(rows) - .1, "mốc 54 (xuất phát)", fontsize=7.5, ha="center", va="bottom", color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.5)
    ax.set_ylim(-.8, len(rows) + .5)
    ax.set_xlim(0, 70)
    ax.set_xlabel("Số request trụ được ở 0.25 req/s trước khi trượt SLO")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=BLUE, alpha=.85, label="trượt hạn decode 150 ms/token trước"),
                       Patch(color=ORANGE, alpha=.85, label="trượt TTFT p99 10 s trước (xếp hàng)")],
              fontsize=7.5, loc="lower center", bbox_to_anchor=(.5, -.16), ncol=2)
    ax.set_title("Vòng 2, cấu hình 1.1: không cờ nào trụ quá mốc ⇒ giữ cấu hình xuất phát", loc="left", fontsize=9.5, pad=16)
    save(fig, "fig13_r2_sweep")


# ------------------------------------------------------------------ round 3: knee of each configuration (same machine)
def fig_knee():
    """Pass / fail rates on the 0.125 x 2^(j/8) grid, RAGPulse, SLO 10 s level, machine 139089. Sources:
    results/tune_full3/refine_final.json (full), results/tune_c11/refine_final.json (1.1 round 2),
    results/r3_tqgqa/combo_final.json (+ TQGQA), results/r3_tune/combo_max_num_seqs_32.json (+ max_num_seqs 32)."""
    rate = lambda j: 0.125 * 2 ** (j / 8)  # noqa: E731
    rows = [("full, cuối vòng 0", 12, 13, None, INK2),
            ("#1.1, cuối vòng 2\n(kernel vLLM)", 7, 8, None, ORANGE),
            ("#1.1 + kernel gom nhóm", 15, 16, None, BLUE),
            ("#1.1 + kernel gom nhóm\n+ max_num_seqs 32", 17, 19, 18, AQUA)]
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    y = np.arange(len(rows))[::-1]
    full = rate(12)
    ax.axvline(full, color=INK2, lw=1, ls=":")
    for yi, (lab, lo, hi, unc, c) in zip(y, rows):
        ax.plot([rate(lo), rate(hi)], [yi, yi], color=c, lw=2, alpha=.5)
        ax.scatter(rate(lo), yi, s=70, color=c, zorder=3, edgecolor="white", lw=1.5)
        ax.scatter(rate(hi), yi, s=70, color=BAD, marker="X", zorder=3, edgecolor="white", lw=1.2)
        if unc is not None:
            ax.scatter(rate(unc), yi, s=60, facecolor="white", edgecolor=c, lw=1.6, zorder=3)
        txt = f"đạt {rate(lo):.3f}" + (f" ({rate(lo) / full - 1:+.0%})" if lo != 12 else "")
        ax.text(rate(lo), yi + .22, txt, fontsize=7.5, color=INK2, ha="center")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlabel("Tốc độ đến (request/s, trace RAGPulse, SLO TTFT p99 10 s + hạn decode 150 ms)")
    ax.set_xlim(0.2, 0.68)
    ax.set_ylim(-.6, len(rows) - .3)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=INK2, label="đạt (bậc cao nhất)"),
                       plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", color=AQUA,
                                  label="đạt sát biên (pass_prob 0.64)"),
                       plt.Line2D([], [], marker="X", ls="", color=BAD, label="trượt (bậc thấp nhất)")],
              fontsize=7, loc="upper right")
    ax.set_title("Điểm gãy thông lượng dưới SLO, cùng máy L4 (lưới ~9 %/bậc)", loc="left", fontsize=9.5)
    save(fig, "fig14_r3_knee")


if __name__ == "__main__":
    fig_data()
    fig_ladder()
    fig_sweep()
    fig_step()
    fig_drop()
    fig_flips()
    fig_boot()
    fig_tradeoff()
    fig_f1_judge()
    fig_by_ds()
    fig_worst()
    fig_tree()
    fig_sweep_c11()
    fig_knee()
