"""Figures of report.html (paper style, matplotlib). Every number is recomputed from results/ except where a comment
names the report table it is copied from. Output: figures/fig*.png (200 dpi) + .pdf.
  .venv/bin/python bench/make_figures.py                                                    (2026-10-23)
"""
import random
import re
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import accept_table as at  # noqa: E402
from analyze import rows, judge_verdicts, _judge_key  # noqa: E402

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
# reference palette of the dataviz skill (light): categorical slots 1-3, status good/critical, text/grid neutrals
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GOOD, BAD = "#0ca30c", "#d03b3b"
INK, INK2, GRID, NOISE = "#0b0b0b", "#52514e", "#dcdad4", "#ecebe7"
plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight",
    "figure.dpi": 100, "lines.linewidth": 2,
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def boot(ps, seed=0, n=5000):
    random.seed(seed)
    bs = []
    for _ in range(n):
        smp = random.choices(ps, k=len(ps))
        bf = sum(p[0] for p in smp)
        bs.append((bf - sum(p[1] for p in smp)) / bf)
    return sorted(bs)


def summary(ps):
    s = at.stats(ps)
    b = boot(ps)
    s.update(lo=b[125], hi=b[4875])
    return s


old, kvq, r1a, r1b = (at.load("quality", partial_filter=True), at.load("quality_kvq"), at.load("quality_r1a"),
                      at.load("quality_r1b"))
r1c = at.load("quality_r1c")  # same-machine re-measure of TurboQuant K3V4 / 3-bit (reports/quality_accept.md §3d)
CB = [("CacheBlend r = 0", "reuse-r0.0-cl0-sA-rg"), ("CacheBlend r = 0.16", "blend-r0.16-cl1-sA-rg"),
      ("CacheBlend r = 0.3", "blend-r0.3-cl1-sA-rg"), ("CacheBlend r = 0.5", "blend-r0.5-cl1-sA-rg"),
      ("CacheBlend r = 0.8", "blend-r0.8-cl1-sA-rg")]
KV = [("KV TurboQuant 4-bit", "full_sep-sA-kvturboquant_4bit_nc"), ("KV TurboQuant K8V4", "full_sep-sA-kvturboquant_k8v4"),
      ("KV FP8", "full_sep-sA-kvfp8"), ("KV INT8 per-token-head", "full_sep-sA-kvint8_per_token_head"),
      ("KV FP8 per-token-head", "full_sep-sA-kvfp8_per_token_head"),
      ("KV INT4 per-token-head", "full_sep-sA-kvint4_per_token_head")]
# round-1 batch A (W4A8 INT8 left out: garbage output on every question, a run failure, not a quality result)
R1 = [("W4A8 FP8", "full_sep-sA-a8fp8"), ("KV TurboQuant K3V4", "full_sep-sA-kvturboquant_k3v4_nc"),
      ("KV TurboQuant 3-bit", "full_sep-sA-kvturboquant_3bit_nc"), ("MoE top-k 6", "full_sep-sA-topk6"),
      ("MoE top-k 7", "full_sep-sA-topk7")]
S = {}
for name, tag in CB:
    S[name] = summary(at.pairs(old[at.REF], old[tag]))
for name, tag in KV:
    S[name] = summary(at.pairs(kvq[at.REF], kvq[tag]))
for name, tag in R1:
    S[name] = summary(at.pairs(r1a[at.REF], r1a[tag]))
for name, tag in R1:  # official verdict of the two 3-bit variants: full and variant in one job on one machine (r1c)
    if tag in r1c:
        S[name] = summary(at.pairs(r1c[at.REF], r1c[tag]))
R2 = [("W4A8 FP8 + TQ 4-bit", "full_sep-sA-kvturboquant_4bit_nc-a8fp8"),
      ("W4A8 FP8 + TQ K8V4", "full_sep-sA-kvturboquant_k8v4-a8fp8"),
      ("W4A8 FP8 + TQ K3V4", "full_sep-sA-kvturboquant_k3v4_nc-a8fp8"),
      ("W4A8 FP8 + TQ 3-bit", "full_sep-sA-kvturboquant_3bit_nc-a8fp8")]
for name, tag in R2:
    S[name] = summary(at.pairs(r1b[at.REF], r1b[tag]))
# pre-registered noise (reports/quality_accept.md §1b, §3d): m_full over the same-machine full runs of quality_noise
NOISE_RUNS = at.full_runs(old, kvq, r1a, r1b)
MFULL = at.m_full(NOISE_RUNS, verbose=False)[0]
THR = 0.01 + MFULL
noise_pairs = at.pairs(NOISE_RUNS["109442 b1"], NOISE_RUNS["109442 -b4"])
# above THR but compared with full on another machine and not re-measured yet (§1b); empty since r1c (2026-10-24)
XMACHINE = set()
PEND = YELLOW


# ---------------------------------------------------------------- Fig 1: quality filter (forest plot)
def fig_quality():
    groups = [[n for n, _ in KV] + ["KV TurboQuant K3V4", "KV TurboQuant 3-bit"],
              ["W4A8 FP8", "MoE top-k 6", "MoE top-k 7"], [n for n, _ in R2], [n for n, _ in CB]]
    order, ys, y = [], [], 0.0
    for g in groups:
        for n in sorted(g, key=lambda n: S[n]["up"]):
            order.append(n)
            ys.append(y)
            y -= 1
        y -= 0.6
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    ax.axvline(1.0, color=INK, lw=1.2, ls=(0, (4, 3)), zorder=1)  # worst-case damage = upper bound - m_full <= 1 % (§2.3 of report.html)
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    for n, y in zip(order, ys):
        s = S[n]
        col = GOOD if s["up"] <= THR else (PEND if n in XMACHINE else BAD)
        ax.plot([s["lo"] * 100, s["hi"] * 100], [y, y], color=INK2, lw=1.4, solid_capstyle="round", zorder=2)
        ax.plot(s["d"] * 100, y, "o", ms=6, mfc="white", mec=INK, mew=1.4, zorder=3)
        ax.plot((s["up"] - MFULL) * 100, y, marker="|", ms=13, mew=2.6, color=col, zorder=4)
        ax.text(43.5, y, f"{(s['up'] - MFULL)*100:+.1f}%", va="center", ha="right", fontsize=8, color=col, fontweight="bold")
    ax.set_yticks(ys, [n + (" †" if n in XMACHINE else "") for n in order])
    ax.set_xlabel("Mức tụt độ đúng so với full (%), giám khảo LLM, 350 câu")
    ax.set_xlim(-12, 44)
    ax.text(43.5, max(ys) + 0.75, "xấu nhất", ha="right", fontsize=7.5, color=INK2)
    ax.grid(axis="y", visible=False)
    ax.text(1.5, max(ys) + 0.75, "ngưỡng 1%", fontsize=8, color=INK)
    ax.set_ylim(min(ys) - 0.7, max(ys) + 1.2)
    leg = [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="mức tụt đo được"),
           Line2D([], [], color=INK2, lw=1.4, label="khoảng tin cậy 95% (hai phía)"),
           Line2D([], [], marker="|", ls="", ms=11, mew=2.6, color=GOOD, label="thiệt hại xấu nhất: đạt"),
           Line2D([], [], marker="|", ls="", ms=11, mew=2.6, color=BAD, label="thiệt hại xấu nhất: trượt"),
           *([Line2D([], [], marker="|", ls="", ms=11, mew=2.6, color=PEND, label="† vượt, so khác máy: chờ đo lại")]
             if XMACHINE else []),
           Line2D([], [], ls="", label=f"thiệt hại xấu nhất = cận trên 95% − nhiễu full ({MFULL*100:.2f}%)")]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=3, fontsize=7.5)
    save(fig, "fig1_quality_filter")


# ---------------------------------------------------------------- Fig 2: prefill speed vs quality trade-off
def p50(exp, tag):
    v = [r["ttft_s"] for r in rows(exp) if r["_key"].rsplit("-" + r["ds"], 1)[0] == tag]
    return statistics.median(v)


def fig_tradeoff():
    full_kvq = p50("quality_kvq", at.REF)
    full_cal = p50("ttft_cal", "full_sep-sA")
    pts = [(n, full_kvq / p50("quality_kvq", t), S[n]["up"] - MFULL) for n, t in KV]
    full_r1a = p50("quality_r1a", at.REF)
    pts += [("W4A8 FP8", full_r1a / p50("quality_r1a", "full_sep-sA-a8fp8"), S["W4A8 FP8"]["up"] - MFULL)]
    full_r1b = p50("quality_r1b", at.REF)
    pts += [(n, full_r1b / p50("quality_r1b", t), S[n]["up"] - MFULL) for n, t in R2 if n.endswith(("4-bit", "K8V4"))]
    pts += [("CacheBlend r = 0.16", full_cal / p50("ttft_cal", "cbe-r0.16-cl1-sA-cpu20"), S["CacheBlend r = 0.16"]["up"] - MFULL),
            ("CacheBlend r = 0.8", full_cal / p50("ttft_cal", "cbe-r0.8-cl1-sA-cpu20"), S["CacheBlend r = 0.8"]["up"] - MFULL)]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.axhspan(-5, 1.0, color="#e6f3e6", zorder=0)
    ax.axhline(1.0, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.axvline(1.0, color=INK2, lw=0.8)
    off = {"KV TurboQuant 4-bit": (-100, -24), "KV TurboQuant K8V4": (-100, -12), "KV FP8": (4, 7),
           "KV INT8 per-token-head": (8, -2), "KV FP8 per-token-head": (8, -3), "KV INT4 per-token-head": (-8, 8),
           "CacheBlend r = 0.16": (-110, -4), "CacheBlend r = 0.8": (-105, 8),
           "W4A8 FP8": (9, -6), "W4A8 FP8 + TQ 4-bit": (9, -14), "W4A8 FP8 + TQ K8V4": (10, 6)}
    for n, sp, up in pts:
        col = BLUE if n.startswith("KV") else (AQUA if n == "W4A8 FP8" else (YELLOW if n.startswith("W4A8") else ORANGE))
        ax.plot(sp, up * 100, "o", ms=8, color=col, mec="white", mew=1.5, zorder=3)
        ax.annotate(n.replace("KV ", ""), (sp, up * 100), xytext=off[n], textcoords="offset points", fontsize=7.5,
                    color=INK)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.7, 1, 1.5, 2, 2.5], ["0.5×", "0.7×", "1×", "1.5×", "2×", "2.5×"])
    ax.minorticks_off()
    ax.set_xlabel("Tốc độ prefill so với full (TTFT một request, full / phương pháp)")
    ax.set_ylabel("Thiệt hại xấu nhất (%)")
    ax.set_ylim(-3, 22)
    ax.text(2.55, 1.6, "ngưỡng 1%", ha="right", fontsize=8)
    ax.text(2.55, -0.6, "vùng đạt chất lượng", fontsize=8, color=GOOD, ha="right")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="lượng tử hóa KV (full recompute)"),
                       Line2D([], [], marker="o", ls="", color=AQUA, label="W4A8 (activation 8 bit)"),
                       Line2D([], [], marker="o", ls="", color=YELLOW, label="W4A8 FP8 + TurboQuant"),
                       Line2D([], [], marker="o", ls="", color=ORANGE, label="CacheBlend")],
              loc="upper left", fontsize=7.5)
    save(fig, "fig2_tradeoff")


# ---------------------------------------------------------------- Fig 3: KV pool capacity
def fig_capacity():
    # pool sizes: "GPU KV cache size" lines of logs/kvq/<step>.log (vLLM 0.31.0, gpu_memory_utilization 0.92)
    steps = [("BF16 (mốc)", "auto"), ("FP8", "fp8"), ("INT8 per-token-head", "int8_pth"),
             ("FP8 per-token-head", "fp8_pth"), ("TurboQuant K8V4", "tq_k8v4"), ("TurboQuant 4-bit", "tq_4bit"),
             ("INT4 per-token-head", "int4_pth"), ("TurboQuant K3V4", "../r1a/tq_k3v4"),
             ("TurboQuant 3-bit", "../r1a/tq_3bit")]
    ok = {"BF16 (mốc)": None, "TurboQuant K8V4": True, "TurboQuant 4-bit": True}
    vals = []
    for n, st in steps:
        m = re.search(r"GPU KV cache size: ([\d,]+) tokens", (ROOT / "logs/kvq" / f"{st}.log").read_text())
        vals.append((n, int(m.group(1).replace(",", ""))))
    vals.sort(key=lambda nv: (not nv[0].startswith("BF16"), nv[1]))
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    base = vals[0][1]
    for i, (n, v) in enumerate(vals):
        col = INK2 if n.startswith("BF16") else (PEND if ok.get(n) == "pend" else (GOOD if ok.get(n) else BAD))
        ax.barh(len(vals) - 1 - i, v / 1000, height=0.62, color=col, alpha=0.9 if col != INK2 else 0.55)
        ax.text(v / 1000 + 2, len(vals) - 1 - i, f"{v:,} ({v/base:.1f}×)".replace(",", " "), va="center", fontsize=7.5)
    ax.axvline(5.5, color=INK, lw=0)  # keep axis from 0
    ax.set_yticks(range(len(vals) - 1, -1, -1), [n for n, _ in vals])
    ax.set_xlabel("Dung lượng pool KV (nghìn token) trên L4 24 GB")
    ax.set_xlim(0, 175)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=GOOD, label="qua vòng chất lượng"), Patch(color=BAD, label="bị loại"),
                       Patch(color=INK2, alpha=0.55, label="mốc")], loc="upper right", fontsize=7.5)
    save(fig, "fig3_kv_capacity")


# ---------------------------------------------------------------- Fig 4: bootstrap distributions (noise explainer)
def fig_bootstrap():
    panels = [("(a) Full so với full (cùng máy, batch 1 và 4)", noise_pairs),
              ("(b) KV TurboQuant 4-bit", at.pairs(kvq[at.REF], kvq["full_sep-sA-kvturboquant_4bit_nc"])),
              ("(c) KV FP8", at.pairs(kvq[at.REF], kvq["full_sep-sA-kvfp8"])),
              ("(d) CacheBlend r = 0.16", at.pairs(old[at.REF], old["blend-r0.16-cl1-sA-rg"]))]
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.2), sharex=True)
    for ax, (title, ps) in zip(axs.flat, panels):
        b = [x * 100 for x in boot(ps)]
        up = b[4750]
        lost = sum(1 for p in ps if p[0] and not p[1])
        gained = sum(1 for p in ps if p[1] and not p[0])
        ax.hist(b, bins=[x / 2 for x in range(-30, 80)], color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.3)
        ax.axvline(up, color=GOOD if up <= THR * 100 else BAD, lw=2)
        ax.axvline(THR * 100, color=INK, lw=1.1, ls=(0, (4, 3)))
        ax.set_title(f"{title}\nlật: {lost} câu mất, {gained} câu được", loc="left", fontsize=8.5)
        ax.text(up + 0.6, ax.get_ylim()[1] * 0.85, f"cận trên\n{up:+.1f}%", fontsize=7.5)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
    for ax in axs[1]:
        ax.set_xlabel("Mức tụt trong 5000 lần bốc lại (%)")
    axs[0][0].set_xlim(-12, 30)
    fig.tight_layout()
    save(fig, "fig4_bootstrap")


# ---------------------------------------------------------------- Fig 5: F1 vs judge
def fig_f1_judge():
    def df1(by, ref, tag):
        d = []
        for ds in at.DS:
            for i in set(by[tag].get(ds, {})) & set(ref.get(ds, {})):
                d.append(by[tag][ds][i]["score"] - ref[ds][i]["score"])
        return sum(d) / len(d)
    pts = [(n, df1(old, old[at.REF], t), S[n]["d"]) for n, t in CB] + \
          [(n, df1(kvq, kvq[at.REF], t), S[n]["d"]) for n, t in KV]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    for n, x, y in pts:
        col = BLUE if n.startswith("KV") else ORANGE
        ax.plot(x, y * 100, "o", ms=7, color=col, mec="white", mew=1.2)
        if n in ("CacheBlend r = 0.16", "CacheBlend r = 0"):
            ax.annotate(n, (x, y * 100), xytext=(6, -11) if n.endswith("0.16") else (-8, 7),
                        textcoords="offset points", fontsize=7, ha="left" if n.endswith("0.16") else "right")
        if n == "KV FP8 per-token-head":
            ax.annotate("KV FP8 per-token-head:\nΔF1 ≈ 0 nhưng mất 7 / được 0", (x, y * 100), xytext=(-0.004, 11.5),
                        textcoords="data", fontsize=7, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.text(-0.005, -3.6, "TurboQuant, FP8, CacheBlend r = 0.8", fontsize=7, color=INK2)
    ax.set_xlabel("Δ F1 so với full (sang phải = F1 tụt nhiều hơn)")
    ax.set_ylim(-5, 28)
    ax.set_ylabel("Mức tụt theo giám khảo (%)")
    ax.set_title("(a) Hai thước đo trên từng phương pháp", loc="left")
    ax.invert_xaxis()
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="lượng tử hóa KV"),
                       Line2D([], [], marker="o", ls="", color=ORANGE, label="CacheBlend")], loc="upper left", fontsize=7)
    # (b) full answers: F1 distribution by judge verdict
    V = judge_verdicts()
    f1_ok, f1_bad = [], []
    for ds in at.DS:
        for i, r in old[at.REF][ds].items():
            (f1_ok if V.get(_judge_key(i, r["output"])) == 1 else f1_bad).append(r["score"])
    ax = axs[1]
    bins = [x / 10 for x in range(11)]
    ax.hist([f1_bad, f1_ok], bins=bins, stacked=False, color=[INK2, AQUA], alpha=0.85, label=[
        f"giám khảo: sai (n={len(f1_bad)})", f"giám khảo: đúng (n={len(f1_ok)})"], edgecolor="white", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_xlabel("F1 của câu trả lời (full)")
    ax.set_ylabel("Số câu (thang log)")
    ax.set_title("(b) F1 theo kết luận của giám khảo", loc="left")
    ax.legend(fontsize=7, loc="upper center")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig5_f1_vs_judge")


# ---------------------------------------------------------------- Fig 6: CacheBlend across models
def fig_models():
    # judge accuracy, full -> CacheBlend r = 0.16; copied from reports/p2_diagnosis.md §14 (bench/analyze.py flips)
    data = [("Mistral-7B\n(mô hình của paper)", (26.0, 23.3), (34.5, 34.5)),
            ("Qwen3-4B\n(dense)", (24.0, 16.0), (32.0, 28.0)),
            ("Qwen3-30B-A3B\n(cấu hình chính)", (32.0, 24.7), (37.5, 34.5))]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
    for ax, (k, title) in zip(axs, ((1, "(a) MuSiQue"), (2, "(b) 2WikiMQA"))):
        for i, row in enumerate(data):
            full, cb = row[k]
            ax.bar(i - 0.19, full, 0.36, color=BLUE, label="full" if i == 0 else None)
            ax.bar(i + 0.19, cb, 0.36, color=ORANGE, label="CacheBlend r = 0.16" if i == 0 else None)
            ax.text(i + 0.19, cb + 0.6, f"{cb - full:+.1f}", ha="center", fontsize=7.5)
        ax.set_xticks(range(3), [d[0] for d in data], fontsize=7.5)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Độ đúng theo giám khảo (%)")
    axs[0].legend(fontsize=7.5, loc="upper left")
    axs[0].set_ylim(0, 45)
    fig.tight_layout()
    save(fig, "fig6_models")


# ---------------------------------------------------------------- Fig 7: rescue techniques (same model)
def fig_rescue():
    # net loss % of questions, parsed from results/judge/sig_table_2026-10-17.txt (bench/sig_table.py)
    txt = (ROOT / "results/judge/sig_table_2026-10-17.txt").read_text().split("== tune")[0]
    net = {}
    for line in txt.splitlines():
        m = re.match(r"(musique|wikimqa) (\S+)\s+n=\s*\d+ net_loss=\s*([+-][\d.]+)%", line)
        if m:
            net.setdefault(m.group(2), {})[m.group(1)] = float(m.group(3))
    items = [("HKVD (CacheBlend gốc)", "blend-r0.16-cl1-sA-rg"),
             ("HKVD + mask chính xác", "blend-r0.16-cl1-sA-rg-Ehkvd0.16cl1k"),
             ("EPIC", "blend-r0.16-cl1-sA-rg-Eepic0.16"),
             ("Lọc dần nhiều layer", "blend-r0.16-cl1-sA-rg-Egrad1-0.24_4-0.2_8-0.16"),
             ("ProphetKV", "blend-r0.16-cl1-sA-rg-Eprophet0.16"),
             ("Khử sink giả + HKVD", "blend-r0.16-cl1-sA-cprefix-rg-Ehkvd0.16cl1k"),
             ("ProphetKV, r = 0.3", "blend-r0.16-cl1-sA-rg-Eprophet0.3"),
             ("HKVD chính xác, r = 0.5", "blend-r0.16-cl1-sA-rg-Ehkvd0.5cl1k"),
             ("ProphetKV, r = 0.5", "blend-r0.16-cl1-sA-rg-Eprophet0.5")]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for i, (n, t) in enumerate(items):
        y = len(items) - 1 - i - (0.5 if i >= 6 else 0)
        mu, wi = net[t]["musique"], net[t]["wikimqa"]
        ax.plot([wi, mu], [y, y], color=GRID, lw=2, zorder=1)
        ax.plot(mu, y, "o", ms=7, color=BLUE, mec="white", mew=1.2, zorder=2, label="MuSiQue" if i == 0 else None)
        ax.plot(wi, y, "s", ms=6.5, color=AQUA, mec="white", mew=1.2, zorder=2, label="2WikiMQA" if i == 0 else None)
    ax.axvline(0, color=INK2, lw=0.8)
    ys = [len(items) - 1 - i - (0.5 if i >= 6 else 0) for i in range(len(items))]
    ax.set_yticks(ys, [n for n, _ in items])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mất ròng (% số câu, giám khảo) so với full; r = 0.16 trừ khi ghi khác")
    ax.text(3.0, 2.25, "r cao hơn (ba dòng dưới): mất ít hơn nhưng hết lợi thế tốc độ", fontsize=7.5, color=INK2,
            va="center")
    ax.legend(fontsize=7.5, loc="lower right")
    save(fig, "fig7_rescue")


if __name__ == "__main__":
    fig_quality()
    fig_tradeoff()
    fig_capacity()
    fig_bootstrap()
    fig_f1_judge()
    fig_models()
    fig_rescue()
