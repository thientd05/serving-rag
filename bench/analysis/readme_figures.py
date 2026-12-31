"""English figures of README.md, recomputed from results/ (same palette as make_figures.py, which is NOT imported: it
deletes figures/ on import). Output: docs/img/*.png.

  .venv/bin/python bench/analysis/readme_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
OUT = ROOT / "docs/img"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, BAD = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdad4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight",
    "figure.dpi": 100, "lines.linewidth": 2,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def rate(j):
    return 0.125 * 2 ** (j / 8)   # Poisson arrival grid of bench/serving/tune.py (~9 % per step)


def fig_throughput():
    """Highest passing / lowest failing grid step per configuration, no W4A8 anywhere (2026-12-31: the earlier version
    plotted config 1.1 = TQ 4-bit + W4A8 FP8, see git history; docs/img/throughput_under_slo.png kept). Machine 139089:
    passes from job fin (results/r4_fin/, one probe per step; full and final 3/3 interleaved), fails of full (j 13,
    round 0) and of the final config (j 18, r3_o_gon18) from earlier rentals of the same machine."""
    j = lambda f: json.load(open(R / f))  # noqa: E731
    def lohi(lo_file, hi_file):
        return {"lo": j(lo_file)["lo"], "hi": j(hi_file)["hi"]}
    rows = [("BF16 KV, tuned vLLM\n(round 0 baseline)", lohi("r4_fin/full_r1_j12.json", "tune_full3/refine_final.json"),
             None, INK2),
            ("TQ 4-bit KV,\nstock vLLM kernel (round 2)", lohi("r4_fin/tq4_j7.json", "r4_fin/tq4_j8.json"), None, ORANGE),
            ("+ GQA-grouped decode\nkernel (round 3)", lohi("r4_fin/tq4g16_j15.json", "r4_fin/tq4g16_j16.json"), None, BLUE),
            ("+ max_num_seqs 32", lohi("r4_fin/final_r1_j17.json", "r3_o_gon18/combo_final.json"), None, AQUA)]
    assert all(j(f"r4_fin/{k}_r{r}_j{i}.json")["lo"] == i for k, i in (("full", 12), ("final", 17)) for r in (1, 2, 3))
    full = rate(rows[0][1]["lo"])
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    y = np.arange(len(rows))[::-1]
    ax.axvline(full, color=INK2, lw=1, ls=":")
    for yi, (lab, r, sure, c) in zip(y, rows):
        lo, hi = (sure if sure is not None else r["lo"]), r["hi"]
        ax.plot([rate(lo), rate(hi)], [yi, yi], color=c, lw=2, alpha=.5)
        ax.scatter(rate(lo), yi, s=70, color=c, zorder=3, edgecolor="white", lw=1.5)
        if sure is not None and r["lo"] != sure:
            ax.scatter(rate(r["lo"]), yi, s=60, facecolor="white", edgecolor=c, lw=1.6, zorder=3)
        ax.scatter(rate(hi), yi, s=70, color=BAD, marker="X", zorder=3, edgecolor="white", lw=1.2)
        txt = f"{rate(lo):.3f} req/s" + (f" ({rate(lo) / full - 1:+.0%})" if yi != y[0] else "")
        ax.text(rate(lo), yi + .24, txt, fontsize=8, color=INK, ha="center")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlabel("Poisson arrival rate (req/s), RAGPulse trace; SLO: TTFT p99 ≤ 10 s + 150 ms/token decode deadline")
    ax.set_xlim(0.2, 0.68)
    ax.set_ylim(-.6, len(rows) - .25)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=INK2, label="highest passing rate"),
                       plt.Line2D([], [], marker="X", ls="", color=BAD, label="lowest failing rate")],
              fontsize=7.5, loc="upper right")
    ax.set_title("Max throughput under SLO, Qwen3-30B-A3B W4A16 on one L4 (same machine)", loc="left")
    save(fig, "throughput_under_slo_t4")


def fig_decode():
    """(a) one-layer TurboQuant decode attention, vLLM kernel vs GQA-grouped (results/round3/bench_decode_*.json);
    (b) per-step kernel time at 16 requests x 2 900 tokens, CUDA graphs on (results/round3/profile_*.json)."""
    d = json.load(open(R / "round3/bench_decode_turboquant_4bit_nc.json"))["rows"]
    B = [r["B"] for r in d]
    v = [r["vllm_ms"] for r in d]
    g = [r["gqa_fp16_kv16_w4"]["ms"] for r in d]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 3.0), gridspec_kw={"width_ratios": [1, 1.25], "wspace": .45})
    a.plot(B, v, "-o", color=ORANGE, ms=4, label="vLLM 0.31 Triton kernel")
    a.plot(B, g, "-o", color=BLUE, ms=4, label="GQA-grouped (this repo)")
    for bb, vv, gg, r in zip(B, v, g, d):
        if bb in (8, 16):
            a.annotate(f"{vv / gg:.1f}×\n{r['kv_bytes'] / vv / 1e6:.0f}→{r['kv_bytes'] / gg / 1e6:.0f} GB/s",
                       (bb, gg), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=7, color=INK2)
    a.set_xlabel("requests in batch (2 900-token context each)")
    a.set_ylabel("ms per layer")
    a.set_xticks(B)
    a.set_ylim(0, max(v) * 1.15)
    a.legend(fontsize=7.5, loc="upper left")
    a.set_title("(a) TurboQuant 4-bit decode attention, 1 layer", loc="left", fontsize=9)

    # 2026-12-31: profiles without W4A8 (the earlier version used profile_c11*.json = with W4A8 FP8); groups summed as
    # report_word/figs/c45_figures.py GROUPS (attention = decode + store + prefill dequant; MoE = Marlin + route align)
    P = [("BF16 KV\n(baseline)", "profile_full.json"),
         ("TQ 4-bit,\nvLLM kernel", "profile_c11_tqonly.json"),
         ("TQ 4-bit,\nGQA-grouped", "profile_gqa_w4a16_moe.json")]
    ATT = ("attn_flash", "attn_tq_decode", "attn_tq_store", "attn_tq_prefill_dequant")
    MOE = ("moe_marlin", "moe_route_align")
    y = np.arange(len(P))[::-1]
    for yi, (lab, f) in zip(y, P):
        p = json.load(open(R / "round3" / f))
        assert p["args"]["marlin_input"] is None, f
        g = p["groups_ms"]
        att, moe, wall = sum(g.get(k, 0.0) for k in ATT), sum(g.get(k, 0.0) for k in MOE), p["wall_ms_per_decode_step"]
        rest = wall - att - moe
        b.barh(yi, att, color=ORANGE, height=.55)
        b.barh(yi, moe, left=att, color=BLUE, height=.55)
        b.barh(yi, rest, left=att + moe, color=GRID, height=.55)
        b.text(att / 2, yi, f"{att:.1f}", ha="center", va="center", fontsize=7.5, color="white")
        b.text(att + moe / 2, yi, f"{moe:.1f}", ha="center", va="center", fontsize=7.5, color="white")
        b.text(wall + 1.5, yi, f"{wall:.1f} ms", va="center", fontsize=8, color=INK)
    b.set_yticks(y)
    b.set_yticklabels([p[0] for p in P], fontsize=8)
    b.set_xlim(0, 125)
    b.set_xlabel("ms per decode step (16 requests × 2 900 tokens, CUDA graphs)")
    b.grid(axis="y", visible=False)
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, BLUE, GRID)],
             labels=["attention decode", "MoE (Marlin)", "other"], fontsize=7.5, loc="upper center",
             bbox_to_anchor=(.5, -.2), ncol=3)
    b.set_title("(b) one decode step of the full model", loc="left", fontsize=9)
    save(fig, "decode_kernel_t4")


if __name__ == "__main__":
    fig_throughput()
    fig_decode()
