"""Build reports/phase1_report.html (phase-1 summary for humans, Vietnamese, inline SVG charts).
Every number below is copied from the file named next to it (results/ or reports/); nothing is computed here except
chart geometry.   python3 reports/build_phase1_report.py   (2026-10-17)"""
from html import escape as esc
from pathlib import Path

OUT = Path(__file__).resolve().parent / "phase1_report.html"


# ---------------------------------------------------------------- chart helpers
def svg(w, h, aria):
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="{esc(aria)}" class="chart">'


def lin(d0, d1, r0, r1):
    return lambda v: r0 + (r1 - r0) * (v - d0) / (d1 - d0)


def hbar_path(x0, x1, y, h, r=4):
    """bar from x0 (baseline, square) to x1 (rounded data end)"""
    w = x1 - x0
    if w < r:
        return f'M{x0:.1f},{y:.1f}h{w:.1f}v{h}h{-w:.1f}z'
    return (f'M{x0:.1f},{y:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{h - 2 * r}a{r},{r} 0 0 1 {-r},{r}'
            f'h{-(w - r):.1f}z')


def vbar_path(x, y0, y1, w, r=4):
    """bar from baseline y0 (square) to data end y1 (rounded), up or down"""
    if abs(y1 - y0) < r:
        return f'M{x:.1f},{min(y0, y1):.1f}h{w}v{abs(y1 - y0):.1f}h{-w}z'
    if y1 < y0:  # up
        return (f'M{x:.1f},{y0:.1f}v{-(y0 - y1 - r):.1f}a{r},{r} 0 0 1 {r},{-r}h{w - 2 * r}a{r},{r} 0 0 1 {r},{r}'
                f'v{y0 - y1 - r:.1f}z')
    return (f'M{x:.1f},{y0:.1f}v{y1 - y0 - r:.1f}a{r},{r} 0 0 0 {r},{r}h{w - 2 * r}a{r},{r} 0 0 0 {r},{-r}'
            f'v{-(y1 - y0 - r):.1f}z')


def hbar(rows, xmax, ticks, fmt, aria):
    """rows: (label, value, css class, value label, tooltip)"""
    W, pl, pr, rh, top = 640, 4, 110, 50, 4
    H = top + len(rows) * rh + 26
    sx = lin(0, xmax, pl, W - pr)
    o = [svg(W, H, aria)]
    for k, t in enumerate(ticks):
        anc = "start" if k == 0 else "middle"
        o.append(f'<line x1="{sx(t):.1f}" y1="{top}" x2="{sx(t):.1f}" y2="{H - 24}" class="grid"/>'
                 f'<text x="{sx(t):.1f}" y="{H - 6}" class="tick" text-anchor="{anc}">{fmt(t)}</text>')
    for i, (lab, v, cls, vl, tip) in enumerate(rows):
        y = top + i * rh
        o.append(f'<g class="mark" tabindex="0" data-tip="{esc(tip)}">'
                 f'<rect x="0" y="{y}" width="{W}" height="{rh}" class="hit"/>'
                 f'<text x="{pl}" y="{y + 16}" class="lab">{esc(lab)}</text>'
                 f'<path d="{hbar_path(sx(0), sx(v), y + 23, 18)}" class="{cls}"/>'
                 f'<text x="{sx(v) + 8:.1f}" y="{y + 37}" class="val">{esc(vl)}</text></g>')
    o.append(f'<line x1="{sx(0):.1f}" y1="{top}" x2="{sx(0):.1f}" y2="{H - 24}" class="axis"/></svg>')
    return "".join(o)


def dotci(rows, series, xmin, xmax, ticks, fmt, aria, band=None):
    """rows: (label, [(value, lo, hi) per series]); series: (name, css class). Optional shaded band (lo, hi, label)."""
    W, pl, pr, rh, top = 660, 6, 14, 54, 26
    H = top + len(rows) * rh + 28
    sx = lin(xmin, xmax, pl, W - pr)
    o = [svg(W, H, aria)]
    if band:
        o.append(f'<rect x="{sx(band[0]):.1f}" y="{top}" width="{sx(band[1]) - sx(band[0]):.1f}" '
                 f'height="{H - top - 26}" class="band"/>'
                 f'<text x="{(sx(band[0]) + sx(band[1])) / 2:.1f}" y="{top - 8}" class="tick" '
                 f'text-anchor="middle">{esc(band[2])}</text>')
    for t in ticks:
        o.append(f'<line x1="{sx(t):.1f}" y1="{top}" x2="{sx(t):.1f}" y2="{H - 26}" class="grid"/>'
                 f'<text x="{sx(t):.1f}" y="{H - 8}" class="tick" text-anchor="middle">{fmt(t)}</text>')
    o.append(f'<line x1="{sx(0):.1f}" y1="{top}" x2="{sx(0):.1f}" y2="{H - 26}" class="axis"/>')
    for i, (lab, vals) in enumerate(rows):
        y = top + i * rh
        tip = lab + "\n" + "\n".join(f"{n}: {fmt(v)} (khoảng 95%: {fmt(lo)} … {fmt(hi)})"
                                     for (n, _), (v, lo, hi) in zip(series, vals))
        o.append(f'<g class="mark" tabindex="0" data-tip="{esc(tip)}">'
                 f'<rect x="0" y="{y}" width="{W}" height="{rh}" class="hit"/>'
                 f'<text x="{pl}" y="{y + 15}" class="lab">{esc(lab)}</text>')
        for j, ((_, cls), (v, lo, hi)) in enumerate(zip(series, vals)):
            yy = y + 28 + j * 12
            o.append(f'<line x1="{sx(lo):.1f}" y1="{yy}" x2="{sx(hi):.1f}" y2="{yy}" class="whisk {cls}"/>'
                     f'<circle cx="{sx(v):.1f}" cy="{yy}" r="5" class="dot {cls}"/>')
        o.append('</g>')
    return "".join(o) + "</svg>"


def linech(series, xticks, xfmt, ymin, ymax, yticks, yfmt, aria, refs=(), W=660, H=300, xlab="", ylab=""):
    """series: (name, css class, [(x, y, lo, hi)], dx offset). refs: (y, label) horizontal reference lines."""
    pl, pr, pt, pb = 58, 18, 34 if ylab else 18, 46  # room for the y label above the top tick
    sx, sy = lin(xticks[0], xticks[-1], pl, W - pr), lin(ymin, ymax, H - pb, pt)
    o = [svg(W, H, aria)]
    for t in yticks:
        o.append(f'<line x1="{pl}" y1="{sy(t):.1f}" x2="{W - pr}" y2="{sy(t):.1f}" class="grid"/>'
                 f'<text x="{pl - 8}" y="{sy(t) + 4:.1f}" class="tick" text-anchor="end">{yfmt(t)}</text>')
    for t in xticks:
        o.append(f'<text x="{sx(t):.1f}" y="{H - pb + 18}" class="tick" text-anchor="middle">{xfmt(t)}</text>')
    if xlab:
        o.append(f'<text x="{(pl + W - pr) / 2:.1f}" y="{H - 6}" class="tick" text-anchor="middle">{esc(xlab)}</text>')
    if ylab:
        o.append(f'<text x="{pl}" y="{pt - 16}" class="tick" text-anchor="start">{esc(ylab)}</text>')
    for y, lab in refs:
        o.append(f'<line x1="{pl}" y1="{sy(y):.1f}" x2="{W - pr}" y2="{sy(y):.1f}" class="ref"/>'
                 f'<text x="{pl + 6}" y="{sy(y) - 6:.1f}" class="reflab" text-anchor="start">{esc(lab)}</text>')
    for name, cls, pts, dx in series:
        d = " ".join(f'{"M" if k == 0 else "L"}{sx(x) + dx:.1f},{sy(y):.1f}' for k, (x, y, lo, hi) in enumerate(pts))
        o.append(f'<path d="{d}" class="line {cls}"/>')
        for x, y, lo, hi in pts:
            if lo is not None:
                o.append(f'<line x1="{sx(x) + dx:.1f}" y1="{sy(lo):.1f}" x2="{sx(x) + dx:.1f}" y2="{sy(hi):.1f}" '
                         f'class="whisk {cls}"/>')
        for x, y, lo, hi in pts:
            ci = f" (khoảng 95%: {yfmt(lo)} … {yfmt(hi)})" if lo is not None else ""
            o.append(f'<g class="mark" tabindex="0" data-tip="{esc(f"{yfmt(y)}{ci}" + chr(10) + f"{name}, {xfmt(x)}")}">'
                     f'<circle cx="{sx(x) + dx:.1f}" cy="{sy(y):.1f}" r="14" class="hit"/>'
                     f'<circle cx="{sx(x) + dx:.1f}" cy="{sy(y):.1f}" r="5" class="dot {cls}"/></g>')
    return "".join(o) + "</svg>"


def vgroup(groups, series, ymin, ymax, yticks, yfmt, aria, refs=(), W=640, H=300):
    """groups: (label, [value per series]); series: (name, css class)."""
    pl, pr, pt, pb = 58, (140 if refs else 10), 26, 40
    sy = lin(ymin, ymax, H - pb, pt)
    g = 22
    gw = (W - pl - pr) / len(groups)
    bw = 24
    o = [svg(W, H, aria)]
    for t in yticks:
        o.append(f'<line x1="{pl}" y1="{sy(t):.1f}" x2="{W - pr}" y2="{sy(t):.1f}" class="grid"/>'
                 f'<text x="{pl - 8}" y="{sy(t) + 4:.1f}" class="tick" text-anchor="end">{yfmt(t)}</text>')
    for y, lab in refs:
        o.append(f'<line x1="{pl}" y1="{sy(y):.1f}" x2="{W - pr + 8}" y2="{sy(y):.1f}" class="ref"/>'
                 f'<text x="{W - pr + 14}" y="{sy(y) + 4:.1f}" class="reflab" text-anchor="start">{esc(lab)}</text>')
    base = sy(max(ymin, 0))
    for i, (lab, vals) in enumerate(groups):
        cx = pl + gw * (i + 0.5)
        o.append(f'<text x="{cx:.1f}" y="{H - pb + 20}" class="lab" text-anchor="middle">{esc(lab)}</text>')
        n = len(vals)
        for j, ((name, cls), v) in enumerate(zip(series, vals)):
            x = cx - (n * bw + (n - 1) * g) / 2 + j * (bw + g)
            if v is None:  # not measured
                o.append(f'<text x="{x + bw / 2:.1f}" y="{base - 7:.1f}" class="tick" text-anchor="middle">—</text>')
                continue
            yv = sy(v)
            ly = yv - 7 if v >= 0 else yv + 16
            o.append(f'<g class="mark" tabindex="0" data-tip="{esc(f"{yfmt(v)}" + chr(10) + f"{name}, {lab}")}">'
                     f'<rect x="{x - 4:.1f}" y="{pt}" width="{bw + 8}" height="{H - pt - pb}" class="hit"/>'
                     f'<path d="{vbar_path(x, base, yv, bw)}" class="{cls}"/>'
                     f'<text x="{x + bw / 2:.1f}" y="{ly:.1f}" class="val sm" text-anchor="middle">{yfmt(v)}</text></g>')
    o.append(f'<line x1="{pl}" y1="{base:.1f}" x2="{W - pr}" y2="{base:.1f}" class="axis"/>')
    return "".join(o) + "</svg>"


def legend(items, kind="dot"):
    sw = {"dot": '<span class="key dot {c}"></span>', "bar": '<span class="key bar {c}"></span>',
          "line": '<span class="key line {c}"></span>'}[kind]
    return '<div class="legend">' + "".join(f'<span>{sw.format(c=c)}{esc(n)}</span>' for n, c in items) + '</div>'


def table(head, rows):
    h = "".join(f"<th>{esc(x)}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{esc(str(x))}</td>" for x in r) + "</tr>" for r in rows)
    return f'<details class="tbl"><summary>Xem bảng số</summary><div class="scroll"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div></details>'


def figure(title, chart, source, extra="", leg=""):
    return (f'<figure><figcaption class="ftitle">{title}</figcaption>{leg}<div class="scroll">{chart}</div>'
            f'<p class="src">Nguồn: {source}</p>{extra}</figure>')


sec = lambda v: f"{v:.2f} s"  # noqa: E731
pct = lambda v: f"{v:+.0f}%" if v else "0%"  # noqa: E731
pct1 = lambda v: f"{v:+.1f}%" if abs(v) > 1e-9 else "0%"  # noqa: E731
f1 = lambda v: f"{v:+.2f}" if abs(v) > 1e-9 else "0"  # noqa: E731
f13 = lambda v: f"{v:+.3f}" if abs(v) > 1e-9 else "0"  # noqa: E731

# ---------------------------------------------------------------- data (each block names its source)
# reports/bottlenecks.md §1, reports/p2_cost.md §1 (host dev 56083610, MuSiQue top-6, TTFT p50)
TTFT1 = [("Tính lại toàn bộ (cách thường)", 0.52, "m0", "0.52 s", "0.52 s\nTính lại toàn bộ, MuSiQue, máy dev"),
         ("CacheBlend trong LMCache, nguyên bản", 1.10, "m2", "1.10 s (chậm hơn)",
          "1.10 s\nCacheBlend nguyên bản: chép lại bảng xoay vị trí 64 MiB ở mỗi lớp"),
         ("CacheBlend sau khi sửa lỗi chép bảng", 0.32, "m1", "0.32 s (nhanh hơn 1.6×)",
          "0.32 s\nCacheBlend đã sửa lỗi, tính lại 16%")]
# reports/bottlenecks.md §1 (nsys, 283 ms window)
WIN = [("GPU ngồi chờ CPU ra lệnh", 165, "m2", "150–180 ms (≈55%)", "150–180 ms, khoảng 53–58% cửa sổ\nGPU rảnh, chờ Python gửi lệnh"),
       ("Lớp chuyên gia (MoE)", 57.6, "m0", "57.6 ms", "57.6 ms\nĐã chạm ~86% trần băng thông bộ nhớ (ước tính)"),
       ("Nạp ghi chú KV từ RAM lên GPU", 37.2, "m0", "37.2 ms", "37.2 ms\n306 MB qua PCIe 7.9 GB/s"),
       ("Hàng nghìn phép tính nhỏ (chọn token, sắp xếp, xoay vị trí)", 28, "m0", "~28 ms", "~28 ms\nỨng viên gộp kernel"),
       ("Chú ý (attention)", 18.0, "m0", "18.0 ms", "18.0 ms"),
       ("Lớp chiếu Q/K/V/O", 17.6, "m0", "17.6 ms", "17.6 ms"),
       ("Phần phụ của MoE (định tuyến)", 5.5, "m0", "5.5 ms", "5.5 ms")]
# reports/phase1_summary.md §4, reports/bottlenecks.md §2 (Fig. 14 minimal, host pcie 56133769)
CAP = [("Tính lại toàn bộ", 0.90, "m0", "≥ 0.90 (chưa bão hòa)", "≥ 0.90 câu/giây\nChưa đạt giới hạn ở mức tải cao nhất đã thử"),
       ("CacheBlend đã sửa, kho 24 GB", 0.879, "m1", "0.88", "0.88 câu/giây\nKho bộ đệm lớn hơn: tỉ lệ dùng lại 8.4%"),
       ("CacheBlend đã sửa, kho 8 GB", 0.80, "m1", "0.80", "0.80 câu/giây\nTỉ lệ dùng lại 3.8%"),
       ("Dùng lại phần đầu giống nhau (prefix caching)", 0.70, "m0", "0.70", "0.70 câu/giây"),
       ("CacheBlend nguyên bản", 0.55, "m2", "0.55 (và sập máy chủ)", "0.55 câu/giây\nMáy chủ sập sau 715/1000 câu (lỗi A13)")]
# reports/p2_cost.md §1 (LMCache path, sửa B12; F1 Δ vs full_sep-sA, CI 95%)
QR_MUS = [(0, -0.070, -0.125, -0.014), (0.16, -0.067, -0.119, -0.017), (0.3, -0.059, -0.107, -0.015),
          (0.5, -0.050, -0.102, 0.001), (0.8, 0.011, -0.029, 0.049), (1.0, -0.017, -0.041, 0.004)]
QR_WIK = [(0, -0.074, -0.125, -0.022), (0.16, -0.040, -0.085, 0.003), (0.3, -0.056, -0.101, -0.014),
          (0.5, -0.031, -0.069, 0.005), (0.8, 0.000, -0.034, 0.030), (1.0, 0.005, 0.000, 0.014)]
# reports/phase1_summary.md §2 (r = 0.16, đường LMCache nguyên bản cho cả ba model)
MODELS = [("Mistral-7B (model của bài báo)", [-0.009, 0.016]), ("Qwen3-4B (không MoE)", [-0.060, -0.063]),
          ("Qwen3-30B-A3B (của ta)", [-0.075, -0.047])]
# reports/p2_diagnosis.md §9 (KL đầu ra, n = 20, laptop)
NOISE = [("Nhiễu 10% vào K", [0.20, 0.80]), ("Nhiễu 30% vào K", [15.2, 3.05])]
# results/judge/sig_table_2026-10-17.txt (judge net loss % of questions, bootstrap CI 95%)
METH = [("Mức nhiễu nền: tính đủ, chỉ bỏ dấu phân cách", [(0.7, -2.0, 3.3), (-1.0, -3.5, 1.5)]),
        ("Không tính lại token nào (r = 0)", [(8.7, 1.3, 16.0), (9.0, 3.5, 15.0)]),
        ("HKVD của CacheBlend, trong LMCache", [(7.3, 1.3, 14.0), (3.0, -2.0, 8.0)]),
        ("HKVD, engine riêng, mặt nạ chính xác", [(6.7, 0.7, 13.3), (1.0, -3.5, 5.5)]),
        ("HKVD, engine riêng, mặt nạ dưới-phải", [(8.0, 2.0, 14.7), (4.0, -1.0, 9.0)]),
        ("ProphetKV", [(7.3, 0.7, 14.0), (5.0, 1.5, 9.0)]),
        ("EPIC", [(10.0, 3.3, 17.3), (2.0, -2.5, 6.5)]),
        ("EPIC, chỉ 32 token mỗi đoạn (~6%)", [(8.0, 1.3, 15.3), (1.0, -4.0, 6.0)]),
        ("Lọc dần qua nhiều lớp (bài báo §4.3)", [(7.3, 1.3, 14.0), (2.0, -2.5, 6.5)]),
        ("Khử điểm hút giả trước, rồi HKVD", [(8.1, 2.7, 13.5), (3.1, -1.6, 8.3)])]
# results/judge/sig_table_2026-10-17.txt, MuSiQue: LMCache path (bottom-right mask) and engine ProphetKV
TR_H = [(0, 8.7, 1.3, 16.0), (0.16, 7.3, 1.3, 14.0), (0.3, 7.3, 1.3, 13.3), (0.5, 4.0, -2.0, 10.0), (0.8, -0.7, -5.3, 4.7)]
TR_P = [(0.16, 7.3, 0.7, 14.0), (0.3, 4.0, -2.0, 10.0), (0.5, 2.7, -1.3, 6.7)]
TR_HW = [(0, 9.0, 3.5, 15.0), (0.16, 3.0, -2.0, 8.0), (0.3, 4.5, 0.0, 9.0), (0.5, 2.5, -1.5, 7.0), (0.8, -0.5, -3.5, 3.0)]
TR_PW = [(0.16, 5.0, 1.5, 9.0), (0.3, 3.5, 0.0, 7.0), (0.5, 0.5, -2.5, 3.5)]
# reports/p2_cost.md §1, TTFT p50 MuSiQue (r = 0.3 / 0.5 measured on host 56240910, others 56083610)
TR_T = [(0, 0.35, None, None), (0.16, 0.32, None, None), (0.3, 0.41, None, None), (0.5, 0.49, None, None),
        (0.8, 0.66, None, None)]

rlab = lambda r: f"{r * 100:.0f}%"  # noqa: E731


def diagram():
    """Schematic: full recompute vs CacheBlend, token cells."""
    W, H = 660, 262
    o = [svg(W, H, "Sơ đồ: tính lại toàn bộ so với CacheBlend")]
    segs = [("Đoạn 1", 14), ("Đoạn 2", 14), ("Đoạn 3", 14), ("Câu hỏi", 5)]
    cw, gap, x0 = 9.6, 2, 138
    picks = {(0, 0), (0, 5), (0, 11), (1, 0), (1, 3), (1, 9), (2, 0), (2, 6), (2, 12)}

    def row(y, title, sub, mode):
        o.append(f'<text x="4" y="{y + 14}" class="lab b">{esc(title)}</text>'
                 f'<text x="4" y="{y + 32}" class="tick">{esc(sub)}</text>')
        x = x0
        for si, (name, n) in enumerate(segs):
            o.append(f'<text x="{x}" y="{y - 6}" class="tick">{esc(name)}</text>')
            for c in range(n):
                if mode == "full" or si == 3 or (si, c) in picks:
                    cls = "m1"
                else:
                    cls = "wash"
                o.append(f'<rect x="{x:.1f}" y="{y}" width="{cw - gap}" height="34" rx="2" class="{cls}"/>')
                x += cw
            x += 12
    row(30, "Cách thường", "đọc lại mọi token", "full")
    row(120, "CacheBlend", "ghép ghi chú có sẵn,", "blend")
    o.append(f'<text x="4" y="{120 + 48}" class="tick">tính lại ~16% token</text>')
    o.append(f'<rect x="{x0}" y="204" width="14" height="14" rx="2" class="m1"/>'
             f'<text x="{x0 + 20}" y="216" class="tick">tính trong lúc trả lời (tốn thời gian)</text>'
             f'<rect x="{x0}" y="230" width="14" height="14" rx="2" class="wash"/>'
             f'<text x="{x0 + 20}" y="242" class="tick">ghi chú lấy từ bộ đệm (gần như miễn phí)</text>')
    return "".join(o) + "</svg>"


# ---------------------------------------------------------------- charts
CH_DIAG = figure("Hình 1. Cách thường đọc lại mọi token; CacheBlend chỉ tính lại một phần nhỏ", diagram(),
                 "sơ đồ minh họa (vị trí các ô tính lại là ví dụ, không phải số đo).")
CH_TTFT = figure("Hình 3. Thời gian tới chữ đầu tiên, một câu hỏi MuSiQue (~3 100 token)",
                 hbar(TTFT1, 1.2, [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2], lambda t: f"{t:.1f} s", "Thời gian tới chữ đầu tiên"),
                 "<code>reports/bottlenecks.md</code> §1, <code>reports/p2_cost.md</code> §1 (trung vị, máy vast 56083610, PCIe 7.9 GB/s).",
                 table(["Cấu hình", "Trung vị"], [(r[0], r[3]) for r in TTFT1]))
CH_WIN = figure("Hình 4. Sau khi sửa lỗi: GPU làm gì trong 283 ms xử lý CacheBlend của một câu hỏi",
                hbar(WIN, 200, [0, 50, 100, 150, 200], lambda t: f"{t:.0f} ms", "Phân rã thời gian"),
                "<code>reports/bottlenecks.md</code> §1 (công cụ nsys, 4 câu hỏi). Phần nạp ghi chú chạy chồng lên thời gian chờ nên tổng các thanh lớn hơn 283 ms.",
                table(["Thành phần", "Thời gian"], [(r[0], r[3]) for r in WIN]))
CH_CAP = figure("Hình 5. Số câu hỏi phục vụ được mỗi giây khi nhiều người hỏi cùng lúc (cao hơn là tốt hơn)",
                hbar(CAP, 1.0, [0, 0.25, 0.5, 0.75, 1.0], lambda t: f"{t:.2f}", "Năng lực phục vụ"),
                "<code>reports/phase1_summary.md</code> §4 (1 000 câu hỏi đến ngẫu nhiên, máy vast 56133769). Bản thu nhỏ của Fig. 14 trong bài báo.",
                table(["Cấu hình", "Câu/giây"], [(r[0], r[3]) for r in CAP]))
CH_QR = figure("Hình 6. Qwen3-30B: điểm F1 thay đổi bao nhiêu so với tính đủ, theo tỉ lệ token được tính lại",
               linech([("MuSiQue", "s1", QR_MUS, -4), ("2Wiki", "s2", QR_WIK, 4)], [0, 0.16, 0.3, 0.5, 0.8, 1.0], rlab,
                      -0.14, 0.06, [-0.12, -0.08, -0.04, 0, 0.04], f1, "F1 theo r",
                      refs=[(0, "bằng tính đủ"), (-0.02, "ngưỡng của bài báo: giảm ≤ 0.02")],
                      xlab="tỉ lệ token được tính lại (r)", ylab="Δ F1"),
               "<code>reports/p2_cost.md</code> §1 (đường LMCache, đã sửa lỗi chép bảng; r = 100% là bản chưa sửa). Vạch dọc là khoảng tin cậy 95%.",
               table(["r", "MuSiQue Δ F1 [95%]", "2Wiki Δ F1 [95%]"],
                     [(rlab(a[0]), f"{f13(a[1])} [{f13(a[2])}, {f13(a[3])}]", f"{f13(b[1])} [{f13(b[2])}, {f13(b[3])}]")
                      for a, b in zip(QR_MUS, QR_WIK)]),
               legend([("MuSiQue (150 câu)", "s1"), ("2Wiki (200 câu)", "s2")]))
CH_MOD = figure("Hình 2. Cùng bộ code, cùng r = 16%: model của bài báo giữ được điểm, hai model Qwen3 thì không",
                vgroup(MODELS, [("MuSiQue", "s1"), ("2Wiki", "s2")], -0.09, 0.03, [-0.08, -0.06, -0.04, -0.02, 0, 0.02], f13,
                       "So sánh model", refs=[(-0.02, "ngưỡng của bài báo")]),
                "<code>reports/phase1_summary.md</code> §2 (Δ F1 so với chính model đó tính đủ).",
                table(["Model", "MuSiQue Δ F1", "2Wiki Δ F1"], [(g, f13(v[0]), f13(v[1])) for g, v in MODELS]),
                legend([("MuSiQue", "s1"), ("2Wiki", "s2")], "bar"))
CH_NOISE = figure("Hình 7. Model nhỏ, cùng một lượng nhiễu thêm vào K: đầu ra lệch bao nhiêu (cao hơn là nhạy hơn)",
                  vgroup(NOISE, [("Qwen3-0.6B", "s3"), ("Qwen2.5-0.5B", "s4")], 0, 17, [0, 4, 8, 12, 16],
                         lambda v: f"{v:.2f}" if v < 1 else f"{v:.1f}", "Độ nhạy với nhiễu", W=560),
                  "<code>reports/p2_diagnosis.md</code> §9 (KL ở token đầu ra, 20 câu MuSiQue, laptop). KL = độ lệch giữa hai phân phối dự đoán; 0 là giống hệt.",
                  table(["Mức nhiễu", "Qwen3-0.6B", "Qwen2.5-0.5B"], [(g, v[0], v[1]) for g, v in NOISE]),
                  legend([("Qwen3-0.6B (có QK-norm)", "s3"), ("Qwen2.5-0.5B (không có)", "s4")], "bar"))
CH_METH = figure("Hình 8. Các cách đã công bố, cùng mức tính lại ~16%: mất bao nhiêu câu đúng so với tính đủ",
                 dotci(METH, [("MuSiQue", "s1"), ("2Wiki", "s2")], -6, 18, [-5, 0, 5, 10, 15], pct, "So sánh phương pháp",
                       band=(-3.5, 3.3, "vùng nhiễu nền")),
                 "<code>results/judge/sig_table_2026-10-17.txt</code> (giám khảo AI, mất ròng theo % số câu, khoảng tin cậy 95%). Chấm trên 150 câu MuSiQue và 200 câu 2Wiki.",
                 table(["Cách", "MuSiQue [95%]", "2Wiki [95%]"],
                       [(lab, f"{pct1(a[0])} [{pct1(a[1])}, {pct1(a[2])}]", f"{pct1(b[0])} [{pct1(b[1])}, {pct1(b[2])}]")
                        for lab, (a, b) in METH]),
                 legend([("MuSiQue", "s1"), ("2Wiki", "s2")]))
CH_TRQ = figure("Hình 9a. Mất bao nhiêu câu đúng (giám khảo AI) theo tỉ lệ tính lại — MuSiQue",
                linech([("HKVD (đường LMCache)", "s1", TR_H, -4), ("ProphetKV (engine riêng)", "s2", TR_P, 4)],
                       [0, 0.16, 0.3, 0.5, 0.8], rlab, -6, 18, [-5, 0, 5, 10, 15], pct, "Mất câu đúng theo r",
                       refs=[(0, "không mất")], H=270, xlab="tỉ lệ token được tính lại (r)", ylab="mất ròng"),
                "<code>results/judge/sig_table_2026-10-17.txt</code>. HKVD đo trên đường LMCache (mặt nạ dưới-phải); ProphetKV đo trên engine riêng (mặt nạ chính xác). Vạch dọc là khoảng tin cậy 95%.",
                table(["r", "HKVD MuSiQue", "ProphetKV MuSiQue", "HKVD 2Wiki", "ProphetKV 2Wiki"],
                      [(rlab(r), next((pct1(p[1]) for p in TR_H if p[0] == r), "—"),
                        next((pct1(p[1]) for p in TR_P if p[0] == r), "—"),
                        next((pct1(p[1]) for p in TR_HW if p[0] == r), "—"),
                        next((pct1(p[1]) for p in TR_PW if p[0] == r), "—")) for r in (0, 0.16, 0.3, 0.5, 0.8)]),
                legend([("HKVD, cách gốc của CacheBlend", "s1"), ("ProphetKV", "s2")]))
CH_TRT = figure("Hình 9b. Thời gian tới chữ đầu tiên theo tỉ lệ tính lại (thấp hơn là nhanh hơn)",
                linech([("CacheBlend (đường LMCache, đã sửa)", "s1", TR_T, 0)], [0, 0.16, 0.3, 0.5, 0.8], rlab,
                       0, 0.8, [0, 0.2, 0.4, 0.6, 0.8], lambda v: f"{v:.2f} s", "Thời gian theo r",
                       refs=[(0.52, "tính lại toàn bộ: 0.52 s")], H=250, xlab="tỉ lệ token được tính lại (r)"),
                "<code>reports/p2_cost.md</code> §1 (MuSiQue; r = 30% và 50% đo trên máy khác có PCIe nhanh hơn, chỉ để xem xu hướng). Engine riêng (ProphetKV) chạy chậm vì viết để đo chất lượng nên không đưa vào đây.",
                table(["r", "Trung vị"], [(rlab(p[0]), sec(p[1])) for p in TR_T]))

# ---------------------------------------------------------------- page
CSS = r"""
<title>CacheBlend trên Qwen3</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:ital,wght@0,400;0,500;0,600;0,700;1,400&family=Lexend:wght@500;600&family=JetBrains+Mono:wght@400;500&display=swap">
<style>
/* Layout: one reading column (~68ch) with wider figures; report read top to bottom like a lab notebook. */
:root{
  --bg:#f5f6f8; --paper:#ffffff; --ink:#151922; --ink2:#454c5a; --muted:#737b8b; --rule:#e1e4ea; --wash:#eef1f6;
  --accent:#2a5bc4;
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; --m0:#9aa3b2; --grid:#e6e8ed; --axis:#bfc5cf;
  --good:#0b7a0b; --goodbg:#e6f4e6; --bad:#b42b2b; --badbg:#fbeaea; --part:#8a5a00; --partbg:#fbf1dc;
  --f-display:"Lexend", "Be Vietnam Pro", system-ui, sans-serif;
  --f-body:"Be Vietnam Pro", system-ui, -apple-system, "Segoe UI", sans-serif;
  --f-mono:"JetBrains Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#0f1217; --paper:#161a21; --ink:#eceff4; --ink2:#c2c8d3; --muted:#8c94a4; --rule:#2a2f39; --wash:#1f2530;
  --accent:#7aa5ff; --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --m0:#5d6574; --grid:#252a33; --axis:#3b414c;
  --good:#5cc95c; --goodbg:#16291a; --bad:#f07a7a; --badbg:#2e1818; --part:#e3b04f; --partbg:#2b2312; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#0f1217; --paper:#161a21; --ink:#eceff4; --ink2:#c2c8d3; --muted:#8c94a4; --rule:#2a2f39; --wash:#1f2530;
  --accent:#7aa5ff; --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --m0:#5d6574; --grid:#252a33; --axis:#3b414c;
  --good:#5cc95c; --goodbg:#16291a; --bad:#f07a7a; --badbg:#2e1818; --part:#e3b04f; --partbg:#2b2312; color-scheme:dark}
body{background:var(--bg);color:var(--ink);font:16px/1.65 var(--f-body);
  padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:0 64px}
.page{max-width:820px;margin:0 auto}
header{padding-block:48px 28px;border-bottom:1px solid var(--rule)}
.eyebrow{font:500 13px/1.4 var(--f-mono);color:var(--muted);letter-spacing:.04em}
h1{font:600 clamp(28px,4.6vw,40px)/1.18 var(--f-display);margin:12px 0 16px;text-wrap:balance;letter-spacing:-.01em}
h2{font:600 26px/1.25 var(--f-display);margin:0 0 12px;text-wrap:balance}
h3{font:600 19px/1.35 var(--f-display);margin:28px 0 8px;text-wrap:balance}
.lead{font-size:18px;color:var(--ink2);max-width:68ch;margin:0}
section{padding-block:40px 8px;border-bottom:1px solid var(--rule)}
p,li{max-width:68ch}
p{margin:0 0 14px}
ul,ol{margin:0 0 14px;padding-left:22px;display:grid;gap:6px}
a{color:var(--accent)}
code{font:13px/1.4 var(--f-mono);background:var(--wash);padding:1px 5px;border-radius:4px;overflow-wrap:anywhere}
.num{font-variant-numeric:tabular-nums}
.summary{background:var(--paper);border:1px solid var(--rule);border-radius:10px;padding:20px 22px;margin-top:24px}
.summary h2{font-size:20px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:18px 0 6px}
.tile{border-top:3px solid var(--ink);padding-top:10px}
.tile .v{font:600 30px/1.1 var(--f-display)}
.tile .l{font-size:14px;color:var(--ink2);margin-top:4px}
.toc{display:grid;gap:4px;margin:18px 0 0;padding-left:20px;font-size:15px}
.step{display:grid;grid-template-columns:auto 1fr;gap:4px 14px;margin:22px 0 6px;align-items:baseline}
.step .n{font:600 13px/1 var(--f-mono);color:var(--paper);background:var(--ink);border-radius:999px;padding:6px 9px}
.step h3{margin:0}
.step .d{grid-column:2;font:13px var(--f-mono);color:var(--muted)}
.qa{display:grid;grid-template-columns:7.5em 1fr;gap:6px 14px;margin:8px 0 16px;max-width:72ch}
.qa dt{font-weight:600;color:var(--ink2)}
.qa dd{margin:0}
.verdict{display:inline-flex;align-items:center;gap:6px;font:600 13px/1 var(--f-body);padding:5px 9px;border-radius:999px;white-space:nowrap}
.verdict::before{font-weight:700}
.v-no{color:var(--bad);background:var(--badbg)} .v-no::before{content:"✕"}
.v-yes{color:var(--good);background:var(--goodbg)} .v-yes::before{content:"✓"}
.v-part{color:var(--part);background:var(--partbg)} .v-part::before{content:"≈"}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;font-size:14px;width:100%;min-width:520px}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-weight:600;color:var(--ink2);font-size:13px}
td{font-variant-numeric:tabular-nums}
.hyp td:last-child{white-space:nowrap}
figure{margin:24px 0 28px;background:var(--paper);border:1px solid var(--rule);border-radius:10px;padding:16px 16px 12px}
.ftitle{font:600 15px/1.4 var(--f-body);margin-bottom:10px;text-wrap:balance}
.src{font-size:12.5px;color:var(--muted);margin:8px 0 0;max-width:none}
svg.chart{display:block;min-width:520px;max-width:100%;height:auto}
svg text{font-family:var(--f-body)}
.grid{stroke:var(--grid);stroke-width:1}
.axis{stroke:var(--axis);stroke-width:1}
.ref{stroke:var(--muted);stroke-width:1}
.reflab{fill:var(--muted);font-size:12px}
.tick{fill:var(--muted);font-size:12px}
.lab{fill:var(--ink2);font-size:13.5px}
.lab.b{fill:var(--ink);font-weight:600}
.val{fill:var(--ink);font-size:13px;font-weight:600}
.val.sm{font-size:12px}
.band{fill:var(--wash)}
.hit{fill:transparent}
.m0{fill:var(--m0)} .m1{fill:var(--s1)} .m2{fill:var(--s2)}
.wash{fill:var(--s1);fill-opacity:.16}
.s1{fill:var(--s1);stroke:var(--s1)} .s2{fill:var(--s2);stroke:var(--s2)} .s3{fill:var(--s3);stroke:var(--s3)} .s4{fill:var(--s4);stroke:var(--s4)}
path.s1,path.s2,path.s3,path.s4{stroke:none}
path.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
path.line.s1{stroke:var(--s1)} path.line.s2{stroke:var(--s2)}
.whisk{stroke-width:2;fill:none;stroke-linecap:round;opacity:.55}
.dot{stroke:var(--paper);stroke-width:2}
.mark{outline:none;cursor:default}
.mark:hover path,.mark:focus path,.mark:hover .dot,.mark:focus .dot{filter:brightness(1.12)}
.mark:focus-visible .hit{stroke:var(--accent);stroke-width:2}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13.5px;color:var(--ink2);margin:0 0 8px}
.legend span{display:inline-flex;align-items:center;gap:7px}
.key{display:inline-block}
.key.dot{width:10px;height:10px;border-radius:50%}
.key.bar{width:12px;height:12px;border-radius:3px}
.key.line{width:16px;height:2px}
.key.s1{background:var(--s1)} .key.s2{background:var(--s2)} .key.s3{background:var(--s3)} .key.s4{background:var(--s4)}
details.tbl{margin-top:8px;font-size:14px}
details.tbl summary{cursor:pointer;color:var(--accent);font-size:13.5px}
details.tbl summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.callout{border-left:3px solid var(--accent);background:var(--paper);padding:12px 16px;margin:18px 0;border-radius:0 8px 8px 0;max-width:72ch}
.callout p:last-child{margin-bottom:0}
.options{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:14px;margin:18px 0}
.opt{background:var(--paper);border:1px solid var(--rule);border-radius:10px;padding:16px 18px;min-width:0}
.opt h3{margin:0 0 6px;font-size:17px}
.opt .meta{font:13px var(--f-mono);color:var(--muted);margin-bottom:8px}
.opt p,.opt li{font-size:15px}
.gloss dt{font-weight:600;margin-top:10px}
.gloss dd{margin:2px 0 0;max-width:68ch;color:var(--ink2)}
#tip{position:fixed;z-index:10;pointer-events:none;background:var(--ink);color:var(--paper);font:13px/1.45 var(--f-body);
  padding:8px 10px;border-radius:6px;max-width:300px;white-space:pre-line;box-shadow:0 4px 16px rgba(0,0,0,.18)}
#tip strong{display:block;font-size:14px}
@media (max-width:560px){.qa{grid-template-columns:1fr}.qa dt{margin-top:6px}h2{font-size:22px}}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style>
"""

JS = r"""
<div id="tip" hidden></div>
<script>
(function(){
  const tip=document.getElementById('tip');
  function fill(el){
    tip.replaceChildren();
    const lines=(el.getAttribute('data-tip')||'').split('\n');
    const s=document.createElement('strong'); s.textContent=lines[0]; tip.appendChild(s);
    for(const l of lines.slice(1)){const d=document.createElement('div'); d.textContent=l; tip.appendChild(d);}
    tip.hidden=false;
  }
  function place(x,y){
    const r=tip.getBoundingClientRect(); let L=x+14, T=y+14;
    if(L+r.width>innerWidth-8) L=x-r.width-14; if(T+r.height>innerHeight-8) T=y-r.height-14;
    tip.style.left=Math.max(8,L)+'px'; tip.style.top=Math.max(8,T)+'px';
  }
  document.querySelectorAll('[data-tip]').forEach(el=>{
    el.addEventListener('pointerenter',e=>{fill(el);place(e.clientX,e.clientY);});
    el.addEventListener('pointermove',e=>place(e.clientX,e.clientY));
    el.addEventListener('pointerleave',()=>{tip.hidden=true;});
    el.addEventListener('focus',()=>{fill(el);const b=el.getBoundingClientRect();place(b.left+b.width/2,b.top);});
    el.addEventListener('blur',()=>{tip.hidden=true;});
  });
})();
</script>
"""


def V(kind, text):
    return f'<span class="verdict v-{kind}">{esc(text)}</span>'


def step(n, title, date):
    return f'<div class="step"><span class="n">{n}</span><h3>{title}</h3><span class="d">{date}</span></div>'


def qa(**kw):
    names = {"van_de": "Vấn đề", "gia_thuyet": "Giả thuyết", "thi_nghiem": "Thí nghiệm", "ket_qua": "Kết quả",
             "ket_luan": "Kết luận", "vi_sao": "Vì sao"}
    return '<dl class="qa">' + "".join(f"<dt>{names[k]}</dt><dd>{v}</dd>" for k, v in kw.items()) + "</dl>"


BODY = f"""
<div class="page">
<header>
  <div class="eyebrow">DỰ ÁN SERVING-RAG · BÁO CÁO GIAI ĐOẠN 1 · 17/10/2026</div>
  <h1>Dùng lại phần đã đọc của tài liệu: CacheBlend trên Qwen3-30B và một GPU L4</h1>
  <p class="lead">Báo cáo kể lại giai đoạn 1 theo đúng trình tự đã làm: bài toán, vấn đề gặp phải, giả thuyết, thí nghiệm
  kiểm chứng, giả thuyết nào bị bác bỏ, cái nào được giữ lại, và vì sao. Mọi con số là số đo của chính dự án, trừ chỗ ghi rõ
  là số của bài báo. Thuật ngữ được giải thích ngay khi dùng; bảng giải thích đầy đủ ở cuối trang.</p>

  <div class="summary">
    <h2>Tóm tắt trong một phút</h2>
    <div class="tiles">
      <div class="tile"><div class="v">1.6× nhanh hơn</div><div class="l">trả lời một câu hỏi khi tính lại 16% token (0.32 s so với 0.52 s)</div></div>
      <div class="tile"><div class="v">32% → 25%</div><div class="l">tỉ lệ trả lời đúng trên bộ câu hỏi khó MuSiQue ở cùng mức đó (2Wiki: 37.5% → 34.5%)</div></div>
      <div class="tile"><div class="v">$10.2</div><div class="l">tổng tiền thuê GPU của cả giai đoạn</div></div>
    </div>
    <ol>
      <li>Kỹ thuật CacheBlend <b>chạy được</b> trên cấu hình đã chọn sau khi sửa 9 lỗi. Bốn lỗi trong đó làm kết quả sai mà không báo gì.</li>
      <li><b>Cách đo của ta đúng:</b> trên chính model mà bài báo dùng (Mistral-7B), ta lặp lại được kết quả của bài báo.</li>
      <li><b>Với một câu hỏi, CacheBlend nhanh hơn 1.6×</b>, sau khi tìm ra và sửa một lỗi chép dữ liệu thừa 3.2 GB mỗi câu hỏi.</li>
      <li><b>Nhưng Qwen3 trả lời kém đi.</b> Ở mức tính lại 16% (mức bài báo khuyên), tỉ lệ trả lời đúng trên MuSiQue giảm từ 32% xuống khoảng 25%.
        Muốn gần như không mất thì phải tính lại khoảng 50% (cách ProphetKV), và khi đó gần như hết lợi thế tốc độ.</li>
      <li><b>Nguyên nhân không nằm ở cài đặt hay cách chọn token.</b> Bằng chứng phù hợp nhất là họ model Qwen3 "nhạy" với sai lệch trong
        bộ nhớ đệm. Một bài báo độc lập cũng thấy điều này trên Qwen3-8B.</li>
      <li><b>Khi nhiều người hỏi cùng lúc, bản hiện tại còn kém cách thường</b>, vì nó xử lý tuần tự từng câu hỏi. Sửa chỗ này là
        việc của giai đoạn 2 (tối ưu tốc độ), <b>chưa làm</b>.</li>
    </ol>
  </div>
  <ol class="toc">
    <li><a href="#bai-toan">Bài toán</a></li>
    <li><a href="#do">Cấu hình và cách đo</a></li>
    <li><a href="#hanh-trinh">Hành trình: sáu chặng thí nghiệm</a></li>
    <li><a href="#cai-gia">Bức tranh đánh đổi: tốc độ đổi lấy chất lượng</a></li>
    <li><a href="#gioi-han">Mức độ tin cậy và những gì chưa làm</a></li>
    <li><a href="#tiep">Các hướng đi tiếp (để bạn chọn)</a></li>
    <li><a href="#chi-phi">Chi phí</a></li>
    <li><a href="#thuat-ngu">Giải thích thuật ngữ</a></li>
  </ol>
</header>

<section id="bai-toan">
  <h2>1. Bài toán</h2>
  <h3>Trợ lý trả lời dựa trên tài liệu phải "đọc" rất nhiều trước khi nói</h3>
  <p>Khi hỏi một trợ lý AI về tài liệu, hệ thống thường tìm vài đoạn văn liên quan (trong thí nghiệm của ta là 6 đoạn), dán chúng
  trước câu hỏi rồi đưa cho model đọc. Cách làm này gọi là <b>RAG</b> (tạo câu trả lời có tra cứu). Một câu hỏi như vậy dài khoảng
  3 100 <b>token</b> (token là mẩu chữ mà model xử lý, cỡ 3/4 một từ tiếng Anh).</p>
  <p>Trước khi viết chữ đầu tiên, model phải đọc hết các token đó. Câu trả lời trong RAG thường ngắn (vài chục token), nên bước đọc
  này chiếm phần lớn thời gian người dùng phải chờ. Ta đo nó bằng <b>thời gian tới chữ đầu tiên</b>.</p>

  <h3>Ghi chú của model và vì sao khó dùng lại</h3>
  <p>Khi đọc mỗi token, model để lại một "ghi chú" ở mỗi lớp của nó. Ghi chú này gọi là <b>bộ nhớ đệm KV</b>, gồm hai vector K và V.
  Lúc viết câu trả lời, model chỉ cần tra các ghi chú. Nếu ghi chú của một đoạn văn đã có sẵn từ lần trước thì không cần đọc lại đoạn đó.</p>
  <p>Khó ở chỗ ghi chú của một token phụ thuộc vào <i>mọi thứ đứng trước nó</i>. Cách dùng lại phổ biến hiện nay (gọi là
  <b>prefix caching</b>) chỉ dùng được khi phần đầu của câu hỏi giống hệt lần trước. Trong RAG, các đoạn văn tìm được thay đổi theo
  từng câu hỏi và xuất hiện theo thứ tự khác nhau, nên phần đầu hiếm khi trùng.</p>

  <h3>Ý tưởng của CacheBlend</h3>
  <p>CacheBlend (bài báo EuroSys 2025, arXiv 2405.16444) làm thế này: tính ghi chú cho <i>từng đoạn văn riêng lẻ</i> một lần và lưu lại.
  Khi có câu hỏi, lấy ghi chú của các đoạn liên quan ghép lại với nhau. Ghép kiểu này thiếu một thứ: lúc tính riêng, các đoạn không
  "nhìn thấy" nhau. CacheBlend bù bằng cách <b>tính lại một tỉ lệ nhỏ r token</b>, chọn những token có ghi chú lệch nhiều nhất so với
  khi đọc đủ. Cách chọn này có tên <b>HKVD</b>.</p>
  {CH_DIAG}
  <p><b>Số của bài báo</b> (máy A40, các model 7–70 tỉ tham số): r dưới 15% thường là đủ, chất lượng giảm không quá 0.02 điểm, nhanh
  hơn 2.2–3.3 lần so với đọc lại toàn bộ.</p>
  <div class="callout"><p><b>Câu hỏi của dự án:</b> mang ý tưởng này lên một cấu hình cụ thể, rẻ, hiện đại. Có đạt được như bài báo không?
  Nếu không thì vì sao, và cái giá phải trả là bao nhiêu? Dự án là kỹ thuật: <b>không tự nghĩ ra thuật toán mới</b>, chỉ dùng những gì
  đã được công bố (có nguồn), rồi đo và tối ưu.</p></div>
</section>

<section id="do">
  <h2>2. Cấu hình và cách đo</h2>
  <div class="scroll"><table>
    <thead><tr><th>Thành phần</th><th>Lựa chọn</th><th>Vì sao</th></tr></thead>
    <tbody>
      <tr><td>Model</td><td>Qwen3-30B-A3B-Instruct-2507</td><td>30 tỉ tham số nhưng mỗi token chỉ dùng khoảng 3 tỉ. Model chia thành 128 "chuyên gia"
        và mỗi token chỉ gọi 8 (kiến trúc <b>MoE</b>), nên chạy nhanh. Các model mới hơn (Qwen3.5/3.6, Nemotron 3) phần lớn không có ghi chú
        theo từng token, nên CacheBlend không áp dụng được.</td></tr>
      <tr><td>Nén trọng số</td><td>4-bit (W4A16)</td><td>Để vừa GPU 24 GB: trọng số chiếm 15.6 GiB, còn chỗ cho ghi chú của khoảng 38 000 token.</td></tr>
      <tr><td>GPU</td><td>NVIDIA L4 24 GB, thuê theo giờ trên vast.ai</td><td>Rẻ (khoảng $0.14–0.41/giờ). Một số công cụ đo chi tiết bị chặn trên máy thuê.</td></tr>
      <tr><td>Phần mềm</td><td>vLLM 0.31 + LMCache 0.5.6</td><td>vLLM là máy chủ chạy model. LMCache là thư viện lưu và nạp ghi chú, có sẵn một bản CacheBlend.</td></tr>
    </tbody></table></div>
  <h3>Đo chất lượng bằng hai thước, luôn đặt cạnh nhau</h3>
  <ul>
    <li><b>Dữ liệu:</b> MuSiQue (150 câu, câu hỏi cần nối nhiều bước suy luận, khó) và 2WikiMultihopQA (200 câu), đúng như bài báo. Mỗi câu
      kèm 6 đoạn văn.</li>
    <li><b>F1</b>: mức trùng chữ giữa câu trả lời và đáp án chuẩn. Đây là thước của bài báo. Nhược điểm: phạt câu trả lời đúng nhưng viết
      khác chữ, ví dụ "USA" so với "United States".</li>
    <li><b>Giám khảo AI</b>: một model Claude đọc câu hỏi, đáp án chuẩn và câu trả lời rồi chấm đúng hay sai. Giám khảo không biết câu trả lời
      đến từ cách nào, và chấm theo một bộ quy tắc viết sẵn (<code>results/judge/RUBRIC.md</code>). Tổng cộng đã chấm hơn 3 100 cặp.</li>
    <li><b>Luôn so với chính model đó khi đọc đủ</b> (gọi là <b>tính lại toàn bộ</b>, hay full recompute), trên đúng từng câu hỏi. Nhờ vậy
      con số chỉ phản ánh phần mất do CacheBlend gây ra.</li>
    <li><b>"Mất ròng"</b> = số câu đọc đủ trả lời đúng mà CacheBlend trả lời sai, trừ đi số câu ngược lại. Kết quả tính theo % tổng số câu.</li>
  </ul>
</section>

<section id="hanh-trinh">
  <h2>3. Hành trình: sáu chặng thí nghiệm</h2>
  <p>Mỗi chặng dưới đây đi theo một khuôn: vấn đề gặp phải, giả thuyết đặt ra, thí nghiệm để kiểm, kết quả, kết luận (bác bỏ hay giữ lại),
  và lý do.</p>

  {step(1, "Làm cho nó chạy", "15/10/2026")}
  {qa(van_de="Bản CacheBlend trong LMCache không hỗ trợ Qwen3-MoE và không khớp với vLLM 0.31.",
      thi_nghiem="Đọc mã nguồn, sửa từng chỗ trong một file vá riêng (<code>blend/patch.py</code>), viết test cho từng chỗ sửa.",
      ket_qua="Sửa 9 lỗi, còn 2 lỗi mở. Bốn lỗi <b>không báo gì</b>: kết quả trông hợp lệ, nhưng thực ra CacheBlend không hề chạy, hoặc trả lời rác.",
      ket_luan="Từ đó, mỗi lần chạy ta đều ghi số token thực sự được dùng lại và dừng ngay nếu bằng 0.")}
  <div class="scroll"><table>
    <thead><tr><th>Lỗi (diễn đạt đơn giản)</th><th>Hậu quả</th><th>Trạng thái</th></tr></thead>
    <tbody>
      <tr><td>Không nhận ra model Qwen3-MoE; không khởi tạo được với vLLM 0.31; không hiểu định dạng bộ nhớ mới; gọi phần chuyên gia ngoài lịch của máy chủ</td><td>Báo lỗi, không chạy</td><td>Đã sửa</td></tr>
      <tr><td>Ký hiệu ngăn cách các đoạn bị cắt mất khoảng trắng khi đọc cấu hình</td><td><b>Âm thầm:</b> không đoạn nào khớp, CacheBlend biến thành đọc lại toàn bộ</td><td>Đã sửa</td></tr>
      <tr><td>Code bỏ nhầm một token đầu (Qwen không có token mở đầu như Llama)</td><td><b>Âm thầm:</b> không khớp bộ đệm</td><td>Đã sửa</td></tr>
      <tr><td>Câu hỏi lặp lại cũng bị lấy từ bộ đệm</td><td><b>Âm thầm:</b> không còn gì để tính, trả lời rác</td><td>Đã sửa</td></tr>
      <tr><td>Bộ MultiNews: trả lời rác từ câu thứ 16 trở đi</td><td><b>Âm thầm</b></td><td>Chưa tìm ra gốc</td></tr>
      <tr><td>Máy chủ sập khi nhiều câu hỏi xếp hàng</td><td>Không phục vụ được tải thật</td><td>Một lỗi đã sửa, một lỗi còn mở</td></tr>
      <tr><td>Bảng xoay vị trí 64 MiB bị chép lại ở mỗi lớp (xem chặng 3)</td><td>Chậm gấp 3.4 lần</td><td>Đã sửa</td></tr>
    </tbody></table></div>
  <p class="src">Nguồn: <code>reports/weaknesses.md</code> (A1–A14, B12), <code>reports/phase1_summary.md</code> §1.</p>

  {step(2, "Kiểm tra cây thước trước khi đổ lỗi cho model", "16/10/2026")}
  {qa(van_de="Lần chạy đầu, Qwen3 mất 0.05–0.08 điểm F1, vượt xa ngưỡng 0.02 của bài báo.",
      gia_thuyet="Bộ code chạy và chấm của ta có lỗi.",
      thi_nghiem="Chạy y hệt trên Mistral-7B, model mà bài báo dùng. Chạy thêm Qwen3-4B, một model cùng họ nhưng không có kiến trúc chuyên gia.",
      ket_qua="Mistral-7B chỉ đổi −0.009 / +0.016 điểm (trong ngưỡng) và nhanh hơn 2.6 lần (bài báo: 2.2–3.3 lần). Qwen3-4B mất giống Qwen3-30B.",
      ket_luan=V("no", "Bác bỏ: bộ code không lỗi") + " Vấn đề nằm ở họ model Qwen3, không phải ở kiến trúc chuyên gia.")}
  {CH_MOD}

  {step(3, "Tốc độ của một câu hỏi", "15–16/10/2026")}
  <p>Trước khi đo, ta đặt ra hai giả thuyết bằng tính toán trên giấy, rồi kiểm bằng số đo:</p>
  <div class="scroll"><table class="hyp">
    <thead><tr><th>Giả thuyết</th><th>Số đo</th><th>Kết luận</th></tr></thead>
    <tbody>
      <tr><td><b>H1.</b> Phần chuyên gia gần như không nhanh hơn khi tính ít token, vì thời gian chủ yếu dành để đọc trọng số từ bộ nhớ, không phải để tính.</td>
        <td>Từ 64 tới 512 token, thời gian gần như không đổi (1.8 → 2.1 ms mỗi lớp). Tính lại 16% chỉ giảm phần chuyên gia 4.2 lần, không phải 6.25 lần.</td><td>{V("yes", "Phù hợp")}</td></tr>
      <tr><td><b>H2.</b> Nạp ghi chú từ RAM lên GPU rẻ hơn tính lại ít nhất 12 lần.</td>
        <td>Rẻ hơn 15 lần trên máy có đường truyền chậm, 48 lần trên máy nhanh.</td><td>{V("yes", "Phù hợp")}</td></tr>
      <tr><td><b>H4.</b> Phần lớn thời gian xử lý CacheBlend là chờ Python ra lệnh, không phải tính.</td>
        <td>Sau khi sửa lỗi bên dưới, GPU rảnh khoảng 55% thời gian (Hình 4).</td><td>{V("yes", "Xác nhận")}</td></tr>
    </tbody></table></div>
  <p class="src">Nguồn: <code>reports/p1.md</code>, <code>reports/bottlenecks.md</code>.</p>
  {qa(van_de="Lần đo đầu tiên, CacheBlend <b>chậm hơn</b> cách thường (1.10 s so với 0.52 s), ngược với bài báo.",
      thi_nghiem="Ghi lại từng việc GPU làm, chính xác tới micro giây (công cụ nsys).",
      ket_qua="Mỗi câu hỏi, LMCache chép 3.2 GB lên GPU, gấp 10 lần lượng ghi chú thật cần nạp. Thủ phạm là một bảng xoay vị trí (<b>RoPE</b>, cách model đánh dấu vị trí của token) nặng 64 MiB, bị chép lại ở mỗi lớp trong 48 lớp.",
      ket_luan="Sửa một dòng để giữ bảng này trên GPU: còn <b>0.32 s, nhanh hơn cách thường 1.6 lần</b>. Chất lượng không đổi.")}
  {CH_TTFT}
  <p>Sau khi sửa, GPU vẫn ngồi chờ hơn nửa thời gian. Lý do: Python phải gửi khoảng 5 000 lệnh nhỏ cho mỗi câu hỏi. Phần tính toán
  thật (chuyên gia, chú ý) đã gần trần phần cứng. Phần chờ này là mục tiêu số một cho giai đoạn 2.</p>
  {CH_WIN}

  {step(4, "Khi nhiều người hỏi cùng lúc", "16/10/2026")}
  {qa(thi_nghiem="Bản thu nhỏ của thí nghiệm Fig. 14 trong bài báo: 1 000 câu hỏi đến ngẫu nhiên, đo xem máy chủ phục vụ được bao nhiêu câu mỗi giây.",
      ket_qua="CacheBlend (kể cả đã sửa) phục vụ <b>ít hơn</b> cách thường. Bài báo thì báo cáo tăng 2.8–5 lần.",
      vi_sao="(1) LMCache xử lý CacheBlend tuần tự từng câu hỏi, chặn cả máy chủ trong lúc đó. (2) LMCache tra bộ đệm theo thứ tự và dừng ở đoạn đầu tiên không có, nên chỉ 3.8–8.4% token được dùng lại, trái với ý tưởng của CacheBlend. (3) Thời gian chờ Python như ở chặng 3.",
      ket_luan="Đây là điểm yếu của cài đặt, không phải của ý tưởng. Sửa là việc của giai đoạn 2.")}
  {CH_CAP}

  {step(5, "Vì sao Qwen3 trả lời kém đi", "16/10/2026")}
  <p>Bài báo cho rằng tính lại 5–18% token là đủ (giả thuyết <b>H3</b> của ta). Trên Qwen3-30B, điểm gần như không hồi phục khi tăng r
  từ 0 lên 50%. Chỉ ở 80% chất lượng mới trở lại, và lúc đó CacheBlend đã chậm hơn đọc lại toàn bộ.</p>
  {CH_QR}
  <p>{V("no", "H3 bị bác bỏ cho Qwen3")} Bảy giả thuyết về nguyên nhân đã được kiểm lần lượt. Một số thí nghiệm chạy trên cặp model nhỏ
  Qwen3-0.6B và Qwen2.5-0.5B ở laptop cho rẻ; chỗ nào làm vậy được ghi rõ.</p>
  <div class="scroll"><table class="hyp">
    <thead><tr><th>Giả thuyết</th><th>Thí nghiệm và kết quả</th><th>Kết luận</th></tr></thead>
    <tbody>
      <tr><td>Do lỗi cài đặt của ta</td><td>Sáu phép thử: điền chỗ trống giữa các đoạn, đo độ lệch trên V thay vì K, chọn token ở lớp 4 thay vì lớp 1,
        kiểm phép xoay vị trí (đúng tới mức làm tròn số)… Không phép nào cứu được. Mistral-7B đạt trên cùng bộ code.</td><td>{V("no", "Bác bỏ")}</td></tr>
      <tr><td>Do kiến trúc chuyên gia khuếch đại sai lệch</td><td>Qwen3-4B, không có chuyên gia, cũng mất 0.06 điểm.</td><td>{V("no", "Bác bỏ")}</td></tr>
      <tr><td>Sai lệch không tập trung vào ít token, nên tiền đề của HKVD sai</td><td>Đúng là không tập trung (15% token lệch nhất chỉ chiếm 34–44% tổng
        sai lệch). Nhưng Mistral-7B cũng vậy mà vẫn đạt, nên chỉ số này không giải thích được gì.</td><td>{V("no", "Bác bỏ")}</td></tr>
      <tr><td>HKVD chọn sai token</td><td>Model nhỏ: chọn theo độ lệch thật đo được sau đó ("biết trước đáp án") cũng không tốt hơn. Model 30B: ba cách chọn
        khác đã công bố (ProphetKV, EPIC, lọc dần nhiều lớp) đều không hơn (chặng 6).</td><td>{V("no", "Bác bỏ")}</td></tr>
      <tr><td>"Điểm hút giả": token đầu mỗi đoạn tính riêng hút chú ý của model</td><td>Có thật: khi không tính lại gì, câu hỏi dồn 41–50% chú ý vào
        các token đó (khi đọc đủ: 0.2%). Nhưng ở r ≥ 16%, HKVD tự chọn đúng các token này để tính lại. Khử chúng trước không giúp thêm.</td><td>{V("part", "Có thật, không phải nguyên nhân")}</td></tr>
      <tr><td>"Mặt nạ dưới-phải" cho token tính lại nhìn trộm token đứng sau nó (cả hai bản code gốc đều dùng)</td><td>Thay bằng mặt nạ chính xác: model nhỏ
        giảm khoảng 37% sai lệch; model 30B lấy lại khoảng 0.02 điểm F1. Vẫn chưa đủ trên MuSiQue.</td><td>{V("part", "Một phần")}</td></tr>
      <tr><td>Qwen3 nhạy với sai lệch trong K</td><td>Model nhỏ: với cùng 30% nhiễu thêm vào K, đầu ra của Qwen3 lệch gấp khoảng 5 lần Qwen2.5 (Hình 7).
        Chú ý của Qwen3 "sắc" hơn: nó dồn vào rất ít token, nên sai lệch nhỏ không đổi gì, còn sai lệch lớn thì đổi hẳn chỗ nó nhìn.
        Bài báo Attuner (arXiv 2609.36722, số của tác giả) cũng thấy CacheBlend làm Qwen3-8B mất 5.2 điểm F1 trên MuSiQue.</td><td>{V("yes", "Phù hợp, chưa chứng minh")}</td></tr>
    </tbody></table></div>
  <p class="src">Nguồn: <code>reports/p2_diagnosis.md</code> §1–13.</p>
  {CH_NOISE}
  <div class="callout"><p>Qwen3 có một bước chuẩn hóa riêng cho Q và K (gọi là <b>QK-norm</b>) mà Mistral và Qwen2.5 không có. Đây là
  <b>ứng viên</b> giải thích độ nhạy, nhưng ta chưa tách được nó khỏi các khác biệt khác giữa hai họ model.</p></div>

  {step(6, "Thử các cách đã công bố khác, chấm bằng giám khảo AI", "16–17/10/2026")}
  {qa(van_de="Nếu HKVD không đủ, liệu các phương pháp mới hơn (công bố sau CacheBlend) có cứu được không?",
      thi_nghiem="Viết một engine riêng (<code>blend/engine.py</code>) để thử nhiều cách chọn token trên cùng model. Kiểm đúng bằng 58 test so với bản tham chiếu, và khi tính lại 100% thì ra đúng đầu ra của cách thường. Các cách đã thử: ProphetKV (2602.02579), EPIC (2410.15332), lọc dần nhiều lớp (bài báo CacheBlend §4.3), APE (2502.05431), khử điểm hút giả trước.",
      ket_qua="Ở mức tính lại khoảng 16%, mọi cách đều như nhau: MuSiQue mất 7–10% số câu, 2Wiki mất 1–5%. Không cách nào hơn HKVD một cách đáng tin. APE (dò 14 cấu hình) cho kết quả y hệt khi không dùng nó trên 74 câu chưa dùng để chỉnh.",
      ket_luan=V("no", "Bác bỏ: không cách chọn token nào cứu được ở mức tính lại thấp"))}
  {CH_METH}
  <p><b>Cách đọc Hình 8:</b> mỗi chấm là số câu mất ròng; vạch ngang là khoảng tin cậy 95%. Nếu thử trên một bộ câu hỏi khác cùng loại,
  giá trị thật nhiều khả năng nằm trong khoảng đó. Vùng xám là <b>mức nhiễu nền</b>: chỉ bỏ ký hiệu ngăn cách giữa các đoạn, một thay đổi
  vô hại, mà kết quả đã dao động khoảng ±3%. Chấm nằm trong vùng xám nghĩa là không phân biệt được với "không mất gì".</p>
  <p><b>F1 và giám khảo không phải lúc nào cũng nói giống nhau.</b> Trên 2Wiki ở r = 16%, F1 báo giảm 0.029 điểm, nhưng giám khảo chỉ thấy mất
  ròng 2 câu trên 200 (1%). F1 phạt những câu trả lời đúng nhưng viết khác chữ. Trên MuSiQue, cả hai thước cùng báo mất thật.</p>
  <p class="src">Ghi chú trung thực: vòng thử APE dừng sớm vì hết bộ nhớ GPU ở bước cuối (<code>blend/engine.py:409</code>). Phần 2Wiki của APE không có số.
  Đã quyết định không chạy lại, vì lỗi sẽ lặp ở cùng câu hỏi và số đã có đủ kết luận. Chi tiết: <code>reports/p2_diagnosis.md</code> §14–15.</p>
</section>

<section id="cai-gia">
  <h2>4. Bức tranh đánh đổi: tốc độ đổi lấy chất lượng</h2>
  <p>Hai hình dưới dùng chung trục ngang (tỉ lệ token tính lại). Kéo r lên thì mất ít câu đúng hơn, nhưng chậm hơn. Ở khoảng 50%,
  CacheBlend chỉ còn nhanh hơn cách thường rất ít.</p>
  {CH_TRQ}
  {CH_TRT}
  <div class="scroll"><table>
    <thead><tr><th>Mức tính lại</th><th>Chất lượng (MuSiQue / 2Wiki)</th><th>Tốc độ một câu hỏi</th><th>Dùng khi</th></tr></thead>
    <tbody>
      <tr><td>16% (HKVD)</td><td>mất ~7% / ~1–3% số câu; F1 −0.06 / −0.03</td><td>0.32 s, nhanh hơn 1.6×</td><td>Ưu tiên tốc độ, chấp nhận mất một ít câu khó</td></tr>
      <tr><td>50% (ProphetKV)</td><td>mất 2.7% / 0.5%; F1 −0.015 / −0.001; 79–82% câu trả lời trùng hệt cách thường (nhiễu nền 83–88%)</td><td>đo với HKVD trong LMCache: 0.47–0.49 s, gần như hết lợi</td><td>Cần gần như không mất; chờ tối ưu tốc độ</td></tr>
      <tr><td>80%</td><td>không mất</td><td>0.66 s, chậm hơn cách thường</td><td>Không có lý do dùng: đọc lại toàn bộ tốt hơn</td></tr>
    </tbody></table></div>
  <div class="callout">
    <p><b>Để so sánh:</b> Qwen3-30B dùng CacheBlend vẫn trả lời đúng nhiều bằng hoặc hơn Mistral-7B đọc đủ (MuSiQue 25.3% so với 26.0%,
    2Wiki 36.5% so với 34.5% số câu, theo giám khảo). Cái giá là có thật, nhưng model vẫn tốt hơn model mà bài báo dùng.</p>
    <p><b>Ước tính, chưa đo:</b> ở r = 50%, nếu cài đặt được tối ưu thì CacheBlend có thể nhanh hơn cách thường khoảng 1.1–1.3 lần
    (công thức ở <code>reports/p2_cost.md</code> §4). Lý do: phần chú ý vẫn phải đọc mọi ghi chú, và phần chuyên gia không nhanh hơn khi tính ít token (H1).</p>
  </div>
</section>

<section id="gioi-han">
  <h2>5. Mức độ tin cậy và những gì chưa làm</h2>
  <ul>
    <li><b>Cỡ mẫu nhỏ:</b> 150 và 200 câu, giống bài báo. Ta biết mức mất nằm trong một khoảng (ví dụ ProphetKV r = 50% trên MuSiQue: từ 0 tới
      khoảng 7%), chưa biết một con số chính xác. Muốn biết tới ±1.5% cần khoảng 1 100 câu (ước tính bằng công thức).</li>
    <li><b>Mỗi cấu hình chạy một lần.</b> Chênh lệch vài câu giữa hai cấu hình gần nhau là dao động ngẫu nhiên. Ví dụ HKVD 30% mất nhiều hơn HKVD 16%,
      ngược xu hướng chung.</li>
    <li><b>Chỉ hai bộ câu hỏi nhiều bước trên Wikipedia.</b> Với tài liệu nội bộ, câu hỏi dài hơn hoặc số đoạn khác, mức mất có thể khác.</li>
    <li><b>Giám khảo AI cũng có thể chấm sai.</b> Khoảng 4% ca ranh giới đổi kết quả khi chấm lại. Vì vậy luôn báo kèm F1.</li>
    <li><b>Cơ chế "Qwen3 nhạy" chủ yếu đo trên model nhỏ</b> (0.5–0.6 tỉ tham số). Trên 30B mới kiểm phần mặt nạ.</li>
    <li><b>Chưa có:</b> số CacheBlend hợp lệ cho bộ MultiNews; thí nghiệm Fig. 14 bản đầy đủ; đo tốc độ thật của ProphetKV; phần 2Wiki của APE.</li>
  </ul>
</section>

<section id="tiep">
  <h2>6. Các hướng đi tiếp (để bạn chọn; chưa làm gì)</h2>
  <div class="options">
    <div class="opt"><h3>A. Chốt cái giá, sang giai đoạn 2 (tối ưu tốc độ)</h3>
      <div class="meta">cần thuê GPU · chưa ước tính tổng giờ</div>
      <p>Gộp nhiều câu hỏi vào một lượt; bỏ thời gian chờ Python (CUDA graph, gộp kernel); nạp ghi chú song song với tính; tra bộ đệm không theo thứ tự.</p>
      <p><b>Ước tính, chưa đo:</b> một câu hỏi 0.32 → khoảng 0.18 s; dưới tải có thể vượt cách thường. Không cải thiện chất lượng.</p></div>
    <div class="opt"><h3>B. Thử Gemma 4 26B-A4B</h3>
      <div class="meta">~1 giờ L4 · ~$0.4</div>
      <p>Chỉ đo chất lượng khi đọc đủ, so với Qwen3, để xem có đáng chuyển model không. Theo bên thứ ba, Gemma 4 suy luận trên văn bản dài tốt hơn.</p>
      <p><b>Rủi ro:</b> Gemma 4 cũng có QK-norm, nên có thể chịu cùng cái giá. Chưa có CacheBlend cho Gemma, phải tự viết.</p></div>
    <div class="opt"><h3>C. Fine-tune kiểu Attuner</h3>
      <div class="meta">thử khả thi ~1 giờ (~$0.4) · bản đầy đủ ~7–27 giờ (~$3–11)</div>
      <p>Huấn luyện thêm một phần rất nhỏ để model quen đọc ghi chú ghép. Trên Qwen3-8B, cách này giảm mức mất từ 5.2 xuống 2.1 điểm F1 (số của tác giả).</p>
      <p><b>Rủi ro:</b> mới một bài báo; số đẹp là trên dữ liệu cùng loại đã học; chưa ai thử trên model chuyên gia nén 4-bit.</p></div>
    <div class="opt"><h3>D. Dừng ở đây</h3>
      <div class="meta">không tốn thêm</div>
      <p>Giữ báo cáo này làm kết quả: CacheBlend trên Qwen3-30B + L4 nhanh hơn 1.6× với cái giá đã đo, kèm danh sách điểm yếu đã định vị.</p></div>
  </div>
  <p class="src">Nguồn: <code>reports/bottlenecks.md</code> §3, <code>reports/model_survey.md</code> §2 và §4.</p>
</section>

<section id="chi-phi">
  <h2>7. Chi phí</h2>
  <div class="scroll"><table>
    <thead><tr><th>Phần việc</th><th>Tiền</th></tr></thead>
    <tbody>
      <tr><td>Đo nền, tốc độ, chất lượng ban đầu, thí nghiệm tải (15–16/10, 2 máy)</td><td class="num">$7.81</td></tr>
      <tr><td>Thử mặt nạ chính xác trên model 30B (16/10)</td><td class="num">$0.47</td></tr>
      <tr><td>Thử các phương pháp khác, vòng 1–5 (16–17/10)</td><td class="num">$1.88</td></tr>
      <tr><td><b>Tổng</b> (credit ban đầu $12.3 + nạp thêm $5, còn $7.14)</td><td class="num"><b>$10.16</b></td></tr>
    </tbody></table></div>
  <p class="src">Nguồn: <code>reports/phase1_summary.md</code> §8, <code>reports/status.md</code>, <code>vastai show invoices</code> (17/10/2026). Hiện không còn máy thuê nào.</p>
</section>

<section id="thuat-ngu">
  <h2>8. Giải thích thuật ngữ</h2>
  <dl class="gloss">
    <dt>RAG</dt><dd>Tạo câu trả lời có tra cứu: tìm vài đoạn tài liệu liên quan, dán trước câu hỏi rồi cho model đọc.</dd>
    <dt>Token</dt><dd>Mẩu chữ mà model xử lý, khoảng 3/4 một từ tiếng Anh.</dd>
    <dt>Bộ nhớ đệm KV ("ghi chú")</dt><dd>Hai vector K và V mà model để lại cho mỗi token ở mỗi lớp khi đọc. Lúc trả lời, model tra các ghi chú này. Mỗi token tốn 96 KiB với model của ta.</dd>
    <dt>Tính lại toàn bộ (full recompute)</dt><dd>Cách thường: đọc lại mọi token mỗi lần hỏi. Là mốc chuẩn để so chất lượng.</dd>
    <dt>Prefix caching</dt><dd>Dùng lại ghi chú khi phần đầu câu hỏi giống hệt lần trước.</dd>
    <dt>CacheBlend, HKVD, r</dt><dd>Ghép ghi chú tính riêng của từng đoạn, rồi tính lại tỉ lệ r token có ghi chú lệch nhiều nhất. Cách chọn token này gọi là HKVD.</dd>
    <dt>ProphetKV, EPIC, APE</dt><dd>Các phương pháp công bố sau CacheBlend: ProphetKV cho câu hỏi đọc qua ghi chú ghép trước, rồi tính lại những token mà câu hỏi chú ý nhiều nhất; EPIC chỉ tính lại vài token đầu mỗi đoạn; APE chỉnh cách model chia sự chú ý giữa các đoạn ghép.</dd>
    <dt>Chú ý (attention)</dt><dd>Cơ chế cho mỗi token "nhìn" các token khác. Mặt nạ chú ý quy định token nào được nhìn token nào. Mặt nạ "dưới-phải" là một cách tính gần đúng, cho token tính lại nhìn trộm token đứng sau nó.</dd>
    <dt>Điểm hút giả (attention sink)</dt><dd>Model thường dồn nhiều chú ý vào token đầu tiên. Khi mỗi đoạn được tính riêng, token đầu của mỗi đoạn cũng bị dồn chú ý, dù khi đọc đủ thì không.</dd>
    <dt>RoPE</dt><dd>Cách model đánh dấu vị trí token bằng phép xoay vector. Khi ghép đoạn vào vị trí mới, phải xoay lại ghi chú K.</dd>
    <dt>QK-norm</dt><dd>Bước chuẩn hóa độ lớn vector Q và K mà Qwen3 có, còn Mistral và Qwen2.5 không có.</dd>
    <dt>MoE (nhiều chuyên gia)</dt><dd>Mỗi lớp có nhiều mạng con ("chuyên gia"), mỗi token chỉ dùng vài cái. Nhờ vậy model lớn mà chạy nhanh.</dd>
    <dt>W4A16</dt><dd>Lưu trọng số bằng 4 bit thay vì 16 bit để vừa GPU; phép tính vẫn làm ở 16 bit.</dd>
    <dt>Thời gian tới chữ đầu tiên (TTFT)</dt><dd>Từ lúc gửi câu hỏi tới lúc model trả về token đầu tiên. Báo bằng trung vị (một nửa số câu nhanh hơn, một nửa chậm hơn).</dd>
    <dt>F1</dt><dd>Điểm trùng chữ giữa câu trả lời và đáp án chuẩn, từ 0 tới 1.</dd>
    <dt>Giám khảo AI</dt><dd>Một model Claude chấm đúng hay sai theo bộ quy tắc viết sẵn, không biết câu trả lời đến từ cách nào.</dd>
    <dt>Mất ròng</dt><dd>Số câu chuyển từ đúng sang sai, trừ số câu chuyển từ sai sang đúng, tính theo % số câu.</dd>
    <dt>Khoảng tin cậy 95%</dt><dd>Khoảng mà giá trị thật nhiều khả năng nằm trong, nếu lặp lại thí nghiệm trên một bộ câu hỏi khác cùng loại. Khoảng chứa 0 nghĩa là chưa chắc có khác biệt.</dd>
    <dt>KL</dt><dd>Độ lệch giữa hai phân phối dự đoán của model; 0 là giống hệt.</dd>
    <dt>LoRA, fine-tune</dt><dd>Huấn luyện thêm model. LoRA chỉ huấn luyện một phần rất nhỏ gắn thêm vào model.</dd>
    <dt>nsys</dt><dd>Công cụ của NVIDIA ghi lại GPU làm gì theo thời gian.</dd>
  </dl>
  <p class="src">Toàn bộ số thô ở <code>results/</code>; các báo cáo chi tiết ở <code>reports/</code> (phase1_summary, p1, bottlenecks, weaknesses,
  p2_diagnosis, p2_cost, model_survey). Trang này được sinh bằng <code>python3 reports/build_phase1_report.py</code>.</p>
</section>
</div>
"""

from build_p2a import part2a, CSS2A, NAV2A  # noqa: E402  phase 2a (2026-10-18)
i = BODY.rindex("</section>") + len("</section>")
BODY = BODY[:i] + part2a(globals()) + BODY[i:]  # after section 8, as section 9
BODY = BODY.replace('<li><a href="#thuat-ngu">Giải thích thuật ngữ</a></li>',
                    '<li><a href="#thuat-ngu">Giải thích thuật ngữ</a></li>\n    <li><a href="#p2a">Giai đoạn 2a (18/10): vá lỗi và đo lại</a></li>', 1)
BODY = BODY.replace('</header>', NAV2A + '</header>', 1)
CSS = CSS.replace("</style>", CSS2A + "</style>", 1)
OUT.write_text(CSS + BODY + JS)
print("wrote", OUT, OUT.stat().st_size, "bytes")
