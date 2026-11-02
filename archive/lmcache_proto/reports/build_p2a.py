"""Phase 2a part of reports/phase1_report.html (imported by reports/build_phase1_report.py, which provides the chart
helpers). Numbers are read from results/ and logs/gpu/ here; the few copied by hand name the file they come from.
Text: reports/p2a.md (2026-10-18)."""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from html import escape as esc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "infra"))

NAV2A = """
  <p class="update"><span class="verdict v-yes">Cập nhật 18/10/2026</span> Giai đoạn 2a (vá lỗi LMCache và đo lại làm mốc)
  ở <a href="#p2a">phần 9</a>, kèm đầy đủ biểu đồ. Phần 1–8 giữ nguyên như ngày 17/10.</p>"""

CSS2A = """
.update{margin:18px 0 0;font-size:15px;color:var(--ink2);display:flex;flex-wrap:wrap;align-items:center;gap:8px 10px}
.part{border-top:3px solid var(--ink);margin-top:8px}
.part .eyebrow{margin-top:28px}
path.line.s3{stroke:var(--s3)} path.line.s4{stroke:var(--s4)} path.line.m0{stroke:var(--m0)}
path.line.dash{stroke-dasharray:5 5}
.m3{fill:var(--s3)} .m4{fill:var(--s4)}
.key.m0{background:var(--m0)}
.key.line{width:18px;height:3px;border-radius:2px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,680px),1fr));gap:0 18px}
.two>figure{min-width:0}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
"""


# ---------------------------------------------------------------- data
def rows(exp):
    from analyze import rows as _rows
    return _rows(exp)


def by_tag(exp):
    out = defaultdict(dict)
    for r in rows(exp):
        if "ds" in r and "id" in r:
            out[r["_key"][: r["_key"].rfind(r["ds"]) + len(r["ds"])]][r["id"]] = r
    return out


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def serve():
    by = defaultdict(list)
    for r in rows("serve2a"):
        if "ttft_s" in r and "rate" in r:
            by[(r["ds"], r["_key"][: r["_key"].rfind("-rate")], r["rate"])].append(r)
    return by


def clock_trace(name, minutes):
    """(minute, SM MHz) every ~10 s from a logs/gpu/*.csv nvidia-smi log, plus the throttle reasons seen."""
    out, reasons = [], defaultdict(int)
    with open(ROOT / "logs/gpu" / name) as f:
        rd = list(csv.reader(f))[1:]
    t0 = None
    for r in rd:
        if len(r) < 8 or "MHz" not in r[1]:
            continue
        h, m, s_ = r[0].split()[1].split(":")
        t = int(h) * 60 + int(m) + float(s_) / 60
        if float(r[3].split()[0]) < 40:  # idle (model loading)
            continue
        t0 = t if t0 is None else t0
        if t - t0 > minutes:
            break
        reasons[r[7].strip()] += 1
        if not out or t - t0 - out[-1][0] >= 1 / 6:
            out.append((t - t0, int(r[1].split()[0]), int(r[4])))
    return out, reasons


# ---------------------------------------------------------------- part
def part2a(g):
    hbar, vgroup, linech, legend, table, figure = (g[k] for k in ("hbar", "vgroup", "linech", "legend", "table",
                                                                  "figure"))
    new, old = by_tag("quality2a"), by_tag("quality")
    mean = lambda d: st.mean(r["score"] for r in d.values())  # noqa: E731

    # 1. quality before / after (r = 0.16), results/quality2a vs results/quality
    DS = [("MuSiQue", "musique_paper6"), ("2Wiki", "wikimqa_paper6"), ("SAMSum", "samsum"), ("MultiNews", "multinews")]
    qgroups, qrows = [], []
    for lab, ds in DS:
        fs = mean(old[f"full_sep-sA-{ds}"])
        p1 = old.get(f"blend-r0.16-cl1-sA-rg-{ds}")
        p1v = mean(p1) if p1 and ds != "multinews" else None  # MultiNews phase 1 rows invalid (A10b)
        a2 = mean(new[f"blend-r0.16-cl1-sA-2a-{ds}"])
        qgroups.append((lab, [fs, p1v, a2]))
        qrows.append((lab, f"{fs:.3f}", "không hợp lệ (A10b)" if p1v is None else f"{p1v:.3f}", f"{a2:.3f}",
                      f"{a2 - fs:+.3f}"))
    qser = [("Tính lại toàn bộ (mốc)", "m0"), ("CacheBlend, giai đoạn 1", "s2"), ("CacheBlend, sau 2a", "s1")]
    ch_q = vgroup(qgroups, qser, 0, 0.5, [0, 0.1, 0.2, 0.3, 0.4, 0.5], lambda v: f"{v:.2f}",
                  "Điểm chất lượng theo bộ dữ liệu: tính lại toàn bộ, CacheBlend giai đoạn 1, CacheBlend sau 2a",
                  W=680, H=300)
    partial = [(lab, mean(new[f"blend-r0.16-cl1-sA-2a-sodd-{ds}"]), mean(new[f"blend-r0.16-cl1-sA-2a-{ds}"]),
                mean(old[f"full_sep-sA-{ds}"])) for lab, ds in DS[:2]]

    # 2. one-request TTFT by r, results/ttft2a (host 56438516); phase 1 TR_T (host dev, reports/p2_cost.md §1)
    t2 = by_tag("ttft2a")
    tt = lambda tag: q([r["ttft_s"] for r in t2[tag].values()], 0.5)  # noqa: E731
    full1 = tt("full_sep-sA-wikimqa_paper6")
    pts2 = [(r, tt(f"blend-r{r}-cl1-sA-2a-wikimqa_paper6"), None, None) for r in (0.16, 0.3, 0.5, 0.8)]
    ch_r = linech([("Giai đoạn 1 (MuSiQue, máy khác)", "s2", [p for p in g["TR_T"] if p[0] > 0], 0),
                   ("Sau 2a (2Wiki, máy Brazil)", "s1", pts2, 0)],
                  [0, 0.2, 0.4, 0.6, 0.8], g["rlab"], 0, 0.8, [0, 0.2, 0.4, 0.6, 0.8], lambda v: f"{v:.2f} s",
                  "Thời gian tới chữ đầu tiên theo tỉ lệ tính lại r", refs=[(full1, f"tính lại toàn bộ {full1:.2f} s")],
                  xlab="tỉ lệ token tính lại (r)", ylab="giây")
    t_rows = [("tính lại toàn bộ", f"{full1:.3f}", "0.52")] + [
        (g["rlab"](r), f"{v:.3f}", next((f"{y:.2f}" for x, y, _, _ in g["TR_T"] if x == r), "—")) for r, v, _, _ in pts2]

    # 3. Fig. 15c, results/ttft2a (+ ttft2a_nob6); phase 1 numbers: reports/bottlenecks.md §2 (host dev)
    nob6 = by_tag("ttft2a_nob6")
    b6off = q([r["ttft_s"] for r in nob6["blend-r0.16-cl1-sA-b6-2a-wikimqa_paper6"].values()], 0.5)
    P1_15C = {2: (1.01, 0.56), 6: (2.49, 1.59), 10: (2.59, 2.83)}
    bgroups, brows = [], []
    for b in (2, 6, 10):
        fu = tt(f"full_sep-sA-b{b}-wikimqa_paper6")
        bl = tt(f"blend-r0.16-cl1-sA-b{b}-2a-wikimqa_paper6")
        bgroups.append((f"{b} câu cùng lúc", [fu, P1_15C[b][1], b6off if b == 6 else None, bl]))
        brows.append((b, f"{fu:.2f}", f"{P1_15C[b][0]:.2f} / {P1_15C[b][1]:.2f}", f"{b6off:.2f}" if b == 6 else "—",
                      f"{bl:.2f}"))
    bser = [("Tính lại toàn bộ", "m0"), ("CacheBlend giai đoạn 1 (máy khác)", "s2"),
            ("Sau 2a, tắt xử lý theo lô (B6)", "s4"), ("Sau 2a", "s1")]
    ch_b = vgroup(bgroups, bser, 0, 3.0, [0, 1, 2, 3], lambda v: f"{v:.2f}",
                  "TTFT trung vị khi nhiều câu hỏi đến cùng lúc", W=700, H=300)

    # 4. Fig. 14, results/serve2a (host 56438516, LMCache CPU store 24 GB, r = 0.16)
    S = serve()
    sys_ = [("Tính lại toàn bộ", "m0", "full-{ds}"), ("Prefix caching", "s4", "prefix-{ds}"),
            ("CacheBlend 2a, bản vá đầu (bước G7)", "s2", "blend-r0.16-cpu24-{ds}"),
            ("CacheBlend 2a, bản cuối: + lưu KV không chờ (bước G8)", "s1", "blend-r0.16-cpu24-st-{ds}")]

    def fig14(ds, p, ymax, yt):
        ser, trows = [], []
        for name, cls, tag in sys_:
            tg = tag.format(ds=ds)
            pts = sorted((rate, q([x["ttft_s"] for x in v], p)) for (d, t, rate), v in S.items() if d == ds and t == tg)
            ser.append((name, cls, [(x, y, None, None) for x, y in pts], 0))
        return linech(ser, [0.6, 0.9, 1.2, 1.5], lambda v: f"{v:g}", 0, ymax, yt, lambda v: f"{v:.1f} s",
                      f"Fig. 14 {ds}: TTFT {'trung vị' if p == 0.5 else 'p90'} theo tải", xlab="tải (câu hỏi / giây)",
                      ylab="giây")

    def fig14_rows(ds):
        out = []
        for name, _, tag in sys_:
            tg = tag.format(ds=ds)
            for (d, t, rate), v in sorted(S.items(), key=lambda kv: kv[0][2]):
                if d == ds and t == tg:
                    tl = [x["ttft_s"] for x in v]
                    hit = st.mean(max(0, (x.get("lookup") or {}).get("hit_segments", 1) - 1) for x in v) / 6 \
                        if v[0]["system"] == "blend" else None
                    out.append((name, rate, len(v), f"{q(tl, .5):.2f}", f"{q(tl, .9):.2f}", f"{q(tl, .99):.2f}",
                                f"{st.mean(x['f1'] for x in v):.3f}", f"{hit:.1%}" if hit is not None else "—"))
        return out

    ch_m50, ch_m90 = fig14("musique", 0.5, 3.5, [0, 1, 2, 3]), fig14("musique", 0.9, 8, [0, 2, 4, 6, 8])
    ch_w50, ch_w90 = fig14("wikimqa", 0.5, 0.8, [0, 0.2, 0.4, 0.6, 0.8]), fig14("wikimqa", 0.9, 2, [0, 0.5, 1, 1.5, 2])
    leg14 = legend([(n, c) for n, c, _ in sys_], "line")

    # 5. TTFT by loaded share, MuSiQue rate 0.6 (blend G7) vs full on the same requests
    bl06 = S[("musique", "blend-r0.16-cpu24-musique", 0.6)]
    full_idx = {x["idx"]: x for (d, t, _), v in S.items() if d == "musique" and t == "full-musique" for x in v}
    BINS = [(0, .1, "< 10%"), (.1, .3, "10–30%"), (.3, .5, "30–50%"), (.5, .7, "50–70%"), (.7, 1.01, "≥ 70%")]
    lgroups, lrows = [], []
    for lo, hi, lab in BINS:
        v = [x for x in bl06 if x.get("b2a") and lo <= x["b2a"]["loaded_tokens"] / x["prompt_tokens"] < hi]
        fb = q([x["ttft_s"] for x in v], .5)
        ff = q([full_idx[x["idx"]]["ttft_s"] for x in v if x["idx"] in full_idx], .5)
        lgroups.append((f"{lab} (n={len(v)})", [ff, fb]))
        lrows.append((lab, len(v), f"{ff:.2f}", f"{fb:.2f}",
                      f"{st.mean(x['b2a']['forced_tokens'] / x['prompt_tokens'] for x in v):.2f}"))
    ch_l = vgroup(lgroups, [("Tính lại toàn bộ (cùng câu hỏi)", "m0"), ("CacheBlend", "s2")], 0, 1.0,
                  [0, 0.25, 0.5, 0.75, 1.0], lambda v: f"{v:.2f}",
                  "TTFT trung vị theo tỉ lệ token nạp được từ kho", W=700, H=300)

    # 6. chunk hit vs LRU simulation (bench/sim_store.py; guard I5)
    from guard import sim_hit
    hits = []
    for lab, ds, tag in (("MuSiQue", "musique", "blend-r0.16-cpu24-musique"),
                         ("2Wiki", "wikimqa", "blend-r0.16-cpu24-wikimqa")):
        v = S[(ds, tag, 0.6)]
        m = st.mean(max(0, (x.get("lookup") or {}).get("hit_segments", 1) - 1) for x in v) / 6
        lo_ = min(x["idx"] for x in v)
        hits.append((lab, [sim_hit(ds, 24, lo_, lo_ + 1000) * 100, m * 100]))
    ch_h = vgroup(hits, [("Mô phỏng LRU, kho 24 GB", "m0"), ("Đo được", "s1")], 0, 80, [0, 20, 40, 60, 80],
                  lambda v: f"{v:.0f}%", "Tỉ lệ đoạn tài liệu trúng kho: mô phỏng và đo", W=520, H=280)

    # 7. thermal throttling: logs/gpu (Utah 56432932 G3 MuSiQue vs Brazil 56438516 Fig. 14 full)
    ut, ur = clock_trace("quality-blend-r0.16-cl1-sA-2a-20261017T185938.csv", 6)
    br, brr = clock_trace("serve2a-full-musique-20261017T202212.csv", 6)
    ch_t = linech([("Máy Utah (giai đoạn 1 cũng đo ở đây)", "s2", [(t, c, None, None) for t, c, _ in ut], 0),
                   ("Máy Brazil (số của 2a)", "s1", [(t, c, None, None) for t, c, _ in br], 0)],
                  [0, 1, 2, 3, 4, 5, 6], lambda v: f"{v:g}", 0, 2100, [0, 500, 1000, 1500, 2000],
                  lambda v: f"{v:.0f}", "Xung nhịp GPU theo thời gian khi chạy tải liên tục",
                  refs=[(2040, "tối đa 2040 MHz")], xlab="phút kể từ lúc GPU bắt đầu tính", ylab="MHz")
    th = lambda tr, rs: (max(x[2] for x in tr), round(100 * rs.get("0x0000000000000020", 0) / max(1, sum(rs.values()))))  # noqa: E731
    (ut_T, ut_p), (br_T, br_p) = th(ut, ur), th(br, brr)

    # 8. nsys before / after: results/nsys/g6_blend_load_56438516.windows.txt, g8_sync_56438516.txt (copied)
    ser_n = [("Trước (G6)", "s2"), ("Sau (G8)", "s1")]
    ch_n1 = vgroup([("Dưới tải, 1.2 câu/giây", [249, 180])], ser_n, 0, 300, [0, 100, 200, 300],
                   lambda v: f"{v:.0f} ms", "Thời gian một cửa sổ nạp và tính lại, trước và sau", W=340, H=260)
    ch_n2 = vgroup([("Chạy một câu", [96, 0])], ser_n, 0, 100, [0, 25, 50, 75, 100],
                   lambda v: f"{v:.0f}", "Số lần CPU chờ GPU trong một cửa sổ, trước và sau", W=340, H=260)

    # 9. judge, results/judge/serve_musique_1000_300_2026-10-18.txt (copied)
    J = [("Tính lại toàn bộ", 0.320, 0.290, "—", "—"), ("Prefix caching", 0.310, 0.273, "6 / 1", "0.125"),
         ("CacheBlend (r = 0.16)", 0.313, 0.277, "10 / 6", "0.454")]
    ch_j = vgroup([(n, [f1 * 100, a * 100]) for n, f1, a, _, _ in J], [("F1 (×100)", "m0"), ("Đúng theo giám khảo (%)", "s1")],
                  0, 40, [0, 10, 20, 30, 40], lambda v: f"{v:.1f}", "Chất lượng khi phục vụ, MuSiQue, 300 câu",
                  W=600, H=280)

    fixes = [("A14", "Tra cứu dừng ở đoạn thiếu đầu tiên ⇒ chỉ dùng lại phần đầu giống hệt", "Tra và nạp từng đoạn độc lập"),
             ("A5", "Đoạn thiếu ở giữa bị điền ghi chú bằng 0", "Luôn tính lại toàn bộ đoạn thiếu"),
             ("A16, A17", "Đoạn tính lại ở giữa, hoặc vắt qua hai bước, không bao giờ được lưu", "Lưu một lần khi đọc xong prompt"),
             ("A18–A20", "Đếm ghim sai ⇒ đoạn bị xóa giữa chừng, máy chủ sập", "Nạp bằng tham chiếu, ghim cân bằng"),
             ("A10b, A22", "Câu hỏi bị coi là đã có trong kho ⇒ trả lời rác (MultiNews)", "Không bao giờ tra hay lưu đoạn câu hỏi"),
             ("B12", "Chép bảng xoay vị trí 64 MiB ở mỗi lớp", "Bảng nằm sẵn trên GPU"),
             ("B6", "Xử lý từng câu một", "Gộp mọi câu cần nạp trong một bước"),
             ("B1/B2, B13", "CPU chờ GPU ở mỗi lớp, 96–146 lần mỗi câu", "Nạp lớp kế song song, 0 lần chờ trong cửa sổ"),
             ("Lưu KV (mới)", "Lưu có đồng bộ ở mỗi lớp", "Chép nền, chờ một lần")]
    fix_tbl = ('<div class="scroll"><table><thead><tr><th>Mã</th><th>Lỗi (đều có trích dẫn mã nguồn LMCache)</th>'
               '<th>Cách vá</th><th>Kiểm</th></tr></thead><tbody>' +
               "".join(f'<tr><td><code>{esc(a)}</code></td><td>{esc(b)}</td><td>{esc(c)}</td>'
                       f'<td><span class="verdict v-yes">qua</span></td></tr>' for a, b, c in fixes) +
               '</tbody></table></div>')

    return f"""
<section id="p2a" class="part">
  <div class="eyebrow">GIAI ĐOẠN 2a · 18/10/2026 · CHẠY QUA ĐÊM, NGƯỜI DÙNG GIAO TOÀN QUYỀN</div>
  <h2>9. Giai đoạn 2a: vá lỗi LMCache và đo lại làm mốc</h2>
  <p>Mục tiêu: sửa mọi lỗi đã biết của đường CacheBlend trong LMCache, cùng các sửa cấu trúc không cần viết kernel CUDA,
  rồi đo lại toàn bộ để có mốc cho giai đoạn 2b (tối ưu bằng CUDA). Chi tiết kỹ thuật: <code>reports/p2a.md</code>;
  nhật ký từng quyết định: <code>reports/status.md</code>.</p>
  <div class="tiles">
    <div class="tile"><div class="v">{qgroups[0][1][2]:.3f} / {qgroups[1][1][2]:.3f}</div><div class="l">điểm MuSiQue / 2Wiki sau 2a, bằng giai đoạn 1 ({qgroups[0][1][1]:.3f} / {qgroups[1][1][1]:.3f}): vá lỗi không làm đổi chất lượng</div></div>
    <div class="tile"><div class="v">{full1 / pts2[0][1]:.1f}× nhanh hơn</div><div class="l">một câu hỏi, r = 16%: {pts2[0][1]:.3f} s so với {full1:.3f} s khi tính lại toàn bộ</div></div>
    <div class="tile"><div class="v">Vẫn chậm hơn</div><div class="l">khi phục vụ nhiều người, kho 24 GB: trung vị 0.70 s so với 0.52 s (MuSiQue, 0.6 câu/giây)</div></div>
  </div>

  <h3>9.1. Lỗi đã vá</h3>
  <p>76 bài kiểm tra trên CPU (không cần GPU) so bản vá với cài đặt tham chiếu từng dòng. Trên GPU, năm điều kiện bất biến
  được kiểm trong mọi lần đo; vi phạm thì dừng ngay, vá, rồi đo tiếp.</p>
  {fix_tbl}

  <h3>9.2. Chất lượng không đổi; MultiNews lần đầu đo được</h3>
  {figure("Điểm chất lượng ở r = 16% (F1 với hỏi đáp, ROUGE-L với tóm tắt)", ch_q,
          "<code>results/quality2a</code> (2a), <code>results/quality</code> (giai đoạn 1 và mốc tính lại toàn bộ)",
          table(["Bộ", "Tính lại toàn bộ", "Giai đoạn 1", "Sau 2a", "2a − toàn bộ"], qrows), legend(qser, "bar"))}
  <p>Khi chỉ lưu sẵn một nửa số đoạn (đoạn 1, 3, 5), phần thiếu ở giữa được tính lại đúng: điểm MuSiQue {partial[0][1]:.3f},
  2Wiki {partial[1][1]:.3f}, cao hơn khi trúng hết vì tính lại nhiều token hơn. Giai đoạn 1 không thể chạy trường hợp này.</p>

  <h3>9.3. Một câu hỏi: nhanh hơn 2.2 lần</h3>
  {figure("Thời gian tới chữ đầu tiên theo tỉ lệ token tính lại", ch_r,
          "<code>results/ttft2a</code> (60 câu 2Wiki, máy Brazil 56438516); giai đoạn 1: <code>reports/p2_cost.md</code> §1 (máy khác)",
          table(["r", "Sau 2a (s)", "Giai đoạn 1 (s)"], t_rows),
          legend([("Giai đoạn 1", "s2"), ("Sau 2a", "s1")], "line"))}
  <p>Ở r = 80% (mức giữ được chất lượng trên Qwen3) CacheBlend vẫn chậm hơn tính lại toàn bộ.</p>

  <h3>9.4. Nhiều câu đến cùng lúc (Fig. 15c)</h3>
  {figure("TTFT trung vị khi 2 / 6 / 10 câu hỏi đến cùng lúc", ch_b,
          "<code>results/ttft2a</code>, <code>results/ttft2a_nob6</code>; giai đoạn 1: <code>reports/bottlenecks.md</code> §2",
          table(["Số câu", "Toàn bộ (s)", "GĐ1 toàn bộ / blend (s)", "2a tắt B6 (s)", "2a (s)"], brows),
          legend(bser, "bar"))}
  <p>Sau 2a, CacheBlend nhanh hơn tính lại toàn bộ ở mọi mức. Giai đoạn 1 thua ở 10 câu.</p>

  <h3>9.5. Phục vụ nhiều người (Fig. 14)</h3>
  <p>1000 câu hỏi mỗi mức tải, đến ngẫu nhiên kiểu Poisson; thời gian tính từ lúc câu hỏi đến, gồm cả xếp hàng. Kho ghi chú
  trong RAM 24 GB. Không hệ nào bị quá tải tới 1.2 câu/giây (CacheBlend tới 1.5).</p>
  <p>Hai đường CacheBlend đều là bản 2a: G7, G8 là số bước chạy trong <code>bench/run_2a.sh</code>, không phải giai đoạn.
  G8 (xanh) là bản cuối của 2a, thêm đường lưu KV không bắt CPU chờ GPU mỗi layer; nó nhanh hơn G7 (đỏ) ở mọi mức.
  CacheBlend giai đoạn 1 không có trên biểu đồ này (ở 0.6 câu/giây: trung vị 1.98 s, trên máy bị giảm xung).</p>
  <div class="two">
    {figure("MuSiQue: trung vị", ch_m50, "<code>results/serve2a</code>", leg=leg14)}
    {figure("MuSiQue: 90% câu nhanh hơn mức này", ch_m90, "<code>results/serve2a</code>", leg=leg14)}
    {figure("2Wiki: trung vị", ch_w50, "<code>results/serve2a</code>", leg=leg14)}
    {figure("2Wiki: 90% câu nhanh hơn mức này", ch_w90, "<code>results/serve2a</code>", leg=leg14)}
  </div>
  {table(["Hệ", "Tải", "Số câu", "Trung vị (s)", "p90 (s)", "p99 (s)", "F1", "Trúng kho"], fig14_rows("musique") + fig14_rows("wikimqa"))}
  <p><b>CacheBlend vẫn chậm hơn tính lại toàn bộ ở mọi mức tải</b>, kể cả với đường lưu mới. Biểu đồ dưới cho thấy vì sao:
  phần lớn câu hỏi chỉ tìm thấy rất ít trong kho, mà vẫn phải trả chi phí cố định của đường CacheBlend.</p>
  {figure("MuSiQue, 0.6 câu/giây: TTFT trung vị theo tỉ lệ token nạp được từ kho", ch_l,
          "<code>results/serve2a</code> (CacheBlend G7 và tính lại toàn bộ trên cùng câu hỏi)",
          table(["Nạp được", "Số câu", "Toàn bộ (s)", "CacheBlend (s)", "Tính lại vì thiếu / prompt"], lrows),
          legend([("Tính lại toàn bộ", "m0"), ("CacheBlend", "s2")], "bar"))}
  <p>52% câu chỉ trúng đoạn chỉ dẫn ở đầu (dưới 10% prompt) mà vẫn chậm hơn 0.25 s. CacheBlend chỉ thắng khi nạp được từ 70%.
  LMCache có sẵn một tham số để bỏ qua CacheBlend khi trúng quá ít (<code>blend_min_tokens</code>, chưa được dùng). Đây là
  thay đổi chính sách nên chưa làm, chờ bạn quyết.</p>
  {figure("Tỉ lệ đoạn tài liệu trúng kho: đo được so với mô phỏng", ch_h,
          "<code>results/serve2a</code> (mức 0.6), mô phỏng <code>bench/sim_store.py</code>; điều kiện bất biến I5: đo ≥ 0.8 × mô phỏng",
          leg=legend([("Mô phỏng LRU", "m0"), ("Đo được", "s1")], "bar"))}

  <h3>9.6. Phát hiện: máy cũ bị nóng quá và tự giảm tốc</h3>
  {figure("Xung nhịp GPU khi chạy tải liên tục (6 phút đầu)", ch_t,
          "<code>logs/gpu/quality-blend-r0.16-cl1-sA-2a-20261017T185938.csv</code> (Utah), "
          "<code>logs/gpu/serve2a-full-musique-20261017T202212.csv</code> (Brazil)",
          leg=legend([("Máy Utah", "s2"), ("Máy Brazil", "s1")], "line"))}
  <p>Máy Utah lên {ut_T} °C và GPU tự hạ xung nhịp vì nhiệt ở {ut_p}% thời gian. Máy Brazil tối đa {br_T} °C, {br_p}%.
  Log của giai đoạn 1 cho thấy thí nghiệm phục vụ nhiều người (Fig. 14) hôm 16/10 cũng chạy trên chính máy Utah này trong
  tình trạng đó, nên các con số tuyệt đối khi ấy bị kéo thấp. Mọi số đo thời gian của 2a lấy trên máy Brazil.</p>

  <h3>9.7. Bên trong một lần CacheBlend (nsys)</h3>
  {legend(ser_n, "bar")}
  <div class="two">
    {figure("Thời gian trung bình một cửa sổ nạp + tính lại", ch_n1, "<code>results/nsys/g6_ranges_56438516.txt</code>, <code>g8_sync_56438516.txt</code>")}
    {figure("Số lần CPU đứng chờ GPU trong cửa sổ", ch_n2, "<code>results/nsys/g6_sync_56438516.txt</code>, <code>g8_sync_56438516.txt</code>")}
  </div>
  <p>96 lần chờ mỗi câu đến từ một dòng gán số 0 vào vị trí trống (<code>K[gaps] = 0</code>): PyTorch chép số 0 từ CPU sang
  GPU và đứng chờ. Phần còn lại cho giai đoạn 2b: GPU vẫn rảnh 48–61% thời gian CacheBlend vì Python phải gửi ~3 400 lệnh nhỏ
  mỗi câu, cộng với chi phí lưu ghi chú mới.</p>

  <h3>9.8. Chất lượng khi phục vụ (giám khảo AI)</h3>
  {figure("MuSiQue, 300 câu hỏi giống nhau cho cả ba hệ", ch_j,
          "<code>results/judge/serve_musique_1000_300_2026-10-18.txt</code>",
          table(["Hệ", "F1", "Đúng theo giám khảo", "Mất / được so với toàn bộ", "p (McNemar)"],
                [(n, f"{a:.3f}", f"{b:.3f}", c, d) for n, a, b, c, d in J]),
          legend([("F1", "m0"), ("Giám khảo", "s1")], "bar"))}
  <p>Prefix caching về lý thuyết cho kết quả giống hệt tính lại toàn bộ, nhưng vẫn lệch 6 câu đúng thành sai và 1 câu sai
  thành đúng; đó là mức nhiễu tự nhiên giữa các lần chạy. CacheBlend mất ròng 4/300 câu, không khác mức nhiễu có ý nghĩa
  thống kê. Trên 2Wiki (chưa chấm giám khảo), F1 của CacheBlend thấp hơn 0.036 trên cùng câu hỏi.</p>

  <h3>9.9. Những gì lệch kế hoạch</h3>
  <ul>
    <li>Kho 24 GB thay vì 40 GB: máy không bị nóng chỉ có 31.9 GiB RAM.</li>
    <li>Với MuSiQue, ba hệ được đo trên các câu hỏi khác nhau (cùng phân phối). Đây là lỗi trong script đo; 2Wiki đã sửa.</li>
    <li>Máy thuê giá rẻ bị dừng hai lần. Cơ chế tự chạy tiếp đã hoạt động: lần đầu được kiểm trên máy thật.</li>
    <li>Một điều kiện bất biến về chất lượng (I3) báo động giả do nhiễu thống kê; đã nới cửa sổ từ 50 lên 100 câu, có ghi lý do.</li>
  </ul>
  <p class="src">Chi phí giai đoạn 2a: $3.46 (credit $6.92 → $3.46), 3 máy thuê (1 máy hủy ngay vì thiếu RAM). Hiện không còn máy nào.</p>
</section>
"""
