#!/usr/bin/env python3
"""Draw docs/modeling_pipeline_diagram.svg, a system-design view of the modeling pipeline.

Every text line is measured with matplotlib's DejaVu Sans metrics (wider than most system sans fonts),
and the script fails if any line would overflow its box.

    .venv/bin/python scripts/make_pipeline_diagram.py
"""
from __future__ import annotations

from html import escape
from pathlib import Path

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/modeling_pipeline_diagram.svg"

W, H = 1280, 1600
X0, X1 = 172, 1260                        # content area
COL_W, GAP = 257, 20
COLS = [X0 + i * (COL_W + GAP) for i in range(4)]
INK, MUTED, LINE = "#14171c", "#4d5562", "#1f2a37"
BAND = "#f4f6f9"
STORE_FILL, STORE_EDGE = "#e9efff", "#1240e0"
OUT_FILL, OUT_EDGE = "#fff1e6", "#d9480f"
PAD = 12
TITLE_PX, BODY_PX = 14, 12

_font = {False: FontProperties(family="DejaVu Sans"), True: FontProperties(family="DejaVu Sans", weight="bold")}


def text_w(s: str, px: float, bold: bool = False) -> float:
    return TextPath((0, 0), s, size=px, prop=_font[bold]).get_extents().width if s.strip() else 0.0


svg: list[str] = []
problems: list[str] = []


def text(x, y, s, px=BODY_PX, bold=False, color=INK, anchor="start", maxw=None, mono=False, halo=False):
    if maxw is not None and text_w(s, px, bold) > maxw:
        problems.append(f"overflow {text_w(s, px, bold):.0f}>{maxw:.0f}px: {s!r}")
    fam = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace" if mono else "inherit"
    h = ' stroke="#ffffff" stroke-width="5" stroke-linejoin="round" paint-order="stroke"' if halo else ""
    svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{px}" font-weight="{700 if bold else 400}" '
               f'fill="{color}" text-anchor="{anchor}" font-family="{fam}"{h}>{escape(s)}</text>')


def box(x, y, w, h, title, lines, kind="process", dashed=False):
    fill, edge = {"process": ("#ffffff", LINE), "store": (STORE_FILL, STORE_EDGE), "output": (OUT_FILL, OUT_EDGE)}[kind]
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    if kind == "store":                    # document shape: folded top-right corner
        f = 12
        svg.append(f'<path d="M{x},{y} H{x + w - f} L{x + w},{y + f} V{y + h} H{x} Z" fill="{fill}" stroke="{edge}" stroke-width="1.4"/>')
        svg.append(f'<path d="M{x + w - f},{y} V{y + f} H{x + w}" fill="none" stroke="{edge}" stroke-width="1.4"/>')
    else:
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{edge}" stroke-width="1.4"{dash}/>')
    ty = y + PAD + TITLE_PX
    text(x + PAD, ty, title, TITLE_PX, True, maxw=w - 2 * PAD - (12 if kind == "store" else 0))
    ly = ty + 6
    for ln in lines:
        ly += BODY_PX + 4.5
        text(x + PAD, ly, ln, BODY_PX, color=INK if kind != "process" else "#252b33", maxw=w - 2 * PAD)
    if ly + PAD - 4 > y + h:
        problems.append(f"box too short ({ly + PAD - 4 - y:.0f}>{h}): {title!r}")


def arrow(x1, y1, x2, y2, label=None, dashed=False, lx=None, ly=None):
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    if x1 == x2 or y1 == y2:
        d = f"M{x1},{y1} L{x2},{y2}"
    else:                                   # elbow: down, across, down
        ym = (y1 + y2) / 2
        d = f"M{x1},{y1} V{ym} H{x2} V{y2}"
    svg.append(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="1.5"{dash} marker-end="url(#ah)"/>')
    if label:
        text(lx if lx is not None else x1 + 7, ly if ly is not None else (y1 + y2) / 2 + 4, label, 11, color=MUTED)


def band(y, h, num, name, where, shade):
    if shade:
        svg.append(f'<rect x="0" y="{y}" width="{W}" height="{h}" fill="{BAND}"/>')
    text(22, y + 30, num, 22, True, color=STORE_EDGE)
    text(52, y + 28, name, 14, True, maxw=X0 - 60)
    for i, wline in enumerate(where):
        text(52, y + 46 + i * 14, wline, 11, color=MUTED, maxw=X0 - 60)


# ------------------------------------------------------------------ bands
B = dict(raw=(90, 134), replay=(234, 300), store=(544, 132), split=(686, 84), fit=(780, 190), sim=(980, 150),
         eval=(1140, 272), confirm=(1422, 132))
band(*B["raw"], "1", "Raw data", ["data/raw/", "XNAS.ITCH/", "<SYMBOL>/"], True)
band(*B["replay"], "2", "Replay", ["scripts/", "process_days.py,", "one process per", "symbol-day"], False)
band(*B["store"], "3", "Processed", ["data/processed/", "<symbol>_30d/", "<SYMBOL>_", "<date>/"], True)
band(*B["split"], "4", "Split", ["configs/", "spy_30d.csv; one", "chronological split", "for all symbols"], False)
band(*B["fit"], "5", "Fit", ["training days only", "notebooks 01–03,", "sections 3–6"], True)
band(*B["sim"], "6", "Simulate", ["notebooks 01–03,", "section 7"], False)
band(*B["eval"], "7", "Evaluate", ["validation days", "notebooks 01–03,", "section 8"], True)
band(*B["confirm"], "8", "Compare and", ["confirm", "notebooks 04, 05"], False)

# ------------------------------------------------------------------ 1 raw data
y = B["raw"][0] + 12
box(X0, y, 330, 110, "Databento XNAS.ITCH MBO", ["Nasdaq TotalView-ITCH, market by order", "one .dbn.zst file per UTC day per symbol",
                                                   "SPY, NVDA, KO: 30 sessions each,", "2026-10-16 to 2026-11-27"], "store")
box(X0 + 350, y, 330, 110, "Delivery metadata", ["sessions.csv: session hours per day", "(11-27 is a half day, 13:00 close)",
                                                  "checksums.csv: every file verified"], "store")
box(X0 + 700, y, X1 - X0 - 700, 110, "Raw-file hygiene", ["non-trading (weekend) files deleted", "for NVDA and KO; one folder per",
                                                          "symbol; raw files never modified"])

# ------------------------------------------------------------------ 2 replay
yb = B["replay"][0] + 12
box(X0, yb, X1 - X0, 76, "Replay every message to rebuild the book (one pass per day feeds four taps)", [
    "ingest in file order (saf.data.ingest)  →  book: orders by ID, size per level, best quote from heaps (saf.data.book)  →  apply exchange groups at F_LAST (saf.data.replay)",
    "a group counts only if the quote before it is valid (both sides, bid below ask) and it has no snapshot or reset; analysis window 09:45–15:45 New York"])
arrow(X0 + 165, y + 110, X0 + 165, yb)
arrow(X0 + 515, y + 110, X0 + 515, yb)
yt = yb + 100
taps = [
    ("GridTap", ["quote at every 1-second grid time", "label: direction of the next mid", "move, its delay, censoring",
                 "best-quote flows, placement", "distances (saf.data.day_grid)"]),
    ("Poisson pipeline", ["6 all-level streams: add, execute,", "cancel × side", "per-second counts and valid",
                          "exposure, 15-min rates, Fano", "(analyze_steps)"]),
    ("QueueStateAccumulator", ["8 best-quote streams: join, improve,", "execute, cancel × side",
                               "exposure and counts by 15-min bin", "× spread × bid size × ask size", "(saf.data.queue_state)"]),
    ("EventLogger", ["one row per event: time, group,", "stream codes, size, distance from", "the best, book state before the",
                     "event; valid intervals", "(saf.data.event_log)"]),
]
for x, (t, ls) in zip(COLS, taps):
    box(x, yt, COL_W, 124, t, ls)
    arrow(x + COL_W / 2, yb + 76, x + COL_W / 2, yt)
yg = yt + 140
svg.append(f'<rect x="{X0}" y="{yg}" width="{X1 - X0}" height="40" rx="6" fill="#eaf7ef" stroke="#1d7a46" stroke-width="1.4"/>')
text(X0 + PAD, yg + 17, "Cross-checks gate every day: state exposure and logged valid intervals equal the pipeline's exposure; logged event counts equal", 12, maxw=X1 - X0 - 2 * PAD)
text(X0 + PAD, yg + 33, "the pipeline's counts; best-quote counts agree across taps.  All 90 symbol-days pass with 100% valid-quote coverage.", 12, True, color="#1d7a46", maxw=X1 - X0 - 2 * PAD)
for x in COLS:
    arrow(x + COL_W / 2, yt + 124, x + COL_W / 2, yg)

# ------------------------------------------------------------------ 3 processed store
ys = B["store"][0] + 14
stores = [
    ("grid.npz", ["quote, valid, y_up, delay_s,", "censored per second", "placement.npz → placement-tail", "study (side analysis)"]),
    ("seconds.npz", ["per-second counts at all levels", "and at the best; exposure", "time_bins.json, summary.json"]),
    ("queue_reactive.npz", ["exposure_ns[bin, spread, bid, ask]", "counts[..., stream], size sums"]),
    ("events.parquet", ["events_meta.json", "0.6M (KO) to 18M (SPY)", "events per day"]),
]
yf = B["fit"][0] + 12
for x, (t, ls) in zip(COLS, stores):
    box(x, ys, COL_W, 108, t, ls, "store")
    arrow(x + COL_W / 2, yg + 40, x + COL_W / 2, ys)
    arrow(x + COL_W / 2, ys + 108, x + COL_W / 2, yf)          # drawn before the split bar, so it passes under it
yh = B["split"][0] + B["split"][1] - 4                             # elbow below the split bar
svg.append(f'<path d="M{COLS[1] + 30},{ys + 108} V{yh} H{COLS[0] + COL_W - 30} V{yf}" fill="none" stroke="{LINE}" '
           f'stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#ah)"/>')
text(COLS[1] + 8, yh - 6, "order-flow counts", 11, color=MUTED, halo=True)

# ------------------------------------------------------------------ 4 split
ysp = B["split"][0] + 16
tot = X1 - X0
seg = [("Training: 20 days, 10-16 to 11-12 (every fitted quantity)", 20, STORE_EDGE, "#ffffff"),
       ("Validation: 5 days", 5, "#7d98ff", "#0b1a4d"), ("Test: 5 days, sealed", 5, "#d3d8e0", INK)]
xs = X0
for label, n, fill, fg in seg:
    w = tot * n / 30
    svg.append(f'<rect x="{xs:.1f}" y="{ysp}" width="{w:.1f}" height="34" fill="{fill}" stroke="#ffffff" stroke-width="2"/>')
    text(xs + 10, ysp + 22, label, 12, True, color=fg, maxw=w - 16)
    xs += w
text(X0 + tot * 25 / 30 - 6, ysp + 50, "11-13 to 11-19: choose decay set, score everything", 11, color=MUTED, anchor="end", halo=True)
text(X1, ysp + 50, "11-20 to 11-27: scored once, at the end", 11, color=MUTED, anchor="end", halo=True)

# ------------------------------------------------------------------ 5 fit (training days)
fits = [
    ("Logistic benchmark", ["imbalance (q_b − q_a)/(q_b + q_a)", "+ spread group, depth, time of day",
                            "+ 1 s and 10 s order flow, OFI", "L2 logistic on standardized", "features; 3 nested models",
                            "→ P(up) directly"], "process"),
    ("Poisson, time of day", ["rate per stream and 15-min bin:", "λ = count / valid exposure",
                              "8 best-quote streams for the", "simulator; 6 all-level streams", "for dispersion checks"], "process"),
    ("Queue-reactive × time of day", ["state: spread × bid × ask bucket", "8 equal-exposure buckets per side",
                                      "(147 states for SPY)", "λ = count / time in state",
                                      "under 60 s → spread-group rate", "× time-of-day factor"], "process"),
    ("Multivariate Hawkes", ["8 dims, time-of-day baseline", "sum-of-exponential kernels,", "fixed decays 0.3 ms to 3 s",
                             "EM + L-BFGS-B, exact compensator,", "500k sampled events per dim",
                             "decay set chosen on validation", "(5 candidates; 9 scales won)"], "process"),
]
for x, (t, ls, k) in zip(COLS, fits):
    box(x, yf, COL_W, 168, t, ls, k)

# ------------------------------------------------------------------ 6 simulate
ysim = B["sim"][0] + 12
GX, GW = COLS[1], COLS[3] - COLS[1] - GAP
box(GX, ysim, GW, 126, "Shared queue simulator (saf.simulation.next_move)", [
    "start at point t: best sizes, spread, time-of-day bin from grid.npz; Hawkes adds",
    "the excitation of that day's events before t",
    "join adds shares; execution or cancel removes a drawn fraction of the queue (from",
    "5 training days of events.parquet); improvement moves the mid; stop at first move",
    "1,000 paths per point and model, 10 s cap:  p = (n_up + ½ n_open + ½) / (N + 1)"])
box(COLS[3], ysim, COL_W, 126, "Result 1: arrival fit", ["all three arrival models: held-out",
                                                        "point-process log-likelihood on",
                                                        "validation days vs. constant rate",
                                                        "Hawkes 2.0 / 2.3 / 3.5 nats per event",
                                                        "(SPY / NVDA / KO), 5/5 days"], "output")
arrow(COLS[1] + COL_W / 2, yf + 168, COLS[1] + COL_W / 2, ysim)
arrow(COLS[2] + COL_W / 2, yf + 168, COLS[2] + COL_W / 2, ysim)
arrow(COLS[3] + 40, yf + 168, COLS[2] + COL_W - 30, ysim)                 # fitted Hawkes model → simulator
arrow(COLS[3] + COL_W - 40, yf + 168, COLS[3] + COL_W - 40, ysim, dashed=True)
text(COLS[3] + COL_W - 46, yf + 188, "scored", 11, color=MUTED, anchor="end", halo=True)

# ------------------------------------------------------------------ 7 evaluate
ye = B["eval"][0] + 12
box(X0, ye, X1 - X0, 62, "Forecast points: 4,000 labelled seconds per validation day (20,000 per symbol, seed 7), the same for all six forecasts", [
    "base rate, imbalance (the benchmark), + context + flow, and the simulated Poisson, queue-reactive and Hawkes forecasts; each is one P(up), never a matched path"])
arrow(COLS[0] + COL_W / 2, yf + 168, COLS[0] + COL_W / 2, ye, "P(up)", lx=COLS[0] + COL_W / 2 + 8)
arrow(GX + GW / 2, ysim + 126, GX + GW / 2, ye, "P(up) by model", lx=GX + GW / 2 + 8)
y2 = ye + 78
HW = (X1 - X0 - GAP) / 2
box(X0, y2, HW, 94, "Scores", ["log loss: primary, a strictly proper scoring rule", "Brier score, AUC, calibration by forecast decile",
                               "by spread regime (1 / 2 / 3+ ticks) and by day"])
box(X0 + HW + GAP, y2, HW, 94, "Inference (saf.evaluation.inference)", ["paired Δ = log loss(benchmark) − log loss(model) per point",
                                                                       "day and 15-min block bootstrap intervals; HAC (Diebold–Mariano)",
                                                                       "t-test, Holm-adjusted; day-level t-test; exact sign test"])
arrow(X0 + HW / 2, ye + 62, X0 + HW / 2, y2)
arrow(X0 + HW + GAP + HW / 2, ye + 62, X0 + HW + GAP + HW / 2, y2)
y3 = y2 + 110
box(X0, y3, X1 - X0, 58, "Result 2: no simulated forecast beats queue imbalance", [
    "Hawkes ties for NVDA and loses narrowly for SPY and KO (significant within days, not across days); calibration, not ranking, is the gap"], "output")
arrow(X0 + HW / 2, y2 + 94, X0 + HW / 2, y3)
arrow(X0 + HW + GAP + HW / 2, y2 + 94, X0 + HW + GAP + HW / 2, y3)

# ------------------------------------------------------------------ 8 compare and confirm
yc = B["confirm"][0] + 12
box(X0, yc, HW, 106, "Cross-asset layer (notebook 04)", ["same pipeline, identical settings for SPY, NVDA, KO",
                                                          "forecast gains vs. relative tick size and spread regime",
                                                          "joint 24-dim Hawkes: cross-instrument excitation",
                                                          "(SPY leads NVDA at 0.3 ms)"])
box(X0 + HW + GAP, yc, HW, 106, "Frozen test run (notebook 05, pending)", ["section 10 of notebooks 01–03 writes notebooks/test_configs/",
                                                                           "<sym>.json and a hashed copy of the selected Hawkes model",
                                                                           "05_test_results.ipynb refits nothing new and scores the",
                                                                           "5 test days once, with the same tests (18 comparisons, Holm)"], dashed=True)
arrow(X0 + HW / 2, y3 + 58, X0 + HW / 2, yc)
arrow(X0 + HW + GAP + HW / 2, y3 + 58, X0 + HW + GAP + HW / 2, yc)

# ------------------------------------------------------------------ legend
yl = H - 40
lx = X0
for label, fill, edge, kind in (("process / model", "#ffffff", LINE, "r"), ("data on disk", STORE_FILL, STORE_EDGE, "r"),
                                ("result", OUT_FILL, OUT_EDGE, "r"), ("check that must pass", "#eaf7ef", "#1d7a46", "r")):
    svg.append(f'<rect x="{lx}" y="{yl}" width="22" height="14" rx="3" fill="{fill}" stroke="{edge}" stroke-width="1.4"/>')
    text(lx + 30, yl + 12, label, 12, color=MUTED)
    lx += 52 + text_w(label, 12)
svg.append(f'<path d="M{lx},{yl + 7} H{lx + 34}" stroke="{LINE}" stroke-width="1.5" stroke-dasharray="5 4"/>')
text(lx + 42, yl + 12, "secondary input or pending", 12, color=MUTED)

head = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img"
 aria-label="Modeling pipeline from raw Databento data to scored next-move forecasts"
 font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif">
<title>Modeling pipeline</title>
<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
<path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker></defs>
<rect width="{W}" height="{H}" fill="#ffffff"/>'''
title = [f'<text x="22" y="42" font-size="24" font-weight="700" fill="{INK}">Modeling pipeline: raw Databento data to scored next-move forecasts</text>',
         f'<text x="22" y="66" font-size="13" fill="{MUTED}">Same pipeline and settings for SPY, NVDA and KO. Steps 1–3 run once per symbol-day; steps 5–7 per symbol in notebooks 01–03.</text>']
OUT.write_text(head + "\n" + "\n".join(title + svg) + "\n</svg>\n")
if problems:
    raise SystemExit("layout problems:\n" + "\n".join(problems))
print(f"wrote {OUT.relative_to(ROOT)} ({W}x{H}), all text fits")
