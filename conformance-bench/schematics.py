"""Vector schematics for the Clever Hans Biomedical Bench manuscript.

Writes two hand-laid-out SVG figures (rendered to PDF/PNG by analyze_paper.py via rsvg-convert):
  manuscript_bench/figs/fig_intro_spurious.svg  (Fig. 1: how spurious correlations arise)
  manuscript_bench/figs/fig_main1_overview.svg  (Fig. 2: benchmark and audit protocol)

Icons: Lucide (ISC License), embedded from lucide_icons.py.
Run:  PYTHONDONTWRITEBYTECODE=1 python3 conformance-bench/schematics.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
from lucide_icons import ICONS  # noqa: E402

FIGS_DIR = BENCH_DIR.parent / "manuscript_bench" / "figs"

# ---------------------------------------------------------------------------
# Palette: ink neutrals + navy (true mechanism) + vermilion (learned shortcut)
# + amber (hidden / unmeasured driver)
# ---------------------------------------------------------------------------
INK = "#1B2433"
MUTE = "#5B6577"
FAINT = "#98A2B3"
LINE = "#D6DCE5"
GRID = "#E8ECF2"
PANEL = "#F5F7FA"
WHITE = "#FFFFFF"
NODE = "#EEF1F5"

TRUE = "#2B5CA8"
TRUE_D = "#1D3F78"
TRUE_T = "#E7EEF9"
TRUE_TT = "#F2F6FC"

SPUR = "#D4483B"
SPUR_D = "#A1322A"
SPUR_T = "#FBE8E5"
SPUR_TT = "#FDF4F2"

HID = "#D9971C"
HID_D = "#8F5F07"
HID_T = "#FCF2DC"

FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.parts: list[str] = []

    def add(self, s: str) -> None:
        self.parts.append(s)

    # -- primitives ---------------------------------------------------------
    def rect(self, x, y, w, h, rx=0, fill="none", stroke="none", sw=1.0, dash=None, op=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' fill-opacity="{op}"' if op is not None else ""
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
                 f'fill="{fill}"{o} stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def circle(self, cx, cy, r, fill="none", stroke="none", sw=1.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def line(self, x1, y1, x2, y2, stroke=INK, sw=1.0, dash=None, marker=None, cap="round"):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#{marker})"' if marker else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
                 f'stroke-width="{sw}" stroke-linecap="{cap}"{d}{m}/>')

    def path(self, d, stroke=INK, sw=1.0, fill="none", dash=None, marker=None, op=None, join="round"):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#{marker})"' if marker else ""
        o = f' fill-opacity="{op}"' if op is not None else ""
        self.add(f'<path d="{d}" fill="{fill}"{o} stroke="{stroke}" stroke-width="{sw}" '
                 f'stroke-linecap="round" stroke-linejoin="{join}"{ds}{m}/>')

    def text(self, x, y, s, size=11, weight=400, fill=INK, anchor="start", italic=False, rotate=None, ls=None, raw=False):
        st = ' font-style="italic"' if italic else ""
        rt = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate is not None else ""
        lsp = f' letter-spacing="{ls}"' if ls is not None else ""
        body = s if raw else esc(s)
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
                 f'text-anchor="{anchor}"{st}{rt}{lsp}>{body}</text>')

    def icon(self, name, cx, cy, size, color, sw=2.0):
        s = size / 24.0
        self.add(f'<g transform="translate({cx - size / 2:.2f} {cy - size / 2:.2f}) scale({s:.4f})" fill="none" '
                 f'stroke="{color}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round">'
                 f'{ICONS[name]}</g>')

    def badge(self, name, cx, cy, r, fill, color=WHITE, size=None, sw=2.0, stroke="none"):
        self.circle(cx, cy, r, fill=fill, stroke=stroke, sw=1.2)
        self.icon(name, cx, cy, size or r * 1.15, color, sw)

    def render(self) -> str:
        defs = []
        for mid, col in [("aTrue", TRUE), ("aSpur", SPUR), ("aHid", HID), ("aInk", INK), ("aMute", FAINT)]:
            defs.append(f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="5.6" '
                        f'markerHeight="5.6" orient="auto-start-reverse"><path d="M1 1.2 L9 5 L1 8.8 z" fill="{col}"/></marker>')
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
                f'height="{self.h}" font-family="{FONT}">\n<defs>{"".join(defs)}</defs>\n'
                f'<rect width="{self.w}" height="{self.h}" fill="{WHITE}"/>\n')
        return head + "\n".join(self.parts) + "\n</svg>\n"


def arrow_between(svg: Svg, x1, y1, r1, x2, y2, r2, color, marker, sw=1.8, dash=None, gap=3.0):
    """Straight arrow between two circular nodes (stops at node rims)."""
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    svg.line(x1 + ux * (r1 + gap), y1 + uy * (r1 + gap), x2 - ux * (r2 + gap + 1), y2 - uy * (r2 + gap + 1),
             stroke=color, sw=sw, dash=dash, marker=marker)


def node(svg: Svg, cx, cy, r, kind, icon=None, label=None, text=None, icon_size=None):
    """kind in {'true','spur','hid','neutral'}."""
    fills = {"true": (TRUE_T, TRUE, TRUE_D), "spur": (SPUR_T, SPUR, SPUR_D),
             "hid": (HID_T, HID, HID_D), "neutral": (NODE, "#7A8496", INK)}
    f, s, c = fills[kind]
    svg.circle(cx, cy, r, fill=f, stroke=s, sw=1.6, dash="4 3" if kind == "hid" else None)
    if icon:
        svg.icon(icon, cx, cy, icon_size or r * 1.05, c, 2.0)
    if text:
        svg.text(cx, cy + 4, text, size=10.5, weight=700, fill=c, anchor="middle")


def chromosome(svg: Svg, cx, cy, h, color):
    """Small chromosome glyph (two chromatids with centromere)."""
    w = h * 0.22
    for sx in (-1, 1):
        x = cx + sx * w * 0.9
        svg.path(f"M{x:.1f} {cy - h / 2:.1f} C{x - sx * w:.1f} {cy - h / 6:.1f} {x - sx * w:.1f} {cy + h / 6:.1f} "
                 f"{x:.1f} {cy + h / 2:.1f}", stroke=color, sw=h * 0.16)
    svg.line(cx - w * 1.3, cy - h * 0.02, cx + w * 1.3, cy - h * 0.02, stroke=color, sw=1.4)


# ===========================================================================
# Figure 1: how spurious correlations arise in real patient data
# ===========================================================================
def fig_intro() -> str:
    W, H = 1240, 486
    s = Svg(W, H)

    # legend row
    lx = 352
    s.line(lx, 20, lx + 30, 20, stroke=TRUE, sw=2.6, marker="aTrue")
    s.text(lx + 40, 24.5, "True biological mechanism", size=12, weight=500, fill=TRUE_D)
    lx2 = lx + 222
    s.line(lx2, 20, lx2 + 30, 20, stroke=SPUR, sw=2.6, marker="aSpur")
    s.text(lx2 + 40, 24.5, "Shortcut learned from patient records", size=12, weight=500, fill=SPUR_D)
    lx3 = lx2 + 290
    s.circle(lx3 + 9, 20, 8, fill=HID_T, stroke=HID, sw=1.5, dash="3 2.4")
    s.text(lx3 + 24, 24.5, "Unmeasured driver", size=12, weight=500, fill=HID_D)

    PW, PH, PY = 394, 436, 40
    xs = [14, 423, 832]
    heads = [
        ("A", "Confounding by indication", "Sicker patients are treated more often", "pill"),
        ("B", "Compensatory dosing", "Insulin is taken to offset eaten carbs", "syringe"),
        ("C", "Collinear proxies", "Bystanders travel with the true driver", "layers"),
    ]
    for (letter, title, sub, ic), x in zip(heads, xs):
        s.rect(x, PY, PW, PH, rx=14, fill=PANEL, stroke=LINE, sw=1)
        s.text(x + 18, PY + 30, letter, size=16, weight=700)
        s.badge(ic, x + 50, PY + 25, 15, fill=INK, size=16, sw=2.1)
        s.text(x + 74, PY + 24, title, size=14, weight=700)
        s.text(x + 74, PY + 40, sub, size=11, fill=MUTE)
        # diagram + plot cards
        s.rect(x + 12, PY + 56, PW - 24, 170, rx=10, fill=WHITE, stroke=LINE, sw=0.8)
        s.rect(x + 12, PY + 236, PW - 24, 188, rx=10, fill=WHITE, stroke=LINE, sw=0.8)
        s.text(x + 26, PY + 76, "CAUSAL STRUCTURE", size=9.2, weight=700, fill=FAINT, ls=1.1)
        s.text(x + 26, PY + 256, "WHAT THE MODEL LEARNS", size=9.2, weight=700, fill=FAINT, ls=1.1)

    # ---------------- panel a: confounding by indication ----------------
    x0, y0 = xs[0] + 12, PY + 56
    U = (x0 + 185, y0 + 56)
    T = (x0 + 72, y0 + 120)
    Y = (x0 + 298, y0 + 120)
    node(s, *U, 21, "hid", icon="activity")
    node(s, *T, 21, "true", icon="pill")
    node(s, *Y, 21, "neutral", icon="gauge")
    arrow_between(s, *U, 21, *T, 21, HID, "aHid", dash="5 3.5")
    arrow_between(s, *U, 21, *Y, 21, HID, "aHid", dash="5 3.5")
    arrow_between(s, *T, 21, *Y, 21, TRUE, "aTrue", sw=2.4)
    s.text(U[0] + 28, U[1] - 4, "Disease severity", size=11, weight=700, fill=HID_D)
    s.text(U[0] + 28, U[1] + 10, "(unmeasured)", size=10, fill=HID_D)
    s.text((T[0] + Y[0]) / 2, T[1] + 18, "lowers BP by 8–12 mmHg", size=10.5, weight=500, fill=TRUE_D, anchor="middle")
    s.text(T[0], T[1] + 37, "BP drug", size=10.5, weight=600, anchor="middle")
    s.text(Y[0], Y[1] + 37, "Systolic BP", size=10.5, weight=600, anchor="middle")

    # plot a
    px, py = xs[0] + 12, PY + 236
    ox, oy, aw, ah = px + 52, py + 160, 296, 112
    s.line(ox, oy, ox + aw, oy, stroke=INK, sw=1)
    s.line(ox, oy, ox, oy - ah, stroke=INK, sw=1)
    s.text(ox - 14, oy - ah / 2, "Systolic BP", size=10, fill=MUTE, anchor="middle", rotate=-90)
    gx = [ox + 70, ox + 226]
    s.text(gx[0], oy + 15, "Off drug", size=10.5, weight=600, anchor="middle")
    s.text(gx[1], oy + 15, "On drug", size=10.5, weight=600, anchor="middle")
    base = oy - 118
    off_pts = [(-14, 70), (-6, 80), (6, 64), (14, 76), (-10, 58), (10, 86), (0, 72)]
    on_pts = [(-14, 30), (-4, 42), (8, 24), (14, 36), (-8, 18), (4, 48), (0, 33)]
    for dx, dy in off_pts:
        s.circle(gx[0] + dx, base + dy, 3.4, fill=FAINT)
    for dx, dy in on_pts:
        s.circle(gx[1] + dx, base + dy, 3.4, fill=FAINT)
    m_off = (gx[0], base + 72)
    m_on = (gx[1], base + 33)
    s.line(m_off[0] + 6, m_off[1] - 2, m_on[0] - 10, m_on[1] + 3, stroke=SPUR, sw=2.6, marker="aSpur")
    s.line(m_off[0] + 6, m_off[1] + 3, m_on[0] - 10, oy - 24, stroke=TRUE, sw=2.6, marker="aTrue")
    s.circle(*m_off, 5.2, fill=INK)
    s.circle(*m_on, 5.2, fill=INK)
    s.text((gx[0] + gx[1]) / 2 - 2, base + 34, "model: +7 mmHg", size=11, weight=700, fill=SPUR_D, anchor="middle", rotate=-14)
    s.text((gx[0] + gx[1]) / 2 + 6, oy - 12, "trials: −10 mmHg", size=11, weight=700, fill=TRUE_D, anchor="middle", rotate=4)

    # ---------------- panel b: compensatory mealtime dosing ----------------
    x0, y0 = xs[1] + 12, PY + 56
    U = (x0 + 185, y0 + 56)
    T = (x0 + 72, y0 + 120)
    Y = (x0 + 298, y0 + 120)
    node(s, *U, 21, "hid", icon="utensils")
    node(s, *T, 21, "true", icon="syringe")
    node(s, *Y, 21, "neutral", icon="droplet")
    arrow_between(s, *U, 21, *T, 21, HID, "aHid", dash="5 3.5")
    arrow_between(s, *U, 21, *Y, 21, HID, "aHid", dash="5 3.5")
    arrow_between(s, *T, 21, *Y, 21, TRUE, "aTrue", sw=2.4)
    s.text(U[0] + 28, U[1] - 4, "Meal carbs", size=11, weight=700, fill=HID_D)
    s.text(U[0] + 28, U[1] + 10, "(often unlogged)", size=10, fill=HID_D)
    s.text((U[0] + T[0]) / 2 - 12, (U[1] + T[1]) / 2 - 12, "bolus covers carbs", size=9.6, weight=600, fill=HID_D, anchor="end")
    s.text((U[0] + Y[0]) / 2 + 12, (U[1] + Y[1]) / 2 - 12, "raises glucose", size=9.6, weight=600, fill=HID_D, anchor="start")
    s.text((T[0] + Y[0]) / 2, T[1] + 18, "insulin lowers glucose", size=10.5, weight=500, fill=TRUE_D, anchor="middle")
    s.text(T[0], T[1] + 37, "Insulin on board", size=10.5, weight=600, anchor="middle")
    s.text(Y[0], Y[1] + 37, "Blood glucose", size=10.5, weight=600, anchor="middle")

    # plot b
    px, py = xs[1] + 12, PY + 236
    ox, oy, aw, ah = px + 52, py + 160, 296, 112
    zero = oy - ah / 2
    s.line(ox, oy, ox + aw, oy, stroke=INK, sw=1)
    s.line(ox, oy, ox, oy - ah, stroke=INK, sw=1)
    s.line(ox, zero, ox + aw, zero, stroke=FAINT, sw=1, dash="3 3")
    s.text(ox + aw - 2, zero - 5, "no change", size=9.5, fill=FAINT, anchor="end")
    s.text(ox - 14, oy - ah / 2, "Change in glucose", size=10, fill=MUTE, anchor="middle", rotate=-90)
    s.text(ox + aw / 2, oy + 15, "Insulin on board", size=10.5, weight=600, anchor="middle")
    s.path(f"M{ox + 8} {zero} C{ox + 110} {zero - 10} {ox + 200} {zero - 30} {ox + aw - 12} {zero - 46}",
           stroke=SPUR, sw=2.8, marker="aSpur")
    s.path(f"M{ox + 8} {zero} C{ox + 110} {zero + 10} {ox + 200} {zero + 30} {ox + aw - 12} {zero + 44}",
           stroke=TRUE, sw=2.8, marker="aTrue")
    s.text(ox + 120, zero - 30, "model: more insulin, higher glucose", size=11, weight=700, fill=SPUR_D, anchor="middle", rotate=-6)
    s.text(ox + 128, zero + 40, "physiology: insulin lowers glucose", size=11, weight=700, fill=TRUE_D, anchor="middle", rotate=6)

    # ---------------- panel c: collinear proxies ----------------
    x0, y0 = xs[2] + 12, PY + 56
    Lc = (x0 + 62, y0 + 106)
    D = (x0 + 186, y0 + 68)
    Bn = (x0 + 186, y0 + 140)
    O = (x0 + 306, y0 + 104)
    s.circle(*Lc, 22, fill=NODE, stroke="#7A8496", sw=1.6)
    chromosome(s, *Lc, 24, INK)
    node(s, *D, 21, "true", text="ERBB2")
    node(s, *Bn, 21, "neutral", text="GRB7")
    node(s, *O, 22, "neutral", icon="trending-up")
    arrow_between(s, *Lc, 22, *D, 21, FAINT, "aMute", sw=1.6)
    arrow_between(s, *Lc, 22, *Bn, 21, FAINT, "aMute", sw=1.6)
    arrow_between(s, *D, 21, *O, 22, TRUE, "aTrue", sw=2.4)
    arrow_between(s, *Bn, 21, *O, 22, SPUR, "aSpur", sw=2.0, dash="5 3.5")
    s.text(Lc[0], Lc[1] + 38, "Co-amplified locus", size=10.5, weight=600, anchor="middle")
    s.text(D[0] - 30, D[1] - 6, "driver", size=10, weight=600, fill=TRUE_D, anchor="end")
    s.text(Bn[0] - 30, Bn[1] + 18, "bystander", size=10, weight=600, fill=MUTE, anchor="end")
    s.text(O[0], O[1] + 38, "mRNA output", size=10.5, weight=600, anchor="middle")
    s.text((Bn[0] + O[0]) / 2 + 2, (Bn[1] + O[1]) / 2 - 8, "learned leak", size=10, weight=700, fill=SPUR_D,
           anchor="middle", rotate=-16.5)

    # plot c: grouped bars
    px, py = xs[2] + 12, PY + 236
    ox, oy, aw, ah = px + 52, py + 160, 296, 112
    s.line(ox, oy, ox + aw, oy, stroke=INK, sw=1)
    s.line(ox, oy, ox, oy - ah, stroke=INK, sw=1)
    s.text(ox - 14, oy - ah / 2, "Attributed effect", size=10, fill=MUTE, anchor="middle", rotate=-90)
    bw = 34
    groups = [(ox + 78, 96, 54, "Driver"), (ox + 222, 2, 46, "Bystander")]
    for gx_, tv, mv, name in groups:
        s.rect(gx_ - bw - 3, oy - tv, bw, tv, rx=3, fill=TRUE)
        s.rect(gx_ + 3, oy - mv, bw, mv, rx=3, fill=SPUR)
        s.text(gx_, oy + 15, name, size=10.5, weight=600, anchor="middle")
    s.text(ox + 78 - bw / 2 - 3, oy - 100, "biology", size=10, weight=700, fill=TRUE_D, anchor="middle")
    s.text(ox + 78 + bw / 2 + 3, oy - 58, "model", size=10, weight=700, fill=SPUR_D, anchor="middle")
    s.text(ox + 222 - bw / 2 - 3, oy - 8, "0", size=10, weight=700, fill=TRUE_D, anchor="middle")
    s.text(ox + 222 + bw / 2 + 3, oy - 50, "model", size=10, weight=700, fill=SPUR_D, anchor="middle")
    s.text(ox + aw - 2, oy - ah + 6, "high R², wrong attribution", size=10.5, weight=700, fill=SPUR_D, anchor="end")
    return s.render()


# ===========================================================================
# Figure 2: benchmark architecture and patient-level audit protocol
# ===========================================================================
def mini_axes(s: Svg, x, y, w, h):
    s.line(x, y + h, x + w, y + h, stroke=INK, sw=0.9)
    s.line(x, y + h, x, y, stroke=INK, sw=0.9)


def fig_overview() -> str:
    W, H = 1240, 676
    s = Svg(W, H)

    # =========================== panel a ===========================
    s.text(14, 30, "A", size=17, weight=700)
    # identifiable block
    bx, by, bw, bh = 36, 12, 790, 248
    s.rect(bx, by, bw, bh, rx=14, fill=TRUE_TT, stroke="#C9D7EE", sw=1)
    s.badge("check", bx + 24, by + 24, 11, fill=TRUE, size=13, sw=2.6)
    s.text(bx + 42, by + 29, "Identifiable tasks", size=14, weight=700, fill=TRUE_D)
    s.text(bx + 172, by + 29, "29 tasks · 12 families · causal direction anchored by design", size=12, fill=MUTE)

    cards = [
        ("calculator", "Clinical equations", "4 tasks", "CKD-EPI · FIB-4 · ALBI · BSA", "exact analytical law"),
        ("heart-pulse", "Trials & protocols", "5 tasks", "FDA ECG trial · exercise ramps", "randomized or graded dose"),
        ("split", "Mendelian genetics", "8 tasks", "GEUVADIS cis-eQTL", "random allele inheritance"),
        ("microscope", "Omics & metabolic", "12 tasks", "DepMap · GDSC2 · CGMacros", "paired negative controls"),
    ]
    cw, ch, cg = 182, 196, 10
    for k, (ic, title, n, src, why) in enumerate(cards):
        cx = bx + 14 + k * (cw + cg)
        cy = by + 46
        s.rect(cx, cy, cw, ch, rx=11, fill=WHITE, stroke="#D3DDEE", sw=1)
        s.badge(ic, cx + 26, cy + 26, 16, fill=TRUE, size=17, sw=2.0)
        s.text(cx + 50, cy + 23, title, size=12, weight=700)
        s.text(cx + 50, cy + 38, n, size=11.2, fill=MUTE)
        gx, gy, gw, gh = cx + 22, cy + 56, cw - 40, 74
        s.rect(cx + 10, cy + 50, cw - 20, 88, rx=7, fill=TRUE_TT)
        if k == 0:
            mini_axes(s, gx, gy + 4, gw, gh - 8)
            s.path(f"M{gx + 4} {gy + 10} C{gx + 40} {gy + 52} {gx + 80} {gy + 60} {gx + gw - 4} {gy + 62}",
                   stroke=INK, sw=1.6, dash="4 3")
            s.path(f"M{gx + 4} {gy + 12} C{gx + 40} {gy + 54} {gx + 80} {gy + 62} {gx + gw - 4} {gy + 64}",
                   stroke=TRUE, sw=2.2)
            s.text(gx + gw - 4, gy + 18, "known f*(x)", size=11.2, weight=700, fill=TRUE_D, anchor="end")
            s.text(gx + gw / 2, gy + gh + 10, "creatinine", size=11.4, fill=MUTE, anchor="middle")
        elif k == 1:
            mini_axes(s, gx, gy + 4, gw, gh - 8)
            pts = [(10, 56), (32, 50), (56, 41), (80, 33), (104, 25), (128, 16)]
            for dx, dy in pts:
                s.circle(gx + dx, gy + dy, 2.8, fill=TRUE)
            s.line(gx + 6, gy + 59, gx + 134, gy + 13, stroke=TRUE, sw=1.8)
            s.text(gx + gw - 2, gy + 60, "monotone", size=11.2, weight=700, fill=TRUE_D, anchor="end")
            s.text(gx + gw / 2, gy + gh + 10, "workload or dose", size=11.4, fill=MUTE, anchor="middle")
        elif k == 2:
            mini_axes(s, gx, gy + 4, gw, gh - 8)
            for j, (mx, my) in enumerate([(26, 52), (70, 38), (114, 22)]):
                for dx, dy in [(-7, 5), (-2, -4), (4, 3), (8, -6), (0, 8)]:
                    s.circle(gx + mx + dx, gy + my + dy, 2.2, fill="#8FA7D2")
                s.line(gx + mx - 12, gy + my, gx + mx + 12, gy + my, stroke=TRUE_D, sw=2.2)
                s.text(gx + mx, gy + gh + 10, ["0", "1", "2"][j], size=11.4, fill=MUTE, anchor="middle")
            s.text(gx + gw + 10, gy + gh + 10, "alleles", size=9.8, fill=MUTE, anchor="end")
        else:
            A = (gx + 18, gy + 26)
            Bm = (gx + 72, gy + 26)
            C = (gx + 128, gy + 26)
            N = (gx + 72, gy + 60)
            for p, lab, kind in [(A, "CN", "true"), (Bm, "mRNA", "true"), (C, "Y", "neutral")]:
                s.circle(*p, 13 if lab != "mRNA" else 16, fill=TRUE_T if kind == "true" else NODE,
                         stroke=TRUE if kind == "true" else "#7A8496", sw=1.3)
                s.text(p[0], p[1] + 3.5, lab, size=9.2 if lab == "mRNA" else 10, weight=700,
                       fill=TRUE_D if kind == "true" else INK, anchor="middle")
            arrow_between(s, *A, 13, *Bm, 16, TRUE, "aTrue", sw=1.6, gap=2)
            arrow_between(s, *Bm, 16, *C, 13, TRUE, "aTrue", sw=1.6, gap=2)
            s.circle(*N, 10, fill=WHITE, stroke=FAINT, sw=1.3, dash="3 2")
            s.text(N[0], N[1] + 3.5, "0", size=11.4, weight=700, fill=MUTE, anchor="middle")
            s.text(N[0] + 15, N[1] + 3.5, "null control", size=11.4, fill=MUTE)
        s.text(cx + 12, cy + 159, src, size=11.4, weight=600, fill=TRUE_D)
        s.text(cx + 12, cy + 176, why, size=11.2, fill=MUTE)

    # confounded block
    rx_, ry_, rw_, rh_ = 838, 12, 388, 248
    s.rect(rx_, ry_, rw_, rh_, rx=14, fill=SPUR_TT, stroke="#F0C9C3", sw=1)
    s.badge("triangle-alert", rx_ + 24, ry_ + 24, 11, fill=SPUR, size=13, sw=2.4)
    s.text(rx_ + 42, ry_ + 29, "Confounded clinical traps", size=14, weight=700, fill=SPUR_D)
    s.text(rx_ + 42, ry_ + 45, "7 tasks · 6 families · direction not identifiable", size=12, fill=MUTE)
    rows = [
        ("pill", "Indication bias", "NHANES antihypertensives", ("severity", "BP drug", "SBP")),
        ("syringe", "Compensatory dosing", "MetaboNet T1D (13 cohorts)", ("meals", "insulin", "glucose")),
        ("wind", "Intraoperative titration", "VitalDB anaesthesia", ("stimulus", "drug dose", "BIS · MAP")),
    ]
    for k, (ic, title, src, (u, t, y)) in enumerate(rows):
        yy = ry_ + 56 + k * 59
        s.rect(rx_ + 12, yy, rw_ - 24, 52, rx=10, fill=WHITE, stroke="#F0D3CE", sw=1)
        s.badge(ic, rx_ + 36, yy + 26, 15, fill=SPUR, size=16, sw=2.0)
        s.text(rx_ + 58, yy + 22, title, size=12, weight=700)
        s.text(rx_ + 58, yy + 38, src, size=10.4, fill=MUTE)
        # mini DAG
        ux, uy = rx_ + 294, yy + 13
        tx, ty = rx_ + 242, yy + 39
        vx, vy = rx_ + 346, yy + 39
        s.circle(ux, uy, 6.5, fill=HID_T, stroke=HID, sw=1.3, dash="2.5 2")
        s.text(ux + 10, uy + 3.8, u, size=11.2, weight=700, fill=HID_D)
        s.line(ux - 5, uy + 5, tx + 10, ty - 7, stroke=HID, sw=1.3, dash="3 2.4", marker="aHid")
        s.line(ux + 5, uy + 5, vx - 10, vy - 7, stroke=HID, sw=1.3, dash="3 2.4", marker="aHid")
        s.rect(tx - 28, ty - 8.5, 56, 17, rx=8.5, fill=TRUE_T, stroke=TRUE, sw=1.1)
        s.text(tx, ty + 3.5, t, size=10.4, weight=700, fill=TRUE_D, anchor="middle")
        s.rect(vx - 28, vy - 8.5, 56, 17, rx=8.5, fill=NODE, stroke="#7A8496", sw=1.1)
        s.text(vx, vy + 3.5, y, size=10.4, weight=700, anchor="middle")
        s.line(tx + 29, ty, vx - 30, vy, stroke=TRUE, sw=1.4, marker="aTrue")
    s.text(rx_ + rw_ / 2, ry_ + rh_ - 6, "observed slope inverts; reported separately as a guardrail", size=10.6, weight=500,
           fill=SPUR_D, anchor="middle", italic=True)

    # =========================== panel b ===========================
    s.text(14, 300, "B", size=17, weight=700)
    pbx, pby, pbw, pbh = 36, 282, 1190, 384
    s.rect(pbx, pby, pbw, pbh, rx=14, fill=PANEL, stroke=LINE, sw=1)
    s.text(pbx + 20, pby + 28, "Patient-level audit protocol", size=14, weight=700)
    s.text(pbx + 222, pby + 28, "every model, every task, three subject-disjoint seeds", size=12, fill=MUTE)

    steps_x = [pbx + 14, pbx + 270, pbx + 538, pbx + 934]
    steps_w = [236, 248, 376, 242]
    sy, shh = pby + 44, 326
    titles = [
        ("users", "1", "Split by patient", "no subject in both train and test"),
        ("chart-spline", "2", "Sweep each patient", "individual response curves (ICE)"),
        ("gauge", "3", "Physiological Conformance Score", "geometric mean, 0 to 100"),
        ("shield-check", "4", "Causal stress audits", "beyond the score"),
    ]
    for k, ((ic, num, t1, t2), x, w) in enumerate(zip(titles, steps_x, steps_w)):
        s.rect(x, sy, w, shh, rx=12, fill=WHITE, stroke=LINE, sw=1)
        s.badge(ic, x + 28, sy + 28, 17, fill=INK, size=18, sw=2.0)
        s.circle(x + 41, sy + 15, 8, fill=TRUE, stroke=WHITE, sw=1.6)
        s.text(x + 41, sy + 18.6, num, size=11.4, weight=700, fill=WHITE, anchor="middle")
        s.text(x + 54, sy + 25, t1, size=12.5, weight=700)
        s.text(x + 54, sy + 41, t2, size=11.2, fill=MUTE)
        if k < 3:
            ax = x + w + (steps_x[k + 1] - (x + w)) / 2
            s.circle(ax, sy + shh / 2, 11, fill=WHITE, stroke=LINE, sw=1)
            s.path(f"M{ax - 3} {sy + shh / 2 - 5} L{ax + 3} {sy + shh / 2} L{ax - 3} {sy + shh / 2 + 5}",
                   stroke=INK, sw=2)

    # ---- step 1: patient split + quantile grid ----
    x, w = steps_x[0], steps_w[0]
    ix = x + 16
    s.rect(ix, sy + 62, w - 32, 96, rx=9, fill=TRUE_TT)
    s.text(ix + 10, sy + 80, "train · 300 rows", size=11.4, weight=700, fill=TRUE_D)
    s.text(ix + w - 42, sy + 80, "test · 300", size=11.4, weight=700, fill=INK, anchor="end")
    for j in range(8):
        px = ix + 18 + (j % 4) * 26
        py = sy + 104 + (j // 4) * 28
        s.icon("user", px, py, 18, TRUE, 2.0)
    s.line(ix + 128, sy + 88, ix + 128, sy + 150, stroke=FAINT, sw=1.2, dash="3 3")
    for j in range(4):
        px = ix + 150 + (j % 2) * 26
        py = sy + 104 + (j // 2) * 28
        s.icon("user", px, py, 18, INK, 2.0)
    s.text(x + w / 2, sy + 176, "group-disjoint · 3 random seeds", size=11.4, fill=MUTE, anchor="middle")
    # quantile grid
    gy = sy + 222
    s.text(ix, sy + 204, "11-point exposure grid", size=11.2, weight=700)
    s.line(ix + 4, gy, ix + w - 36, gy, stroke=INK, sw=1.2)
    for j in range(11):
        tx = ix + 4 + j * (w - 40) / 10
        s.circle(tx, gy, 3.2, fill=TRUE if j in (0, 10) else WHITE, stroke=TRUE, sw=1.4)
    s.text(ix + 4, gy + 17, "5th pct", size=11.2, fill=MUTE)
    s.text(ix + w - 36, gy + 17, "95th pct", size=11.2, fill=MUTE, anchor="end")
    s.rect(ix, sy + 256, w - 32, 54, rx=9, fill=HID_T)
    s.text(ix + 10, sy + 276, "derived covariates move jointly", size=11.4, weight=700, fill=HID_D)
    s.text(ix + 10, sy + 293, "e.g. BMI = weight / height²", size=11.4, fill=HID_D)

    # ---- step 2: ICE curves ----
    x, w = steps_x[1], steps_w[1]
    ox, oy, aw, ah = x + 34, sy + 238, w - 56, 160
    mini_axes(s, ox, oy - ah, aw, ah)
    s.text(ox - 12, oy - ah / 2, "predicted outcome", size=11.2, fill=MUTE, anchor="middle", rotate=-90)
    s.text(ox + aw / 2, oy + 15, "exposure grid", size=11.2, fill=MUTE, anchor="middle")
    for k, off in enumerate([0, 14, 26, 40, 54, 66]):
        s.path(f"M{ox + 6} {oy - 14 - off * 0.3} C{ox + 60} {oy - 40 - off * 0.6} {ox + 120} {oy - 80 - off * 0.8} "
               f"{ox + aw - 6} {oy - 118 - off * 0.55}", stroke="#B9C6DD", sw=1.2)
    s.path(f"M{ox + 6} {oy - 22} L{ox + 46} {oy - 64} L{ox + 82} {oy - 34} L{ox + 122} {oy - 72} "
           f"L{ox + 160} {oy - 46} L{ox + aw - 6} {oy - 58}", stroke=SPUR, sw=2.0)
    s.path(f"M{ox + 6} {oy - 20} C{ox + 60} {oy - 48} {ox + 120} {oy - 86} {ox + aw - 6} {oy - 132}",
           stroke=TRUE, sw=3.0)
    s.text(ox + aw - 6, oy - ah + 2, "mean PDP", size=11.4, weight=700, fill=TRUE_D, anchor="end")
    s.text(ox + 148, oy - 28, "reversing patient", size=11.4, weight=700, fill=SPUR_D, anchor="middle")
    s.rect(x + 16, sy + 266, w - 32, 44, rx=9, fill=SPUR_TT)
    s.text(x + w / 2, sy + 284, "a clean mean curve can hide", size=11.4, weight=600, fill=SPUR_D, anchor="middle")
    s.text(x + w / 2, sy + 299, "patients who respond the wrong way", size=11.4, weight=600, fill=SPUR_D, anchor="middle")

    # ---- step 3: PCS pillars ----
    x, w = steps_x[2], steps_w[2]
    tw, th = (w - 42) / 2, 98
    tiles = [
        ("Sign agreement", "correct direction per patient"),
        ("Smoothness", "no oscillation beyond 0.02 SD"),
        ("Negative-control selectivity", "|causal| / (|causal| + |null|)"),
        ("Exact-law fidelity (diag.)", "reported separately on equations"),
    ]
    for k, (name, desc) in enumerate(tiles):
        tx = x + 16 + (k % 2) * (tw + 10)
        ty = sy + 60 + (k // 2) * (th + 10)
        s.rect(tx, ty, tw, th, rx=9, fill=TRUE_TT, stroke="#D3DDEE", sw=1)
        s.text(tx + 10, ty + 18, name, size=11.2, weight=700)
        s.text(tx + 10, ty + th - 8, desc, size=10.2, fill=MUTE)
        gx, gy = tx + 14, ty + 28
        if k == 0:
            s.line(gx + 4, gy + 40, gx + 48, gy + 8, stroke=TRUE, sw=2.4, marker="aTrue")
            s.icon("check", gx + 60, gy + 8, 13, TRUE, 2.8)
            s.line(gx + 82, gy + 8, gx + 126, gy + 40, stroke=SPUR, sw=2.4, marker="aSpur")
            s.icon("x", gx + 138, gy + 40, 13, SPUR, 2.8)
        elif k == 1:
            s.path(f"M{gx} {gy + 40} C{gx + 40} {gy + 32} {gx + 80} {gy + 16} {gx + 140} {gy + 6}",
                   stroke=TRUE, sw=2.4)
            s.path(f"M{gx} {gy + 34} L{gx + 23} {gy + 14} L{gx + 47} {gy + 36} L{gx + 70} {gy + 12} "
                   f"L{gx + 93} {gy + 32} L{gx + 117} {gy + 10} L{gx + 140} {gy + 24}", stroke=SPUR, sw=1.6, dash="4 3")
        elif k == 2:
            base = gy + 44
            s.rect(gx + 4, base - 42, 20, 42, rx=3, fill=TRUE)
            s.rect(gx + 30, base - 8, 20, 8, rx=2, fill=SPUR)
            s.rect(gx + 56, base - 4, 20, 4, rx=2, fill=FAINT)
            s.text(gx + 82, base - 30, "causal", size=11.2, weight=700, fill=TRUE_D)
            s.text(gx + 80, base - 16, "linked null", size=9.8, weight=700, fill=SPUR_D)
            s.text(gx + 80, base - 2, "unlinked null", size=9.8, weight=700, fill=MUTE)
        else:
            s.path(f"M{gx} {gy + 40} C{gx + 50} {gy + 40} {gx + 66} {gy + 8} {gx + 140} {gy + 6}",
                   stroke=INK, sw=1.6, dash="4 3")
            s.path(f"M{gx} {gy + 38} C{gx + 52} {gy + 40} {gx + 62} {gy + 12} {gx + 140} {gy + 10}",
                   stroke=TRUE, sw=2.4)
            s.text(gx + 140, gy + 38, "truth vs. model", size=11.2, weight=700, fill=MUTE, anchor="end")
    # formula strip
    fy = sy + 280
    s.rect(x + 16, fy - 12, w - 32, 46, rx=9, fill=INK)
    sup = '<tspan baseline-shift="super" font-size="8.5">1/3</tspan>'
    s.text(x + w / 2, fy + 6,
           "PCS = 100 · (Sign · Smooth · Sel)" + sup,
           size=13.0, weight=700, fill=WHITE, anchor="middle", raw=True)
    s.text(x + w / 2, fy + 25, "geometric mean across all 11 clean identifiable families",
           size=10.4, fill="#C9D1DE", anchor="middle")

    # ---- step 4: stress audits ----
    x, w = steps_x[3], steps_w[3]
    audits = [
        ("filter", "Negative controls", "slopes on null features", TRUE),
        ("combine", "Coupled covariates", "joint BMI = weight / height²", TRUE),
        ("git-fork", "Mediation", "CN → mRNA → dependency", TRUE),
        ("triangle-alert", "Confounded-trap guardrail", "sign agreement on traps", SPUR),
    ]
    for k, (ic, name, desc, col) in enumerate(audits):
        ty = sy + 60 + k * 64
        fill = SPUR_TT if col == SPUR else TRUE_TT
        s.rect(x + 14, ty, w - 28, 56, rx=9, fill=fill, stroke="#F0D3CE" if col == SPUR else "#D3DDEE", sw=1)
        s.badge(ic, x + 38, ty + 28, 14, fill=col, size=15, sw=2.0)
        s.text(x + 60, ty + 24, name, size=11.4, weight=700, fill=SPUR_D if col == SPUR else INK)
        s.text(x + 60, ty + 41, desc, size=10.2, fill=MUTE)
    return s.render()


def write_all() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    (FIGS_DIR / "fig_intro_spurious.svg").write_text(fig_intro(), encoding="utf-8")
    (FIGS_DIR / "fig_main1_overview.svg").write_text(fig_overview(), encoding="utf-8")


if __name__ == "__main__":
    write_all()
    print(f"Wrote schematics to {FIGS_DIR}")
