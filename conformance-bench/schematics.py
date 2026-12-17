"""Vector schematics for the Clever Hans Biomedical Bench manuscript.

Writes two hand-laid-out SVG figures (rendered to PDF/PNG by analyze_paper.py via rsvg-convert):
  manuscript_bench/figs/fig_intro_spurious.svg  (Fig. 1: how spurious correlations arise)
  manuscript_bench/figs/fig_main1_overview.svg  (Fig. 2: causal relations and expected conformance)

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
# Figure 2: causal relations and expected physiological conformance (simplified)
# ===========================================================================
def mini_axes(s: Svg, x, y, w, h):
    s.line(x, y + h, x + w, y + h, stroke=INK, sw=1.0)
    s.line(x, y + h, x, y, stroke=INK, sw=1.0)


def tw(text: str, size: float, weight: int = 400) -> float:
    w = 0.0
    for ch in text:
        if ch in "il.,:;|!' ()[]·":
            w += 0.30
        elif ch in "mwMW":
            w += 0.86
        elif ch.isupper():
            w += 0.68
        else:
            w += 0.56
    return w * size * (1.06 if weight >= 600 else 1.0)


def pill(s: Svg, x, cy, text, kind="true", size=11.8, h=24) -> float:
    styles = {"true": (TRUE_T, TRUE, TRUE_D), "out": (NODE, "#7A8496", INK), "hid": (HID_T, HID, HID_D)}
    f, st, c = styles[kind]
    w = tw(text, size, 600) + 20
    s.rect(x, cy - h / 2, w, h, rx=h / 2, fill=f, stroke=st, sw=1.4, dash="4 3" if kind == "hid" else None)
    s.text(x + w / 2, cy + size * 0.36, text, size=size, weight=600, fill=c, anchor="middle")
    return w


def sign_badge(s: Svg, cx, cy, sign, color=TRUE, dark=TRUE_D):
    r = 12.0 if len(sign) > 1 else 10.5
    sz = 9.8 if len(sign) > 1 else 12.5
    dy = 3.5 if len(sign) > 1 else 4.4
    s.circle(cx, cy, r, fill=WHITE, stroke=color, sw=1.6)
    s.text(cx, cy + dy, sign, size=sz, weight=700, fill=dark, anchor="middle")


def _curve_pts(kind: str) -> list[tuple[float, float]]:
    us = [i / 24 for i in range(25)]
    if kind == "down_convex":
        return [(u, 0.08 + 0.84 * math.exp(-2.8 * u)) for u in us]
    if kind == "up_lin":
        return [(u, 0.12 + 0.76 * u) for u in us]
    if kind == "down_lin":
        return [(u, 0.88 - 0.76 * u) for u in us]
    if kind == "sat_up":
        return [(u, 0.10 + 0.80 * (1 - math.exp(-3 * u)) / (1 - math.exp(-3))) for u in us]
    if kind == "raw_up":
        return [(u, 0.28 + 0.48 * u) for u in us]
    if kind == "raw_flat":
        return [(u, 0.54 + 0.06 * math.sin(7 * u) - 0.04 * u) for u in us]
    raise KeyError(kind)


def sketch(s: Svg, px, py, pw, ph, kind, color, sw=2.6, dash=None, dot_fill=None):
    def X(u):
        return px + 10 + u * (pw - 20)

    def Y(v):
        return py + ph - 8 - v * (ph - 16)

    if kind in ("step_down", "rawstep_up"):
        a, b = {"step_down": (0.80, 0.22), "rawstep_up": (0.42, 0.78)}[kind]
        s.line(X(0.18), Y(a), X(0.82), Y(b), stroke=color, sw=sw, dash=dash)
        for u, v in ((0.18, a), (0.82, b)):
            s.circle(X(u), Y(v), 4.8, fill=dot_fill or color, stroke=color, sw=1.4)
        return
    if kind == "steps3":
        for u, v in ((0.16, 0.22), (0.50, 0.50), (0.84, 0.78)):
            s.line(X(u) - 14, Y(v), X(u) + 14, Y(v), stroke=color, sw=2.8)
            for du, dv in ((-7, 5), (-2, -5), (4, 3), (8, -6)):
                s.circle(X(u) + du, Y(v) + dv, 2.0, fill="#8FA7D2")
        s.line(X(0.16), Y(0.22), X(0.84), Y(0.78), stroke=color, sw=1.1, dash="3 3")
        return
    pts = _curve_pts(kind)
    d = "M" + " L".join(f"{X(u):.1f} {Y(v):.1f}" for u, v in pts)
    s.path(d, stroke=color, sw=sw, dash=dash)


def fig_relations() -> str:
    W, H = 1240, 520
    s = Svg(W, H)

    # Shared neutral + navy palette (no red/amber split)
    COL_BG = PANEL
    COL_BD = LINE
    TAG_BG = "#E8EEF7"
    TAG_FG = TRUE_D

    def col_box(x, y, w, h, letter, title, subtitle):
        s.rect(x, y, w, h, rx=14, fill=COL_BG, stroke=COL_BD, sw=1.1)
        s.text(x + 18, y + 30, letter, size=18.0, weight=800, fill=INK)
        s.text(x + 39, y + 29, title, size=15.0, weight=700, fill=INK)
        s.text(x + 18, y + 48, subtitle, size=11.5, fill=MUTE)

    def tag_pill(x, y, text):
        w = tw(text, 9.6, 700) + 16
        s.rect(x, y, w, 20, rx=10, fill=TAG_BG, stroke="#C6D6EE", sw=0.9)
        s.text(x + w / 2, y + 13.4, text, size=9.6, weight=700, fill=TAG_FG, anchor="middle")

    # ---- Panel A: Three representative tasks ----
    ax, ay, aw, ah = 16, 16, 420, 488
    col_box(ax, ay, aw, ah, "A", "Representative Tasks (18 Families)",
            "Each task defines a causal probe, expected direction, and checks")

    tasks = [
        ("EXACT FORMULA (4 FAM)", "CKD-EPI eGFR (NHANES)",
         "Creatinine → eGFR (−)", "Checked against exact clinical law",
         "down_convex", "−"),
        ("IDENTIFIABLE COHORT (8 FAM)", "17q12 ERBB2 (DepMap)",
         "DNA copies → mRNA (+)", "Null control: neighbor GRB7 (0)",
         "up_lin", "+"),
        ("CONFOUNDED COHORT (6 FAM)", "T1D Insulin (MetaboNet)",
         "Insulin bolus → Glucose (−)", "Unmeasured meals (sign check only)",
         "down_lin", "−"),
    ]
    cx, cw, ch = ax + 16, aw - 32, 126
    for i, (tag, title, rel, note, curve, sgn) in enumerate(tasks):
        cy = ay + 66 + i * 138
        s.rect(cx, cy, cw, ch, rx=10, fill=WHITE, stroke="#D3DDEE", sw=1.0)
        tag_pill(cx + 14, cy + 12, tag)
        s.text(cx + 14, cy + 52, title, size=13.5, weight=700, fill=INK)
        s.text(cx + 14, cy + 74, rel, size=12.0, weight=600, fill=TRUE_D)
        s.text(cx + 14, cy + 98, note, size=11.0, fill=MUTE)

        # Mini expected curve box on right
        mx, my, mw, mh = cx + cw - 110, cy + 16, 94, 94
        s.rect(mx, my, mw, mh, rx=8, fill="#F8FAFD", stroke="#E2E8F0", sw=0.9)
        mini_axes(s, mx + 12, my + 14, mw - 24, mh - 28)
        sketch(s, mx + 12, my + 14, mw - 24, mh - 28, curve, TRUE, sw=2.5)
        sign_badge(s, mx + mw - 16, my + 18, sgn, color=TRUE, dark=TRUE_D)

    # Connector A -> B
    s.line(ax + aw + 3, 260, ax + aw + 17, 260, stroke=TRUE, sw=2.2, marker="aTrue")

    # ---- Panel B: Patient-level ICE checks ----
    bx, by, bw, bh = 456, 16, 370, 488
    col_box(bx, by, bw, bh, "B", "Patient-Level ICE Checks",
            "11-point quantile sweep per held-out patient")

    checks = [
        ("trending-up", "Sign Agreement (Sign)",
         "Net endpoint change matches truth", "Applies to: all 18 families"),
        ("chart-spline", "Smoothness (Smooth)",
         "No zig-zag steps > 0.02 SD_Y", "Applies to: 12 identifiable families"),
        ("filter", "Selectivity (Sel)",
         "|causal| / (|causal| + |null|)", "Applies to: 10 control families"),
        ("calculator", "Formula Fidelity (Fid)",
         "1 − RMSE(curve, law) / SD_Y", "Applies to: 4 formula families"),
    ]
    kx, kw, kh = bx + 16, bw - 32, 92
    for i, (ic, title, desc, scope) in enumerate(checks):
        ky = by + 66 + i * 104
        s.rect(kx, ky, kw, kh, rx=10, fill=WHITE, stroke="#D3DDEE", sw=1.0)
        s.badge(ic, kx + 28, ky + kh / 2, 15.0, fill=TRUE, size=15.5, sw=2.0)
        s.text(kx + 54, ky + 28, title, size=13.0, weight=700, fill=INK)
        s.text(kx + 54, ky + 49, desc, size=11.4, weight=600, fill=TRUE_D)
        s.text(kx + 54, ky + 69, scope, size=10.6, fill=MUTE)

    # Connector B -> C
    s.line(bx + bw + 3, 260, bx + bw + 17, 260, stroke=TRUE, sw=2.2, marker="aTrue")

    # ---- Panel C: Unified PCS derivation ----
    px, py, pw, ph = 846, 16, 378, 488
    col_box(px, py, pw, ph, "C", "Unified PCS Derivation",
            "Geometric mean per family, equal mean across 18")

    sub_f = '<tspan baseline-shift="sub" font-size="9.5">f</tspan>'
    sub_k = '<tspan baseline-shift="sub" font-size="9.5">f,k</tspan>'
    sub_M = '<tspan baseline-shift="sub" font-size="9.5">f</tspan>'
    sup_4 = '<tspan baseline-shift="super" font-size="9.5">1/4</tspan>'
    sup_m = '<tspan baseline-shift="super" font-size="9.5">1/|M' + sub_M + '|</tspan>'

    formulas = [
        ("Exact Formulas (4 families)",
         "S" + sub_f + " = (Sign · Smooth · Sel · Fid)" + sup_4,
         "Joint BMI + weight sweep on Du Bois BSA"),
        ("Identifiable Cohorts (8 families)",
         "S" + sub_f + " = (∏ m" + sub_k + ")" + sup_m,
         "Geometric mean of applicable checks"),
        ("Confounded Cohorts (6 families)",
         "S" + sub_f + " = Sign" + sub_f,
         "Monotonic sign agreement only"),
    ]
    fx, fw, fh = px + 16, pw - 32, 92
    for i, (title, eq, note) in enumerate(formulas):
        fy = py + 66 + i * 104
        s.rect(fx, fy, fw, fh, rx=10, fill=WHITE, stroke="#D3DDEE", sw=1.0)
        s.text(fx + 14, fy + 25, title, size=12.4, weight=700, fill=INK)
        s.text(fx + 14, fy + 51, eq, size=13.2, weight=700, fill=TRUE_D, raw=True)
        s.text(fx + 14, fy + 74, note, size=10.8, fill=MUTE)

    # Downward arrow into Unified PCS
    s.line(px + pw / 2, py + 364, px + pw / 2, py + 390, stroke=TRUE, sw=2.2, marker="aTrue")

    # Unified PCS summary box
    ux, uy, uw, uh = px + 16, py + 394, pw - 32, 78
    s.rect(ux, uy, uw, uh, rx=12, fill=INK)
    s.text(ux + uw / 2, uy + 34, "PCS = (100 / 18) · Σ" + sub_f + " S" + sub_f,
           size=15.0, weight=700, fill=WHITE, anchor="middle", raw=True)
    s.text(ux + uw / 2, uy + 58, "Equal-weighted mean across all 18 families (0–100)",
           size=11.0, fill="#C9D1DE", anchor="middle")

    return s.render()

def write_all() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    (FIGS_DIR / "fig_intro_spurious.svg").write_text(fig_intro(), encoding="utf-8")
    (FIGS_DIR / "fig_main1_overview.svg").write_text(fig_relations(), encoding="utf-8")


if __name__ == "__main__":
    write_all()
    print(f"Wrote schematics to {FIGS_DIR}")
