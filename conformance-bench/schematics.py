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
    W, H = 1240, 704
    s = Svg(W, H)

    # ---- top legend row ----
    y = 20
    lx = 160
    s.line(lx, y, lx + 32, y, stroke=TRUE, sw=2.6, marker="aTrue")
    sign_badge(s, lx + 14, y, "+")
    s.text(lx + 44, y + 4.5, "known causal direction", size=12.5, weight=500, fill=TRUE_D)

    lx2 = lx + 215
    s.circle(lx2 + 8, y, 8.0, fill=WHITE, stroke=FAINT, sw=1.3, dash="2.5 2")
    s.text(lx2 + 8, y + 3.6, "0", size=9.5, weight=700, fill=MUTE, anchor="middle")
    s.text(lx2 + 23, y + 4.5, "negative control (null effect)", size=12.5, weight=500, fill=MUTE)

    lx3 = lx2 + 240
    s.rect(lx3, y - 8.5, 22, 17, rx=8.5, fill=HID_T, stroke=HID, sw=1.3, dash="3 2.4")
    s.text(lx3 + 30, y + 4.5, "unmeasured driver", size=12.5, weight=500, fill=HID_D)

    lx4 = lx3 + 170
    s.line(lx4, y, lx4 + 28, y, stroke=TRUE, sw=2.6)
    s.text(lx4 + 36, y + 4.5, "expected", size=12.5, weight=500, fill=TRUE_D)
    s.line(lx4 + 114, y, lx4 + 142, y, stroke=SPUR, sw=2.2, dash="4 3")
    s.text(lx4 + 150, y + 4.5, "raw association", size=12.5, weight=500, fill=SPUR_D)

    # ---------------- Panel A: Identifiable Tasks (4 evidence cards) ----------------
    bx, by, bw, bh = 36, 42, 1190, 272
    s.text(14, by + 26, "A", size=18, weight=700)
    s.rect(bx, by, bw, bh, rx=14, fill=TRUE_TT, stroke="#C9D7EE", sw=1)
    s.badge("check", bx + 24, by + 24, 11.5, fill=TRUE, size=13.5, sw=2.6)
    s.text(bx + 44, by + 29, "Identifiable tasks", size=15, weight=700, fill=TRUE_D)
    s.text(bx + 186, by + 29, "29 tasks · 12 families · biological direction fixed by design (full list in Table B1)", size=12.2, fill=MUTE)

    ident_cards = [
        dict(icon="calculator", title="Clinical formulas", sub="4 tasks · NHANES",
             exp="creatinine", sign="−", out="eGFR",
             curve="down_convex", xlab="creatinine", curve_note="exact f*(x)",
             examples="CKD-EPI · FIB-4 · ALBI · BSA",
             nulls="linked & unlinked labs"),
        dict(icon="heart-pulse", title="Trials & exercise", sub="5 tasks · ECG · PhysioNet",
             exp="drug / power", sign="+", out="QTc · VO₂",
             curve="up_lin", xlab="dose or workload", curve_note="monotone",
             examples="FDA QTc · treadmill · cycling",
             nulls="verapamil (placebo-like)"),
        dict(icon="split", title="Mendelian genetics", sub="8 tasks · GEUVADIS",
             exp="cis-SNP", sign="±", out="mRNA",
             curve="steps3", xlab="0 · 1 · 2 alleles", curve_note="7 up, 1 down",
             examples="8 germline cis-eQTL genes",
             nulls="4 trans-SNPs per gene"),
        dict(icon="microscope", title="Measured panels", sub="12 tasks · Omics · Meals",
             exp="CN / carbs", sign="+", out="mRNA · glu",
             curve="sat_up", xlab="copy no. or carbs", curve_note="monotone",
             examples="CGMacros · DepMap · GDSC2",
             nulls="neighbor genes · passengers"),
    ]

    cw, ch, gap = 281, 212, 12
    for k, d in enumerate(ident_cards):
        cx = bx + 14 + k * (cw + gap)
        cy = by + 46
        s.rect(cx, cy, cw, ch, rx=11, fill=WHITE, stroke="#D3DDEE", sw=1)
        s.badge(d["icon"], cx + 26, cy + 26, 15, fill=TRUE, size=16, sw=2.0)
        s.text(cx + 50, cy + 23, d["title"], size=13.2, weight=700)
        s.text(cx + 50, cy + 39, d["sub"], size=11.0, fill=MUTE)

        # causal pill row
        py_row = cy + 66
        x0 = cx + 14
        ew = pill(s, x0, py_row, d["exp"], "true", size=11.0, h=22)
        ax0, ax1 = x0 + ew + 3, x0 + ew + 43
        s.line(ax0, py_row, ax1, py_row, stroke=TRUE, sw=2.2, marker="aTrue")
        sign_badge(s, (ax0 + ax1) / 2 - 1, py_row, d["sign"])
        pill(s, ax1 + 3, py_row, d["out"], "out", size=11.0, h=22)

        # expected curve box
        gx, gy_, gw, gh = cx + 18, cy + 88, cw - 36, 68
        s.rect(cx + 12, cy + 84, cw - 24, 84, rx=8, fill=TRUE_TT)
        mini_axes(s, gx + 4, gy_ + 2, gw - 8, gh - 12)
        sketch(s, gx + 4, gy_ + 2, gw - 8, gh - 12, d["curve"], TRUE)
        if k == 0:
            s.text(gx + gw - 6, gy_ + 15, d["curve_note"], size=10.8, weight=700, fill=TRUE_D, anchor="end")
        elif k == 2:
            s.text(gx + 10, gy_ + 15, d["curve_note"], size=10.8, weight=700, fill=TRUE_D, anchor="start")
        else:
            s.text(gx + gw - 6, gy_ + gh - 18, d["curve_note"], size=10.8, weight=700, fill=TRUE_D, anchor="end")
        s.text(gx + gw / 2, gy_ + gh + 4, d["xlab"], size=10.5, fill=MUTE, anchor="middle")

        # footer lines
        s.text(cx + 14, cy + 184, d["examples"], size=11.0, weight=600, fill=TRUE_D)
        s.circle(cx + 21, cy + 199, 6.5, fill=WHITE, stroke=FAINT, sw=1.2, dash="2.2 1.8")
        s.text(cx + 21, cy + 202.2, "0", size=8.6, weight=700, fill=MUTE, anchor="middle")
        s.text(cx + 32, cy + 202.5, d["nulls"], size=10.8, fill=MUTE)

    # ---------------- Panel B: Confounded Clinical Traps (3 mechanism cards) ----------------
    by2, bh2 = by + bh + 16, 224
    s.text(14, by2 + 26, "B", size=18, weight=700)
    s.rect(bx, by2, bw, bh2, rx=14, fill=SPUR_TT, stroke="#F0C9C3", sw=1)
    s.badge("triangle-alert", bx + 24, by2 + 24, 11.5, fill=SPUR, size=13.5, sw=2.4)
    s.text(bx + 44, by2 + 29, "Confounded clinical traps", size=15, weight=700, fill=SPUR_D)
    s.text(bx + 240, by2 + 29, "7 tasks · 6 families · true effect known from trials/pharmacology, but clinical dosing biases records", size=12.2, fill=MUTE)

    trap_cards = [
        dict(icon="syringe", title="Meal-compensated dosing", sub="1 task · MetaboNet T1D (13 cohorts)",
             conf="meal carbs", exp="insulin (IOB)", sign="−", out="glucose",
             curve="down_lin", raw="raw_up", xlab="insulin on board",
             note="boluses cover meals → raw slope flips upward"),
        dict(icon="wind", title="Intraoperative titration", sub="5 tasks · VitalDB surgery",
             conf="surgical state / CO₂", exp="drug / vent.", sign="−/+", out="BIS · EtCO₂",
             curve="down_lin", raw="raw_flat", xlab="anesthetic or vent.",
             note="titrated in real time → raw slope flattened"),
        dict(icon="pill", title="Confounding by indication", sub="1 task · NHANES outpatient",
             conf="untreated BP", exp="BP drug", sign="−", out="systolic BP",
             curve="step_down", raw="rawstep_up", xlab="off · on drug",
             note="prescribed for high BP → raw slope flips upward"),
    ]

    tw_, th_, tgap = 378, 164, 14
    for k, d in enumerate(trap_cards):
        cx = bx + 14 + k * (tw_ + tgap)
        cy = by2 + 46
        s.rect(cx, cy, tw_, th_, rx=11, fill=WHITE, stroke="#F0D3CE", sw=1)
        s.badge(d["icon"], cx + 26, cy + 25, 14.5, fill=SPUR, size=15.5, sw=2.0)
        s.text(cx + 48, cy + 22, d["title"], size=13.2, weight=700)
        s.text(cx + 48, cy + 38, d["sub"], size=10.8, fill=MUTE)

        # left: causal DAG
        x0 = cx + 14
        cy_row = cy + 114
        ew = pill(s, x0, cy_row, d["exp"], "true", size=10.8, h=22)
        ax0, ax1 = x0 + ew + 3, x0 + ew + 43
        s.line(ax0, cy_row, ax1, cy_row, stroke=TRUE, sw=2.2, marker="aTrue")
        sign_badge(s, (ax0 + ax1) / 2 - 1, cy_row, d["sign"])
        ow = pill(s, ax1 + 3, cy_row, d["out"], "out", size=10.8, h=22)
        mid = (x0 + ax1 + 3 + ow) / 2
        hwid = tw(d["conf"], 10.6, 600) + 18
        hx = mid - hwid / 2
        hcy = cy + 72
        pill(s, hx, hcy, d["conf"], "hid", size=10.6, h=21)
        s.line(hx + 14, hcy + 10.5, x0 + ew * 0.52, cy_row - 12, stroke=HID, sw=1.5, dash="4 3", marker="aHid")
        s.line(hx + hwid - 14, hcy + 10.5, ax1 + 3 + ow * 0.48, cy_row - 12, stroke=HID, sw=1.5, dash="4 3", marker="aHid")

        # right: expected vs raw sketch
        px, py_, pw_, ph = cx + tw_ - 124, cy + 54, 108, 66
        s.rect(px - 5, py_ - 5, pw_ + 10, ph + 24, rx=8, fill="#FFF8F6")
        mini_axes(s, px, py_, pw_, ph)
        sketch(s, px, py_, pw_, ph, d["raw"], SPUR, sw=2.2, dash="4 3", dot_fill=WHITE)
        sketch(s, px, py_, pw_, ph, d["curve"], TRUE, sw=2.5)
        s.text(px + pw_ / 2, py_ + ph + 14, d["xlab"], size=10.0, fill=MUTE, anchor="middle")

        # bottom note
        s.text(cx + 14, cy + 150, d["note"], size=11.0, weight=600, fill=SPUR_D)

    # ---------------- Panel C: From expectations to audit metrics ----------------
    by3, bh3 = by2 + bh2 + 16, 118
    s.text(14, by3 + 26, "C", size=18, weight=700)
    s.rect(bx, by3, bw, bh3, rx=14, fill=PANEL, stroke=LINE, sw=1)
    s.text(bx + 20, by3 + 27, "From expected physiology to audit metrics", size=14.5, weight=700)
    s.text(bx + 340, by3 + 27, "swept across an 11-point grid for every held-out patient (ICE curves)", size=12.0, fill=MUTE)

    boxes = [
        ("trending-up", "Correct direction", "→ Sign agreement", "patients moving the right way"),
        ("chart-spline", "Monotone shape", "→ Smoothness", "no zig-zag above 0.02 SD"),
        ("filter", "Null controls flat", "→ Selectivity", "|causal| / (|causal| + |null|)"),
        ("calculator", "Exact formula", "→ Fidelity", "curve error vs. law (separate)"),
    ]
    bxw, bgap = 212, 10
    for k, (ic, title, metric, desc) in enumerate(boxes):
        x = bx + 14 + k * (bxw + bgap)
        yy = by3 + 40
        s.rect(x, yy, bxw, 66, rx=9, fill=WHITE, stroke="#D3DDEE", sw=1)
        s.badge(ic, x + 25, yy + 33, 13.5, fill=TRUE, size=14.5, sw=2.0)
        s.text(x + 46, yy + 21, title, size=11.8, weight=700)
        s.text(x + 46, yy + 38, metric, size=11.4, weight=700, fill=TRUE_D)
        s.text(x + 46, yy + 54, desc, size=10.0, fill=MUTE)

    dx = bx + 14 + 4 * (bxw + bgap)
    dw = bx + bw - 14 - dx
    s.rect(dx, by3 + 40, dw, 66, rx=9, fill=INK)
    sup = '<tspan baseline-shift="super" font-size="8.8">1/3</tspan>'
    s.text(dx + dw / 2, by3 + 64, "PCS = 100 · (Sign · Smooth · Sel)" + sup, size=13.0, weight=700,
           fill=WHITE, anchor="middle", raw=True)
    s.text(dx + dw / 2, by3 + 82, "mean over all 12 identifiable families (A)", size=10.6, fill="#C9D1DE", anchor="middle")
    s.text(dx + dw / 2, by3 + 97, "traps (B): sign reported separately", size=10.6, fill="#F3B7AE", anchor="middle")

    return s.render()


def write_all() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    (FIGS_DIR / "fig_intro_spurious.svg").write_text(fig_intro(), encoding="utf-8")
    (FIGS_DIR / "fig_main1_overview.svg").write_text(fig_relations(), encoding="utf-8")


if __name__ == "__main__":
    write_all()
    print(f"Wrote schematics to {FIGS_DIR}")
