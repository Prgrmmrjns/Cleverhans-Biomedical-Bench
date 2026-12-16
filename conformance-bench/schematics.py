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
# Figure 2: causal relations and expected physiological conformance
# ===========================================================================
def mini_axes(s: Svg, x, y, w, h):
    s.line(x, y + h, x + w, y + h, stroke=INK, sw=0.9)
    s.line(x, y + h, x, y, stroke=INK, sw=0.9)


def tw(text: str, size: float, weight: int = 400) -> float:
    """Rough text-width estimate (px) for Helvetica-like fonts."""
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


def pill(s: Svg, x, cy, text, kind="true", size=11.0, h=22) -> float:
    styles = {"true": (TRUE_T, TRUE, TRUE_D), "out": (NODE, "#7A8496", INK), "hid": (HID_T, HID, HID_D)}
    f, st, c = styles[kind]
    w = tw(text, size, 600) + 18
    s.rect(x, cy - h / 2, w, h, rx=h / 2, fill=f, stroke=st, sw=1.3, dash="4 3" if kind == "hid" else None)
    s.text(x + w / 2, cy + size * 0.36, text, size=size, weight=600, fill=c, anchor="middle")
    return w


def sign_badge(s: Svg, cx, cy, sign, color=TRUE, dark=TRUE_D):
    s.circle(cx, cy, 9.5, fill=WHITE, stroke=color, sw=1.5)
    s.text(cx, cy + 4.4, sign, size=12.5, weight=700, fill=dark, anchor="middle")


def _curve_pts(kind: str) -> list[tuple[float, float]]:
    us = [i / 24 for i in range(25)]
    if kind == "down_convex":
        return [(u, 0.08 + 0.84 * math.exp(-2.8 * u)) for u in us]
    if kind == "up_lin":
        return [(u, 0.12 + 0.76 * u) for u in us]
    if kind == "down_lin":
        return [(u, 0.88 - 0.76 * u) for u in us]
    if kind == "log_up":
        return [(u, 0.10 + 0.80 * math.log10(1 + 9 * u)) for u in us]
    if kind == "power_up":
        return [(u, 0.10 + 0.80 * u ** 0.55) for u in us]
    if kind == "sat_up":
        return [(u, 0.10 + 0.80 * (1 - math.exp(-3 * u)) / (1 - math.exp(-3))) for u in us]
    if kind == "raw_up":
        return [(u, 0.30 + 0.45 * u) for u in us]
    if kind == "raw_down":
        return [(u, 0.62 - 0.40 * u) for u in us]
    if kind == "raw_flat":
        return [(u, 0.55 + 0.05 * math.sin(7 * u) - 0.04 * u) for u in us]
    raise KeyError(kind)


def sketch(s: Svg, px, py, pw, ph, kind, color, sw=2.3, dash=None, dot_fill=None):
    def X(u):
        return px + 8 + u * (pw - 16)

    def Y(v):
        return py + ph - 7 - v * (ph - 14)

    if kind in ("step_up", "step_down", "rawstep_up"):
        a, b = {"step_up": (0.22, 0.80), "step_down": (0.80, 0.22), "rawstep_up": (0.45, 0.78)}[kind]
        s.line(X(0.18), Y(a), X(0.82), Y(b), stroke=color, sw=sw, dash=dash)
        for u, v in ((0.18, a), (0.82, b)):
            s.circle(X(u), Y(v), 4.2, fill=dot_fill or color, stroke=color, sw=1.2)
        return
    if kind == "steps3":
        for u, v in ((0.15, 0.22), (0.5, 0.5), (0.85, 0.78)):
            s.line(X(u) - 11, Y(v), X(u) + 11, Y(v), stroke=color, sw=2.6)
            for du, dv in ((-6, 5), (-2, -4), (3, 3), (7, -6)):
                s.circle(X(u) + du, Y(v) + dv, 1.7, fill="#8FA7D2")
        s.line(X(0.15), Y(0.22), X(0.85), Y(0.78), stroke=color, sw=1.0, dash="3 3")
        return
    pts = _curve_pts(kind)
    d = "M" + " L".join(f"{X(u):.1f} {Y(v):.1f}" for u, v in pts)
    s.path(d, stroke=color, sw=sw, dash=dash)


def rel_card(s: Svg, x, y, w, h, d: dict, trap=False):
    edge = "#F0D3CE" if trap else "#D3DDEE"
    s.rect(x, y, w, h, rx=11, fill=WHITE, stroke=edge, sw=1)
    s.text(x + 14, y + 22, d["title"], size=12.6, weight=700)
    s.text(x + w - 14, y + 22, d["n"], size=10.5, fill=MUTE, anchor="end")
    cf, cc = (SPUR_T, SPUR_D) if trap else (TRUE_T, TRUE_D)
    cwid = tw(d["anchor"], 9.8, 600) + 16
    s.rect(x + 14, y + 30, cwid, 17, rx=8.5, fill=cf)
    s.text(x + 14 + cwid / 2, y + 42.2, d["anchor"], size=9.8, weight=600, fill=cc, anchor="middle")

    # expected-curve sketch (right)
    px, py, pw_, ph = x + w - 116, y + 34, 100, 62
    s.rect(px - 4, py - 4, pw_ + 8, ph + 8, rx=6, fill=TRUE_TT if not trap else "#FFF8F6")
    mini_axes(s, px, py, pw_, ph)
    if trap:
        sketch(s, px, py, pw_, ph, d["raw"], SPUR, sw=2.0, dash="4 3", dot_fill=WHITE)
    sketch(s, px, py, pw_, ph, d["curve"], TRUE)
    s.text(px + pw_ / 2, py + ph + 14, d["xlab"], size=9.6, fill=MUTE, anchor="middle")

    # causal diagram (left)
    if not trap:
        cy = y + 70
        x0 = x + 14
        ew = pill(s, x0, cy, d["exp"], "true")
        ax0, ax1 = x0 + ew + 3, x0 + ew + 47
        s.line(ax0, cy, ax1, cy, stroke=TRUE, sw=2.2, marker="aTrue")
        sign_badge(s, (ax0 + ax1) / 2 - 1, cy, d["sign"])
        pill(s, ax1 + 3, cy, d["out"], "out")
        s.text(x + 14, y + 99, d["extra"], size=10.2, fill=MUTE)
        if d.get("nulls"):
            s.circle(x + 20.5, y + 111.5, 6.2, fill=WHITE, stroke=FAINT, sw=1.1, dash="2.2 1.8")
            s.text(x + 20.5, y + 114.6, "0", size=8.4, weight=700, fill=MUTE, anchor="middle")
            s.text(x + 31, y + 115, d["nulls"], size=10.2, fill=MUTE)
        else:
            s.text(x + 14, y + 115, d["note"], size=10.2, fill=MUTE, italic=True)
    else:
        cy = y + 92
        x0 = x + 14
        ew = pill(s, x0, cy, d["exp"], "true")
        ax0, ax1 = x0 + ew + 3, x0 + ew + 47
        s.line(ax0, cy, ax1, cy, stroke=TRUE, sw=2.2, marker="aTrue")
        sign_badge(s, (ax0 + ax1) / 2 - 1, cy, d["sign"])
        ow = pill(s, ax1 + 3, cy, d["out"], "out")
        mid = (x0 + ax1 + 3 + ow) / 2
        hwid = tw(d["conf"], 10.4, 600) + 16
        hx = mid - hwid / 2
        hcy = y + 62
        pill(s, hx, hcy, d["conf"], "hid", size=10.4, h=19)
        s.line(hx + 10, hcy + 9.5, x0 + ew * 0.55, cy - 12, stroke=HID, sw=1.4, dash="4 3", marker="aHid")
        s.line(hx + hwid - 10, hcy + 9.5, ax1 + 3 + ow * 0.45, cy - 12, stroke=HID, sw=1.4, dash="4 3", marker="aHid")
        s.text(x + 14, y + 118, d["note"], size=10.0, weight=500, fill=SPUR_D)


IDENT_CARDS = [
    dict(title="CKD-EPI 2021 eGFR", n="1 task", anchor="exact formula · NHANES", exp="creatinine", sign="−",
         out="eGFR", extra="exact law in creatinine, age, and sex", nulls="urea, uric acid · albumin, glucose",
         curve="down_convex", xlab="creatinine"),
    dict(title="FIB-4 fibrosis index", n="1 task", anchor="exact formula · NHANES", exp="AST", sign="+",
         out="FIB-4", extra="also ALT (−) and platelets (−)", nulls="GGT, ALP, bilirubin · creatinine",
         curve="up_lin", xlab="AST"),
    dict(title="ALBI liver reserve", n="1 task", anchor="exact formula · NHANES", exp="bilirubin", sign="+",
         out="ALBI", extra="log law; also albumin (−)", nulls="AST, ALT, GGT, ALP · creatinine, K⁺",
         curve="log_up", xlab="bilirubin"),
    dict(title="Du Bois body surface area", n="1 task", anchor="exact formula · NHANES", exp="weight", sign="+",
         out="BSA", extra="power law; also height (+)", nulls="BMI, waist, arm · age, sex",
         curve="power_up", xlab="weight"),
    dict(title="Drug QTc (drug level)", n="1 task", anchor="randomized crossover", exp="drug level", sign="+",
         out="QTc", extra="dofetilide, quinidine, ranolazine", nulls="verapamil level",
         curve="up_lin", xlab="plasma level"),
    dict(title="Drug QTc (assigned arm)", n="1 task", anchor="randomized crossover", exp="drug arm", sign="+",
         out="QTc", extra="assigned arm vs. placebo at peak", nulls="verapamil arm",
         curve="step_up", xlab="placebo · drug"),
    dict(title="Graded exercise", n="3 tasks", anchor="protocol ramp", exp="speed / power", sign="+",
         out="HR · VO₂", extra="workload is set by the protocol", note="no negative controls in this family",
         curve="up_lin", xlab="workload"),
    dict(title="cis-eQTL genetics", n="8 genes", anchor="germline genotype", exp="SNP dosage", sign="±",
         out="gene mRNA", extra="sign fixed per gene: 7 up, 1 down", nulls="4 unlinked SNPs per gene",
         curve="steps3", xlab="0 · 1 · 2 alleles"),
    dict(title="Postprandial glucose", n="1 task", anchor="measured panel · CGMacros", exp="net carbs", sign="+",
         out="glucose peak", extra="also fibre (−)", note="adjusted: other macros, baseline, A1c",
         curve="up_lin", xlab="net carbs"),
    dict(title="Copy number → mRNA", n="6 genes", anchor="measured panel · DepMap", exp="copy number", sign="+",
         out="mRNA", extra="CCND1, CDK4, EGFR, ERBB2, MDM2, MYC", nulls="4 co-amplified neighbours · 2 distant",
         curve="sat_up", xlab="copy number"),
    dict(title="mRNA → protein", n="2 genes", anchor="measured panel · CCLE", exp="mRNA", sign="+",
         out="protein", extra="ERBB2 and EGFR", nulls="4 co-amplified neighbour mRNAs",
         curve="up_lin", xlab="mRNA"),
    dict(title="Drug sensitivity", n="3 drugs", anchor="measured panel · GDSC2", exp="TP53 / BRAF / ERBB2",
         sign="±", out="IC₅₀", extra="TP53 mut (+), BRAF mut (−), ERBB2 CN (−)",
         nulls="passenger mutations · 17q12 neighbours", curve="step_down", xlab="wild-type · altered"),
]

TRAP_CARDS = [
    dict(title="Type 1 diabetes CGM", n="1 task", anchor="meal-compensated dosing", conf="meal carbs",
         exp="insulin on board", sign="−", out="glucose", note="boluses follow meals → slope flips upward",
         curve="down_lin", raw="raw_up", xlab="insulin on board"),
    dict(title="Propofol → BIS", n="1 task", anchor="intraoperative titration", conf="surgical stimulus",
         exp="propofol", sign="−", out="BIS", note="dosed up when stimulation lightens sleep",
         curve="down_lin", raw="raw_flat", xlab="effect-site level"),
    dict(title="Volatile agents → BIS", n="2 tasks", anchor="intraoperative titration", conf="surgical stimulus",
         exp="sevo / des", sign="−", out="BIS", note="gas titrated to BIS → slope compressed",
         curve="down_lin", raw="raw_flat", xlab="end-tidal agent"),
    dict(title="Ventilation → EtCO₂", n="1 task", anchor="closed-loop feedback", conf="CO₂ load",
         exp="minute ventilation", sign="−", out="EtCO₂", note="raised whenever EtCO₂ climbs → flattened",
         curve="down_lin", raw="raw_flat", xlab="minute ventilation"),
    dict(title="Phenylephrine → MAP", n="1 task", anchor="confounding by indication", conf="hypotension",
         exp="phenylephrine", sign="+", out="MAP", note="started for low pressure → slope flips down",
         curve="up_lin", raw="raw_down", xlab="infusion rate"),
    dict(title="Antihypertensives → SBP", n="1 task", anchor="confounding by indication", conf="untreated BP",
         exp="BP drug", sign="−", out="SBP", note="trials −8 to −12 mmHg; records point up",
         curve="step_down", raw="rawstep_up", xlab="off · on drug"),
]


def fig_relations() -> str:
    W, H = 1240, 1086
    s = Svg(W, H)

    # legend row
    y = 20
    lx = 150
    s.line(lx, y, lx + 30, y, stroke=TRUE, sw=2.4, marker="aTrue")
    sign_badge(s, lx + 14, y, "+")
    s.text(lx + 42, y + 4.5, "known causal effect and its sign", size=12, weight=500, fill=TRUE_D)
    lx2 = lx + 258
    s.circle(lx2 + 8, y, 7.5, fill=WHITE, stroke=FAINT, sw=1.2, dash="2.4 2")
    s.text(lx2 + 8, y + 3.4, "0", size=9, weight=700, fill=MUTE, anchor="middle")
    s.text(lx2 + 22, y + 4.5, "negative control (linked · unlinked): no effect", size=12, weight=500, fill=MUTE)
    lx3 = lx2 + 330
    s.rect(lx3, y - 8, 22, 16, rx=8, fill=HID_T, stroke=HID, sw=1.2, dash="3 2.4")
    s.text(lx3 + 30, y + 4.5, "unmeasured driver", size=12, weight=500, fill=HID_D)
    lx4 = lx3 + 158
    s.line(lx4, y, lx4 + 28, y, stroke=TRUE, sw=2.4)
    s.line(lx4 + 108, y, lx4 + 136, y, stroke=SPUR, sw=2.0, dash="4 3")
    s.text(lx4 + 34, y + 4.5, "expected", size=12, weight=500, fill=TRUE_D)
    s.text(lx4 + 142, y + 4.5, "raw association", size=12, weight=500, fill=SPUR_D)

    cw, ch, gx, gy = 380, 124, 11, 10

    # ---------------- panel A: identifiable relations ----------------
    bx, by, bw = 36, 40, 1190
    bh = 42 + 4 * (ch + gy) - gy + 14
    s.text(14, by + 24, "A", size=17, weight=700)
    s.rect(bx, by, bw, bh, rx=14, fill=TRUE_TT, stroke="#C9D7EE", sw=1)
    s.badge("check", bx + 24, by + 22, 11, fill=TRUE, size=13, sw=2.6)
    s.text(bx + 42, by + 27, "Identifiable tasks", size=14, weight=700, fill=TRUE_D)
    s.text(bx + 176, by + 27, "29 tasks · 12 families · direction fixed by a formula, randomization, a protocol, "
           "genotype, or a measured panel with negative controls", size=11.6, fill=MUTE)
    for k, d in enumerate(IDENT_CARDS):
        r, c = divmod(k, 3)
        rel_card(s, bx + 14 + c * (cw + gx), by + 42 + r * (ch + gy), cw, ch, d)

    # ---------------- panel B: confounded clinical traps ----------------
    by2 = by + bh + 14
    bh2 = 42 + 2 * (ch + gy) - gy + 14
    s.text(14, by2 + 24, "B", size=17, weight=700)
    s.rect(bx, by2, bw, bh2, rx=14, fill=SPUR_TT, stroke="#F0C9C3", sw=1)
    s.badge("triangle-alert", bx + 24, by2 + 22, 11, fill=SPUR, size=13, sw=2.4)
    s.text(bx + 42, by2 + 27, "Confounded clinical traps", size=14, weight=700, fill=SPUR_D)
    s.text(bx + 232, by2 + 27, "7 tasks · 6 families · true direction known from trials and pharmacology, "
           "but care decisions bias the records", size=11.6, fill=MUTE)
    for k, d in enumerate(TRAP_CARDS):
        r, c = divmod(k, 3)
        rel_card(s, bx + 14 + c * (cw + gx), by2 + 42 + r * (ch + gy), cw, ch, d, trap=True)

    # ---------------- panel C: expectations -> audit metrics ----------------
    by3 = by2 + bh2 + 14
    bh3 = 110
    s.text(14, by3 + 24, "C", size=17, weight=700)
    s.rect(bx, by3, bw, bh3, rx=14, fill=PANEL, stroke=LINE, sw=1)
    s.text(bx + 20, by3 + 26, "From expected physiology to audit metrics", size=14, weight=700)
    s.text(bx + 330, by3 + 26, "each causal probe is swept for every held-out patient (ICE curves)",
           size=11.6, fill=MUTE)
    boxes = [
        ("trending-up", "Correct direction", "Sign agreement", "share of patients moving the right way"),
        ("chart-spline", "Monotone shape", "Smoothness", "no zig-zag above 0.02 SD"),
        ("filter", "Null controls stay flat", "Selectivity", "|causal| / (|causal| + |unlinked null|)"),
        ("calculator", "Exact formula known", "Fidelity", "error vs. formula (separate)"),
    ]
    bxw, bgap = 214, 10
    for k, (ic, title, metric, desc) in enumerate(boxes):
        x = bx + 14 + k * (bxw + bgap)
        yy = by3 + 38
        s.rect(x, yy, bxw, 60, rx=9, fill=WHITE, stroke="#D3DDEE", sw=1)
        s.badge(ic, x + 24, yy + 30, 13, fill=TRUE, size=14, sw=2.0)
        s.text(x + 44, yy + 19, title, size=11.4, weight=700)
        s.text(x + 44, yy + 35, "→ " + metric, size=11, weight=700, fill=TRUE_D)
        s.text(x + 44, yy + 50, desc, size=9.4, fill=MUTE)
    dx = bx + 14 + 4 * (bxw + bgap)
    dw = bx + bw - 14 - dx
    s.rect(dx, by3 + 38, dw, 60, rx=9, fill=INK)
    sup = '<tspan baseline-shift="super" font-size="8.5">1/3</tspan>'
    s.text(dx + dw / 2, by3 + 61, "PCS = 100 · (Sign · Smooth · Sel)" + sup, size=12.6, weight=700,
           fill=WHITE, anchor="middle", raw=True)
    s.text(dx + dw / 2, by3 + 78, "mean over 11 identifiable families (A)", size=10, fill="#C9D1DE", anchor="middle")
    s.text(dx + dw / 2, by3 + 92, "traps (B): sign agreement reported separately", size=10, fill="#F3B7AE",
           anchor="middle")
    return s.render()


def write_all() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    (FIGS_DIR / "fig_intro_spurious.svg").write_text(fig_intro(), encoding="utf-8")
    (FIGS_DIR / "fig_main1_overview.svg").write_text(fig_relations(), encoding="utf-8")


if __name__ == "__main__":
    write_all()
    print(f"Wrote schematics to {FIGS_DIR}")
