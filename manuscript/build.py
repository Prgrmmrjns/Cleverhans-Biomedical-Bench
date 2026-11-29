"""Build main.tex from main.md (the single source) and compile it.

  python build.py          # writes main.tex and runs latexmk
  python build.py --no-pdf # writes main.tex only

Handles the Markdown subset used in main.md: headings, paragraphs, bullet and
numbered lists, **bold**, *italic*, `code`, ^sup^, ~sub~, [@key; @key] citations,
pipe tables under a "Table N. caption" line (optional "Note:" line after), and
figures as ![caption](path). Sections before "## Abstract" are skipped.
"""
from __future__ import annotations

import re
import subprocess
import sys

UNI = {"−": "$-$", "×": "$\\times$", "≥": "$\\geq$", "≤": "$\\leq$", "µ": "\\textmu{}",
       "τ": "$\\tau$", "±": "$\\pm$", "→": "$\\rightarrow$", "↓": "$\\downarrow$",
       "↑": "$\\uparrow$", "≈": "$\\approx$", "α": "$\\alpha$", "–": "--", "—": "---",
       "‘": "`", "’": "'", "“": "``", "”": "''", "²": "$^2$", "…": "\\ldots{}"}
SPECIAL = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "#": "\\#", "_": "\\_",
           "$": "\\$", "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\^{}",
           "<": "$<$", ">": "$>$"}


def esc(t: str) -> str:
    return "".join(SPECIAL.get(c, UNI.get(c, c)) for c in t)


def inline(t: str) -> str:
    """Escape text, keeping markup: code, citations, bold, italic, sup/sub, URLs."""
    keep: list[str] = []

    def hold(s: str) -> str:
        keep.append(s)
        return f"\x00{len(keep) - 1}\x00"

    t = re.sub(r"`([^`]+)`", lambda m: hold("\\texttt{" + esc(m.group(1)) + "}"), t)
    t = re.sub(r"\[(@[^\]]+)\]",
               lambda m: hold("\\cite{" + ",".join(k.strip().lstrip("@") for k in m.group(1).split(";")) + "}"), t)
    t = re.sub(r"https?://[^\s)]+[^\s).,;]", lambda m: hold("\\url{" + m.group(0) + "}"), t)
    t = re.sub(r"\^([^\^\s]+)\^", lambda m: hold("\\textsuperscript{" + esc(m.group(1)) + "}"), t)
    t = re.sub(r"~([^~\s]+)~", lambda m: hold("\\textsubscript{" + esc(m.group(1)) + "}"), t)
    t = re.sub(r"\*\*(.+?)\*\*", lambda m: hold("\\textbf{" + inline(m.group(1)) + "}"), t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", lambda m: hold("\\emph{" + inline(m.group(1)) + "}"), t)
    t = esc(t)
    while "\x00" in t:
        t = re.sub("\x00(\\d+)\x00", lambda m: keep[int(m.group(1))], t)
    return t


def table(caption: str, rows: list[str], note: str | None, n: int) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], [c for c in cells[2:]]
    ncol = len(head)
    # column widths in proportion to the longest cell (capped), so wide tables wrap instead of overflowing
    L = [min(max(14, max(len(r[j]) if j < len(r) else 0 for r in [head] + body)), 40) + 4 for j in range(ncol)]
    wide = sum(L) > 75
    spec = "@{}" + "".join(">{\\raggedright\\arraybackslash}p{%.3f\\linewidth}" % (0.98 * x / sum(L) - 0.034)
                           for x in L) + "@{}" if wide else "@{}" + "l" * ncol + "@{}"
    env = "table*" if wide else "table"
    out = [f"\\begin{{{env}}}[!htbp]", "\\centering", f"\\caption{{{inline(caption)}}}\\label{{tab:{n}}}",
           "\\footnotesize" if wide else "\\small", f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
           " & ".join(inline(h) for h in head) + " \\\\", "\\midrule"]
    out += [" & ".join(inline(c) for c in r) + " \\\\" for r in body]
    out += ["\\botrule", "\\end{tabular}"]
    if note:
        out.append(f"\\footnotetext{{{inline(note)}}}")
    out.append(f"\\end{{{env}}}")
    return "\n".join(out)


def figure(caption: str, path: str, n: int) -> str:
    return "\n".join(["\\begin{figure*}[!htbp]", "\\centering",
                      f"\\includegraphics[width=\\textwidth]{{{path}}}",
                      f"\\caption{{{inline(caption)}}}\\label{{fig:{n}}}", "\\end{figure*}"])


def convert(md: str):
    lines = md.splitlines()
    title = lines[0].lstrip("# ").strip()
    start = next(i for i, l in enumerate(lines) if l.strip() == "## Abstract")
    abstract, keywords, body, back, floats = [], "", [], [], []
    section, para, lst, i = "Abstract", [], None, start + 1

    def flush():
        nonlocal para, lst
        target = {"Abstract": abstract, "Declarations": back}.get(section, body)
        if para:
            target.append(inline(" ".join(para)))
            target.append("")
            para = []
        if lst:
            kind, items = lst
            target.append(f"\\begin{{{kind}}}")
            target += [f"\\item {inline(x)}" for x in items]
            target += [f"\\end{{{kind}}}", ""]
            lst = None

    while i < len(lines):
        l = lines[i].rstrip()
        s = l.strip()
        if s == "---":
            flush(); i += 1; continue
        if s.startswith("## "):
            flush(); section = s[3:].strip()
            if section not in ("Abstract", "Declarations", "Tables", "Figures", "Additional files"):
                body.append(f"\\section{{{inline(section)}}}\n")
            if section == "Additional files":
                body.append("\\section*{Additional files}\n")
            i += 1; continue
        if s.startswith("### "):
            flush()
            h = s[4:].strip()
            (back if section == "Declarations" else body).append(
                f"\\bmhead{{{inline(h)}}}" if section == "Declarations" else f"\\subsection{{{inline(h)}}}\n")
            i += 1; continue
        if section == "Tables" and re.match(r"Table \d+\.", s):
            cap = re.sub(r"^Table \d+\.\s*", "", s)
            i += 1
            while not lines[i].strip():
                i += 1
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i]); i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            note = None
            if i < len(lines) and lines[i].strip().startswith("Note:"):
                note = lines[i].strip()[5:].strip(); i += 1
            floats.append(table(cap, rows, note, len(floats) + 1))
            continue
        if section == "Figures":
            m = re.match(r"!\[(?:Figure \d+\.\s*)?(.*)\]\((.+)\)$", s)
            if m:
                floats.append(figure(m.group(1), m.group(2), len(floats) + 1))
            elif s:
                body.append(f"% {s}")
            i += 1; continue
        if section == "Abstract" and s.startswith("**Keywords:**"):
            flush(); keywords = s.replace("**Keywords:**", "").strip(); i += 1; continue
        if not s:
            flush(); i += 1; continue
        m = re.match(r"^(-|\d+\.)\s+(.*)", s)
        if m:
            if para:
                flush()
            kind = "itemize" if m.group(1) == "-" else "enumerate"
            if lst and lst[0] != kind:
                flush()
            lst = lst or (kind, [])
            lst[1].append(m.group(2))
            i += 1; continue
        if lst and l.startswith("  "):
            lst[1][-1] += " " + s; i += 1; continue
        if lst:
            flush()
        para.append(s)
        i += 1
    flush()
    return title, abstract, keywords, body, back, floats


PREAMBLE = r"""%% GENERATED from main.md by build.py -- edit main.md, not this file.
%% Springer Nature LaTeX template (sn-jnl), Vancouver numbering for BMC.
\documentclass[pdflatex,sn-vancouver-num]{sn-jnl}
\usepackage{graphicx}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{array}
\usepackage{textcomp}
\usepackage{manyfoot}
\usepackage{url}
\raggedbottom
\begin{document}
"""


def main():
    title, abstract, keywords, body, back, floats = convert(open("main.md", encoding="utf-8").read())
    abs_tex = "\n".join(a for a in abstract if a).replace("\n", "\n\n")
    tex = [PREAMBLE,
           f"\\title[Plausibility audit of foundation models]{{{inline(title)}}}",
           "\\author*[1]{\\fnm{Jonas C.} \\sur{Wolber}}\\email{CORRESPONDING@EMAIL}",
           "%% TODO: confirm the full author list, order and affiliations before submission.",
           "\\author[1]{\\fnm{Andreas} \\sur{Schuppert}}",
           "\\affil[1]{\\orgdiv{DEPARTMENT}, \\orgname{INSTITUTION}, \\orgaddress{\\city{CITY}, \\country{COUNTRY}}}",
           f"\\abstract{{{abs_tex}}}", f"\\keywords{{{inline(keywords)}}}", "\\maketitle", "",
           "\n".join(body), "\\backmatter", "", "\n".join(back), "", "\\bibliography{references}", "",
           "\\clearpage", "\n\n".join(floats), "", "\\end{document}", ""]
    open("main.tex", "w", encoding="utf-8").write("\n".join(tex))
    print("main.tex written:", len(floats), "floats")
    if "--no-pdf" not in sys.argv:
        r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                           capture_output=True, text=True)
        print("latexmk exit", r.returncode)
        if r.returncode:
            print(r.stdout[-3000:])


if __name__ == "__main__":
    main()
