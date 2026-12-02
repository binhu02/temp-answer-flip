"""Figure 1: the 6-token running example (logits ln x, A={1,5,6}, B={2,3,7})."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
out = sys.argv[1] if len(sys.argv) > 1 else "fig1.pdf"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5,
    "axes.titlesize": 9, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "hatch.linewidth": 0.6,
})
CA, CB = "#257de0", "#f47230"
TA, TB = "#1a5fb4", "#b9471a"   # darker text shades: WCAG contrast >= 4.5:1 on white
GRID = "#d9d9d9"; TXT = "#222222"
A = [1, 5, 6]; B = [2, 3, 7]
xs = sorted(A + B)
z = {x: np.log(x) for x in xs}
T = np.logspace(np.log10(0.2), np.log10(5), 800)
beta = 1 / T
W = {x: np.exp(beta * z[x]) for x in xs}
Z = sum(W.values())
q = {x: W[x] / Z for x in xs}
M = sum(q[x] for x in A) - sum(q[x] for x in B)
Mpp = 100 * M

fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95),
                         gridspec_kw={"width_ratios": [1.05, 1.05, 0.83]})
LS_B = (0, (4, 1.6))
def tlog(ax):
    ax.set_xscale("log"); ax.set_xlim(0.2, 5)
    ax.set_xticks([0.2, 0.5, 1, 2, 5]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "5"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("temperature $T$")

# (a)
ax = axes[0]
for x in xs:
    inA = x in A
    ax.plot(T, q[x], color=CA if inA else CB, lw=1.3, ls="-" if inA else LS_B)
for t in (0.5, 1.0):
    ax.axvline(t, color="#9c9c9c", lw=0.6, ls=":", zorder=0)
tlog(ax)
ax.set_ylim(0, 0.75)
ax.set_ylabel("token probability")
ax.set_title("(a)", loc="left")
ax.grid(axis="y", color=GRID, lw=0.5)
# token labels placed on the curves (left part), semi-transparent box
pos_T = {7: 0.25, 6: 0.25, 5: 0.25, 3: 0.38, 2: 0.75, 1: 1.35}
for x, tx in pos_T.items():
    inA = x in A
    ty = x ** (1 / tx) / sum(y ** (1 / tx) for y in xs)
    ax.text(tx, ty, f"{x}{'A' if inA else 'B'}", fontsize=7.3, ha="center", va="center",
            color=TA if inA else TB, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.75))
ax.plot([], [], color=CA, lw=1.3, label="label A")
ax.plot([], [], color=CB, lw=1.3, ls=LS_B, label="label B")
ax.legend(frameon=False, fontsize=7.5, loc="upper right", handlelength=2.2,
          borderaxespad=0.2)

# (b)
ax = axes[1]
ax.axhline(0, color="#7a7a7a", lw=0.7)
ax.plot(T, Mpp, color=TXT, lw=1.3)
ax.fill_between(T, Mpp, 0, where=M > 0, color=CA, alpha=0.30, lw=0)
ax.fill_between(T, Mpp, 0, where=M < 0, facecolor=CB, alpha=0.30, lw=0)
for t in (0.5, 1.0):
    ax.axvline(t, color="#9c9c9c", lw=0.6, ls=":", zorder=0)
    ax.plot([t], [0], marker="o", ms=4, mfc="white", mec=TXT, mew=0.8, zorder=5)
tlog(ax)
ax.set_ylabel("margin $M(T)$ (pp)")
ax.text(2.2, -2.6, "B wins", fontsize=7.6, color=TXT, ha="center")
ax.text(0.70, 1.35, "A wins", fontsize=7.6, color=TXT, ha="center")
ax.set_title("(b)", loc="left")
ax.set_ylim(-6, 3)
ax.set_yticks([-6, -4, -2, 0, 2])
for yv in (-1, 1):
    ax.axhline(yv, color="#6b6b6b", lw=0.6, ls=(0, (3, 2)), zorder=1)
ax.grid(axis="y", color=GRID, lw=0.5)

# (c)
ax = axes[2]
order = sorted(xs, reverse=True)
S, s = [0], 0
for x in order:
    s += 1 if x in A else -1
    S.append(s)
S = np.array(S); pos = np.arange(len(order) + 1)
ax.axhline(0, color="#7a7a7a", lw=0.7)
for i, v in enumerate(S[1:]):
    if v != 0:
        ax.add_patch(plt.Rectangle((i, 0), 1, v, color=CA if v > 0 else CB, alpha=0.30, lw=0))
ax.step(pos, S, where="pre", color=TXT, lw=1.2)
ax.plot(pos[1:] - 0.5, S[1:], "o", ms=3.0, color=TXT, zorder=5)
for i, x in enumerate(order):
    inA = x in A
    ax.add_patch(plt.Rectangle((i + 0.06, -1.72), 0.88, 0.40, facecolor=CA if inA else CB,
                               edgecolor="white", lw=0, hatch=None if inA else "////"))
    ax.text(i + 0.5, -1.52, f"{x}{'A' if inA else 'B'}", ha="center", va="center",
            fontsize=7.5, color="#111111", fontweight="bold",
            bbox=None)
ax.set_xlim(-0.15, len(order) + 0.15)
ax.set_ylim(-1.76, 1.12)
ax.set_yticks([-1, 0, 1])
ax.spines["left"].set_bounds(-1, 1)
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.set_xlabel("tokens by logit, high $\\rightarrow$ low")
ax.set_ylabel("running count $S$")
ax.set_title("(c)", loc="left")

fig.tight_layout(pad=0.3, w_pad=1.0)
fig.subplots_adjust(wspace=0.42)
fig.savefig(out)

def outline_fonts(path):
    """AAAI forbids CID/Identity-H fonts, even inside figures: convert text to outlines."""
    import os, shutil, subprocess
    if shutil.which("gs") is None:
        print("warning: Ghostscript not found; fonts in", path, "are not outlined")
        return
    tmp = path + ".tmp.pdf"
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-dNoOutputFonts",
                    "-sDEVICE=pdfwrite", "-o", tmp, path], check=True)
    os.replace(tmp, path)


outline_fonts(out)
