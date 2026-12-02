"""Figure 3: bounds on the maximum number of eps-robust flips vs n.
Band between the construction of Thm 1(ii) (dashed) and the upper bound of
Thm 1(i) (solid, with the binary-entropy budget and the
small-n argument), for two margins, with n-1 (no margin) for contrast."""
import sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "fig3.pdf"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
COL = {0.5: "#257de0", 0.9: "#f47230"}   # same blue/orange as Figs. 1 and 2
TXT = "#222222"
NMAX = 1e5


def kappa(e):
    return e * math.log((1 + e) / (1 - e))


def n_k(R, k):
    return sum(R ** j for j in range(k, -1, -2))


ns = np.unique(np.round(np.logspace(np.log10(2), np.log10(NMAX), 4000)).astype(np.int64))
fig, ax = plt.subplots(figsize=(3.3, 1.95))
nn = np.arange(2, 40)
ax.plot(nn, nn - 1, color="#8c8c8c", lw=1.0, zorder=1)
ends = {}
for e in (0.5, 0.9):
    R = math.floor((1 + e) / (1 - e)) + 1
    hb = -((1 + e) / 2) * math.log((1 + e) / 2) - ((1 - e) / 2) * math.log((1 - e) / 2)
    # Theorem 1(i) with the binary-entropy budget; 0 when n <= (1+e)/(1-e) (direct argument)
    up = np.array([0 if n <= (1 + e) / (1 - e) else
                   min(n - 1, math.floor((math.log(n) + hb) / kappa(e))) for n in ns])
    lo = []
    for n in ns:
        k = 0
        while n_k(R, k + 1) <= n:
            k += 1
        lo.append(min(k, n - 1))
    lo = np.array(lo)
    ax.fill_between(ns, lo, up, step="post", color=COL[e], alpha=0.22, lw=0, zorder=2)
    ax.step(ns, up, where="post", color=COL[e], lw=1.2, zorder=3)
    ax.step(ns, lo, where="post", color=COL[e], lw=1.4, ls=(0, (2.5, 1.2)), zorder=3)
    ends[e] = (up[-1], lo[-1], R)
    print(e, R, "upper@max", up[-1], "lower@max", lo[-1])
for e, (u, l, R) in ends.items():
    ax.text(NMAX * 1.3, (u + l) / 2, rf"$\varepsilon={e}$", fontsize=8, va="center",
            color=TXT)
ax.plot([], [], color=TXT, lw=1.2, label="upper bound")
ax.plot([], [], color=TXT, lw=1.2, ls=(0, (2.5, 1.2)), label="constructive lower bound")
ax.plot([], [], color="#8c8c8c", lw=1.0, label="unrestricted ($n-1$)")
ax.legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0.3, 1.02),
          handlelength=2.2, labelspacing=0.3)
ax.set_xscale("log")
ax.set_xlim(2, NMAX)
ax.set_ylim(0, 27.5)
ax.set_yticks([0, 5, 10, 15, 20])
ax.set_xlabel("answer forms per label $n$")
ax.set_ylabel(r"max. $\varepsilon$-robust flips")
ax.grid(axis="y", color="#d9d9d9", lw=0.5, zorder=0)
fig.tight_layout(pad=0.3)
fig.subplots_adjust(right=0.86)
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
