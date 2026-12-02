"""Figure 2: the entropy cost behind Theorem 1(i), drawn in the (entropy, margin)
plane on the construction of Theorem 1(ii) with R=4, rho=30, k=3, D=1e5
(n=68 forms per label, eps=0.5). As T increases the point (H(T), M(T)) moves
right; every alternation between the two eps-zones advances H by >= kappa(eps),
and H never exceeds ln(2n)."""
import sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "fig2.pdf"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
CA, CB, TXT = "#257de0", "#f47230", "#222222"
R, rho, k, D, eps = 4, 30.0, 3, 1e5, 0.5

z = [0.0]
for j in range(k):
    z.append(z[-1] - rho ** j)
cnt = [R ** j for j in range(k + 1)]
lab = [1 if j % 2 == 0 else -1 for j in range(k + 1)]
pad = abs(sum((-R) ** j for j in range(k + 1)))
zs = np.array(sum([[z[j]] * cnt[j] for j in range(k + 1)], []) + [z[k] - D] * pad)
ls = np.array(sum([[lab[j]] * cnt[j] for j in range(k + 1)], []) + [-lab[k]] * pad)
n = len(zs) // 2
assert (ls == 1).sum() == (ls == -1).sum() == n


def state(T):
    T = np.atleast_1d(T)
    L = (1 / T)[:, None] * zs[None, :]
    L -= L.max(1, keepdims=True)
    q = np.exp(L)
    q /= q.sum(1, keepdims=True)
    return (q * ls).sum(1), -(q * np.log(np.where(q > 0, q, 1))).sum(1)


T = np.logspace(math.log10(rho ** -0.5 / math.log(R)), 7, 6000)   # start at T_0
M, H = state(T)
kap = eps * math.log((1 + eps) / (1 - eps))
Hmax = math.log(2 * n)
cps = np.array([rho ** (j - 0.5) / math.log(R) for j in range(k + 1)])
Mc, Hc = state(cps)

fig, ax = plt.subplots(figsize=(3.3, 1.9))
ax.axhspan(eps, 1.08, color=CA, alpha=0.14, lw=0)
ax.axhspan(-1.1, -eps, color=CB, alpha=0.16, lw=0)
ax.axhline(0, color="#9c9c9c", lw=0.5)
ax.axvline(Hmax, color="#7a7a7a", lw=0.8, ls="--")
ax.text(Hmax - 0.06, 0.93, r"$\ln 2n$", fontsize=7.8, ha="right", va="center", color=TXT)
ax.plot(H, M, color=TXT, lw=1.0)
i = np.searchsorted(T, 20.0)
ax.annotate("", xy=(H[i + 40], M[i + 40]), xytext=(H[i], M[i]),
            arrowprops=dict(arrowstyle="-|>", lw=0.8, color=TXT, mutation_scale=7))
ax.plot(Hc, Mc, "o", ms=3.6, color=TXT, zorder=5)
for j in range(k + 1):
    dy = -0.13 if j == 0 else (0.10 if Mc[j] > 0 else -0.10)
    ax.text(Hc[j] + 0.1, Mc[j] + dy, rf"$T_{j}$", fontsize=7.8,
            va="bottom" if dy > 0 else "top", color=TXT)
# entropy gained between consecutive checkpoints (thin bracket) vs the
# guaranteed minimum kappa(eps) (thick bar)
yb = -1.24
for j in range(k):
    ax.plot([Hc[j], Hc[j + 1]], [yb, yb], color="#a8a8a8", lw=0.8)
    for xe in (Hc[j], Hc[j + 1]):
        ax.plot([xe, xe], [yb - 0.05, yb + 0.05], color="#a8a8a8", lw=0.8)
    ax.plot([Hc[j], Hc[j] + kap], [yb, yb], color="#111111", lw=3.2, solid_capstyle="butt")
ax.text(Hc[0] + kap / 2, yb + 0.05, r"$\kappa(\varepsilon)$", fontsize=7.4, va="bottom",
        ha="center", color=TXT)
ax.set_xlim(0, Hmax + 0.15)
ax.set_ylim(-1.34, 1.08)
ax.set_yticks([-1, -eps, 0, eps, 1])
ax.spines["left"].set_bounds(-1.08, 1.08)
ax.set_yticklabels(["$-1$", r"$-\varepsilon$", "0", r"$\varepsilon$", "1"])
ax.set_xlabel("token entropy $H(T)$ (nats)")
ax.set_ylabel("margin $M(T)$")
fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.215)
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
print("n", n, "margins", np.round(Mc, 3), "H", np.round(Hc, 3), "gains",
      np.round(np.diff(Hc), 3), "kappa", round(kap, 3), "ln2n", round(Hmax, 3),
      "H at T=1e7", round(H[-1], 3))
