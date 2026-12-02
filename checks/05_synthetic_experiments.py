"""Synthetic experiments (Table 2 and Appendix F): fraction of logit vectors with flips.
Usage: python 05_synthetic_experiments.py [vectors per setting, default 40000]
The default takes a few minutes. The logit distributions are hand-specified,
not fitted to any model."""
import sys
import numpy as np
from scipy.special import logsumexp
M = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
rng = np.random.default_rng(2026)

def scen_yesno(sd):          # S1/S2: four forms per label
    n = 4; d = rng.normal(0, sd, M)
    offA = np.c_[np.zeros(M), -(2 + rng.exponential(2, (M, n-1)))]
    offB = np.c_[np.zeros(M), -(2 + rng.exponential(2, (M, n-1)))]
    return offA + d[:, None]/2, offB - d[:, None]/2
def scen_parity():           # S3: digit parity
    z = rng.normal(0, 1.5, (M, 10)); k = rng.integers(0, 10, M)
    z[np.arange(M), k] += rng.exponential(3, M)
    return z[:, 0::2], z[:, 1::2]
def scen_syn():              # S4: synonyms, labels with different concentration
    n = 8; r = np.log(np.arange(1, n+1))
    aA = rng.uniform(1, 3, M)[:, None]; aB = rng.uniform(1, 3, M)[:, None]
    d = rng.normal(0, 2, M)[:, None]
    return d/2 - aA*r + rng.normal(0, .5, (M, n)), -d/2 - aB*r + rng.normal(0, .5, (M, n))
def scen_rand():             # S5: random control
    z = rng.normal(0, 2, (M, 10)); return z[:, :5], z[:, 5:]

def run(zA, zB, T):
    b = 1/T; flips = np.zeros(len(zA), int); eps = np.full(len(zA), np.nan); Bt = 2000
    for s in range(0, len(zA), Bt):
        L = logsumexp(zA[s:s+Bt, :, None]*b, 1) - logsumexp(zB[s:s+Bt, :, None]*b, 1)  # >0 => A wins
        sg = np.sign(L); ch = (sg[:, 1:]*sg[:, :-1]) < 0
        flips[s:s+Bt] = ch.sum(1); dl = np.abs(np.tanh(L/2))     # |delta| = |q(A)-q(B)|
        for i in np.where(ch.any(1))[0]:
            cuts = [0] + list(np.where(ch[i])[0]+1) + [L.shape[1]]
            eps[s+i] = min(dl[i, u:v].max() for u, v in zip(cuts, cuts[1:]))
    return flips, eps
def S_bound(zA, zB):
    z = np.c_[zA, zB]; lab = np.c_[np.ones_like(zA), -np.ones_like(zB)]
    S = np.cumsum(np.take_along_axis(lab, np.argsort(-z, 1), 1), 1)
    return np.array([int((r[r != 0][1:]*r[r != 0][:-1] < 0).sum()) for r in S])

Tp = np.exp(np.linspace(np.log(0.05), np.log(3), 1500))
Tf = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 3000))
scens = {"S1 Yes/No, wide gap": lambda: scen_yesno(3), "S2 Yes/No, narrow gap": lambda: scen_yesno(0.5),
         "S3 digit parity": scen_parity, "S4 synonyms (Zipf)": scen_syn, "S5 random control": scen_rand}
pct = lambda x: f"{100*x:.2f}%"
for name, f in scens.items():
    zA, zB = f()
    fp, ep = run(zA, zB, Tp); ff, _ = run(zA, zB, Tf); sb = S_bound(zA, zB)
    print(f"== {name}")
    print("  T in [0.05,3]:  >=1 flip", pct((fp>=1).mean()), " >=2", pct((fp>=2).mean()), " >=3", pct((fp>=3).mean()))
    print("  flips with margin >=0.1 in every winner interval:", pct(((fp>=1)&(ep>=0.1)).mean()), " >=0.2:", pct(((fp>=1)&(ep>=0.2)).mean()),
          " >=2 flips with margin >=0.1:", pct(((fp>=2)&(ep>=0.1)).mean()))
    print("  median margin: with a flip", round(np.nanmedian(ep[fp>=1]), 3),
          " with >=2 flips", round(np.nanmedian(ep[fp>=2]), 4) if (fp>=2).any() else "-")
    print("  T in (0.001,1000): >=1 flip", pct((ff>=1).mean()), " >=2", pct((ff>=2).mean()),
          "  vectors exceeding the Prop. C bound:", int((ff > sb).sum()))
