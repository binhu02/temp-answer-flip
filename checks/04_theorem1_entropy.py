"""Theorem 1(i) (entropy budget) on random instances, and the geometric
construction of Theorem 1(ii) / Proposition 1 with real-valued group weights
(fixed margin, number of flips ~ log n)."""
import numpy as np
def analyze(z, w, sig, bs):
    L = np.outer(bs, z) + np.log(w); L -= L.max(1, keepdims=True)
    q = np.exp(L); q /= q.sum(1, keepdims=True)
    d = q @ sig; s = np.sign(d)
    cuts = [0] + [i+1 for i in range(len(s)-1) if s[i]*s[i+1] < 0] + [len(s)]
    eps = min(np.abs(d[a:b]).max() for a, b in zip(cuts, cuts[1:]))
    return len(cuts) - 2, eps
c = lambda e: e*np.log((1+e)/(1-e))
bs = np.exp(np.linspace(np.log(200), np.log(1e-3), 6000))   # from cold to hot
rng = np.random.default_rng(0); worst = np.inf; cnt = 0
for _ in range(300):
    n = rng.integers(2, 12); z = rng.normal(size=2*n) * rng.choice([.3, 1, 3])
    sig = np.r_[np.ones(n), -np.ones(n)]
    k, eps = analyze(z, np.ones(2*n), sig, bs)
    if k > 0:
        cnt += 1; worst = min(worst, np.log(2*n)/c(eps) - k)
print(f"Theorem 1(i): {cnt} random instances with flips, smallest slack of the bound = {worst:.2f} (must be >= 0)")

print("\nTheorem 1(ii): alternating A/B groups, group j has ~R^j tokens, logit gaps 1,3,9,...")
R = np.exp(4.0)
for K in [2, 3, 4, 5]:
    z = -np.r_[0, np.cumsum(3.0**np.arange(K))]; w = R**np.arange(K+1)
    sig = np.array([(-1)**j for j in range(K+1)], float)
    k, eps = analyze(z, w, sig, np.exp(np.linspace(np.log(50), np.log(1e-4), 20000)))
    N = w.sum()
    print(f"  groups={K+1}: flips={k}  eps={eps:.3f}  ~{max(w[sig>0].sum(), w[sig<0].sum()):.1e} tokens per label  Theorem 1(i) bound={np.log(N)/c(eps):.1f}")
