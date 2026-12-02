"""Proposition C: on random instances, the number of flips is at most the number
of sign changes s of the running lead S (tokens queued by decreasing logit)."""
import numpy as np
rng = np.random.default_rng(0)
bs = np.linspace(1e-3, 30, 4000)
bad, tight = 0, 0
for _ in range(400):
    n = rng.integers(2, 8)
    z = rng.normal(size=2*n) * 2
    lab = rng.permutation([1]*n + [-1]*n)
    S = np.cumsum(lab[np.argsort(-z)]); s = S[S != 0]
    bound = int((s[1:] * s[:-1] < 0).sum())
    G = (np.exp(np.outer(bs, z - z.max())) * lab).sum(1)
    flips = int((np.sign(G[1:]) * np.sign(G[:-1]) < 0).sum())
    bad += flips > bound; tight += flips == bound
print(f"400 random instances: {bad} violate the bound; the bound is attained in {tight}")
