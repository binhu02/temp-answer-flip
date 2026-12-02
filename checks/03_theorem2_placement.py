"""Theorem 2: the paired ("dipole") construction flips exactly n-1 times,
near the prescribed beta = i*ln 4 (60-digit working precision)."""
import numpy as np
from numpy.polynomial import polynomial as P
from mpmath import mp, mpf, exp
mp.dps = 60
def F(zA, zB, b): return sum(exp(b*z) for z in zA) - sum(exp(b*z) for z in zB)
for n in [3, 4, 5, 6, 8]:
    c = P.polyfromroots([4.0**i for i in range(1, n)])
    d = 1e-3 / np.abs(c).max()
    zA, zB = [], []
    for j, cj in enumerate(c):
        hi, lo = mpf(j) + mpf(d*abs(cj)), mpf(j)
        (zA if cj > 0 else zB).append(hi); (zB if cj > 0 else zA).append(lo)
    order = ''.join('A' if z in zA else 'B' for z in sorted(zA + zB, reverse=True))
    bs = np.linspace(1e-3, n*np.log(4) + 1, 6000)
    s = [np.sign(float(F(zA, zB, mpf(b)))) for b in bs]
    ch = [bs[i] for i in range(len(s)-1) if s[i] != s[i+1]]
    print(f"n={n}: flips={len(ch)} (target {n-1})  located at={np.round(ch,2)}  targets={np.round(np.arange(1,n)*np.log(4),2)}  queue={order}")
