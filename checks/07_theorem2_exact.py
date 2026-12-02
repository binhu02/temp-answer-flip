"""Theorem 2 (exact placement, Appendix D): solve the implicit-function
construction at 50-digit precision and check that the merged winner flips
exactly at the prescribed beta_i = i*ln 4 and nowhere else.

Tokens: B at logit j, A at logit j + d_j (j = 0..n-1), with d_{n-1} = t small.
"""
import mpmath as mp

mp.mp.dps = 50


def poly_from_roots(r):
    """Coefficients c_0..c_m of prod (x - r_i), low to high."""
    c = [mp.mpf(1)]
    for ri in r:
        c = [-ri * c[0]] + [c[j - 1] - ri * c[j] for j in range(1, len(c))] + [c[-1]]
    return c


def solve_exact(betas):
    n = len(betas) + 1
    c = poly_from_roots([mp.e ** b for b in betas])
    t = mp.mpf("1e-6") / max(abs(x) for x in c)

    def Phi(*dfree):
        d = list(dfree) + [t]
        return [sum(mp.e ** (j * b) * (mp.e ** (b * d[j]) - 1) for j in range(n)) / mp.e ** ((n - 1) * b)
                for b in betas]

    sol = mp.findroot(Phi, [t * cj for cj in c[:-1]])
    d = [sol[i] for i in range(n - 1)] if hasattr(sol, "rows") else [sol]
    return d + [t], c


for n in [2, 3, 4, 5, 6]:
    betas = [mp.mpf(i) * mp.log(4) for i in range(1, n)]
    d, c = solve_exact(betas)
    zA = [j + d[j] for j in range(n)]
    zB = [mp.mpf(j) for j in range(n)]
    F = lambda b: sum(mp.e ** (b * z) for z in zA) - sum(mp.e ** (b * z) for z in zB)
    res = max(abs(F(b)) / mp.e ** ((n - 1) * b) for b in betas)
    grid = [mp.mpf("1e-3") + (n * mp.log(4) + 1) * k / 400 for k in range(401)]
    sg = [mp.sign(F(b)) for b in grid]
    flips = sum(1 for k in range(400) if sg[k] * sg[k + 1] < 0)
    signs = all(mp.sign(d[j]) == mp.sign(c[j]) for j in range(n))
    print(f"n={n}: residual at targets {mp.nstr(res, 3)}  flips on grid={flips} (target {n - 1})  "
          f"sign(d_j)=sign(c_j): {signs}  max|d_j|={mp.nstr(max(abs(x) for x in d), 3)}")
