"""Checks of the constants in Proposition 1 (Appendix C).

For integer R>=2, rho>1 and k flips, build the construction of Appendix C
(including the padding group) and check:
  1) |A| = |B| = n and n < (4/3) R^k;
  2) the running lead S changes sign exactly k times (the bound of Prop. C);
  3) at the checkpoints beta*_j = rho^(1/2-j) ln R the winner alternates
     with margin >= eps0;
  4) a fine sweep over beta finds exactly k flips.
Here lambda = R^-(1-rho^-1/2) + R^-(sqrt(rho)-1) / (1 - R^-2(sqrt(rho)-1)) + omega
and eps0 = (1 - lambda) / (1 + lambda).
"""
import math
import numpy as np

OMEGA = 1e-3  # upper bound on the relative weight of the padding at the checkpoints


def lam0(R, rho):
    psi = 1 - rho ** -0.5
    phi1 = rho ** 0.5 - 1
    return R ** (-psi) + R ** (-phi1) / (1 - R ** (-2 * phi1))


def kappa(e):
    return e * math.log((1 + e) / (1 - e))


def build(R, rho, k, omega=OMEGA):
    """Return (logit, token count, label sign) per group and the k+1 checkpoints. A=+1, B=-1."""
    z = -np.r_[0.0, np.cumsum(float(rho) ** np.arange(k))]
    N = np.array([float(R) ** j for j in range(k + 1)])
    sig = np.array([(-1.0) ** j for j in range(k + 1)])
    b = float(rho) ** (0.5 - np.arange(k + 1)) * math.log(R)
    P = abs((N * sig).sum())                 # difference between the label sizes
    D = math.log(1 / omega) / b[k]           # the padding group sits D below group k
    z = np.r_[z, z[k] - D]
    N = np.r_[N, P]
    sig = np.r_[sig, -sig[k]]
    return z, N, sig, b


def margin(z, N, sig, bs):
    L = np.outer(bs, z) + np.log(N)
    L -= L.max(1, keepdims=True)
    q = np.exp(L)
    q /= q.sum(1, keepdims=True)
    return q @ sig


def sign_changes(v):
    s = np.sign(v[np.abs(v) > 0])
    return int((s[1:] * s[:-1] < 0).sum())


def check(R, rho, k):
    z, N, sig, b = build(R, rho, k)
    nA, nB = N[sig > 0].sum(), N[sig < 0].sum()
    assert nA == nB, "label sizes must be equal"
    n = nA
    assert n < 4 / 3 * R ** k
    S = np.cumsum(N * sig)                   # running lead, tokens by decreasing logit
    s = sign_changes(S[:-1])
    lam = lam0(R, rho) + OMEGA
    eps0 = (1 - lam) / (1 + lam)
    Mtest = margin(z, N, sig, b) * np.array([(-1.0) ** j for j in range(k + 1)])
    bs = np.exp(np.linspace(math.log(10 * b[0]), math.log(1e-4 * b[k]), 60000))
    M = margin(z, N, sig, bs)
    sg = np.sign(M)
    cuts = [0] + [i + 1 for i in range(len(sg) - 1) if sg[i] * sg[i + 1] < 0] + [len(sg)]
    flips = len(cuts) - 2
    eps_scan = min(np.abs(M[a:c]).max() for a, c in zip(cuts, cuts[1:]))
    ok = (s == k) and (flips == k) and (Mtest.min() >= eps0)
    upper = math.log(2 * n) / kappa(eps_scan)
    lower = math.log(0.75 * n) / math.log(R)
    print(f"  R={R:<4} rho={rho:<6} k={k}: n={n:.3e}  S sign changes={s}  swept flips={flips}  "
          f"eps0(formula)={eps0:.4f}  min checkpoint margin={Mtest.min():.4f}  swept eps={eps_scan:.4f}  "
          f"k>log_R(3n/4)={lower:.2f}  Thm 1(i) bound={upper:.1f}  {'OK' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    print("Formula values (without the padding term omega):")
    for R, rho in [(math.exp(4), 3), (55, 3), (2, 400), (3, 400), (9, 400), (99, 10000)]:
        l = lam0(R, rho)
        lim = (R - 1) / (R + 1)
        print(f"  R={R:<8.4g} rho={rho:<6}: lambda={l:.4f}  eps0={(1-l)/(1+l):.4f}  "
              f"rho->inf limit (R-1)/(R+1)={lim:.4f}")
    print(f"\nCase-by-case check (omega={OMEGA}):")
    allok = True
    for R, rho in [(55, 3), (2, 400), (3, 400), (9, 400), (99, 10000)]:
        for k in [2, 3, 4, 5]:
            allok &= check(R, rho, k)
    print("\nAll checks passed" if allok else "\nSome checks FAILED")
